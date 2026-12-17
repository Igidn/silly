"""silly training loop (JAX/XLA, pmap over 2x T4).

Usage
-----
    # synthetic smoke (no data needed)
    python -m train.train --synthetic --steps 20 --run-dir runs/smoke
    # real packed stream, explicit files (backwards compatible)
    python -m train.train --tokens tok.npy --offsets offsets.npy \
        --variant silly-loop --seq-len 4096 --run-dir runs/silly-loop
    # real packed stream from data-v1/train (+ data-v1/val if present)
    python -m train.train --data-dir data-v1 --variant silly-loop \
        --seq-len 4096 --run-dir runs/silly-loop
    python -m train.train ... --resume latest

What the loop does, per optimizer step:
  1. ``BatchPlan`` yields the global batch (256 rows x seq_len) split as
     [accum, n_devices, micro_batch] -- identical data for 1 or 2 processes.
  2. Each device runs ``lax.scan`` over its microbatch stack, accumulating
     gradients of the *scaled* loss (static loss scale) without all-reducing
     per microbatch.
  3. Gradients are unscaled, averaged, all-reduced once (``lax.pmean``), clipped
     by global norm, then split: Muon on body 2-D matrices (it sees the gradient
     summed over all 4 loop applications), AdamW on emb/head/norms/loop emb/
     LayerScale via ``optax.apply_updates``.
  4. On any non-finite gradient the whole step is skipped collectively
     (``lax.pmin``) and the loss scale halves; +20% every 100 clean steps.

The checkpoint stores params, both optimizer states, the loss-scale
bookkeeping and the step -- which is also the data cursor, because BatchPlan is
a pure function of (step, seed).
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

import jax
import jax.numpy as jnp

from . import checkpoint as ckpt
from .config import TrainConfig, train_config
from .data import BatchPlan, PackedTokenStream, synthetic_stream
from .model import build_rope, init_params, loss_parts
from .optim import (
    adamw_apply,
    clip_by_global_norm,
    cosine_lr,
    make_adamw,
    muon_update,
    partition_params,
    tree_all_finite,
    update_loss_scale,
)

BATCH_KEYS = ("ids", "labels", "seg", "weight")


def _load_env(path: str | os.PathLike[str] = ".env") -> None: # why not just use dot env ffs
    """Load ``KEY=VALUE`` lines from a ``.env`` file without clobbering existing env vars."""
    p = Path(path)
    if not p.exists():
        return
    for raw in p.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def make_wandb_logger(project: str | None = None,
                      entity: str | None = None,
                      name: str | None = None,
                      config: dict | None = None,
                      enabled: bool = True):
    """Return a ``row -> None`` callback that logs to wandb, or a no-op.

    Requires ``WANDB_API_KEY`` to be set (e.g. via ``.env``) when enabled.
    """
    if not enabled:
        return lambda row: None
    try:
        import wandb # just import it at the start bro no body cares
    except ImportError as exc:
        raise ImportError(
            "wandb logging requested but the `wandb` package is not installed. "
            "Install it with `uv add --group dev wandb` or `pip install wandb`."
        ) from exc
    wandb.init(project=project, entity=entity, name=name, config=config,
               reinit=True, allow_val_change=True)
    return wandb.log


# ---------------------------------------------------------------------------
# data helpers
# ---------------------------------------------------------------------------
class RowSubset:
    """A contiguous row view of a PackedTokenStream (train / val split)."""

    def __init__(self, dataset, start: int, stop: int):
        self.dataset = dataset
        self.start = start
        self.stop = stop

    @property
    def n_rows(self) -> int:
        return self.stop - self.start

    @property
    def seq_len(self) -> int:
        return self.dataset.seq_len

    def row(self, index: int):
        return self.dataset.row(self.start + index)

    def rows(self, indices):
        return self.dataset.rows(np.asarray(indices) + self.start)


def stack_micro_batches(plan: BatchPlan, step: int):
    """[n_devices, accum, micro_batch, S] arrays, ready for pmap in_axes=0."""
    per_rank = [plan.micro_batches(step, rank) for rank in range(plan.n_devices)]
    return {k: jnp.asarray(np.stack([b[k] for b in per_rank])) for k in BATCH_KEYS}


def load_array(path: str | os.PathLike[str]):
    path = str(path)
    if path.endswith(".npy"):
        return np.load(path, mmap_mode="r")
    # Raw packed-stream fallback: the dataset pipeline (s3_pack.py, tok-mix-v2)
    # writes uint16 token streams (vocab 49,154 < 65,536). Verified on
    # nn@192.168.0.111:/home/nn/ai/dataset-pipeline/tok-mix-v2 (137 uint16 bins).
    return np.memmap(path, dtype=np.uint16, mode="r")


# ---------------------------------------------------------------------------
# pmap steps
# ---------------------------------------------------------------------------
def make_train_step(cfg: TrainConfig):
    mcfg, ocfg = cfg.model, cfg.optim
    cos, sin = build_rope(mcfg.seq_len, mcfg.head_dim, mcfg.rope_theta)

    def step(params, adam_state, muon_buf, tokens, labels, seg, weight, scale, lr):
        muon_params, adam_params = partition_params(params)

        def micro_loss(pp, tok, lab, sg, wt):
            ce_sum, w_sum = loss_parts(
                pp, tok, lab, wt, sg, mcfg, cos, sin,
                remat=cfg.remat, attn_impl=cfg.attn_impl,
                block_q=cfg.attn_block_q, block_k=cfg.attn_block_k,
            )
            return ce_sum * scale, w_sum

        def body(carry, batch):
            grads_acc, finite_acc, loss_acc, weight_acc = carry
            tok, lab, sg, wt = batch
            (loss, w_sum), grads = jax.value_and_grad(micro_loss, has_aux=True)(
                params, tok, lab, sg, wt
            )
            finite_acc = finite_acc & tree_all_finite(grads)
            grads_acc = jax.tree_util.tree_map(jnp.add, grads_acc, grads)
            return (
                grads_acc, finite_acc, loss_acc + loss, weight_acc + w_sum
            ), None

        zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
        (grads, finite, loss_sum, weight_sum), _ = jax.lax.scan(
            body,
            (zeros, jnp.bool_(True), jnp.float32(0.0), jnp.float32(0.0)),
            (tokens, labels, seg, weight),
        )

        # Exact data-parallel reduction of sum(w*ce)/sum(w): each rank has a
        # partial numerator and denominator; pmean of both averages over ranks.
        # Averaging per-rank *means* instead would be wrong when ranks hold
        # different numbers of trainable tokens.
        grads, loss_sum, weight_sum = jax.lax.pmean(
            (grads, loss_sum, weight_sum), "dp"
        )
        weight_sum = jnp.maximum(weight_sum, 1.0)
        grads = jax.tree_util.tree_map(lambda g: g / (scale * weight_sum), grads)
        finite = jax.lax.pmin(finite.astype(jnp.int32), "dp").astype(jnp.bool_)
        grads, gnorm, _ = clip_by_global_norm(grads, ocfg.grad_clip)

        muon_grads = {k: grads[k] for k in muon_params}
        muon_new, buf_new = muon_update(muon_params, muon_grads, muon_buf, lr, ocfg)
        adam_grads = {k: grads[k] for k in adam_params}
        adam_new, adam_state_new = adamw_apply(
            adam_params, adam_grads, adam_state, lr, ocfg
        )

        new_params = dict(params)
        new_params.update(muon_new)
        new_params.update(adam_new)

        # collective skip: every replica applies or skips together
        keep = finite
        params_final = jax.tree_util.tree_map(
            lambda new, old: jnp.where(keep, new, old), new_params, params
        )
        buf_final = jax.tree_util.tree_map(
            lambda new, old: jnp.where(keep, new, old), buf_new, muon_buf
        )
        adam_final = jax.tree_util.tree_map(
            lambda new, old: jnp.where(keep, new, old), adam_state_new, adam_state
        )
        loss_val = loss_sum / (scale * weight_sum)
        return {
            "p": params_final,
            "adam_state": adam_final,
            "muon_buf": buf_final,
            "loss": loss_val,
            "gnorm": gnorm,
            "finite": finite,
        }

    return jax.pmap(
        step,
        axis_name="dp",
        in_axes=(None, None, None, 0, 0, 0, 0, None, None),
        out_axes={
            "p": None,
            "adam_state": None,
            "muon_buf": None,
            "loss": 0,
            "gnorm": 0,
            "finite": 0,
        },
    )


def make_eval_step(cfg: TrainConfig):
    mcfg = cfg.model
    cos, sin = build_rope(mcfg.seq_len, mcfg.head_dim, mcfg.rope_theta)

    def eval_step(params, tokens, labels, seg, weight):
        def body(carry, batch):
            tok, lab, sg, wt = batch
            ce_sum, w_sum = loss_parts(
                params, tok, lab, wt, sg, mcfg, cos, sin,
                remat=False, attn_impl=cfg.attn_impl,
                block_q=cfg.attn_block_q, block_k=cfg.attn_block_k,
            )
            return (carry[0] + ce_sum, carry[1] + w_sum), None

        return jax.lax.scan(
            body, (jnp.float32(0.0), jnp.float32(0.0)),
            (tokens, labels, seg, weight),
        )[0]

    return jax.pmap(
        eval_step, axis_name="dp", in_axes=(None, 0, 0, 0, 0), out_axes=0
    )


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------
def save(run_dir, step, params, adam_state, muon_buf, scale, clean_streak, cfg):
    state = {"params": params, "adam_state": adam_state, "muon_buf": muon_buf}
    meta = {
        "step": step,
        "loss_scale": float(scale),
        "clean_streak": int(clean_streak),
        "seed": cfg.seed,
        "variant": cfg.variant,
        "seq_len": cfg.model.seq_len,
        "config": asdict(cfg),
    }
    return ckpt.save_checkpoint(ckpt.checkpoint_path(run_dir, step), state, meta)


def train(
    cfg: TrainConfig,
    train_plan: BatchPlan,
    val_plan: BatchPlan | None = None,
    resume: str | None = None,
    eval_batches: int = 4,
    log=None,
    wandb_log=None,
    stop_after_step: int | None = None,
) -> dict:
    n_dev = jax.local_device_count()
    if train_plan.n_devices != n_dev:
        raise ValueError(
            f"train_plan.n_devices {train_plan.n_devices} != local device "
            f"count {n_dev}; rebuild the plan for these devices"
        )
    if val_plan is not None and val_plan.n_devices != n_dev:
        raise ValueError(
            f"val_plan.n_devices {val_plan.n_devices} != local device "
            f"count {n_dev}; rebuild the plan for these devices"
        )
    if n_dev != cfg.data.n_devices:
        cfg = replace(cfg, data=replace(cfg.data, n_devices=n_dev))
    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    log = log or (lambda row: None)
    wandb_log = wandb_log or (lambda row: None)
    log_path = run_dir / "metrics.jsonl"

    params = init_params(cfg.model, seed=cfg.seed)
    muon_params, adam_params = partition_params(params)
    muon_buf = {k: jnp.zeros_like(v) for k, v in muon_params.items()}
    adam_state = make_adamw(cfg.optim).init(adam_params)
    scale = cfg.optim.loss_scale_init
    clean_streak = 0
    start_step = 0

    if resume:
        path = resume
        if resume == "latest":
            latest = ckpt.latest_checkpoint(run_dir)
            if latest is None:
                raise FileNotFoundError(f"no checkpoint in {run_dir}")
            path = latest[1]
        template = {"params": params, "adam_state": adam_state, "muon_buf": muon_buf}
        loaded, meta = ckpt.load_checkpoint(path, template)
        # Deepen validation vs the stored full config. optim.total_steps is
        # legitimately extended on resume; data.n_devices/micro_batch are
        # device-count independent by design, so neither is compared.
        mismatched = []
        saved_cfg = meta.get("config")
        if isinstance(saved_cfg, dict):
            saved_norm = json.loads(json.dumps(saved_cfg))
            current_norm = json.loads(json.dumps(asdict(cfg)))
            if saved_norm.get("model") != current_norm.get("model"):
                mismatched.append("model")
            if "variant" in saved_norm and saved_norm.get("variant") != cfg.variant:
                mismatched.append("variant")
            saved_data = saved_norm.get("data") or {}
            current_data = current_norm.get("data") or {}
            for field in ("global_batch_rows", "seq_len"):
                if saved_data.get(field) != current_data.get(field):
                    mismatched.append(f"data.{field}")
        elif meta.get("variant") != cfg.variant or meta.get("seq_len") != cfg.model.seq_len:
            mismatched.append("model")
        if mismatched:
            raise ValueError(
                f"resume mismatch in sections: {', '.join(mismatched)} "
                f"(checkpoint {path} vs run {cfg.variant}/{cfg.model.seq_len})"
            )
        if meta.get("seed") != cfg.seed:
            raise ValueError("resume seed mismatch -- the data order would differ")
        params = loaded["params"]
        adam_state = loaded["adam_state"]
        muon_buf = loaded["muon_buf"]
        scale = meta["loss_scale"]
        clean_streak = meta["clean_streak"]
        start_step = meta["step"]
        print(f"resumed {path} at step {start_step}", flush=True)

    if start_step >= cfg.optim.total_steps:
        raise ValueError(
            f"start_step {start_step} >= total_steps {cfg.optim.total_steps}; "
            "nothing to run (extend total_steps to resume further)"
        )

    pstep = make_train_step(cfg)
    peval = make_eval_step(cfg) if val_plan is not None else None

    total_steps = cfg.optim.total_steps
    end_step = total_steps if stop_after_step is None else min(total_steps, stop_after_step)
    skipped = 0
    t_start = time.perf_counter()
    t_tokens = 0
    losses = []
    actual_end_step = start_step

    for step in range(start_step, end_step):
        batch = stack_micro_batches(train_plan, step)
        lr = jnp.float32(cosine_lr(step, cfg.optim))
        t0 = time.perf_counter()
        out = pstep(
            params, adam_state, muon_buf,
            batch["ids"], batch["labels"], batch["seg"], batch["weight"],
            jnp.float32(scale), lr,
        )
        jax.block_until_ready(out["loss"])
        dt = time.perf_counter() - t0

        params = out["p"]
        adam_state = out["adam_state"]
        muon_buf = out["muon_buf"]
        finite = bool(np.all(np.asarray(out["finite"])))
        loss = float(np.mean(np.asarray(out["loss"])))
        gnorm = float(np.mean(np.asarray(out["gnorm"])))

        if finite:
            losses.append(loss)
        else:
            skipped += 1
            losses.append(float("nan"))
        # update_loss_scale solely owns streak transitions (increments/resets).
        scale, clean_streak = update_loss_scale(finite, scale, clean_streak, cfg.optim)
        actual_end_step = step + 1
        t_tokens += cfg.data.tokens_per_step
        tok_s = cfg.data.tokens_per_step / dt if dt > 0 else 0.0

        # wandb: log every step
        wandb_log({
            "step": step,
            "loss": loss,
            "grad_norm": gnorm,
            "lr": float(lr),
            "loss_scale": float(scale),
            "skipped": skipped,
            "finite": finite,
            "tokens": (step + 1) * cfg.data.tokens_per_step,
            "tokens_per_sec": tok_s,
            "step_ms": dt * 1e3,
        })

        if cfg.log_every and (step % cfg.log_every == 0 or step == end_step - 1):
            row = {
                "step": step,
                "loss": loss,
                "grad_norm": gnorm,
                "lr": float(lr),
                "loss_scale": float(scale),
                "skipped": skipped,
                "finite": finite,
                "tokens": (step + 1) * cfg.data.tokens_per_step,
                "tokens_per_sec": tok_s,
                "step_ms": dt * 1e3,
            }
            print(
                f"step {step:6d} loss {loss:8.4f} gnorm {gnorm:7.4f} "
                f"lr {float(lr):.3e} scale {scale:8.0f} "
                f"{tok_s / 1e3:7.1f}k tok/s",
                flush=True,
            )
            log(row)
            with open(log_path, "a") as fh:
                fh.write(json.dumps(row) + "\n")

        if cfg.eval_every and peval is not None and (step + 1) % cfg.eval_every == 0:
            val_ce = val_w = 0.0
            for b in range(eval_batches):
                vb = stack_micro_batches(val_plan, b)
                ce, w = peval(params, vb["ids"], vb["labels"], vb["seg"], vb["weight"])
                jax.block_until_ready(ce)
                val_ce += float(np.sum(np.asarray(ce)))
                val_w += float(np.sum(np.asarray(w)))
            row = {"step": step, "val_loss": val_ce / max(val_w, 1.0)}
            print(f"step {step:6d} val_loss {row['val_loss']:.4f}", flush=True)
            log(row)
            with open(log_path, "a") as fh:
                fh.write(json.dumps(row) + "\n")

        if cfg.checkpoint_every and (step + 1) % cfg.checkpoint_every == 0:
            path = save(run_dir, step + 1, params, adam_state, muon_buf,
                        scale, clean_streak, cfg)
            ckpt.prune_checkpoints(run_dir, cfg.keep_last_checkpoints)
            print(f"checkpoint {path}", flush=True)

    path = save(run_dir, actual_end_step, params, adam_state, muon_buf, scale,
                clean_streak, cfg)
    ckpt.prune_checkpoints(run_dir, cfg.keep_last_checkpoints)

    elapsed = time.perf_counter() - t_start
    summary = {
        "steps": actual_end_step - start_step,
        "tokens": t_tokens,
        "elapsed_s": elapsed,
        "tokens_per_sec": t_tokens / elapsed if elapsed > 0 else 0.0,
        "final_loss": losses[-1] if losses else None,
        "skipped_steps": skipped,
        "final_loss_scale": float(scale),
        "final_checkpoint": str(path),
        "params": int(sum(np.size(v) for v in jax.tree_util.tree_leaves(params))),
    }
    print(json.dumps(summary, indent=2), flush=True)
    with open(run_dir / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="silly trainer (JAX, pmap)")
    parser.add_argument("--tokens", help="packed token stream (.npy or raw uint16 .bin, see transfer/merge_tokmix.py)")
    parser.add_argument("--offsets", help="document start offsets (.npy)")
    parser.add_argument("--loss-mask", help="optional per-token loss mask (.npy)")
    parser.add_argument("--synthetic", action="store_true",
                        help="use the synthetic stream instead of files")
    parser.add_argument("--data-dir", type=Path, default=Path("data-v1"),
                        help="root dir containing train/ and val/ packed streams "
                             "(default: data-v1)")
    parser.add_argument("--train-dir", type=Path, default=None,
                        help="override train stream dir (default: <data-dir>/train)")
    parser.add_argument("--val-dir", type=Path, default=None,
                        help="override val stream dir (default: <data-dir>/val)")
    parser.add_argument("--variant", default="silly-loop",
                        choices=["silly-loop", "silly-base"])
    parser.add_argument("--seq-len", type=int, default=4_096)
    parser.add_argument("--steps", type=int, default=None,
                        help="total optimizer steps (also sets the LR schedule horizon)")
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--resume", default=None, help="'latest' or a checkpoint path")
    parser.add_argument("--val-fraction", type=float, default=0.01)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb-project", default=None,
                        help="wandb project name (enables wandb logging)")
    parser.add_argument("--wandb-entity", default=None, help="wandb entity/team")
    parser.add_argument("--wandb-name", default=None, help="wandb run name")
    parser.add_argument("--no-wandb", action="store_true",
                        help="disable wandb even if --wandb-project is set")
    parser.add_argument("--no-window-kernel", action="store_true",
                        help="use the explicit [B,1,S,S] mask reference path "
                             "(same as --attn-impl explicit)")
    parser.add_argument("--attn-impl", default=None,
                        choices=["chunked", "kernel", "explicit"],
                        help="attention path (default: chunked tiled kernel; "
                             "see reports/attn-chunked.md)")
    parser.add_argument("--attn-block-q", type=int, default=None,
                        help="query rows per chunked-attention tile (default 512)")
    parser.add_argument("--attn-block-k", type=int, default=None,
                        help="key rows per chunked-attention tile (default 512)")
    parser.add_argument("--no-remat", action="store_true")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override nested config, e.g. model__dim=768")
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> TrainConfig:
    cfg = train_config(args.variant, seq_len=args.seq_len, total_steps=args.steps)
    overrides = {k: v for k, v in {
        "seed": args.seed,
        "log_every": args.log_every,
        "eval_every": args.eval_every,
        "checkpoint_every": args.checkpoint_every,
        "remat": not args.no_remat,
    }.items()}
    if args.attn_impl:
        overrides["attn_impl"] = args.attn_impl
    if args.no_window_kernel:
        overrides["attn_impl"] = "explicit"
    if args.attn_block_q:
        overrides["attn_block_q"] = args.attn_block_q
    if args.attn_block_k:
        overrides["attn_block_k"] = args.attn_block_k
    if args.run_dir:
        overrides["run_dir"] = args.run_dir
    for item in args.set:
        key, _, value = item.partition("=")
        try:
            overrides[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            overrides[key] = value
    return cfg.with_overrides(**overrides)


def main(argv=None) -> int:
    args = parse_args(argv)
    _load_env(".env")
    cfg = config_from_args(args)
    if cfg.run_dir is None:
        cfg = replace(cfg, run_dir=f"runs/{cfg.variant}")
    # the batch layout must match the devices pmap will actually use
    cfg = replace(cfg, data=replace(cfg.data, n_devices=jax.local_device_count()))
    Path(cfg.run_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(cfg.run_dir) / "config.json", "w") as fh:
        json.dump(asdict(cfg), fh, indent=2, default=str)

    wandb_enabled = bool(args.wandb_project) and not args.no_wandb
    wandb_logger = make_wandb_logger(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=args.wandb_name,
        config=asdict(cfg),
        enabled=wandb_enabled,
    )

    print(f"jax {jax.__version__} devices {jax.device_count()} "
          f"{[d.platform for d in jax.devices()]}", flush=True)

    _dev_platforms = {d.platform for d in jax.devices()}
    _has_gpu = any(p in ("gpu", "cuda") for p in _dev_platforms)
    if not _has_gpu:
        raise SystemExit(
            "no GPU device found for JAX (platforms: "
            f"{sorted(_dev_platforms)}). Training on CPU is not supported here — "
            "unset VIRTUAL_ENV and run `uv sync --extra cuda` so the project .venv "
            "picks up the CUDA jaxlib, then re-run."
        )
    n_dev = jax.local_device_count()

    def _load_stream(tokens_path, offsets_path, loss_mask_path, seq_len):
        """Build a PackedTokenStream from tokens/offsets (+ optional loss mask)."""
        return PackedTokenStream(
            load_array(tokens_path),
            load_array(offsets_path),
            seq_len,
            loss_mask=load_array(loss_mask_path) if loss_mask_path else None,
        )

    def _find_tokens(stream_dir: Path) -> Path | None:
        """Locate the packed token stream in a data dir (`.npy` or raw `.bin`)."""
        for name in ("tokens.npy", "tokens.bin", "tokens"):
            p = stream_dir / name
            if p.exists():
                return p
        return None

    def _find_offsets(stream_dir: Path) -> Path | None:
        p = stream_dir / "offsets.npy"
        return p if p.exists() else None

    def _find_loss_mask(stream_dir: Path, override) -> Path | None:
        if override is not None:
            p = Path(override)
            return p if p.exists() else None
        for name in ("loss_mask.npy", "loss_mask.bin"):
            p = stream_dir / name
            if p.exists():
                return p
        return None

    if args.synthetic:
        train_stream = synthetic_stream(seq_len=cfg.data.seq_len, seed=cfg.seed)
        val_stream = None
    elif args.tokens or args.offsets:
        # Explicit single-stream mode (backwards compatible).
        if not args.tokens or not args.offsets:
            raise SystemExit("--tokens and --offsets are required (or --synthetic)")
        train_stream = _load_stream(
            args.tokens, args.offsets, args.loss_mask, cfg.data.seq_len,
        )
        val_stream = None
    else:
        # Default mode: read from data-v1/train (+ data-v1/val if present).
        # These directories are not part of the repo; they are provisioned on
        # the training machine (they deliberately do not exist here).
        train_dir = args.train_dir or (args.data_dir / "train")
        val_dir = args.val_dir or (args.data_dir / "val")
        train_tok = _find_tokens(train_dir)
        train_off = _find_offsets(train_dir)
        if train_tok is None or train_off is None:
            raise SystemExit(
                f"missing train stream in {train_dir}: expected tokens.npy/tokens.bin "
                f"and offsets.npy (use --synthetic or pass --tokens/--offsets)"
            )
        train_stream = _load_stream(
            train_tok, train_off,
            _find_loss_mask(train_dir, args.loss_mask),
            cfg.data.seq_len,
        )
        val_stream = None
        val_tok = _find_tokens(val_dir)
        val_off = _find_offsets(val_dir)
        if val_tok is not None and val_off is not None:
            val_stream = _load_stream(
                val_tok, val_off,
                _find_loss_mask(val_dir, args.loss_mask),
                cfg.data.seq_len,
            )

    if val_stream is not None:
        train_rows, val_rows = train_stream, val_stream
    else:
        n_val = int(train_stream.n_rows * args.val_fraction)
        if n_val > 0:
            train_rows = RowSubset(train_stream, 0, train_stream.n_rows - n_val)
            val_rows = RowSubset(train_stream, train_stream.n_rows - n_val, train_stream.n_rows)
        else:
            train_rows, val_rows = train_stream, None

    train_plan = BatchPlan(
        train_rows, cfg.data.global_batch_rows, cfg.data.micro_batch,
        cfg.data.n_devices, seed=cfg.seed,
    )
    val_plan = None
    if val_rows is not None:
        val_plan = BatchPlan(
            val_rows, cfg.data.global_batch_rows, cfg.data.micro_batch,
            cfg.data.n_devices, seed=cfg.seed + 1,
        )

    print(f"rows train {train_rows.n_rows} val {val_rows.n_rows if val_rows else 0} "
          f"accum {cfg.data.accum_steps} tokens/step {cfg.data.tokens_per_step}",
          flush=True)
    train(cfg, train_plan, val_plan, resume=args.resume,
          eval_batches=args.eval_batches, wandb_log=wandb_logger)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
