import os
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import wandb
from dotenv import load_dotenv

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


VARIANT = "silly-base"
SEQ_LEN = 4_096
TOTAL_STEPS = None
SEED = 42
RUN_DIR = None
LOG_EVERY = 1
EVAL_EVERY = 250
CHECKPOINT_EVERY = 250
EVAL_BATCHES = 4
RESUME = None
VAL_FRACTION = 0.01
REMAT = "auto"
ATTN_IMPL = "chunked"
ATTN_BLOCK_Q = 512
ATTN_BLOCK_K = 512
ATTN_LOGIT_DTYPE = "fp16"


DATA_SOURCE = "files"
DATA_DIR = Path.home() / "data-v1"
TRAIN_DIR = None
VAL_DIR = None
TOKENS = None
OFFSETS = None
LOSS_MASK = None


WANDB_PROJECT = "train100M-v2"
WANDB_ENTITY = None
WANDB_NAME = None


def _find_tokens(stream_dir: Path) -> Path | None:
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


def _load_stream(tokens_path, offsets_path, loss_mask_path, seq_len):
    return PackedTokenStream(
        load_array(tokens_path),
        load_array(offsets_path),
        seq_len,
        loss_mask=load_array(loss_mask_path) if loss_mask_path else None,
    )


def stack_micro_batches(plan: BatchPlan, step: int):
    per_rank = [plan.micro_batches(step, rank) for rank in range(plan.n_devices)]
    return {k: jnp.asarray(np.stack([b[k] for b in per_rank])) for k in BATCH_KEYS}


def load_array(path: str | os.PathLike[str]):
    path = str(path)
    if path.endswith(".npy"):
        return np.load(path, mmap_mode="r")
    return np.memmap(path, dtype=np.uint16, mode="r")


def make_wandb_logger(
    project: str | None = None,
    entity: str | None = None,
    name: str | None = None,
    config: dict | None = None,
    enabled: bool = True,
):

    wandb.init(
        project=project,
        entity=entity,
        name=name,
        config=config,
        reinit=True,
        allow_val_change=True,
    )
    return wandb.log


class RowSubset:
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


class _StepBase:
    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        self.mcfg = cfg.model
        self.cos, self.sin = build_rope(
            self.mcfg.seq_len, self.mcfg.head_dim, self.mcfg.rope_theta
        )

    def _loss(self, params, tok, lab, wt, sg, *, remat):
        return loss_parts(
            params,
            tok,
            lab,
            wt,
            sg,
            self.mcfg,
            self.cos,
            self.sin,
            remat=remat,
            attn_impl=self.cfg.attn_impl,
            block_q=self.cfg.attn_block_q,
            block_k=self.cfg.attn_block_k,
            attn_logit_dtype=self.cfg.attn_logit_dtype,
        )


class TrainStep(_StepBase):
    def __init__(self, cfg: TrainConfig):
        super().__init__(cfg)
        self.ocfg = cfg.optim
        self._fn = jax.pmap(
            self._step,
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

    def __call__(
        self, params, adam_state, muon_buf, tokens, labels, seg, weight, scale, lr
    ):
        return self._fn(
            params, adam_state, muon_buf, tokens, labels, seg, weight, scale, lr
        )

    def _step(
        self, params, adam_state, muon_buf, tokens, labels, seg, weight, scale, lr
    ):
        muon_params, adam_params = partition_params(params)
        ocfg = self.ocfg

        def micro_loss(pp, tok, lab, sg, wt):
            ce_sum, w_sum = self._loss(pp, tok, lab, wt, sg, remat=self.cfg.remat)
            return ce_sum * scale, w_sum

        def body(carry, batch):
            grads_acc, finite_acc, loss_acc, weight_acc = carry
            tok, lab, sg, wt = batch
            (loss, w_sum), grads = jax.value_and_grad(micro_loss, has_aux=True)(
                params, tok, lab, sg, wt
            )
            finite_acc = finite_acc & tree_all_finite(grads)
            grads_acc = jax.tree_util.tree_map(jnp.add, grads_acc, grads)
            return (grads_acc, finite_acc, loss_acc + loss, weight_acc + w_sum), None

        zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
        (grads, finite, loss_sum, weight_sum), _ = jax.lax.scan(
            body,
            (zeros, jnp.bool_(True), jnp.float32(0.0), jnp.float32(0.0)),
            (tokens, labels, seg, weight),
        )

        grads, loss_sum, weight_sum = jax.lax.pmean((grads, loss_sum, weight_sum), "dp")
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


class EvalStep(_StepBase):
    def __init__(self, cfg: TrainConfig):
        super().__init__(cfg)
        self._fn = jax.pmap(
            self._step, axis_name="dp", in_axes=(None, 0, 0, 0, 0), out_axes=0
        )

    def __call__(self, params, tokens, labels, seg, weight):
        return self._fn(params, tokens, labels, seg, weight)

    def _step(self, params, tokens, labels, seg, weight):
        def body(carry, batch):
            tok, lab, sg, wt = batch
            ce_sum, w_sum = self._loss(params, tok, lab, wt, sg, remat=False)
            return (carry[0] + ce_sum, carry[1] + w_sum), None

        return jax.lax.scan(
            body,
            (jnp.float32(0.0), jnp.float32(0.0)),
            (tokens, labels, seg, weight),
        )[0]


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


def _validate_resume_meta(meta: dict, cfg: TrainConfig, path) -> None:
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


def _resume_from_checkpoint(resume, run_dir, cfg, params, adam_state, muon_buf):
    path = resume
    if resume == "latest":
        latest = ckpt.latest_checkpoint(run_dir)
        if latest is None:
            raise FileNotFoundError(f"no checkpoint in {run_dir}")
        path = latest[1]
    template = {"params": params, "adam_state": adam_state, "muon_buf": muon_buf}
    loaded, meta = ckpt.load_checkpoint(path, template)
    _validate_resume_meta(meta, cfg, path)
    start_step = meta["step"]
    print(f"resumed {path} at step {start_step}", flush=True)
    return (
        loaded["params"],
        loaded["adam_state"],
        loaded["muon_buf"],
        meta["loss_scale"],
        meta["clean_streak"],
        start_step,
    )


def _log_step(
    wandb_log, cfg, *, step, loss, gnorm, lr, scale, skipped, finite, dt, tok_s
):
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
    wandb_log(row)
    return row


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
        (params, adam_state, muon_buf, scale, clean_streak, start_step) = (
            _resume_from_checkpoint(resume, run_dir, cfg, params, adam_state, muon_buf)
        )

    if start_step >= cfg.optim.total_steps:
        raise ValueError(
            f"start_step {start_step} >= total_steps {cfg.optim.total_steps}; "
            "nothing to run (extend total_steps to resume further)"
        )

    pstep = TrainStep(cfg)
    peval = EvalStep(cfg) if val_plan is not None else None

    total_steps = cfg.optim.total_steps
    end_step = (
        total_steps if stop_after_step is None else min(total_steps, stop_after_step)
    )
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
            params,
            adam_state,
            muon_buf,
            batch["ids"],
            batch["labels"],
            batch["seg"],
            batch["weight"],
            jnp.float32(scale),
            lr,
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

        row = _log_step(
            wandb_log,
            cfg,
            step=step,
            loss=loss,
            gnorm=gnorm,
            lr=lr,
            scale=scale,
            skipped=skipped,
            finite=finite,
            dt=dt,
            tok_s=tok_s,
        )

        if cfg.log_every and (step % cfg.log_every == 0 or step == end_step - 1):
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
            path = save(
                run_dir,
                step + 1,
                params,
                adam_state,
                muon_buf,
                scale,
                clean_streak,
                cfg,
            )
            ckpt.prune_checkpoints(run_dir, cfg.keep_last_checkpoints)
            print(f"checkpoint {path}", flush=True)

    path = save(
        run_dir, actual_end_step, params, adam_state, muon_buf, scale, clean_streak, cfg
    )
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


def main(argv=None) -> int:
    load_dotenv(".env", override=False)

    cfg = train_config(VARIANT, seq_len=SEQ_LEN, total_steps=TOTAL_STEPS)
    _remat = REMAT
    if _remat == "auto":
        _remat = (
            "none" if (cfg.model.n_loops == 1 and ATTN_IMPL == "chunked") else "all"
        )
    cfg = cfg.with_overrides(
        seed=SEED,
        run_dir=RUN_DIR,
        log_every=LOG_EVERY,
        eval_every=EVAL_EVERY,
        checkpoint_every=CHECKPOINT_EVERY,
        remat=_remat,
        attn_impl=ATTN_IMPL,
        attn_block_q=ATTN_BLOCK_Q,
        attn_block_k=ATTN_BLOCK_K,
        attn_logit_dtype=ATTN_LOGIT_DTYPE,
    )
    if cfg.run_dir is None:
        cfg = replace(cfg, run_dir=f"runs/{cfg.variant}")
    # the batch layout must match the devices pmap will actually use
    cfg = replace(cfg, data=replace(cfg.data, n_devices=jax.local_device_count()))
    Path(cfg.run_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(cfg.run_dir) / "config.json", "w") as fh:
        json.dump(asdict(cfg), fh, indent=2, default=str)

    wandb_enabled = bool(WANDB_PROJECT)
    wandb_logger = make_wandb_logger(
        project=WANDB_PROJECT,
        entity=WANDB_ENTITY,
        name=WANDB_NAME,
        config=asdict(cfg),
        enabled=wandb_enabled,
    )

    print(
        f"jax {jax.__version__} devices {jax.device_count()} "
        f"{[d.platform for d in jax.devices()]}",
        flush=True,
    )

    _dev_platforms = {d.platform for d in jax.devices()}
    _has_gpu = any(p in ("gpu", "cuda") for p in _dev_platforms)

    if DATA_SOURCE == "synthetic":
        train_stream = synthetic_stream(seq_len=cfg.data.seq_len, seed=cfg.seed)
        val_stream = None
    elif DATA_SOURCE == "files":
        train_dir = Path(TRAIN_DIR) if TRAIN_DIR is not None else (DATA_DIR / "train")
        val_dir = Path(VAL_DIR) if VAL_DIR is not None else (DATA_DIR / "val")
        train_tok = Path(TOKENS) if TOKENS is not None else _find_tokens(train_dir)
        train_off = Path(OFFSETS) if OFFSETS is not None else _find_offsets(train_dir)
        if train_tok is None or train_off is None:
            raise SystemExit(
                f"missing train stream in {train_dir}: expected tokens.npy/tokens.bin "
                f"and offsets.npy"
            )
        train_stream = _load_stream(
            train_tok,
            train_off,
            Path(LOSS_MASK)
            if LOSS_MASK is not None
            else _find_loss_mask(train_dir, None),
            cfg.data.seq_len,
        )
        val_stream = None
        val_tok = _find_tokens(val_dir)
        val_off = _find_offsets(val_dir)
        if val_tok is not None and val_off is not None:
            val_stream = _load_stream(
                val_tok,
                val_off,
                _find_loss_mask(val_dir, None),
                cfg.data.seq_len,
            )
    else:
        raise ValueError(f"unknown DATA_SOURCE {DATA_SOURCE!r} (synthetic|files)")

    if val_stream is not None:
        train_rows, val_rows = train_stream, val_stream
    else:
        n_val = int(train_stream.n_rows * VAL_FRACTION)
        if n_val > 0:
            train_rows = RowSubset(train_stream, 0, train_stream.n_rows - n_val)
            val_rows = RowSubset(
                train_stream, train_stream.n_rows - n_val, train_stream.n_rows
            )
        else:
            train_rows, val_rows = train_stream, None

    train_plan = BatchPlan(
        train_rows,
        cfg.data.global_batch_rows,
        cfg.data.micro_batch,
        cfg.data.n_devices,
        seed=cfg.seed,
    )
    val_plan = None
    if val_rows is not None:
        val_plan = BatchPlan(
            val_rows,
            cfg.data.global_batch_rows,
            cfg.data.micro_batch,
            cfg.data.n_devices,
            seed=cfg.seed + 1,
        )

    print(
        f"rows train {train_rows.n_rows} val {val_rows.n_rows if val_rows else 0} "
        f"accum {cfg.data.accum_steps} tokens/step {cfg.data.tokens_per_step}",
        flush=True,
    )
    train(
        cfg,
        train_plan,
        val_plan,
        resume=RESUME,
        eval_batches=EVAL_BATCHES,
        wandb_log=wandb_logger,
    )
    return 0


if __name__ == "__main__":
    main()
