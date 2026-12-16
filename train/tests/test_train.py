"""Integration tests for train/train.py (tiny config, real pmap path).

Run with: pytest train/tests/test_train.py -q
Covers AGENT.md §6.1 gates: pmap/pmean reduction sanity, one end-to-end run,
and resume reproducibility of the optimizer state / data cursor.
"""

from dataclasses import replace

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from train.checkpoint import load_checkpoint
from train.config import DataConfig, OptimConfig, TrainConfig
from train.data import BatchPlan, synthetic_stream
from train.model import build_rope, init_params, loss_parts
from train.tests.test_model import TINY
from train.train import train


def tiny_run_config(tmp_path, steps=2):
    n_dev = jax.local_device_count()
    data = DataConfig(
        seq_len=16,
        global_batch_rows=4 * n_dev,   # accum = 2 rows per micro step
        micro_batch=2,
        n_devices=n_dev,
    )
    optim = replace(OptimConfig(), total_steps=steps, warmup_steps=1)
    # TrainConfig requires variant/n_loops consistency (silly-loop -> 4).
    model = replace(TINY, n_loops=4)
    return TrainConfig(
        model=model,
        optim=optim,
        data=data,
        variant="silly-loop",
        run_dir=str(tmp_path / "run"),
        log_every=1,
        eval_every=1,
        checkpoint_every=1,
    )


def test_train_smoke_and_resume(tmp_path):
    cfg = tiny_run_config(tmp_path, steps=2)
    stream = synthetic_stream(n_docs=8, seq_len=16, vocab_size=TINY.vocab_size, seed=0)
    plan = BatchPlan(stream, cfg.data.global_batch_rows, cfg.data.micro_batch,
                     cfg.data.n_devices, seed=0)

    summary = train(cfg, plan, val_plan=plan, eval_batches=1)
    assert summary["steps"] == 2
    assert (tmp_path / "run" / "ckpt_step_0000002.npz").exists()
    assert (tmp_path / "run" / "summary.json").exists()

    # resume from the checkpoint for two more steps: the cursor (step) continues
    cfg2 = replace(cfg, optim=replace(cfg.optim, total_steps=4))
    summary2 = train(cfg2, plan, val_plan=plan, resume="latest", eval_batches=1)
    assert summary2["steps"] == 2
    assert (tmp_path / "run" / "ckpt_step_0000004.npz").exists()


def _load_params(path, model):
    template = {"params": init_params(model, seed=42)}
    loaded, _ = load_checkpoint(path, template)
    return loaded["params"]


def test_resume_reproducibility(tmp_path):
    """Split run (stop at 2, resume to 4) must reproduce uninterrupted run to 4."""
    stream = synthetic_stream(n_docs=8, seq_len=16, vocab_size=TINY.vocab_size, seed=0)

    # Uninterrupted run to step 4.
    cfg_full = tiny_run_config(tmp_path / "full", steps=4)
    plan = BatchPlan(stream, cfg_full.data.global_batch_rows, cfg_full.data.micro_batch,
                     cfg_full.data.n_devices, seed=0)
    full_summary = train(cfg_full, plan, val_plan=plan, eval_batches=1)
    assert full_summary["steps"] == 4
    full_params = _load_params(tmp_path / "full" / "run" / "ckpt_step_0000004.npz",
                               cfg_full.model)

    # Split run: stop after step 2, then resume to 4.
    cfg_split = tiny_run_config(tmp_path / "split", steps=4)
    split_plan = BatchPlan(stream, cfg_split.data.global_batch_rows,
                           cfg_split.data.micro_batch, cfg_split.data.n_devices, seed=0)
    first = train(cfg_split, split_plan, val_plan=split_plan, eval_batches=1,
                  stop_after_step=2)
    assert first["steps"] == 2
    assert (tmp_path / "split" / "run" / "ckpt_step_0000002.npz").exists()
    second = train(cfg_split, split_plan, val_plan=split_plan, resume="latest",
                   eval_batches=1)
    assert second["steps"] == 2
    split_params = _load_params(tmp_path / "split" / "run" / "ckpt_step_0000004.npz",
                                cfg_split.model)

    # Preferred: bitwise equality. Fall back to allclose(atol=1e-6) if the
    # platform's reductions are not bitwise deterministic across runs.
    if not all(np.array_equal(np.asarray(full_params[k]), np.asarray(split_params[k]))
               for k in full_params):
        assert all(np.allclose(np.asarray(full_params[k]), np.asarray(split_params[k]),
                               atol=1e-6) for k in full_params)


def test_pmean_reduction_matches_single_replica():
    """Exact DP reduction: mean of rank sums / mean of rank weights == global ratio."""
    n_dev = jax.local_device_count()
    if n_dev < 2:
        pytest.skip("needs >= 2 devices to compare replicas")
    params = init_params(TINY, seed=0)
    cos, sin = build_rope(16, TINY.head_dim, TINY.rope_theta)
    rng = np.random.default_rng(0)
    mb = 2
    ids = jnp.asarray(rng.integers(0, TINY.vocab_size, (n_dev * mb, 16), dtype=np.int32))
    labels = jnp.asarray(rng.integers(0, TINY.vocab_size, (n_dev * mb, 16), dtype=np.int32))
    seg = jnp.zeros((n_dev * mb, 16), jnp.int32)
    seg = seg.at[:, 8:].set(1)
    # deliberately unequal trainable-token counts per rank
    weight = jnp.ones((n_dev * mb, 16), jnp.float32)
    weight = weight.at[: n_dev * mb // 2, 0].set(0.0)
    weight = weight.at[n_dev * mb // 2 :, 0].set(0.0)
    weight = weight.at[n_dev * mb // 2 :, 1].set(0.0)

    def parts(p, i, l, s, w):
        return loss_parts(p, i, l, w, s, TINY, cos, sin, remat=False)

    ce_all, w_all = parts(params, ids, labels, seg, weight)
    pmapped = jax.pmap(parts, axis_name="dp", in_axes=(None, 0, 0, 0, 0))
    ce_r, w_r = pmapped(
        params,
        ids.reshape(n_dev, mb, 16),
        labels.reshape(n_dev, mb, 16),
        seg.reshape(n_dev, mb, 16),
        weight.reshape(n_dev, mb, 16),
    )
    global_ratio = float(ce_all) / float(w_all)
    reduced = float(jnp.mean(ce_r)) / float(jnp.mean(w_r))
    assert reduced == pytest.approx(global_ratio, rel=1e-4)
