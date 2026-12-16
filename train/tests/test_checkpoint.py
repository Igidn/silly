"""Unit tests for train/checkpoint.py.

Run with: pytest train/tests/test_checkpoint.py -q
The roundtrip gate is AGENT.md §6.2: checkpoint + optimizer state + cursor
must save and a resume must reproduce the run bitwise.
"""

import numpy as np

import jax
import jax.numpy as jnp

from train.checkpoint import (
    checkpoint_path,
    latest_checkpoint,
    list_checkpoints,
    load_checkpoint,
    prune_checkpoints,
    read_meta,
    save_checkpoint,
)
from train.config import OptimConfig
from train.model import init_params
from train.optim import make_adamw, partition_params
from train.tests.test_model import TINY


def make_state(seed=0):
    rng = np.random.default_rng(seed)
    return {
        "params": {
            "embed": jnp.asarray(rng.standard_normal((4, 3), np.float32)),
            "l0_q": jnp.asarray(rng.standard_normal((3, 5), np.float32)),
            "norm": jnp.ones((3,), jnp.float32),
        },
        # optax states are nested tuples of dicts/arrays -- roundtrip must survive that
        "adam_state": (
            {"m": jnp.zeros((3, 5), jnp.float32), "v": jnp.ones((3, 5), jnp.float32)},
            jnp.asarray(7.0, jnp.float32),
        ),
        "muon_buf": {"l0_q": jnp.asarray(rng.standard_normal((3, 5), np.float32))},
    }


def test_roundtrip_is_bitwise_exact(tmp_path):
    state = make_state()
    meta = {"step": 250, "loss_scale": 2048.0, "variant": "silly-loop"}
    path = save_checkpoint(tmp_path / "ckpt_step_0000250", state, meta)
    assert path.suffix == ".npz"

    loaded, loaded_meta = load_checkpoint(path, state)
    assert loaded_meta == meta
    a = [np.asarray(x) for x in jax.tree_util.tree_leaves(state)]
    b = [np.asarray(x) for x in jax.tree_util.tree_leaves(loaded)]
    assert len(a) == len(b)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_meta_is_readable_without_template(tmp_path):
    path = save_checkpoint(tmp_path / "ckpt_step_0000001", make_state(), {"step": 1})
    assert read_meta(path)["step"] == 1


def test_list_and_latest(tmp_path):
    for step in (3, 1, 2):
        save_checkpoint(checkpoint_path(tmp_path, step), make_state(step), {"step": step})
    assert [s for s, _ in list_checkpoints(tmp_path)] == [1, 2, 3]
    assert latest_checkpoint(tmp_path)[0] == 3
    assert latest_checkpoint(tmp_path / "empty") is None


def test_prune_keeps_last_and_milestones(tmp_path):
    for step in range(1, 6):
        save_checkpoint(checkpoint_path(tmp_path, step), make_state(step), {"step": step})
    removed = prune_checkpoints(tmp_path, keep_last=2, milestones=(1,))
    assert {p.name for p in removed} == {
        "ckpt_step_0000002.npz", "ckpt_step_0000003.npz",
    }
    assert [s for s, _ in list_checkpoints(tmp_path)] == [1, 4, 5]


def test_real_optax_adam_state_roundtrip(tmp_path):
    params = init_params(TINY, seed=0)
    _, adam_params = partition_params(params)
    adam_state = make_adamw(OptimConfig()).init(adam_params)
    # Perturb moments so the roundtrip is not just zeros/count.
    adam_state = jax.tree_util.tree_map(
        lambda x: x + 1 if hasattr(x, "shape") and x.dtype == jnp.float32 and x.size > 0 else x,
        adam_state,
    )
    state = {"params": params, "adam_state": adam_state}
    path = save_checkpoint(tmp_path / "ckpt_step_0000001", state, {"step": 1})
    loaded, _ = load_checkpoint(path, state)
    a = [np.asarray(x) for x in jax.tree_util.tree_leaves(state)]
    b = [np.asarray(x) for x in jax.tree_util.tree_leaves(loaded)]
    assert len(a) == len(b)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_prune_keep_last_zero_keeps_latest(tmp_path):
    for step in range(1, 4):
        save_checkpoint(checkpoint_path(tmp_path, step), make_state(step), {"step": step})
    prune_checkpoints(tmp_path, keep_last=0)
    assert [s for s, _ in list_checkpoints(tmp_path)] == [3]


def test_save_is_atomic(tmp_path):
    save_checkpoint(tmp_path / "ckpt_step_0000001", make_state(), {"step": 1})
    assert not list(tmp_path.glob("*.tmp"))
