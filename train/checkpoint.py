"""Resumable checkpoints (AGENT.md §6.2, reports/design.md §2).

A checkpoint contains the full pmap-host state -- model params, Muon momentum,
AdamW moments and the static loss-scale bookkeeping -- plus metadata: the
optimizer step (which is also the data cursor: ``BatchPlan`` is a pure function
of the step and the seed), the seed, and the locked config.

The training step consumes no randomness (no dropout, no stochastic depth), so
the RNG state is the seed itself; it is recorded in the metadata rather than
pretending to save a key nothing uses.

Format: one ``.npz`` (fp32, bitwise-exact roundtrip) with the tree leaves keyed
by their JAX tree path and a ``__meta__`` JSON string. Orbax is the documented
production backend; this module is the dependency-free, testable first cut and
the format is a drop-in for a later ``orbax`` migration.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

META_KEY = "__meta__"
CKPT_RE = re.compile(r"ckpt_step_(\d+)\.npz$")


def _as_npz_path(path) -> Path:
    path = Path(path)
    return path if path.suffix == ".npz" else path.with_suffix(".npz")


def _leaf_key(path) -> str:
    return jax.tree_util.keystr(path)


def save_checkpoint(path, state, meta: dict) -> Path:
    """Atomically write ``state`` + ``meta``. Returns the final path."""
    path = _as_npz_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    leaves, _ = jax.tree_util.tree_flatten_with_path(state)
    arrays = {_leaf_key(kp): np.asarray(v) for kp, v in leaves}
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, **{META_KEY: np.asarray(json.dumps(meta))}, **arrays)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return path


def load_checkpoint(path, template):
    """Load a checkpoint into the structure of ``template``.

    Returns ``(state, meta)``; arrays are restored as ``jax.numpy`` arrays.
    """
    path = _as_npz_path(path)
    with np.load(path) as npz:
        meta = json.loads(str(npz[META_KEY]))
        leaves, treedef = jax.tree_util.tree_flatten_with_path(template)
        values = []
        for kp, leaf in leaves:
            key = _leaf_key(kp)
            if key not in npz:
                raise KeyError(f"checkpoint {path} is missing leaf {key}")
            arr = npz[key]
            if arr.shape != tuple(jnp.shape(leaf)):
                raise ValueError(
                    f"leaf {key}: checkpoint shape {arr.shape} != template "
                    f"shape {tuple(jnp.shape(leaf))}"
                )
            values.append(jnp.asarray(arr, dtype=jnp.asarray(leaf).dtype))
    return jax.tree_util.tree_unflatten(treedef, values), meta


def read_meta(path) -> dict:
    with np.load(_as_npz_path(path)) as npz:
        return json.loads(str(npz[META_KEY]))


def checkpoint_path(run_dir, step: int) -> Path:
    return Path(run_dir) / f"ckpt_step_{step:07d}.npz"


def list_checkpoints(run_dir) -> list[tuple[int, Path]]:
    """[(step, path)] sorted by step, ignoring temp files."""
    out = []
    for path in Path(run_dir).glob("ckpt_step_*.npz"):
        match = CKPT_RE.search(path.name)
        if match:
            out.append((int(match.group(1)), path))
    return sorted(out)


def latest_checkpoint(run_dir) -> tuple[int, Path] | None:
    ckpts = list_checkpoints(run_dir)
    return ckpts[-1] if ckpts else None


def prune_checkpoints(run_dir, keep_last: int, milestones: tuple[int, ...] = ()) -> list[Path]:
    """Delete old checkpoints, keeping the last ``keep_last`` + milestones.

    ``keep_last <= 0`` keeps the single latest checkpoint (never deletes all).
    """
    ckpts = list_checkpoints(run_dir)
    keep_steps = {step for step, _ in ckpts[-max(keep_last, 1):]} if ckpts else set()
    keep_steps |= set(milestones)
    removed = []
    for step, path in ckpts:
        if step not in keep_steps:
            path.unlink()
            removed.append(path)
    return removed
