"""Muon + AdamW optimizer utilities for the silly trainer.

Implements the locked optimizer recipe from ``reports/design.md`` §2 and
``reports/loop-design.md``:

- **Muon** on the shared 2-D body matrices (``q/k/v/o/gate/up/down``), fp32
  Newton-Schulz orthogonalisation, Moonlight RMS match (``consistent_rms=0.2``),
  nesterov momentum and decoupled weight decay.  The body matrices are shared
  across loop applications, so the gradient this sees is already the *sum* over
  the 4 applications (autograd sums shared-weight gradients); there is no
  per-loop handling here.
- **AdamW** on everything else (tied embedding/head, RMSNorm gains, loop
  embedding, per-loop LayerScale), applied through ``optax.apply_updates``.
  Never assign optax ``.update()`` output as parameters -- it returns the
  update vector, not the new parameters (``reports/incidents.md``).
- One shared cosine LR (linear warmup, then cosine to ``min_lr_ratio``).
- Global-norm gradient clipping and the static loss-scale state machine.

All parameter math is fp32.  Every function is pure and safe inside
``jax.jit`` / ``pmap`` (no Python branching on traced values, no globals).
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import optax

from .config import OptimConfig

__all__ = [
    "BODY_TAGS",
    "is_muon_param",
    "partition_params",
    "count_params",
    "zeropower_ns",
    "muon_update",
    "make_adamw",
    "adamw_apply",
    "cosine_lr",
    "clip_by_global_norm",
    "tree_all_finite",
    "update_loss_scale",
]

# Suffixes of the 2-D transformer-body matrices that go to Muon.
BODY_TAGS = ("_q", "_k", "_v", "_o", "_gate", "_up", "_down")

# Names that are always AdamW even when 2-D: the tied embedding/head, norm
# gains, the loop embedding, and the per-loop LayerScale tables.
_ADAMW_NAME_TAGS = ("embed", "head", "norm", "loop_emb", "attn_scale", "mlp_scale")


# ---------------------------------------------------------------------------
# Parameter partition
# ---------------------------------------------------------------------------
def is_muon_param(name: str, value) -> bool:
    """True iff ``value`` is a 2-D body matrix that Muon should own.

    The split rule (``reports/design.md`` §2, verified in the one-step test):
    Muon = 2-D matrices whose name ends with a :data:`BODY_TAGS` suffix.  The
    tied embedding/head, RMSNorm gains, loop embedding and LayerScale scalars
    are AdamW.  1-D (or scalar) parameters are *never* Muon.
    """
    if jnp.ndim(value) != 2:
        return False
    if not name.endswith(BODY_TAGS):
        return False
    return not any(tag in name for tag in _ADAMW_NAME_TAGS)


def partition_params(params: dict) -> tuple[dict, dict]:
    """Split ``params`` into ``(muon, adamw)`` preserving insertion order."""
    muon: dict = {}
    adamw: dict = {}
    for name, value in params.items():
        if is_muon_param(name, value):
            muon[name] = value
        else:
            adamw[name] = value
    return muon, adamw


def count_params(tree) -> int:
    """Total number of scalar elements in a (possibly nested) pytree."""
    return int(sum(int(jnp.size(leaf)) for leaf in jax.tree_util.tree_leaves(tree)))


# ---------------------------------------------------------------------------
# Muon
# ---------------------------------------------------------------------------
def zeropower_ns(g, steps: int = 5, coeffs=(3.4445, -4.775, 2.0315)):
    """Keller Jordan Newton-Schulz orthogonalisation in fp32.

    Transposes when ``rows > cols`` so the iterated Gram matrix is the smaller
    ``min(rows, cols)`` square, normalises by the Frobenius norm (+1e-7), then
    runs ``steps`` quintic iterations::

        A = X X^T
        B = b*A + c*(A@A)
        X = a*X + B@X

    Everything stays fp32; the output shape equals the input shape.
    """
    a, b, c = coeffs
    X = jnp.asarray(g, dtype=jnp.float32)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    X = X / (jnp.linalg.norm(X) + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X


def muon_update(params: dict, grads: dict, buf: dict, lr, cfg: OptimConfig):
    """One Muon step over a dict of body matrices.

    Nesterov momentum ``b = m*buf + g``, ``g_eff = g + m*b``; the update is the
    fp32 Newton-Schulz factor scaled by ``consistent_rms * sqrt(max(shape))``;
    weight decay is decoupled: ``p_new = p*(1 - lr*wd) - lr*u``.

    Returns ``(new_params, new_buf)``.  ``lr`` may be a traced scalar.
    """
    m = cfg.muon_momentum
    wd = cfg.muon_weight_decay
    new_params: dict = {}
    new_buf: dict = {}
    for name, p in params.items():
        g = jnp.asarray(grads[name], dtype=jnp.float32)
        b_prev = jnp.asarray(buf[name], dtype=jnp.float32)
        p32 = jnp.asarray(p, dtype=jnp.float32)

        b = m * b_prev + g
        g_eff = g + m * b
        u = zeropower_ns(g_eff, cfg.muon_ns_steps, cfg.muon_ns_coeffs)
        u = u * (cfg.muon_consistent_rms * math.sqrt(max(g_eff.shape)))

        new_buf[name] = b
        new_params[name] = p32 * (1.0 - lr * wd) - lr * u
    return new_params, new_buf


# ---------------------------------------------------------------------------
# AdamW
# ---------------------------------------------------------------------------
def make_adamw(cfg: OptimConfig):
    """AdamW with ``learning_rate=1.0``.

    The LR is applied afterwards as a traced multiplier (see
    :func:`adamw_apply`) so the pmap step never retraces when the schedule
    changes.  With ``weight_decay == 0`` this is exactly AdamW at the given LR.
    """
    return optax.adamw(
        learning_rate=1.0,
        b1=cfg.adam_b1,
        b2=cfg.adam_b2,
        eps=cfg.adam_eps,
        weight_decay=cfg.adam_weight_decay,
    )


def adamw_apply(params, grads, state, lr, cfg: OptimConfig):
    """One AdamW step: ``updates *= lr`` then ``apply_updates``.

    ``state`` is an ``optax`` state created by ``make_adamw(cfg).init(params)``
    (optax states are plain pytrees, so a freshly built optimizer with the same
    hyper-parameters is interchangeable).  Returns ``(new_params, new_state)``.

    ``optax`` ``.update()`` returns *updates*, not parameters: assigning them
    directly as parameters froze the model (``reports/incidents.md``).
    """
    adam = make_adamw(cfg)
    updates, new_state = adam.update(grads, state, params)
    updates = jax.tree_util.tree_map(lambda u: u * lr, updates)
    new_params = optax.apply_updates(params, updates)
    return new_params, new_state


# ---------------------------------------------------------------------------
# LR schedule
# ---------------------------------------------------------------------------
def cosine_lr(step, cfg: OptimConfig):
    """Linear warmup ``0 -> lr`` then cosine ``lr -> lr*min_lr_ratio``.

    ``step`` is clamped to ``[0, total_steps]``.  Returns an fp32 scalar; works
    with a traced step.
    """
    total = int(cfg.total_steps)
    warmup = int(cfg.warmup_steps)
    peak = float(cfg.lr)
    min_lr = peak * float(cfg.min_lr_ratio)

    s = jnp.clip(jnp.asarray(step, dtype=jnp.float32), 0.0, float(total))

    if warmup <= 0:
        progress = jnp.clip(s / float(max(total, 1)), 0.0, 1.0)
        return min_lr + 0.5 * (peak - min_lr) * (1.0 + jnp.cos(jnp.pi * progress))

    warm = peak * s / float(warmup)
    progress = jnp.clip((s - warmup) / float(max(total - warmup, 1)), 0.0, 1.0)
    cosine = min_lr + 0.5 * (peak - min_lr) * (1.0 + jnp.cos(jnp.pi * progress))
    return jnp.where(s < warmup, warm, cosine)


# ---------------------------------------------------------------------------
# Gradient utilities
# ---------------------------------------------------------------------------
def clip_by_global_norm(grads, clip: float):
    """Clip a pytree of gradients to a global L2 norm.

    Returns ``(clipped_grads, global_norm, coef)`` with
    ``coef = min(1, clip / (global_norm + 1e-12))``.  Zero gradients give
    ``norm == 0`` and ``coef == 1``; when the norm exceeds ``clip`` the clipped
    tree has norm ``clip`` and the direction is preserved.
    """
    norm_sq = jax.tree_util.tree_reduce(
        lambda acc, g: acc + jnp.sum(jnp.square(g.astype(jnp.float32))),
        grads,
        jnp.float32(0.0),
    )
    global_norm = jnp.sqrt(norm_sq)
    coef = jnp.minimum(1.0, jnp.asarray(clip, dtype=jnp.float32) / (global_norm + 1e-12))
    clipped = jax.tree_util.tree_map(lambda g: (g * coef).astype(g.dtype), grads)
    return clipped, global_norm, coef


def tree_all_finite(tree):
    """``True`` iff every element of every leaf is finite (jax scalar bool)."""
    return jax.tree_util.tree_reduce(
        lambda acc, x: acc & jnp.all(jnp.isfinite(x)),
        tree,
        jnp.bool_(True),
    )


# ---------------------------------------------------------------------------
# Static loss scale
# ---------------------------------------------------------------------------
def update_loss_scale(finite, scale: float, clean_streak: int, cfg: OptimConfig):
    """Advance the static-loss-scale state machine.

    - non-finite: ``scale = max(scale*backoff, min)``, ``streak = 0``.
    - finite: ``streak += 1``; every ``growth_interval`` clean steps
      ``scale = min(scale*factor, max)`` and the streak wraps to 0.

    Returns ``(scale, streak)``.  ``finite`` may be traced.
    """
    interval = max(int(cfg.loss_scale_growth_interval), 1)
    finite = jnp.asarray(finite, dtype=jnp.bool_)
    scale = jnp.asarray(scale, dtype=jnp.float32)
    streak = jnp.asarray(clean_streak, dtype=jnp.int32)

    grown = jnp.minimum(
        scale * float(cfg.loss_scale_growth_factor), float(cfg.loss_scale_max)
    )
    backed_off = jnp.maximum(
        scale * float(cfg.loss_scale_backoff_factor), float(cfg.loss_scale_min)
    )

    next_streak = streak + 1
    grow = (next_streak % interval) == 0

    new_scale = jnp.where(finite, jnp.where(grow, grown, scale), backed_off)
    new_streak = jnp.where(
        finite, next_streak % interval, jnp.int32(0)
    ).astype(jnp.int32)
    return new_scale, new_streak
