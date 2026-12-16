"""Unit tests for ``train/optim.py`` (pytest + JAX/NumPy).

Run with: ``pytest train/tests/test_optim.py -q``

Covers the optimizer gates from AGENT.md §6.2, reports/design.md §6 and
reports/incidents.md:

1. partition rule (2-D body matrices -> Muon; emb/head/norms/loop modulation ->
   AdamW) and parameter counts,
2. Newton-Schulz output shape/finiteness and a bounded orthogonality error,
3. Muon nesterov buffer, ``p - lr*u`` and decoupled weight decay,
4. AdamW is applied with ``apply_updates`` (never the raw optax updates) and
   does not collapse a parameter group,
5. cosine schedule endpoints and monotonicity,
6. global-norm clipping (zero, huge, direction),
7. static loss scale backoff/growth/cap/reset,
8. ``tree_all_finite`` catches one non-finite leaf.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import optax
import pytest

from train.config import OptimConfig
from train.optim import (
    adamw_apply,
    clip_by_global_norm,
    cosine_lr,
    count_params,
    is_muon_param,
    make_adamw,
    muon_update,
    partition_params,
    tree_all_finite,
    update_loss_scale,
    zeropower_ns,
)


def _key(seed: int):
    return jax.random.PRNGKey(seed)


# ---------------------------------------------------------------------------
# 1. Partition
# ---------------------------------------------------------------------------
def _fake_tree() -> dict:
    return {
        "l0_q": jnp.zeros((8, 8)),
        "l0_k": jnp.zeros((8, 4)),
        "l0_v": jnp.zeros((8, 4)),
        "l0_o": jnp.zeros((8, 8)),
        "l0_gate": jnp.zeros((8, 16)),
        "l0_up": jnp.zeros((8, 16)),
        "l0_down": jnp.zeros((16, 8)),
        "l0_attn_norm": jnp.zeros((8,)),
        "l0_mlp_norm": jnp.zeros((8,)),
        "embed": jnp.zeros((32, 8)),
        "final_norm": jnp.zeros((8,)),
        "loop_emb": jnp.zeros((4, 8)),
        "attn_scale": jnp.zeros((4, 2)),
        "mlp_scale": jnp.zeros((4, 2)),
    }


def test_partition_rules_and_counts():
    tree = _fake_tree()
    muon, adam = partition_params(tree)

    assert list(muon) == [
        "l0_q", "l0_k", "l0_v", "l0_o", "l0_gate", "l0_up", "l0_down",
    ]
    assert list(adam) == [
        "l0_attn_norm", "l0_mlp_norm", "embed", "final_norm",
        "loop_emb", "attn_scale", "mlp_scale",
    ]

    # embed/head, 1-D norms, loop emb and LayerScale are AdamW; 1-D is never Muon.
    for name in ("embed", "final_norm", "loop_emb", "attn_scale", "mlp_scale",
                 "l0_attn_norm", "l0_mlp_norm"):
        assert not is_muon_param(name, tree[name]), name
    assert is_muon_param("l0_q", tree["l0_q"])
    assert not is_muon_param("l0_proj", jnp.zeros((4, 4)))  # no body tag -> AdamW

    # Counts add up and match the shapes above (576 + 328 = 904).
    assert count_params(muon) == 576
    assert count_params(adam) == 328
    assert count_params(muon) + count_params(adam) == count_params(tree) == 904

    empty_muon, empty_adam = partition_params({})
    assert empty_muon == {} and empty_adam == {}


def test_count_params_nested():
    tree = {"a": jnp.zeros((2, 3)), "b": [jnp.zeros(4), jnp.array(1.0)]}
    assert count_params(tree) == 6 + 4 + 1


# ---------------------------------------------------------------------------
# 2. Newton-Schulz
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("shape,seed", [((12, 4), 0), ((4, 12), 1)])
def test_zeropower_ns_shape_and_bounded(shape, seed):
    g = jax.random.normal(_key(seed), shape)
    w = zeropower_ns(g)

    assert w.shape == shape
    assert w.dtype == jnp.float32
    assert bool(tree_all_finite({"w": w}))

    m = min(shape)
    gram = w @ w.T if shape[0] <= shape[1] else w.T @ w
    err = jnp.linalg.norm(gram - jnp.eye(m))

    # The vendored quintic is a fixed 5-step approximation: it must stay bounded
    # and well scaled.  An exact-orthogonality threshold is still an open gate
    # (reports/loop-design.md, "Still open: NS orthogonality threshold check"),
    # so this asserts a bounded error rather than an exact one.
    assert float(err) < 3.0
    sv = jnp.linalg.svd(w, compute_uv=False)
    assert float(jnp.max(sv)) < 2.0
    assert float(jnp.min(sv)) > 1e-3  # not collapsed to zero


def test_zeropower_ns_one_step_matches_formula():
    g = jax.random.normal(_key(3), (5, 9))
    a, b, c = (3.4445, -4.775, 2.0315)
    x = g / (jnp.linalg.norm(g) + 1e-7)
    A = x @ x.T
    B = b * A + c * (A @ A)
    expected = a * x + B @ x
    assert jnp.allclose(zeropower_ns(g, steps=1), expected, rtol=1e-5, atol=1e-5)


def test_zeropower_ns_transpose_equivariant():
    g = jax.random.normal(_key(4), (7, 3))
    assert jnp.allclose(zeropower_ns(g).T, zeropower_ns(g.T), rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. Muon update
# ---------------------------------------------------------------------------
def _muon_reference(p, g, buf, lr, cfg):
    m = cfg.muon_momentum
    b = m * buf + g
    g_eff = g + m * b
    u = zeropower_ns(g_eff, cfg.muon_ns_steps, cfg.muon_ns_coeffs)
    u = u * (cfg.muon_consistent_rms * math.sqrt(max(g.shape)))
    return p * (1.0 - lr * cfg.muon_weight_decay) - lr * u, b


def test_muon_update_no_wd_matches_p_minus_lr_u():
    cfg = OptimConfig(muon_weight_decay=0.0)
    p = {"w": jax.random.normal(_key(10), (6, 4)) * 0.1}
    g = {"w": jax.random.normal(_key(11), (6, 4))}
    buf = {"w": jnp.zeros_like(g["w"])}
    lr = 0.1

    new_p, new_buf = muon_update(p, g, buf, lr, cfg)
    expected_p, expected_buf = _muon_reference(p["w"], g["w"], buf["w"], lr, cfg)

    assert jnp.allclose(new_buf["w"], expected_buf, rtol=1e-6, atol=1e-7)
    assert jnp.allclose(new_p["w"], expected_p, rtol=1e-5, atol=1e-7)

    # wd == 0 is exactly p - lr*u, with u the scaled NS factor of nesterov g_eff
    m = cfg.muon_momentum
    g_eff = g["w"] + m * (m * buf["w"] + g["w"])
    u = zeropower_ns(g_eff, cfg.muon_ns_steps, cfg.muon_ns_coeffs) * (
        cfg.muon_consistent_rms * math.sqrt(max(g["w"].shape))
    )
    assert jnp.allclose(new_p["w"], p["w"] - lr * u, rtol=1e-5, atol=1e-7)
    assert not jnp.allclose(new_p["w"], p["w"])


def test_muon_update_weight_decay_and_buffer_recurrence():
    cfg = OptimConfig(muon_weight_decay=0.3)
    p = {"w": jax.random.normal(_key(12), (5, 3)) * 0.2}
    g = {"w": jax.random.normal(_key(13), (5, 3))}
    buf = {"w": jax.random.normal(_key(14), (5, 3)) * 0.05}
    lr = 0.05

    new_p, new_buf = muon_update(p, g, buf, lr, cfg)
    expected_p, expected_buf = _muon_reference(p["w"], g["w"], buf["w"], lr, cfg)

    # nesterov: b = m*buf + g
    assert jnp.allclose(new_buf["w"], cfg.muon_momentum * buf["w"] + g["w"])
    # decoupled wd multiplies the parameter by (1 - lr*wd)
    assert jnp.allclose(new_p["w"], expected_p, rtol=1e-5, atol=1e-7)
    wd_only = p["w"] * (1.0 - lr * cfg.muon_weight_decay)
    assert not jnp.allclose(new_p["w"], wd_only)


# ---------------------------------------------------------------------------
# 4. AdamW
# ---------------------------------------------------------------------------
def test_adamw_apply_is_apply_updates_not_raw_updates():
    cfg = OptimConfig()
    p = {"w": jnp.full((5, 3), 0.5)}
    g = {"w": jax.random.normal(_key(20), (5, 3))}
    opt = make_adamw(cfg)
    state = opt.init(p)
    lr = 1e-3

    new_p, _ = adamw_apply(p, g, state, lr, cfg)

    raw_updates, _ = opt.update(g, state, p)
    expected = optax.apply_updates(
        p, jax.tree_util.tree_map(lambda u: u * lr, raw_updates)
    )
    assert jnp.allclose(new_p["w"], expected["w"], rtol=1e-6, atol=1e-8)

    # one step is O(lr), not O(1)
    delta = float(jnp.max(jnp.abs(new_p["w"] - p["w"])))
    assert 0.1 * lr <= delta <= 10.0 * lr

    # incidents.md guard: no parameter group norm may collapse by >10% in one step
    assert float(jnp.linalg.norm(new_p["w"])) > 0.9 * float(jnp.linalg.norm(p["w"]))

    # the incident itself: assigning optax updates as params looks nothing like this
    assert not jnp.allclose(new_p["w"], raw_updates["w"])


# ---------------------------------------------------------------------------
# 5. Cosine LR
# ---------------------------------------------------------------------------
def test_cosine_lr_endpoints_and_monotonicity():
    cfg = OptimConfig(lr=1.0, warmup_steps=10, total_steps=100, min_lr_ratio=0.1)

    assert float(cosine_lr(0, cfg)) == pytest.approx(0.0, abs=1e-7)
    assert float(cosine_lr(10, cfg)) == pytest.approx(1.0, rel=1e-6)
    assert float(cosine_lr(100, cfg)) == pytest.approx(0.1, rel=1e-6)

    # clamped to [0, total_steps]
    assert float(cosine_lr(-5, cfg)) == pytest.approx(0.0, abs=1e-7)
    assert float(cosine_lr(1000, cfg)) == pytest.approx(0.1, rel=1e-6)

    warm = [float(cosine_lr(s, cfg)) for s in range(0, 11)]
    for a, b in zip(warm, warm[1:]):
        assert b >= a - 1e-6

    decay = [float(cosine_lr(s, cfg)) for s in range(10, 101)]
    for a, b in zip(decay, decay[1:]):
        assert b <= a + 1e-6


def test_cosine_lr_jit():
    cfg = OptimConfig(lr=4e-4, warmup_steps=3, total_steps=20)
    sched = jax.jit(lambda s: cosine_lr(s, cfg))
    assert float(sched(jnp.float32(3))) == pytest.approx(4e-4, rel=1e-6)
    assert float(sched(jnp.float32(20))) == pytest.approx(4e-5, rel=1e-6)


# ---------------------------------------------------------------------------
# 6. Gradient clipping
# ---------------------------------------------------------------------------
def _flat(tree):
    return jnp.concatenate([leaf.ravel() for leaf in jax.tree_util.tree_leaves(tree)])


def test_clip_zero_grads():
    grads = {"a": jnp.zeros(3), "b": jnp.zeros((2, 2))}
    clipped, norm, coef = clip_by_global_norm(grads, 1.0)
    assert float(norm) == pytest.approx(0.0)
    assert float(coef) == pytest.approx(1.0)
    assert float(jnp.linalg.norm(_flat(clipped))) == pytest.approx(0.0)


def test_clip_huge_grads():
    grads = {"a": jnp.full((4,), 1000.0)}
    clipped, norm, coef = clip_by_global_norm(grads, 1.0)
    assert float(norm) == pytest.approx(2000.0)
    assert float(coef) == pytest.approx(1.0 / 2000.0, rel=1e-6)
    assert float(jnp.linalg.norm(_flat(clipped))) == pytest.approx(1.0, rel=1e-5)


def test_clip_preserves_direction():
    grads = {
        "a": jax.random.normal(_key(30), (3, 4)),
        "b": jax.random.normal(_key(31), (5,)),
    }
    clipped, norm, coef = clip_by_global_norm(grads, 0.5)
    g = _flat(grads)
    c = _flat(clipped)
    assert float(coef) < 1.0
    assert jnp.allclose(c / jnp.linalg.norm(c), g / jnp.linalg.norm(g), atol=1e-5)


# ---------------------------------------------------------------------------
# 7. Loss scale
# ---------------------------------------------------------------------------
LS_CFG = OptimConfig(
    loss_scale_min=4.0,
    loss_scale_max=16.0,
    loss_scale_growth_interval=3,
    loss_scale_growth_factor=2.0,
    loss_scale_backoff_factor=0.5,
)


def test_loss_scale_backoff_and_floor():
    scale, streak = update_loss_scale(jnp.array(False), 8.0, 2, LS_CFG)
    assert float(scale) == 4.0
    assert int(streak) == 0

    scale, streak = update_loss_scale(jnp.array(False), 4.0, 0, LS_CFG)
    assert float(scale) == 4.0  # floor
    assert int(streak) == 0


def test_loss_scale_growth_and_cap():
    scale, streak = 8.0, 0
    seen = []
    for _ in range(9):
        scale, streak = update_loss_scale(jnp.array(True), scale, streak, LS_CFG)
        seen.append((float(scale), int(streak)))
    assert seen == [
        (8.0, 1), (8.0, 2), (16.0, 0),
        (16.0, 1), (16.0, 2), (16.0, 0),
        (16.0, 1), (16.0, 2), (16.0, 0),
    ]


def test_loss_scale_streak_resets_on_nonfinite():
    scale, streak = update_loss_scale(jnp.array(False), 16.0, 2, LS_CFG)
    assert float(scale) == 8.0
    assert int(streak) == 0


def test_loss_scale_jit():
    step = jax.jit(lambda fin, sc, st: update_loss_scale(fin, sc, st, LS_CFG))
    scale, streak = step(jnp.array(True), jnp.float32(8.0), jnp.int32(2))
    assert float(scale) == 16.0
    assert int(streak) == 0


# ---------------------------------------------------------------------------
# 8. tree_all_finite
# ---------------------------------------------------------------------------
def test_tree_all_finite():
    assert bool(tree_all_finite({"a": jnp.ones(3), "b": (jnp.zeros((2, 2)),)}))
    assert not bool(tree_all_finite({"a": jnp.array([1.0, jnp.inf])}))
    assert not bool(tree_all_finite({"a": jnp.array([1.0, jnp.nan])}))
    assert not bool(
        tree_all_finite({"ok": jnp.ones(2), "bad": jnp.array([-jnp.inf])})
    )
