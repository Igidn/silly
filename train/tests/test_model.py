"""Unit tests for train/model.py.

Run with: pytest train/tests/test_model.py -q
These are correctness gates from AGENT.md §6.1 / reports/design.md §6. They are
written to run on a small config on CPU or GPU; the kernel-vs-explicit mask
equality is the gate that must pass on the target JAX build before a long run.
"""

from dataclasses import replace

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from train.config import ModelConfig, train_config
from train.model import (
    apply_rope,
    build_rope,
    causal_segment_mask,
    forward,
    init_params,
    loss_fn,
    make_masks,
    param_count,
    segment_mask,
)
from train.optim import count_params, partition_params

TINY = ModelConfig(
    vocab_size=128,
    dim=32,
    n_layers=2,
    n_heads=4,
    n_kv_heads=2,
    head_dim=8,
    ffn_dim=64,
    window=4,
    global_layers=(1,),
    n_loops=2,
    seq_len=16,
)


def tiny_batch(seed=0, batch=2, seq=16):
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, TINY.vocab_size, size=(batch, seq)).astype(np.int32)
    labels = rng.integers(0, TINY.vocab_size, size=(batch, seq)).astype(np.int32)
    seg = np.zeros((batch, seq), np.int32)
    seg[:, seq // 2:] = 1
    weight = np.ones((batch, seq), np.float32)
    weight[:, 0] = 0.0
    return (jnp.asarray(ids), jnp.asarray(labels), jnp.asarray(seg), jnp.asarray(weight))


def tiny_forward(ids, seg):
    params = init_params(TINY, seed=0)
    cos, sin = build_rope(ids.shape[1], TINY.head_dim, TINY.rope_theta)
    masks = make_masks(seg, TINY, window_kernel=False)
    return forward(params, ids, masks, TINY, cos, sin, remat=False)


# ---------------------------------------------------------------------------
# parameter accounting
# ---------------------------------------------------------------------------
def test_param_count_matches_locked_tables():
    loop = train_config("silly-loop").model
    base = train_config("silly-base").model
    assert param_count(loop) == 100_780_880
    assert param_count(base) == 100_777_728


def test_optimizer_partition_counts():
    cfg = train_config("silly-loop").model
    params = init_params(cfg, seed=0)
    muon, adam = partition_params(params)
    assert count_params(params) == 100_780_880
    assert count_params(muon) == 62_914_560     # body 2-D matrices only
    assert count_params(adam) == 37_866_320     # emb/head, norms, loop emb, LayerScale
    # 1-D parameters are never Muon, and the tied embedding is AdamW.
    for name, value in muon.items():
        assert value.ndim == 2 and name.endswith(("_q", "_k", "_v", "_o", "_gate", "_up", "_down"))
    assert params["embed"].ndim == 2 and "embed" not in muon


def test_init_is_deterministic_and_shaped():
    a = init_params(TINY, seed=7)
    b = init_params(TINY, seed=7)
    c = init_params(TINY, seed=8)
    assert all(np.array_equal(np.asarray(a[k]), np.asarray(b[k])) for k in a)
    assert not np.array_equal(np.asarray(a["embed"]), np.asarray(c["embed"]))
    assert a["attn_scale"].shape == (TINY.n_loops, TINY.n_layers)
    assert float(jnp.max(jnp.abs(a["loop_emb"]))) == 0.0
    assert float(a["attn_scale"][0, 0]) == pytest.approx(0.1)


# ---------------------------------------------------------------------------
# RoPE
# ---------------------------------------------------------------------------
def test_rope_is_relative():
    hd, seq = 8, 16
    cos, sin = build_rope(seq, hd)
    q = jax.random.normal(jax.random.PRNGKey(0), (1, 1, 1, hd), dtype=jnp.float32)
    k = jax.random.normal(jax.random.PRNGKey(1), (1, 1, 1, hd), dtype=jnp.float32)

    def rotated(x, pos):
        return apply_rope(x, cos[:, pos:pos + 1], sin[:, pos:pos + 1])

    for p, d in ((0, 5), (3, 4), (9, 6)):
        lhs = jnp.sum(rotated(q, p) * rotated(k, p + d))
        rhs = jnp.sum(rotated(q, 0) * rotated(k, d))
        assert float(lhs) == pytest.approx(float(rhs), abs=1e-4)


def test_apply_rope_preserves_dtype():
    cos, sin = build_rope(8, 8)
    x = jnp.ones((1, 8, 1, 8), jnp.float16)  # BTNH
    assert apply_rope(x, cos, sin).dtype == jnp.float16


# ---------------------------------------------------------------------------
# attention masks
# ---------------------------------------------------------------------------
def _reference_mask(seg_row, window=None, valid_row=None):
    seq = len(seg_row)
    out = np.zeros((seq, seq), bool)
    for i in range(seq):
        for j in range(seq):
            ok = j <= i and seg_row[i] == seg_row[j]
            if window is not None:
                ok = ok and (i - j) < window
            if valid_row is not None and not valid_row[j]:
                ok = False
            out[i, j] = ok
    return out


@pytest.mark.parametrize("window", [None, 1, 3, 1024])
def test_explicit_mask_matches_reference(window):
    seg = jnp.asarray([[0, 0, 0, 1, 1, 2, 2, 2], [3, 3, 3, 3, 3, 3, 3, 3]])
    got = np.asarray(causal_segment_mask(seg, window=window))[:, 0]
    want = np.stack([_reference_mask(r, window) for r in np.asarray(seg)])
    assert np.array_equal(got, want)


def test_segment_mask_padding_excludes_padded_keys():
    seg = jnp.asarray([[0, 0, 0, 0]])
    valid = jnp.asarray([[True, True, False, False]])
    mask = np.asarray(segment_mask(seg, valid))[0, 0]
    assert mask[:, 2:].sum() == 0
    assert mask[:2, :2].all()


def test_window_bounds_corners():
    seq, window = 8, 3
    seg = jnp.zeros((1, seq), jnp.int32)
    mask = np.asarray(causal_segment_mask(seg, window=window))[0, 0]
    for i in range(seq):
        for j in range(seq):
            assert mask[i, j] == (j <= i and i - j < window)


def test_global_layer_sees_all_previous_within_doc():
    seg = jnp.asarray([[0, 0, 0, 1, 1]])
    g = np.asarray(causal_segment_mask(seg, None))[0, 0]
    l = np.asarray(causal_segment_mask(seg, 2))[0, 0]
    assert g[2, 0] and g[2, 1] and g[2, 2]
    assert not l[2, 0] and l[2, 1] and l[2, 2]
    assert not g[3, 2]  # document boundary holds even for global layers


# ---------------------------------------------------------------------------
# model behaviour
# ---------------------------------------------------------------------------
def test_forward_shape_and_finite():
    ids, _, seg, _ = tiny_batch()
    h = tiny_forward(ids, seg)
    assert h.shape == ids.shape + (TINY.dim,)
    assert bool(jnp.all(jnp.isfinite(h)))


def test_loss_and_grads_are_finite():
    ids, labels, seg, weight = tiny_batch()
    params = init_params(TINY, seed=0)
    cos, sin = build_rope(ids.shape[1], TINY.head_dim, TINY.rope_theta)

    def f(p):
        return loss_fn(p, ids, labels, weight, seg, TINY, cos, sin, remat=False)

    loss, grads = jax.value_and_grad(f)(params)
    assert bool(jnp.isfinite(loss))
    leaves = jax.tree_util.tree_leaves(grads)
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in leaves)
    # the shared body gets gradient through every loop application
    assert float(jnp.max(jnp.abs(grads["l0_q"]))) > 0.0


def test_kernel_mask_matches_explicit_reference():
    """The XLA kernel path (segment mask + window) must equal the explicit mask."""
    ids, labels, seg, weight = tiny_batch(seed=3)
    params = init_params(TINY, seed=0)
    cos, sin = build_rope(ids.shape[1], TINY.head_dim, TINY.rope_theta)
    kernel = loss_fn(params, ids, labels, weight, seg, TINY, cos, sin,
                     remat=False, window_kernel=True)
    explicit = loss_fn(params, ids, labels, weight, seg, TINY, cos, sin,
                       remat=False, window_kernel=False)
    assert float(kernel) == pytest.approx(float(explicit), abs=1e-3)


def test_kernel_matches_explicit_at_window_3():
    cfg = replace(TINY, window=3)
    ids, labels, seg, weight = tiny_batch(seed=3)
    params = init_params(cfg, seed=0)
    cos, sin = build_rope(ids.shape[1], cfg.head_dim, cfg.rope_theta)
    kernel = loss_fn(params, ids, labels, weight, seg, cfg, cos, sin,
                     remat=False, window_kernel=True)
    explicit = loss_fn(params, ids, labels, weight, seg, cfg, cos, sin,
                       remat=False, window_kernel=False)
    assert float(kernel) == pytest.approx(float(explicit), abs=1e-3)


@pytest.mark.parametrize("window_kernel", [False, True])
def test_remat_gradients_match(window_kernel):
    ids, labels, seg, weight = tiny_batch()
    params = init_params(TINY, seed=0)
    cos, sin = build_rope(ids.shape[1], TINY.head_dim, TINY.rope_theta)

    def make_fn(remat):
        return lambda p: loss_fn(
            p, ids, labels, weight, seg, TINY, cos, sin,
            remat=remat, window_kernel=window_kernel,
        )

    loss_off, grads_off = jax.value_and_grad(make_fn(False))(params)
    loss_on, grads_on = jax.value_and_grad(make_fn(True))(params)
    assert float(loss_on) == pytest.approx(float(loss_off), abs=1e-5)
    diffs = jax.tree_util.tree_map(
        lambda a, b: jnp.max(jnp.abs(a - b)), grads_off, grads_on
    )
    max_diff = max(float(d) for d in jax.tree_util.tree_leaves(diffs))
    assert max_diff < 1e-5


def test_documents_cannot_attend_across_boundary():
    """Mutating document B must not change document A's hidden states when B precedes A."""
    seq = 16
    seg = jnp.asarray([[0] * (seq // 2) + [1] * (seq // 2)])
    base = jnp.full((1, seq), 5, jnp.int32)
    changed = base.at[:, : seq // 2].set(11)  # only document B differs

    h_base = tiny_forward(base, seg)
    h_changed = tiny_forward(changed, seg)
    a = slice(seq // 2, seq)
    assert np.allclose(np.asarray(h_base[:, a]), np.asarray(h_changed[:, a]), atol=1e-5)
    assert not np.allclose(
        np.asarray(h_base[:, : seq // 2]), np.asarray(h_changed[:, : seq // 2]), atol=1e-5
    )


def test_loop_application_changes_representation():
    """Loop 2 output must differ from loop 1 on real inputs (no fixed point at init)."""
    ids, _, seg, _ = tiny_batch()
    cos, sin = build_rope(ids.shape[1], TINY.head_dim, TINY.rope_theta)
    params = init_params(TINY, seed=0)
    masks = make_masks(seg, TINY, window_kernel=False)
    h1 = forward(params, ids, masks, replace(TINY, n_loops=1), cos, sin, remat=False)
    h2 = forward(params, ids, masks, TINY, cos, sin, remat=False)
    assert not np.allclose(np.asarray(h1), np.asarray(h2), atol=1e-6)
