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
    attention_tiles,
    build_rope,
    causal_segment_mask,
    chunked_attention,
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


# ---------------------------------------------------------------------------
# chunked attention (the trainer's default path)
# ---------------------------------------------------------------------------
def _numpy_attention(q, k, v, seg, window=None):
    """Explicit fp32 reference for chunked_attention (q [B,T,N,H], k/v [B,S,K,H])."""
    B, T, N, H = q.shape
    S, K = k.shape[1], k.shape[2]
    G = N // K
    scale = 1.0 / np.sqrt(H)
    out = np.zeros((B, T, N, H), np.float32)
    for b in range(B):
        for t in range(T):
            lo = 0 if window is None else max(0, t - window + 1)
            keys = [
                j for j in range(lo, min(t, S - 1) + 1)
                if seg[b, j] == seg[b, t]
            ]
            for n in range(N):
                kk = n // G
                if not keys:
                    continue
                scores = np.array([q[b, t, n] @ k[b, j, kk] for j in keys]) * scale
                w = np.exp(scores - scores.max())
                w /= w.sum()
                out[b, t, n] = sum(wi * v[b, j, kk] for wi, j in zip(w, keys))
    return out


@pytest.mark.parametrize("window", [None, 1, 3, 8])
@pytest.mark.parametrize("block_q,block_k", [(4, 4), (8, 4), (4, 8), (16, 16), (3, 5)])
def test_chunked_attention_matches_numpy_reference(window, block_q, block_k):
    rng = np.random.default_rng(0)
    B, T, N, K, H = 2, 12, 4, 2, 8
    q = rng.normal(size=(B, T, N, H)).astype(np.float16)
    k = rng.normal(size=(B, T, K, H)).astype(np.float16)
    v = rng.normal(size=(B, T, K, H)).astype(np.float16)
    seg = np.zeros((B, T), np.int32)
    seg[:, 7:] = 1
    seg[1, :] = 0  # batch 1 is a single document

    got = np.asarray(chunked_attention(
        jnp.asarray(q), jnp.asarray(k), jnp.asarray(v), jnp.asarray(seg),
        window=window, block_q=block_q, block_k=block_k,
    ), dtype=np.float32)
    want = _numpy_attention(q.astype(np.float32), k.astype(np.float32),
                            v.astype(np.float32), seg, window)
    assert got.shape == (B, T, N, H)
    np.testing.assert_allclose(got, want, atol=2e-3, rtol=2e-3)


def test_chunked_attention_respects_padding_mask():
    rng = np.random.default_rng(1)
    B, T, N, K, H = 1, 8, 2, 1, 4
    q = rng.normal(size=(B, T, N, H)).astype(np.float16)
    k = rng.normal(size=(B, T, K, H)).astype(np.float16)
    v = rng.normal(size=(B, T, K, H)).astype(np.float16)
    seg = np.zeros((B, T), np.int32)
    valid = np.ones((B, T), bool)
    valid[:, 2:4] = False           # two interior key columns are padding

    got = np.asarray(chunked_attention(
        jnp.asarray(q), jnp.asarray(k), jnp.asarray(v), jnp.asarray(seg),
        valid=jnp.asarray(valid), block_q=4, block_k=4,
    ), dtype=np.float32)
    want = np.zeros((B, T, N, H), np.float32)
    for t in range(T):
        keys = [j for j in range(0, t + 1) if valid[0, j]]
        for n in range(N):
            kk = n // (N // K)
            scores = np.array([q[0, t, n] @ k[0, j, kk] for j in keys]) / np.sqrt(H)
            w = np.exp(scores - scores.max())
            w /= w.sum()
            want[0, t, n] = sum(wi * v[0, j, kk] for wi, j in zip(w, keys))
    np.testing.assert_allclose(got, want, atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("block_q,block_k", [(4, 4), (8, 8)])
def test_chunked_loss_matches_explicit_reference(block_q, block_k):
    ids, labels, seg, weight = tiny_batch(seed=11)
    params = init_params(TINY, seed=0)
    cos, sin = build_rope(ids.shape[1], TINY.head_dim, TINY.rope_theta)
    chunked = loss_fn(
        params, ids, labels, weight, seg, TINY, cos, sin, remat=False,
        attn_impl="chunked", block_q=block_q, block_k=block_k,
    )
    explicit = loss_fn(
        params, ids, labels, weight, seg, TINY, cos, sin, remat=False,
        attn_impl="explicit",
    )
    assert float(chunked) == pytest.approx(float(explicit), abs=2e-3)


def test_chunked_gradients_are_finite():
    ids, labels, seg, weight = tiny_batch(seed=2)
    params = init_params(TINY, seed=0)
    cos, sin = build_rope(ids.shape[1], TINY.head_dim, TINY.rope_theta)

    def f(p):
        return loss_fn(p, ids, labels, weight, seg, TINY, cos, sin,
                       remat=False, attn_impl="chunked", block_q=4, block_k=4)

    loss, grads = jax.value_and_grad(f)(params)
    assert bool(jnp.isfinite(loss))
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree_util.tree_leaves(grads))
    assert float(jnp.max(jnp.abs(grads["l0_q"]))) > 0.0


def test_chunked_documents_cannot_attend_across_boundary():
    """Same isolation gate as the explicit path, through the chunked kernel."""
    seq = 16
    seg = jnp.asarray([[0] * (seq // 2) + [1] * (seq // 2)])
    base = jnp.full((1, seq), 5, jnp.int32)
    changed = base.at[:, : seq // 2].set(11)
    params = init_params(TINY, seed=0)
    cos, sin = build_rope(seq, TINY.head_dim, TINY.rope_theta)
    masks = make_masks(seg, TINY, attn_impl="chunked", block_q=4, block_k=4)
    h_base = forward(params, base, masks, TINY, cos, sin, remat=False)
    h_changed = forward(params, changed, masks, TINY, cos, sin, remat=False)
    a = slice(seq // 2, seq)
    assert np.allclose(np.asarray(h_base[:, a]), np.asarray(h_changed[:, a]), atol=1e-5)
    assert not np.allclose(
        np.asarray(h_base[:, : seq // 2]), np.asarray(h_changed[:, : seq // 2]), atol=1e-5
    )


def test_attention_tile_counts_show_window_savings():
    dense = (4096 // 512) ** 2                     # tiles the old path always computed
    global_tiles = attention_tiles(4096, None, 512, 512)
    swa_tiles = attention_tiles(4096, 1024, 512, 512)
    assert global_tiles == dense                   # same work, bounded memory
    assert swa_tiles == 8 * 3                      # 8 query blocks x 3 key tiles
    assert swa_tiles < global_tiles


def test_chunked_fp16_logits_close_to_fp32():
    """fp16 QK logits (softmax still fp32) must stay near the fp32 path."""
    rng = np.random.default_rng(3)
    B, T, N, K, H = 2, 16, 4, 2, 8
    q = jnp.asarray(rng.normal(size=(B, T, N, H)).astype(np.float16))
    k = jnp.asarray(rng.normal(size=(B, T, K, H)).astype(np.float16))
    v = jnp.asarray(rng.normal(size=(B, T, K, H)).astype(np.float16))
    seg = jnp.zeros((B, T), jnp.int32).at[:, T // 2:].set(1)
    got32 = chunked_attention(q, k, v, seg, window=4, block_q=4, block_k=4)
    got16 = chunked_attention(q, k, v, seg, window=4, block_q=4, block_k=4,
                              logit_dtype="fp16")
    assert np.max(np.abs(np.asarray(got16, np.float32) - np.asarray(got32, np.float32))) < 0.02


def test_remat_global_only_matches_all():
    ids, labels, seg, weight = tiny_batch(seed=5)
    params = init_params(TINY, seed=0)
    cos, sin = build_rope(ids.shape[1], TINY.head_dim, TINY.rope_theta)

    def make(remat):
        return lambda p: loss_fn(p, ids, labels, weight, seg, TINY, cos, sin,
                                 remat=remat, attn_impl="chunked", block_q=4, block_k=4)

    loss_all, grads_all = jax.value_and_grad(make(True))(params)
    loss_sel, grads_sel = jax.value_and_grad(make("global_only"))(params)
    assert float(loss_sel) == pytest.approx(float(loss_all), abs=1e-5)
    for g_all, g_sel in zip(jax.tree_util.tree_leaves(grads_all),
                            jax.tree_util.tree_leaves(grads_sel)):
        np.testing.assert_allclose(np.asarray(g_sel), np.asarray(g_all), atol=1e-5, rtol=1e-4)


def test_ce_matches_manual_full_reference():
    """Chunked CE (checkpointed scan) vs a direct full-logits computation."""
    ids, labels, seg, weight = tiny_batch(seed=7)
    params = init_params(TINY, seed=0)
    cos, sin = build_rope(ids.shape[1], TINY.head_dim, TINY.rope_theta)

    def manual(p):
        masks = make_masks(seg, TINY, attn_impl="explicit")
        hidden = forward(p, ids, masks, TINY, cos, sin, remat=False)
        x = hidden.reshape(-1, TINY.dim).astype(jnp.float16)
        logits = jnp.matmul(x, p["embed"].T.astype(jnp.float16)).astype(jnp.float32)
        logp = jax.nn.log_softmax(logits, axis=-1)
        y = labels.reshape(-1)
        ce = -jnp.take_along_axis(logp, y[:, None], axis=-1)[:, 0]
        w = weight.reshape(-1).astype(jnp.float32)
        return jnp.sum(w * ce) / jnp.sum(w)

    def chunked(p):
        return loss_fn(p, ids, labels, weight, seg, TINY, cos, sin,
                       remat=False, attn_impl="chunked", block_q=4, block_k=4)

    want_loss, want_grads = jax.value_and_grad(manual)(params)
    got_loss, got_grads = jax.value_and_grad(chunked)(params)
    assert float(got_loss) == pytest.approx(float(want_loss), abs=1e-4)
    for g_want, g_got in zip(jax.tree_util.tree_leaves(want_grads),
                              jax.tree_util.tree_leaves(got_grads)):
        np.testing.assert_allclose(np.asarray(g_got), np.asarray(g_want), atol=1e-4, rtol=1e-3)

