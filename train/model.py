"""Hybrid SWA + global-attention transformer, with the looped variant.

Both variants use the same attention pattern (reports/loop-design.md):
  - 10 unique layers, dim 768, 12 heads / 4 KV heads (GQA), head_dim 64
  - sliding-window attention W=1024 on every layer except unique layers 3, 7, 9
  - global layers are fully causal (still document-masked)
  - RoPE theta 500,000, positions never reset per loop
`silly-loop` applies the shared block L=4 times with a loop embedding and
per-(loop, layer) LayerScale; `silly-base` applies it once with no loop
modulation (reports/config-diff.md: the loop adds exactly 3,152 params).

Precision protocol (measured PASS in reports/jax-gpu-smoke.md):
  - fp32 master params; matmuls cast both operands to fp16, accumulate fp32
  - attention in fp16 via jax.nn.dot_product_attention(implementation="xla")
  - fp32 RMSNorm, fp32 softmax/CE (chunked), fp32 RoPE tables, fp32 SwiGLU product
  - the static loss scale lives in the trainer, not here

Cross-document masking (AGENT.md R4): every token attends only within its own
packed document.

Three attention paths, selected by ``make_masks`` / ``loss_parts`` (``attn_impl``):

- ``"chunked"`` (default, trainer): :func:`chunked_attention`, a flash-style
  tiled kernel. Scores never exist as a [B,N,S,S] tensor; SWA layers only visit
  the key tiles that intersect ``[q_start-W+1, q_end]``, so the window is a real
  FLOP *and* memory saving. This is the only path that is fast on pre-Ampere
  GPUs (Volta/Turing have no fused flash attention).
- ``"kernel"``: ``jax.nn.dot_product_attention`` with ``local_window_size``.
  Its XLA implementation materialises the full fp32 [B,N,S,S] logits and applies
  the window as a post-hoc mask, so the window saves nothing (see
  ``reports/attn-chunked.md``). Kept as a reference / A-B control.
- ``"explicit"``: full [B,1,S,S] boolean causal+window+segment mask. Correctness
  reference only -- it is the slowest and the most memory hungry.

A [B,H,S,S] mask is never materialised on any path.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp

from .config import ModelConfig

try:  # the policy the reference smoke uses (reports/design.md §4.1)
    from jax.checkpoint_policies import dots_saveable as _REMAT_POLICY
except Exception:  # pragma: no cover - older/newer jax
    _REMAT_POLICY = None

CE_CHUNK = 512  # rows per CE chunk (reports/design.md §2)


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _key(seed: int):
    try:
        return jax.random.key(seed)
    except AttributeError:  # pragma: no cover - legacy jax
        return jax.random.PRNGKey(seed)


def matmul(x, w):
    """fp16 matmul with fp32 accumulation (JAX has no autocast)."""
    return jnp.matmul(x.astype(jnp.float16), w.astype(jnp.float16)).astype(jnp.float32)


def rmsnorm(x, g, eps: float = 1e-5):
    x32 = x.astype(jnp.float32)
    x32 = x32 * jax.lax.rsqrt(jnp.mean(x32 * x32, axis=-1, keepdims=True) + eps)
    return x32 * g.astype(jnp.float32)


def _dot(q, k, v, **kwargs):
    try:
        return jax.nn.dot_product_attention(q, k, v, implementation="xla", **kwargs)
    except TypeError as e:  # pragma: no cover - older jax without implementation=
        if "implementation" not in str(e):
            raise
        return jax.nn.dot_product_attention(q, k, v, **kwargs)


def build_rope(seq_len: int, head_dim: int, theta: float = 500_000.0):
    """fp32 RoPE cos/sin tables [1,S,1,hd] (BTNH). One scheme for train and inference."""
    inv_freq = 1.0 / (theta ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim))
    t = jnp.arange(seq_len, dtype=jnp.float32)
    freqs = jnp.outer(t, inv_freq)                       # [S, hd/2]
    emb = jnp.concatenate([freqs, freqs], axis=-1)       # [S, hd]
    return jnp.cos(emb)[None, :, None], jnp.sin(emb)[None, :, None]


def apply_rope(x, cos, sin):
    """Rotate the last dim by the fp32 tables, cast back to x's dtype."""
    x32 = x.astype(jnp.float32)
    half = x.shape[-1] // 2
    rot = jnp.concatenate([-x32[..., half:], x32[..., :half]], axis=-1)
    return (x32 * cos + rot * sin).astype(x.dtype)


# ---------------------------------------------------------------------------
# attention masks
# ---------------------------------------------------------------------------
def segment_mask(seg, valid=None):
    """Boolean [B,1,S,S]: query i may attend key j iff same document.

    ``seg`` is [B,S] int32 document ids. ``valid`` is an optional [B,S] bool
    padding mask; padded key columns are excluded (AGENT.md §4.2 padding test).
    """
    same = seg[:, :, None] == seg[:, None, :]             # [B,S,S]
    if valid is not None:
        same = same & valid[:, None, :].astype(jnp.bool_)
    return same[:, None, :, :]


def causal_segment_mask(seg, window=None, valid=None):
    """Explicit reference mask [B,1,S,S]: causal (+ window) AND same document."""
    _, seq = seg.shape
    i = jnp.arange(seq)[:, None]
    j = jnp.arange(seq)[None, :]
    allowed = j <= i
    if window is not None:
        allowed = allowed & ((i - j) < window)           # i attends [i-W+1, i]
    same = seg[:, :, None] == seg[:, None, :]
    if valid is not None:
        same = same & valid[:, None, :].astype(jnp.bool_)
    return (same & allowed[None, :, :])[:, None, :, :]


def make_masks(
    seg,
    cfg: ModelConfig,
    window_kernel: bool = True,
    valid=None,
    attn_impl: str | None = None,
    block_q: int = 512,
    block_k: int = 512,
):
    """Build only the masks the chosen attention path needs.

    ``attn_impl`` is ``"chunked" | "kernel" | "explicit"``; ``None`` keeps the
    pre-chunked behaviour (``window_kernel`` picks ``"kernel"`` vs ``"explicit"``)
    so the reference tests keep exercising the old paths.
    """
    impl = attn_impl if attn_impl is not None else (
        "kernel" if window_kernel else "explicit"
    )
    if impl == "chunked":
        # The tiled kernel derives causal/window/document masks per tile from
        # the raw segment ids: nothing [B,S,S] is ever built.
        return {
            "seg_ids": seg,
            "valid": valid,
            "block_q": int(block_q),
            "block_k": int(block_k),
        }
    if impl == "kernel":
        return {"seg": segment_mask(seg, valid)}
    if impl == "explicit":
        return {
            "local": causal_segment_mask(seg, cfg.window, valid),
            "global": causal_segment_mask(seg, None, valid),
        }
    raise ValueError(f"unknown attn_impl {impl!r} (chunked|kernel|explicit)")


# ---------------------------------------------------------------------------
# chunked (flash-style) attention
# ---------------------------------------------------------------------------
_NEG = -1e30  # masked logit; finite so a fully-masked tile cannot produce NaN


def attention_tiles(seq_len: int, window: int | None, block_q: int, block_k: int) -> int:
    """Number of ``[block_q, block_k]`` score tiles the chunked path computes.

    The inner loop is a static-length ``lax.scan`` (reverse-mode needs a static
    trip count) padded to the widest query block, so this is
    ``n_query_blocks * max_tiles_per_query_block``. Dense attention is always
    ``ceil(S/block_q) * ceil(S/block_k)``. Reported in
    ``reports/attn-chunked.md``.
    """
    bq = max(1, min(int(block_q), int(seq_len)))
    bk = max(1, min(int(block_k), int(seq_len)))
    widest = 0
    for qs in range(0, seq_len, bq):
        qe = min(qs + bq, seq_len)
        lo = 0 if window is None else max(0, qs - window + 1)
        widest = max(widest, max(0, (-(-qe // bk)) - (lo // bk)))
    return -(-seq_len // bq) * widest


def chunked_attention(
    q, k, v, seg, window=None, valid=None, block_q: int = 512, block_k: int = 512,
):
    """Causal (+ optional sliding window) attention with document masking.

    ``q`` is ``[B, T, N, H]`` and ``k``/``v`` are ``[B, S, K, H]`` (BTNH, GQA
    with ``N % K == 0``), all fp16 in the trainer. ``seg`` is ``[B, S]`` int32
    document ids; query ``i`` may only attend key ``j`` in the same document.

    Two nested loops keep every intermediate bounded:

    - outer ``lax.scan`` over query blocks of ``block_q`` rows;
    - inner ``lax.scan`` over the key tiles of ``[q_start - (W-1), q_end]``
      (``[0, q_end]`` when ``window`` is ``None``), with an online
      (running-max) softmax. The trip count is static because reverse-mode
      cannot differentiate a dynamic-bound loop; tiles outside a block's range
      are masked out.

    Peak score memory is ``B * block_q * N * block_k`` fp32 instead of
    ``B * N * S * S``, and out-of-window key tiles are never even gathered, so
    SWA layers visit ``ceil((W-1+block_q)/block_k)`` tiles per query block while
    global layers visit the whole causal prefix.

    Returns ``[B, T, N, H]`` in ``q.dtype``.
    """
    B, T, N, H = q.shape
    S, K = k.shape[1], k.shape[2]
    if N % K:
        raise ValueError(f"n_heads {N} not divisible by n_kv_heads {K}")
    G = N // K
    scale = 1.0 / math.sqrt(H)
    dtype = q.dtype
    block_q = max(1, min(int(block_q), T))
    block_k = max(1, min(int(block_k), S))

    # pad the sequence axes so the block shapes are static
    n_qb = -(-T // block_q)
    t_pad = n_qb * block_q
    if t_pad != T:
        q = jnp.pad(q, ((0, 0), (0, t_pad - T), (0, 0), (0, 0)))
        seg_q = jnp.pad(seg, ((0, 0), (0, t_pad - T)), constant_values=-1)
    else:
        seg_q = seg

    n_kb = -(-S // block_k)
    s_pad = n_kb * block_k
    if s_pad != S:
        k = jnp.pad(k, ((0, 0), (0, s_pad - S), (0, 0), (0, 0)))
        v = jnp.pad(v, ((0, 0), (0, s_pad - S), (0, 0), (0, 0)))
        seg_k = jnp.pad(seg, ((0, 0), (0, s_pad - S)), constant_values=-1)
        valid_k = (
            None if valid is None
            else jnp.pad(valid, ((0, 0), (0, s_pad - S)), constant_values=False)
        )
    else:
        seg_k = seg
        valid_k = valid

    # widest key range any query tile needs -> the static inner trip count
    widest = 0
    for qs in range(0, t_pad, block_q):
        qe = min(qs + block_q, S)
        lo = 0 if window is None else max(0, qs - window + 1)
        widest = max(widest, max(0, (-(-qe // block_k)) - (lo // block_k)))
    widest = max(widest, 1)

    qg = q.reshape(B, n_qb, block_q, K, G, H)      # [B, n_qb, bq, K, G, H]
    sq = seg_q.reshape(B, n_qb, block_q)           # [B, n_qb, bq]
    qi = jnp.arange(block_q)
    kj = jnp.arange(block_k)

    def attn_block(carry, xs):
        qt, sqb, bidx = xs                          # [B,bq,K,G,H] [B,bq] scalar
        qpos = bidx * block_q + qi                  # [bq]
        lo = 0 if window is None else jnp.maximum(0, bidx * block_q - (window - 1))
        hi = jnp.minimum(bidx * block_q + block_q, S)
        kb0 = lo // block_k
        n_tiles = -(-hi // block_k) - kb0           # active tiles for this block

        def tile(state, j):
            m, l, acc = state
            kb = kb0 + j
            active = j < n_tiles                        # j is an offset, not an index
            # clamp so dynamic_slice stays in bounds; inactive tiles are masked
            start = jnp.minimum(kb, n_kb - 1) * block_k
            kt = jax.lax.dynamic_slice(k, (0, start, 0, 0), (B, block_k, K, H))
            vt = jax.lax.dynamic_slice(v, (0, start, 0, 0), (B, block_k, K, H))
            sk = jax.lax.dynamic_slice(seg_k, (0, start), (B, block_k))
            kpos = start + kj                       # [bk]

            allowed = kpos[None, :] <= qpos[:, None]            # causal [bq,bk]
            if window is not None:
                allowed = allowed & ((qpos[:, None] - kpos[None, :]) < window)
            allowed = allowed & (kpos < S)[None, :] & active     # padded/inactive
            mask = (sqb[:, :, None] == sk[:, None, :]) & allowed[None, :, :]
            if valid_k is not None:
                kv = jax.lax.dynamic_slice(valid_k, (0, start), (B, block_k))
                mask = mask & kv[:, None, :]

            logits = jnp.einsum(
                "BQKGH,BSKH->BQKGS", qt, kt, preferred_element_type=jnp.float32,
            ) * scale
            logits = jnp.where(mask[:, :, None, None, :], logits, _NEG)

            m_new = jnp.maximum(m, jnp.max(logits, axis=-1, keepdims=True))
            alpha = jnp.exp(m - m_new)
            p = jnp.exp(logits - m_new)
            l = l * alpha + jnp.sum(p, axis=-1, keepdims=True)
            acc = acc * alpha + jnp.einsum(
                "BQKGS,BSKH->BQKGH", p.astype(dtype), vt,
                preferred_element_type=jnp.float32,
            )
            return (m_new, l, acc), None

        state = (
            jnp.full((B, block_q, K, G, 1), _NEG, jnp.float32),
            jnp.zeros((B, block_q, K, G, 1), jnp.float32),
            jnp.zeros((B, block_q, K, G, H), jnp.float32),
        )
        (_, l, acc), _ = jax.lax.scan(tile, state, jnp.arange(widest))
        l = jnp.where(l > 0, l, jnp.ones_like(l))
        return carry, (acc / l).astype(dtype).reshape(B, block_q, N, H)

    _, out = jax.lax.scan(
        attn_block,
        jnp.float32(0.0),
        (qg.transpose(1, 0, 2, 3, 4, 5), sq.transpose(1, 0, 2), jnp.arange(n_qb)),
    )
    out = out.transpose(1, 0, 2, 3, 4).reshape(B, t_pad, N, H)
    return out[:, :T]


# ---------------------------------------------------------------------------
# parameters
# ---------------------------------------------------------------------------
def init_params(cfg: ModelConfig, seed: int = 0) -> dict:
    """Deterministic init. std=0.02 for every matrix (incidents.md: N(0,1) diverges).

    Loop embedding is initialised to zeros; LayerScale to ``layer_scale_init``
    (0.1). Both are stated in reports/loop-design.md.
    """
    key = _key(seed)

    def next_key():
        nonlocal key
        key, sub = jax.random.split(key)
        return sub

    def normal(shape):
        return jax.random.normal(next_key(), shape, dtype=jnp.float32) * 0.02

    p = {}
    for i in range(cfg.n_layers):
        p[f"l{i}_attn_norm"] = jnp.ones((cfg.dim,), dtype=jnp.float32)
        p[f"l{i}_mlp_norm"] = jnp.ones((cfg.dim,), dtype=jnp.float32)
        p[f"l{i}_q"] = normal((cfg.dim, cfg.n_heads * cfg.head_dim))
        p[f"l{i}_k"] = normal((cfg.dim, cfg.n_kv_heads * cfg.head_dim))
        p[f"l{i}_v"] = normal((cfg.dim, cfg.n_kv_heads * cfg.head_dim))
        p[f"l{i}_o"] = normal((cfg.n_heads * cfg.head_dim, cfg.dim))
        p[f"l{i}_gate"] = normal((cfg.dim, cfg.ffn_dim))
        p[f"l{i}_up"] = normal((cfg.dim, cfg.ffn_dim))
        p[f"l{i}_down"] = normal((cfg.ffn_dim, cfg.dim))
    p["embed"] = normal((cfg.vocab_size, cfg.dim))       # tied input/output head
    p["final_norm"] = jnp.ones((cfg.dim,), dtype=jnp.float32)

    if cfg.is_looped:
        if cfg.loop_emb_init == "zeros":
            p["loop_emb"] = jnp.zeros((cfg.n_loops, cfg.dim), dtype=jnp.float32)
        elif cfg.loop_emb_init == "normal":
            p["loop_emb"] = normal((cfg.n_loops, cfg.dim))
        else:
            raise ValueError(f"unknown loop_emb_init {cfg.loop_emb_init!r}")
        p["attn_scale"] = jnp.full(
            (cfg.n_loops, cfg.n_layers), cfg.layer_scale_init, dtype=jnp.float32
        )
        p["mlp_scale"] = jnp.full(
            (cfg.n_loops, cfg.n_layers), cfg.layer_scale_init, dtype=jnp.float32
        )
    return p


# ---------------------------------------------------------------------------
# forward
# ---------------------------------------------------------------------------
def _block(params, x, layer: int, loop: int, cfg: ModelConfig, cos, sin, masks):
    batch, seq, _ = x.shape
    h = rmsnorm(x, params[f"l{layer}_attn_norm"], cfg.norm_eps)
    q = matmul(h, params[f"l{layer}_q"]).reshape(batch, seq, cfg.n_heads, cfg.head_dim)
    k = matmul(h, params[f"l{layer}_k"]).reshape(batch, seq, cfg.n_kv_heads, cfg.head_dim)
    v = matmul(h, params[f"l{layer}_v"]).reshape(batch, seq, cfg.n_kv_heads, cfg.head_dim)
    # BTNH layout [B,S,H,HD] as dot_product_attention expects; no transposes.
    q = q.astype(jnp.float16)
    k = k.astype(jnp.float16)
    v = v.astype(jnp.float16)
    q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

    is_global = layer in cfg.global_layers
    if "seg_ids" in masks:  # chunked tiled kernel (default): GQA handled inside
        attn = chunked_attention(
            q, k, v, masks["seg_ids"],
            window=None if is_global else cfg.window,
            valid=masks.get("valid"),
            block_q=masks["block_q"], block_k=masks["block_k"],
        )
    else:
        if cfg.n_heads != cfg.n_kv_heads:
            k = jnp.repeat(k, cfg.n_heads // cfg.n_kv_heads, axis=2)
            v = jnp.repeat(v, cfg.n_heads // cfg.n_kv_heads, axis=2)
        # Mask [B,1,S,S] broadcasts over heads to BNTS (B,N,T,S).
        if "seg" in masks:  # kernel path: XLA applies causal/window, we add doc bounds
            if is_global:
                attn = _dot(q, k, v, mask=masks["seg"], is_causal=True)
            else:
                attn = _dot(
                    q, k, v, mask=masks["seg"], is_causal=True,
                    local_window_size=(cfg.window - 1, 0),
                )
        else:  # explicit reference path: the mask already encodes causal+window+doc
            attn = _dot(q, k, v, mask=masks["global" if is_global else "local"])

    attn = attn.reshape(batch, seq, cfg.n_heads * cfg.head_dim)  # already [B,S,H,HD]
    attn = matmul(attn.astype(jnp.float32), params[f"l{layer}_o"])
    if cfg.is_looped:
        x = x + params["attn_scale"][loop, layer] * attn
    else:
        x = x + attn

    h2 = rmsnorm(x, params[f"l{layer}_mlp_norm"], cfg.norm_eps)
    gate = matmul(h2, params[f"l{layer}_gate"])
    up = matmul(h2, params[f"l{layer}_up"])
    mlp = jax.nn.silu(gate) * up                         # fp32 SwiGLU product
    mlp = matmul(mlp, params[f"l{layer}_down"])
    if cfg.is_looped:
        x = x + params["mlp_scale"][loop, layer] * mlp
    else:
        x = x + mlp
    return x


def forward(params, ids, masks, cfg: ModelConfig, cos, sin, remat: bool = True):
    """Hidden states [B,S,D] after all loop applications and the final norm."""
    x = params["embed"][ids]
    for loop in range(cfg.n_loops):
        if cfg.is_looped:
            x = x + params["loop_emb"][loop]
        for layer in range(cfg.n_layers):
            fn = functools.partial(
                _block, params, layer=layer, loop=loop,
                cfg=cfg, cos=cos, sin=sin, masks=masks,
            )
            if remat:
                if _REMAT_POLICY is not None:
                    x = jax.checkpoint(fn, policy=_REMAT_POLICY)(x)
                else:
                    x = jax.checkpoint(fn)(x)
            else:
                x = fn(x)
    return rmsnorm(x, params["final_norm"], cfg.norm_eps)


def _chunked_ce_parts(hidden, embed_t, labels, weight):
    """fp32 chunked cross-entropy: returns (sum(w*ce), sum(w)).

    Keeping the denominator separate lets data-parallel ranks combine their
    partial sums exactly (``lax.pmean`` of both), instead of averaging
    per-rank means -- which is only equal when every rank has the same number
    of trainable tokens.
    """
    batch, seq, dim = hidden.shape
    n = batch * seq
    x = hidden.reshape(n, dim)
    y = labels.reshape(n)
    w = weight.reshape(n).astype(jnp.float32)
    pad = (-n) % CE_CHUNK
    if pad:
        x = jnp.pad(x, ((0, pad), (0, 0)))
        y = jnp.pad(y, (0, pad))
        w = jnp.pad(w, (0, pad))
    x = x.reshape(-1, CE_CHUNK, dim)
    y = y.reshape(-1, CE_CHUNK)
    w = w.reshape(-1, CE_CHUNK)

    def body(carry, xs):
        xc, yc, wc = xs
        logits = matmul(xc, embed_t)                      # [chunk, vocab] fp32
        logp = jax.nn.log_softmax(logits, axis=-1)
        ce = -jnp.take_along_axis(logp, yc[:, None], axis=-1)[:, 0]
        return (carry[0] + jnp.sum(wc * ce), carry[1] + jnp.sum(wc)), None

    return jax.lax.scan(body, (jnp.float32(0.0), jnp.float32(0.0)), (x, y, w))[0]


def loss_parts(
    params,
    ids,
    labels,
    weight,
    seg,
    cfg: ModelConfig,
    cos,
    sin,
    remat: bool = True,
    window_kernel: bool = True,
    valid=None,
    attn_impl: str | None = None,
    block_q: int = 512,
    block_k: int = 512,
):
    """(sum(w*ce), sum(w)) for one microbatch. ``weight`` excludes cross-doc targets.

    ``attn_impl`` selects ``"chunked"`` (default for the trainer), ``"kernel"``
    or ``"explicit"``; ``None`` derives it from ``window_kernel`` for backwards
    compatibility (see :func:`make_masks`).
    """
    masks = make_masks(
        seg, cfg, window_kernel=window_kernel, valid=valid,
        attn_impl=attn_impl, block_q=block_q, block_k=block_k,
    )
    hidden = forward(params, ids, masks, cfg, cos, sin, remat=remat)
    return _chunked_ce_parts(hidden, params["embed"].T, labels, weight)


def loss_fn(
    params,
    ids,
    labels,
    weight,
    seg,
    cfg: ModelConfig,
    cos,
    sin,
    remat: bool = True,
    window_kernel: bool = True,
    valid=None,
    attn_impl: str | None = None,
    block_q: int = 512,
    block_k: int = 512,
    eps: float = 1e-8,
):
    """Weighted next-token CE. ``weight`` already excludes cross-doc targets."""
    num, den = loss_parts(
        params, ids, labels, weight, seg, cfg, cos, sin,
        remat=remat, window_kernel=window_kernel, valid=valid,
        attn_impl=attn_impl, block_q=block_q, block_k=block_k,
    )
    return num / (den + eps)


# ---------------------------------------------------------------------------
# FLOP / param accounting (reports/design.md §3-4)
# ---------------------------------------------------------------------------
def param_count(cfg: ModelConfig) -> int:
    """Exact parameter count, incl. vocab padding and loop modulation."""
    vocab, dim = cfg.vocab_size, cfg.dim
    per_layer = (
        dim * cfg.n_heads * cfg.head_dim
        + 2 * dim * cfg.n_kv_heads * cfg.head_dim
        + cfg.n_heads * cfg.head_dim * dim
        + 3 * dim * cfg.ffn_dim
        + 2 * dim
    )
    total = cfg.n_layers * per_layer + vocab * dim + dim
    if cfg.is_looped:
        total += cfg.n_loops * dim + 2 * cfg.n_loops * cfg.n_layers
    return total
