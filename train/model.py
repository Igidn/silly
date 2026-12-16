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
packed document. The kernel path passes a boolean segment mask to XLA together
with `local_window_size` for SWA layers; the explicit path materialises the full
causal+window+segment mask as the correctness reference. A [B,H,S,S] mask is
never materialised -- the mask is [B,1,S,S] and broadcasts over heads.
"""

from __future__ import annotations

import functools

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


def make_masks(seg, cfg: ModelConfig, window_kernel: bool = True, valid=None):
    """Build only the masks the chosen attention path needs."""
    if window_kernel:
        return {"seg": segment_mask(seg, valid)}
    return {
        "local": causal_segment_mask(seg, cfg.window, valid),
        "global": causal_segment_mask(seg, None, valid),
    }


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
    if cfg.n_heads != cfg.n_kv_heads:
        k = jnp.repeat(k, cfg.n_heads // cfg.n_kv_heads, axis=2)
        v = jnp.repeat(v, cfg.n_heads // cfg.n_kv_heads, axis=2)

    is_global = layer in cfg.global_layers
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
):
    """(sum(w*ce), sum(w)) for one microbatch. ``weight`` excludes cross-doc targets."""
    masks = make_masks(seg, cfg, window_kernel=window_kernel, valid=valid)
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
    eps: float = 1e-8,
):
    """Weighted next-token CE. ``weight`` already excludes cross-doc targets."""
    num, den = loss_parts(
        params, ids, labels, weight, seg, cfg, cos, sin,
        remat=remat, window_kernel=window_kernel, valid=valid,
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
