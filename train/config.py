"""Central configuration for the silly trainer.

Every number here is traceable to a report:

- ``reports/design.md`` §2 (locked shared config), §3-4 (variants, FLOPs)
- ``reports/loop-design.md`` (loop + hybrid attention decisions)
- ``reports/config-diff.md`` (what may differ between the variants)
- ``reports/jax-gpu-smoke.md`` (measured fp16 protocol / microbatch limits)

Nothing in this file is a tuning knob that may drift between the two
variants: ``silly-base`` is ``ModelConfig(n_loops=1)`` and ``silly-loop`` is
``ModelConfig(n_loops=4)``; every other field is identical by construction.
"""

from __future__ import annotations

from dataclasses import dataclass, replace


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelConfig:
    """Architecture config. Base and loop share every field but ``n_loops``.

    Param accounting (padded vocab 49,280, from reports/config-diff.md):
      base (n_loops == 1): 100,777,728
      loop (n_loops == 4): 100,780,880  (+3,152 = loop emb 4x768 + LayerScale 80)
    """

    vocab_size: int = 49_280          # 49,154 tokenizer ids padded to a multiple of 128
    dim: int = 768
    n_layers: int = 10               # unique layers; the loop re-applies this block
    n_heads: int = 12
    n_kv_heads: int = 4              # GQA
    head_dim: int = 64
    ffn_dim: int = 2_048            # SwiGLU intermediate
    window: int = 1_024            # sliding-window size in tokens (SWA layers)
    global_layers: tuple[int, ...] = (3, 7, 9)   # 0-based unique-layer indices
    rope_theta: float = 500_000.0
    norm_eps: float = 1e-5
    n_loops: int = 4                # 1 => silly-base, 4 => silly-loop
    layer_scale_init: float = 0.1
    loop_emb_init: str = "zeros"     # "zeros" | "normal"
    seq_len: int = 4_096
    # Memory/compute tradeoffs for loop variant (L=4)
    remat_policy: str = "dots_saveable"   # "dots_saveable" | "nothing_saveable" | "off"
    activation_dtype: str = "fp32"         # "fp32" | "fp16" (storage for remat residuals)

    def __post_init__(self) -> None:
        if self.vocab_size < 1:
            raise ValueError("vocab_size must be >= 1")
        if self.n_layers < 1:
            raise ValueError("n_layers must be >= 1")
        if self.ffn_dim < 1:
            raise ValueError("ffn_dim must be >= 1")
        if self.seq_len < 1:
            raise ValueError("seq_len must be >= 1")
        if len(set(self.global_layers)) != len(self.global_layers):
            raise ValueError(f"global_layers {self.global_layers} must be unique")
        if self.dim != self.n_heads * self.head_dim:
            raise ValueError(
                f"dim {self.dim} != n_heads*head_dim {self.n_heads * self.head_dim}"
            )
        if self.n_kv_heads <= 0 or self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be a multiple of n_kv_heads")
        if self.n_loops < 1:
            raise ValueError("n_loops must be >= 1")
        if any(i >= self.n_layers or i < 0 for i in self.global_layers):
            raise ValueError(f"global_layers {self.global_layers} out of range")
        if self.window < 1:
            raise ValueError("window must be >= 1")
        if self.remat_policy not in ("dots_saveable", "nothing_saveable", "simple", "off"):
            raise ValueError(f"remat_policy {self.remat_policy!r} must be dots_saveable|nothing_saveable|simple|off")
        if self.activation_dtype not in ("fp32", "fp16"):
            raise ValueError(f"activation_dtype {self.activation_dtype!r} must be fp32|fp16")

    @property
    def is_looped(self) -> bool:
        return self.n_loops > 1


# ---------------------------------------------------------------------------
# Optimizer / precision
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class OptimConfig:
    """Muon + AdamW split, one shared Moonlight LR (reports/design.md §2)."""

    lr: float = 4e-4
    warmup_steps: int = 150          # ~157M tokens at the design's batch
    min_lr_ratio: float = 0.1        # cosine -> 10% of peak
    total_steps: int = 4_769        # 4,578 @4096 + 191 @8192 = 5.0B tokens
    grad_clip: float = 1.0

    # Muon (vendored Keller Jordan reference, fp32 Newton-Schulz)
    muon_momentum: float = 0.95
    muon_ns_steps: int = 5
    muon_ns_coeffs: tuple[float, float, float] = (3.4445, -4.775, 2.0315)
    muon_consistent_rms: float = 0.2   # update *= 0.2 * sqrt(max(fan_in, fan_out))
    muon_weight_decay: float = 0.1

    # AdamW (emb/head/norms/loop modulation); weight decay 0
    adam_b1: float = 0.9
    adam_b2: float = 0.95
    adam_eps: float = 1e-8
    adam_weight_decay: float = 0.0

    # Static loss scale (fp16 protocol; reports/jax-gpu-smoke.md)
    # min=0.00625 / interval=200 after NaN onsets at steps 394 (scale 4),
    # ~1492 (scale 0.5), ~2523 and ~3869 (scale 0.1), ~4001 (scale 0.025) on V100
    # (reports/v100-throughput.md): spiky batches overflow fp16 backward
    # accumulation (dq/dk partial sums, layer-5 attention) at scale 4;
    # finite at scale 1 (measured, row 210463). The floor must stay below
    # the worst-row threshold as the model grows; episodes recur roughly
    # every ~1000 steps as weights grow.
    loss_scale_init: float = 2_048.0
    loss_scale_min: float = 0.00625
    loss_scale_max: float = 16_384.0
    loss_scale_growth_interval: int = 200   # clean steps between growth events
    loss_scale_growth_factor: float = 1.2
    loss_scale_backoff_factor: float = 0.5

    def __post_init__(self) -> None:
        if self.total_steps < 1:
            raise ValueError("total_steps must be >= 1")
        if self.lr <= 0:
            raise ValueError("lr must be > 0")
        if not 0 <= self.min_lr_ratio <= 1:
            raise ValueError("min_lr_ratio must be in [0, 1]")
        if self.muon_ns_steps < 1:
            raise ValueError("muon_ns_steps must be >= 1")
        if self.loss_scale_min <= 0:
            raise ValueError("loss_scale_min must be > 0")
        if self.loss_scale_min > self.loss_scale_max:
            raise ValueError("loss_scale_min must be <= loss_scale_max")
        if self.loss_scale_growth_interval < 1:
            raise ValueError("loss_scale_growth_interval must be >= 1")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DataConfig:
    """Packed-stream batching (reports/data-5b-plan.md §"Loader changes").

    Global batch is 256 rows x seq_len tokens per optimizer step. The rows are
    arranged as ``[accum, n_devices, micro_batch]`` so the global batch is
    identical no matter how many processes consume it.
    """

    seq_len: int = 4_096
    global_batch_rows: int = 256
    micro_batch: int = 4            # per device; default variant (loop) OOMs at 8
    n_devices: int = 2             # 2 x T4

    def __post_init__(self) -> None:
        per_micro = self.micro_batch * self.n_devices
        if self.global_batch_rows % per_micro != 0:
            raise ValueError(
                f"global_batch_rows {self.global_batch_rows} not divisible by "
                f"micro_batch*n_devices {per_micro}"
            )

    @property
    def rows_per_micro_step(self) -> int:
        return self.micro_batch * self.n_devices

    @property
    def accum_steps(self) -> int:
        return self.global_batch_rows // self.rows_per_micro_step

    @property
    def tokens_per_step(self) -> int:
        return self.global_batch_rows * self.seq_len


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TrainConfig:
    model: ModelConfig = ModelConfig()
    optim: OptimConfig = OptimConfig()
    data: DataConfig = DataConfig()

    variant: str = "silly-loop"
    seed: int = 42
    run_dir: str = "runs/silly-loop"
    log_every: int = 10
    eval_every: int = 250
    checkpoint_every: int = 250
    keep_last_checkpoints: int = 2
    # Attention path. "kernel" uses XLA Flash Attention via
    # jax.nn.dot_product_attention (fastest on Ampere+). "chunked" is a
    # custom tiled kernel for pre-Ampere GPUs; "explicit" is a reference.
    attn_impl: str = "chunked"
    attn_block_q: int = 512          # query rows per tile
    attn_block_k: int = 512          # key rows per tile
    # QK^T output dtype on the chunked path ("fp32" locked protocol default;
    # "fp16" is the measured V100 trainer setting, reports/v100-throughput.md).
    attn_logit_dtype: str = "fp32"
    # True/"all", False/"none", or "global_only" (see model.forward).
    remat: bool | str = True

    def __post_init__(self) -> None:
        expected_loops = {"silly-base": 1, "silly-loop": 4}.get(self.variant)
        if expected_loops is None or self.model.n_loops != expected_loops:
            raise ValueError(
                f"variant {self.variant!r} inconsistent with model.n_loops "
                f"{self.model.n_loops} (silly-base->1, silly-loop->4)"
            )
        if self.model.seq_len != self.data.seq_len:
            raise ValueError(
                f"model.seq_len {self.model.seq_len} != data.seq_len {self.data.seq_len}"
            )
        if self.log_every < 1:
            raise ValueError("log_every must be >= 1")
        if self.attn_impl not in ("chunked", "kernel", "explicit"):
            raise ValueError(
                f"attn_impl {self.attn_impl!r} must be chunked|kernel|explicit"
            )
        if self.attn_block_q < 1 or self.attn_block_k < 1:
            raise ValueError("attn_block_q/attn_block_k must be >= 1")
        if self.attn_logit_dtype not in ("fp32", "fp16"):
            raise ValueError(f"attn_logit_dtype {self.attn_logit_dtype!r} must be fp32|fp16")
        if isinstance(self.remat, str):
            if self.remat not in ("all", "global_only", "none"):
                raise ValueError(f"remat {self.remat!r} must be all|global_only|none")

    def with_overrides(self, **kwargs) -> "TrainConfig":
        """Replace nested configs with ``model__dim=...`` style keys."""
        nested = {"model": self.model, "optim": self.optim, "data": self.data}
        flat: dict[str, object] = {
            "variant": self.variant, "seed": self.seed, "run_dir": self.run_dir,
            "log_every": self.log_every, "eval_every": self.eval_every,
            "checkpoint_every": self.checkpoint_every,
            "keep_last_checkpoints": self.keep_last_checkpoints,
            "attn_impl": self.attn_impl,
            "attn_block_q": self.attn_block_q, "attn_block_k": self.attn_block_k,
            "attn_logit_dtype": self.attn_logit_dtype,
            "remat": self.remat,
        }
        for key, value in kwargs.items():
            if key in flat:
                flat[key] = value
            elif "__" in key:
                group, field = key.split("__", 1)
                if group not in nested:
                    raise KeyError(key)
                nested[group] = replace(nested[group], **{field: value})
            else:
                raise KeyError(key)
        return replace(self, **flat, **nested)


# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------
def model_config(variant: str = "silly-loop", seq_len: int = 4_096) -> ModelConfig:
    """Return the locked architecture for a variant name."""
    if variant == "silly-base":
        return ModelConfig(n_loops=1, seq_len=seq_len)
    if variant == "silly-loop":
        # Loop variant: use simple checkpointing (no policy) to fit on V100 16GB
        return ModelConfig(
            n_loops=4, seq_len=seq_len,
            remat_policy="simple",
        )
    raise ValueError(f"unknown variant {variant!r}")


def train_config(
    variant: str = "silly-loop",
    seq_len: int = 4_096,
    total_steps: int | None = None,
) -> TrainConfig:
    """Full locked config for a variant at a phase length.

    ``micro_batch`` is OOM-driven, not a knob (reports/v100-throughput.md).
    The anneal (8192) is unmeasured (design.md §2); mb=2 until measured.
    """
    model = model_config(variant, seq_len)
    # Microbatch 4/GPU for both variants on the chunked path (measured on
    # 2xV100, reports/v100-throughput.md): mb=8 OOMs without full remat and
    # is not faster per token with it. 8192 stays unmeasured; mb=2 is the
    # conservative anneal setting until it is measured.
    if seq_len >= 8_192:
        micro_batch = 2
    else:
        micro_batch = 4
    # global batch is 1,048,576 tokens in both phases: 256x4096, 128x8192
    global_batch_rows = 256 if seq_len <= 4_096 else 128
    data = DataConfig(
        seq_len=seq_len, global_batch_rows=global_batch_rows, micro_batch=micro_batch
    )
    optim = OptimConfig()
    if total_steps is not None:
        optim = replace(optim, total_steps=total_steps)
    return TrainConfig(model=model, optim=optim, data=data, variant=variant)
