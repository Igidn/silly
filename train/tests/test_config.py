"""Unit tests for train/config.py."""

from dataclasses import fields

import pytest

from train.config import DataConfig, ModelConfig, OptimConfig, TrainConfig, train_config


def test_variants_differ_only_in_looping():
    base = train_config("silly-base").model
    loop = train_config("silly-loop").model
    assert loop.n_loops == 4 and base.n_loops == 1
    diff = {f.name for f in fields(ModelConfig) if getattr(base, f.name) != getattr(loop, f.name)}
    # remat_policy is a memory knob (ignored except "off"), not architecture.
    assert diff <= {"n_loops", "remat_policy"}
    # everything else in the run config is shared too
    assert train_config("silly-base").optim == train_config("silly-loop").optim


@pytest.mark.parametrize("seq_len,rows,micro", [(4096, 256, 4), (8192, 128, 2)])
def test_global_batch_is_one_million_tokens(seq_len, rows, micro):
    cfg = train_config("silly-loop", seq_len=seq_len)
    assert cfg.data.global_batch_rows == rows
    assert cfg.data.micro_batch == micro
    assert cfg.data.tokens_per_step == 1_048_576
    assert cfg.data.accum_steps == rows // (micro * cfg.data.n_devices)


def test_base_microbatch_is_four():
    # Chunked path on V100: mb=8 OOMs without full remat, no faster with it
    # (reports/v100-throughput.md).
    cfg = train_config("silly-base")
    assert cfg.data.micro_batch == 4
    assert cfg.data.accum_steps == 32


def test_data_config_rejects_indivisible_batch():
    with pytest.raises(ValueError):
        DataConfig(global_batch_rows=10, micro_batch=4, n_devices=2)


def test_overrides_are_nested_and_typed():
    cfg = train_config("silly-loop")
    out = cfg.with_overrides(seed=7, model__window=512, optim__lr=1e-3)
    assert out.seed == 7
    assert out.model.window == 512
    assert out.optim.lr == 1e-3
    assert out.model.n_loops == cfg.model.n_loops
    with pytest.raises(KeyError):
        cfg.with_overrides(nope=1)


def test_model_config_validates_shapes():
    with pytest.raises(ValueError):
        ModelConfig(dim=768, n_heads=12, head_dim=32)
    with pytest.raises(ValueError):
        ModelConfig(global_layers=(10,))
    with pytest.raises(ValueError):
        ModelConfig(global_layers=(3, 3))
    with pytest.raises(ValueError):
        ModelConfig(vocab_size=0)
    with pytest.raises(ValueError):
        ModelConfig(seq_len=0)


def test_train_config_variant_must_match_n_loops():
    with pytest.raises(ValueError):
        TrainConfig(variant="silly-base", model=ModelConfig(n_loops=4))
    with pytest.raises(ValueError):
        TrainConfig(variant="silly-loop", model=ModelConfig(n_loops=1))
    with pytest.raises(ValueError):
        TrainConfig(variant="unknown", model=ModelConfig(n_loops=4))


def test_train_config_seq_len_must_match_data():
    with pytest.raises(ValueError):
        TrainConfig(
            model=ModelConfig(seq_len=16),
            data=DataConfig(seq_len=4_096),
            variant="silly-loop",
        )
    with pytest.raises(ValueError):
        TrainConfig(log_every=0)


@pytest.mark.parametrize("kwargs", [
    {"total_steps": 0},
    {"lr": 0.0},
    {"lr": -1e-3},
    {"min_lr_ratio": -0.1},
    {"min_lr_ratio": 1.1},
    {"loss_scale_min": 0.0},
    {"loss_scale_min": 100.0, "loss_scale_max": 10.0},
    {"loss_scale_growth_interval": 0},
    {"muon_ns_steps": 0},
])
def test_optim_config_validates(kwargs):
    with pytest.raises(ValueError):
        OptimConfig(**kwargs)


def test_default_micro_batch_is_four():
    assert DataConfig().micro_batch == 4


def test_attention_impl_is_validated():
    cfg = TrainConfig(variant="silly-loop")
    assert cfg.attn_impl == "chunked"           # tiled kernel (Volta/Turing)
    assert cfg.attn_block_q >= 1 and cfg.attn_block_k >= 1
    with pytest.raises(ValueError):
        TrainConfig(variant="silly-loop", attn_impl="nope")
    with pytest.raises(ValueError):
        TrainConfig(variant="silly-loop", attn_block_q=0)
    assert cfg.with_overrides(attn_impl="explicit").attn_impl == "explicit"
    assert cfg.attn_logit_dtype == "fp32"       # locked-protocol default
    with pytest.raises(ValueError):
        TrainConfig(variant="silly-loop", attn_logit_dtype="bf16")
    with pytest.raises(ValueError):
        TrainConfig(variant="silly-loop", remat="sometimes")
    assert cfg.with_overrides(attn_logit_dtype="fp16").attn_logit_dtype == "fp16"

