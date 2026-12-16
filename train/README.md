# train/ — silly trainer (JAX/XLA, 2× T4)

Status: **first implementation of the `silly-loop` training path** (L=4).
`reports/design.md`, `reports/loop-design.md`, `reports/config-diff.md` and
`AGENT.md` are the spec; `kaggle/jax-smoke-gpu/smoke.py` is the measured
reference this ports.

## Layout

| File | What it is |
|---|---|
| `config.py` | Locked hyper-parameters (`ModelConfig`, `OptimConfig`, `DataConfig`, `TrainConfig`) and the `silly-loop` / `silly-base` presets |
| `model.py` | Hybrid SWA (W=1024) + global (layers 3, 7, 9) attention, looped block (loop emb + per-loop LayerScale), fp16 protocol, segment masks, chunked fp32 CE, param accounting |
| `optim.py` | Muon (vendored, fp32 NS, Moonlight RMS-match) + AdamW split, cosine schedule, clip, loss-scale state |
| `data.py` | Packed token stream → fixed rows, segment ids, cross-doc loss mask, deterministic `[accum, n_devices, mb]` batching |
| `checkpoint.py` | Resumable `.npz` checkpoints (params + both optimizer states + step cursor), pruning |
| `train.py` | `pmap` loop: gradient accumulation under a static loss scale, one all-reduce per step, collective skip-on-inf, logging, eval, checkpoint/resume |
| `tests/` | Correctness gates from AGENT.md §6.1 / reports/design.md §6 |

## Run

```bash
# synthetic smoke (no data needed)
python -m train --synthetic --steps 20 --run-dir runs/smoke

# real packed stream (token stream + doc offsets from s3_pack.py)
python -m train --tokens tok.npy --offsets offsets.npy \
    --seq-len 4096 --run-dir runs/silly-loop

# resume
python -m train ... --resume latest
```

`--set model__dim=768` overrides nested config fields. The global batch is
always 256 rows; `micro_batch × n_devices` only changes the accumulation count
(loop @4096: mb 4 → 32 accumulation steps on 2 GPUs).

## Tests

```bash
pytest train/tests -q
```

The gates that must pass on the target JAX build before a long run:
`test_kernel_mask_matches_explicit_reference` (XLA segment mask + window equals
the explicit mask), the pmap/pmean reduction test, partition counts
(Muon 62,914,560 / AdamW 37,866,320), and resume reproducibility.

## Implemented

- Both attention paths: kernel (`mask=` segment ids + `is_causal` +
  `local_window_size`) and the explicit `[B,1,S,S]` reference.
- Exact data-parallel reduction: ranks all-reduce the CE numerator **and**
  denominator, so `sum(w·ce)/sum(w)` is correct when ranks hold different
  numbers of trainable tokens.
- Gradient accumulation (`lax.scan` over the microbatch stack), one
  `pmean` per optimizer step, collective skip-on-inf, static loss scale with
  +20%/100 clean steps and halving on overflow.
- Muon sees the gradient summed over the 4 loop applications (shared params,
  one orthogonalization); the tied head is updated once.
- Checkpoint/resume of params, Muon momentum, AdamW moments, loss scale and
  the data cursor (= step, since `BatchPlan` is a pure function of step+seed).

## Open (not in this cut)

- Behavioral eval harness (the AGENT.md §7.1 gate set): only val loss is wired.
- KV cache / decode path (the loop needs per-(loop, layer) KV; the
  cached-vs-full-forward gate is still open).
- 8192 anneal: unmeasured memory/throughput; pre-warm a second static shape.
- Orbax backend (the `.npz` format is a drop-in first cut).
- Kaggle kernel wrapper once the 5B data snapshot exists.
