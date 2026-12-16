"""silly trainer package (JAX/XLA, 2x T4).

Modules:
  config      locked hyper-parameters for silly-base / silly-loop
  model       hybrid SWA+GA transformer, looped variant, fp16 protocol
  optim       Muon + AdamW partition, cosine schedule, loss-scale state
  data        packed token stream -> rows, segment ids, deterministic batches
  checkpoint  resumable npz checkpoints (params + optimizer + cursor + RNG)
  train       pmap training loop with gradient accumulation and resume
"""
