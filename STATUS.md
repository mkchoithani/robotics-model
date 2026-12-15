# Project status

Pick-up notes so anyone (or any new session) can continue from here.

## Done
- meson0.1 codebase: model, data pipeline, training, runtime, policy server. 109 tests pass on CPU.
- Full-size model (5.19B) checked on one H100: runs, trains with gradient checkpointing, 75.6 ms per action
  chunk with `torch.compile`.
- LIBERO pipeline: `meson_small_libero()` config (199M), LeRobot-format loader (`data/libero.py`),
  `scripts/train_libero.py`, `scripts/serve_libero.py` (speaks openpi's LIBERO client protocol),
  `scripts/pod/run_libero.sh` (unattended: setup → download → train → simulator eval → results → stop pod).

## First LIBERO run (199M model, from scratch) — done
- Training: 12,000 steps (batch 128) on one H100, ~4.3 h. Loss 9.20 → 0.75; action (flow) loss 1.71 → 0.055.
- Evaluation in the LIBERO simulator (software rendering; GPU EGL rendering hung on reset), 10 trials per task,
  400 attempts: libero_object 90%, libero_goal 77%, libero_spatial 76%, libero_10 40% (average 70.75%).
- The trained model and results were copied to the user's local backup (outside the repo); see handoff/CONTEXT.md.

## Next
1. Delete the training machine once the local model copy is verified.
2. Option B: full 5B with pretrained weights + LoRA; or an Apache-licensed backbone (Qwen3 / SmolLM + SigLIP).
3. Larger public data (Open X-Embodiment, DROID), automatic quality/subtask labels, subgoal world model.
