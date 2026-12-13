# Project status

Pick-up notes so anyone (or any new session) can continue from here.

## Done
- meson0.1 codebase: model, data pipeline, training, runtime, policy server. 109 tests pass on CPU.
- Full-size model (5.19B) checked on one H100: runs, trains with gradient checkpointing, 75.6 ms per action
  chunk with `torch.compile`.
- LIBERO pipeline: `meson_small_libero()` config (199M), LeRobot-format loader (`data/libero.py`),
  `scripts/train_libero.py`, `scripts/serve_libero.py` (speaks openpi's LIBERO client protocol),
  `scripts/pod/run_libero.sh` (unattended: setup → download → train → simulator eval → results → stop pod).

## In progress: first LIBERO run (Option A: small model from scratch)
- GPU pod runs `scripts/pod/run_libero.sh` by itself and stops itself when done, or after a hard time cap.
- Progress on the pod: `/workspace/run/STATE`; log: `/workspace/run/pipeline.log`;
  results: `/workspace/run/results.md` and `results.json`; checkpoints: `/workspace/run/*.pt`.
- After it stops: start the pod, copy `results.md`, `results.json`, `log.jsonl`, `eval/*/eval.log` and the
  final checkpoint back, then terminate the pod.

## Next
1. Record the LIBERO results here.
2. Option B: full 5B with pretrained Gemma3 + LoRA (needs a Hugging Face token for the gated Gemma3 weights).
3. Larger public data (Open X-Embodiment, DROID), automatic quality/subtask labels, subgoal world model.
