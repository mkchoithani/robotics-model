# meson0.1 — session handoff

Everything a new session needs to continue this project. Read this first, then `STATUS.md`,
`docs/DESIGN_NOTES.md` (what the source paper specifies) and `docs/SPEC.md` (module interfaces).
Last updated: 2026-12-15.

## 1. What this project is

meson0.1 is an educational, non-commercial reimplementation, in PyTorch, of the ideas in the π0.7 paper
("π0.7: a Steerable Generalist Robotic Foundation Model with Emergent Capabilities", Physical Intelligence, 2026).
Conventions follow openpi (github.com/Physical-Intelligence/openpi); no openpi code is copied.

What makes it different, as far as we found in December 2026: no open model combines all of π0.7's features.
meson0.1 has them all in one codebase:
- a context prompt with task, subtask, episode metadata (speed, quality, mistake) and control mode, each part randomly
  dropped in training, plus classifier-free guidance on the metadata at run time;
- MEM-style video memory: 6 history frames compressed to one frame's worth of vision tokens;
- subgoal-image conditioning, with a small flow-matching world model and a BAGEL adapter stub;
- knowledge insulation: FAST discrete action tokens train the backbone, gradients from the action expert are blocked;
- training-time real-time chunking (delay-aware action chunks) and the Algorithm-1 runtime (async subtask and
  subgoal threads, 4 s subgoal refresh, execute 15–25 steps per chunk), with an openpi-compatible websocket server.

## 2. Code map

```
src/meson01/config.py      meson_full() 5.19B (Gemma3-4B-sized backbone 3.88B, expert 859M, vision 448M),
                           meson_tiny() for tests, meson_small_libero() 199M for LIBERO
src/meson01/models/        transformer.py (backbone + action expert, gradient checkpointing), attention.py
                           (block-causal masks), vision.py (MEM encoder), meson.py (model, losses, sampling, CFG, RTC)
src/meson01/prompt.py      prompt format, metadata, all dropout / sampling rules from the paper
src/meson01/tokenizer.py   byte / Gemma3 text tokenizer, FAST action tokenizer (DCT fallback)
src/meson01/data/          libero.py (LeRobot v2.0 LIBERO reader), dataset.py, collate.py, normalize.py, synthetic.py
src/meson01/training/      train loop, optimizer, EMA, checkpoints
src/meson01/runtime/       runtime loop, high-level policy, Policy.infer, websocket server
src/meson01/world_model/   tiny flow-matching subgoal generator, BAGEL adapter stub
scripts/train_libero.py    LIBERO training;  scripts/serve_libero.py  openpi-protocol server for the LIBERO client
scripts/pod/run_libero.sh  unattended GPU-machine pipeline: setup → download → train → simulator eval → results → stop
scripts/bench_full.py, bench_compile.py, profile_infer.py   full-scale GPU benchmarks
tests/                     109 tests, ~8 s on CPU:  python -m pytest tests -q
```

## 3. Results so far

- Full-size model (random weights) on one H100: 5.19B params; one action chunk 316 ms → 214 ms (skip empty image
  slots, drop padding tokens) → 75.6 ms with torch.compile + CUDA graphs on the expert (paper: 38 ms). Training step
  batch 8 with gradient checkpointing: 5.0 s, 66 GB.
- First LIBERO run (meson_small_libero, 199M, from scratch, byte tokenizer, so no Gemma terms):
  - data: Hugging Face `physical-intelligence/libero` (CC-BY-4.0): 1,693 demos, 40 tasks, 10 Hz, 2 cameras.
  - training: 12,000 steps, batch 128, one H100, ~4.3 h. Total loss 9.20 → 0.75, flow (action) loss 1.71 → 0.055.
  - simulator evaluation (openpi LIBERO client, 10 trials per task, 4 suites in parallel) — interim at 205 of 400
    attempts: libero_object 89%, libero_spatial 82%, libero_goal 78%, libero_10 46% (79% overall).
    The run finished, but the final numbers have not been read yet (see section 5).

## 4. Lessons learned (avoid repeating these)

- Batch 128 without gradient checkpointing runs out of memory on 80 GB; with it the small model uses ~18 GB.
- `nproc` inside the container reported the host's 224 cores; data workers are capped at 24.
- DataLoader workers use /dev/shm heavily (float32 images); two runs at once overflowed 100 GB → "Bus error".
  `prefetch_factor` is now 2.
- MuJoCo GPU rendering (EGL) hung on env.reset on H100 hosts; evaluation uses software rendering (OSMesa) with the
  four suites in parallel.
- The machine's self-stop must use the provider's GraphQL `podStop` mutation with the machine's own scoped key;
  the REST call silently failed.
- Never `pkill -f <pattern>` inside a remote shell whose own command line contains the pattern — it kills itself.
- A stopped GPU machine can only restart on its original host; if that host's GPU is rented, it cannot start.

## 5. What is pending

The trained model (`/workspace/run/last.pt`, 3.2 GB incl. optimizer + EMA; also `step_7500.pt`, `step_10000.pt`),
`norm_stats.json`, `task_speeds.json`, `log.jsonl`, `results.md`, `results.json`, `eval/<suite>/eval.log` and robot
videos are on the volume of the user's stopped cloud GPU machine (the user knows which one). As of 2026-12-15 it could
not restart because its host's GPU was in use by someone else; the volume still incurs a small storage charge.

1. Start that machine (or start it without a GPU from the provider's console, if offered) and turn off its auto-run
   first (`rm /workspace/AUTOSTART`, and kill the pipeline with SIGKILL by PID so its exit trap does not stop the
   machine).
2. Read the final scores (`/workspace/run/results.md`; per-suite `eval/*/eval.log`).
3. Copy the model (also a slim EMA-weights-only version), results and logs to the user's Mac; verify checksums.
4. Add a LIBERO section with the final scores to README.md, update STATUS.md and the one-page slide deck, push.
5. Only after the copy is verified: terminate (delete) the machine so the storage charge stops.

The user pre-approved steps 1–5 for finishing this run. Anything else (new machines, new training, other spending)
needs their explicit OK.

## 6. Possible next steps (discussed, not started)

- Option B: full 5B with pretrained Gemma3 weights + LoRA on one H100 (needs the user's Hugging Face token for the
  gated Gemma3; Gemma-derived weights must carry Gemma's terms, notice and use restrictions).
- Option C: put meson0.1's features on top of an already-pretrained VLA, e.g. π0.5 (strongest; Gemma terms) or
  SmolVLA (Apache-2.0), via a weight converter.
- Truly open base instead of Gemma: SigLIP / SigLIP 2 vision + Qwen3 or SmolLM language (Apache-2.0; verify each card).
- Metadata steering only shows its value with mixed-quality data: reuse evaluation rollouts (including failures),
  labelled with quality, as training data. Larger public data later: Open X-Embodiment, DROID.

## 7. The user's rules for this repo

- License stays **non-commercial, educational use only** (the user's explicit choice; do not change it).
- Author: mkchoithani. Commits use the GitHub noreply address
  `17144080+mkchoithani@users.noreply.github.com`, with no Claude / AI co-author lines.
- No cloud-provider account details in the repo: no machine ids, account info, SSH addresses or costs. Name hardware
  generically ("one H100").
- Keep the source paper and openpi credited in README (Credits section).
- The user tracks cost closely: quote prices before creating anything billable, make long runs stop themselves, and
  report what is billing. Times for the user are in US Eastern (EST).
- The user's other project (daedalus) is separate: do not touch its files or resources.
