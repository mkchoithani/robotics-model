# meson0.1

**A steerable vision-language-action (VLA) model for robot manipulation, built for learning and research.**

> **Non-commercial, educational use only.** meson0.1 is a teaching and research codebase. It is not a
> product, ships no trained weights, and must not be used commercially or to control real robots around
> people without your own safety engineering. See [LICENSE](LICENSE).

meson0.1 turns camera images, the robot's joint state and a text prompt into a chunk of future robot
actions. What makes it interesting to study is *how much* you can tell it in the prompt. Beyond the
task, the prompt can say **how** to do it: the current subtask, a picture of what the scene should
look like next, how fast and how carefully to work, and whether to use joint or end-effector control.
Because every part of the prompt is randomly dropped during training, any subset works at run time,
and you can steer the robot (for example, "fast, high quality, no mistakes") without retraining.

## How it works

```
 cameras (up to 4 views × 6 history frames) ─► vision encoder (history compressed to 1 frame of tokens) ─┐
 joint state (one token per history step) ─────────────────────────────────────────────────────────────┤
 prompt: "Task: … Subtask: … Speed: … Quality: 5. Mistake: false. Control Mode: joint." ───────────────┼─► 3.9B language backbone
 subgoal images (optional, from a small world model) ─────────────────────────────────────────────────┘          │ (shared attention)
                                                                                                                  ▼
                                               noise ─► 860M action expert ×5 denoising steps ─► 50-step action chunk
```

| Piece | What it does | Code |
|---|---|---|
| Vision encoder (448M) | Image transformer that folds 6 seconds of history into the tokens of a single frame | `models/vision.py` |
| Backbone (3.9B) | Gemma3-style decoder that reads images, state and prompt | `models/transformer.py` |
| Action expert (860M) | Small transformer that turns noise into actions by flow matching, reading the backbone at every layer | `models/transformer.py`, `models/meson.py` |
| Attention layout | Which tokens may see which (images and state together, text left-to-right, subgoals, actions) | `models/attention.py` |
| Gradient shielding | The backbone learns from discrete action tokens; the action expert's gradients are blocked from it | `models/meson.py` |
| Rich prompt + dropout | Task, subtask, speed, quality, mistake flag and control mode, each randomly dropped in training | `prompt.py`, `data/dataset.py` |
| Delay-aware chunks | Trains for 0–12 steps of inference delay so the next chunk joins smoothly onto the current one | `models/meson.py` |
| Guidance | Pushes actions further toward "fast, high quality" at run time | `models/meson.py` |
| Subgoal world model | Small image generator that draws the next desired scene from the current one and the subtask | `world_model/` |
| Runtime loop | Background threads for subtasks and subgoals, 4 s subgoal refresh, executes 15–25 steps per chunk | `runtime/runtime.py` |
| Policy server | Websocket server and client for remote inference | `runtime/server.py` |
| Training | AdamW, warmup + cosine schedule, EMA, checkpoints, resume, gradient checkpointing | `training/` |

Two configurations share the same code: `meson_tiny()` (a few million parameters, trains on a laptop in
seconds) and `meson_full()` (5.19B parameters, needs a datacenter GPU).

## Quick start

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m pytest tests -q
.venv/bin/python scripts/train.py --config tiny --steps 300 --batch-size 8 --device cpu --out-dir checkpoints/tiny
```

The test suite (109 tests) runs in about 8 seconds on a laptop CPU. The tiny training run uses a built-in
synthetic dataset of moving shapes, so you can watch every loss go down without downloading anything.

## Measured on one NVIDIA H100 (80 GB), random weights

| | Result |
|---|---|
| Parameters | 5.19B total: vision 448M, backbone 3.88B, action expert 859M |
| One action chunk, 3 cameras, plain PyTorch | 214 ms |
| One action chunk, 3 cameras, `torch.compile` + CUDA graphs on the action expert | 75.6 ms |
| Training step, batch 8, 3 cameras × 6 history frames + 3 subgoals, gradient checkpointing | 5.0 s, 66 GB peak (weights and gradients only, no optimizer state) |

Benchmarks: `scripts/bench_full.py`, `scripts/bench_compile.py`, `scripts/profile_infer.py`.

## LIBERO results (199M model, trained from scratch)

A first end-to-end check on the [LIBERO](https://libero-project.github.io) simulation benchmark: the
`meson_small_libero()` configuration (199M parameters, byte-level tokenizer, no pretrained weights) trained on the
public LeRobot copy of the LIBERO demonstrations, then tested in the LIBERO simulator through openpi's evaluation client.

| Suite | What it tests | Success (100 attempts) |
|---|---|---|
| libero_object | picking the right object | **90%** |
| libero_goal | different goals in the same scene | **77%** |
| libero_spatial | following spatial instructions | **76%** |
| libero_10 | long, multi-step tasks | **40%** |
| **Average** | | **70.75%** |

Training: 12,000 steps at batch 128 on one H100 (about 4.3 hours); total loss 9.20 → 0.75, action (flow) loss
1.71 → 0.055. Evaluation: 10 attempts for each of the 40 tasks, episode metadata prompting (speed = 15th percentile
of the task's demo lengths), no history frames, no subgoal images.

For scale: large models pretrained on thousands of hours of robot data report about 92–99% per suite (openpi lists π0.5 at 98.8% spatial, 98.2% object, 98.0% goal, 92.4% libero_10). This
run is small, short and starts from zero; it shows the whole pipeline works, not a ceiling.

```bash
python scripts/train_libero.py --data <libero_dir> --out <run_dir> --steps 12000 --batch-size 128
python scripts/serve_libero.py --run <run_dir>    # then run openpi's examples/libero/main.py against port 8000
```
`scripts/pod/run_libero.sh` runs the whole pipeline unattended on a fresh GPU machine.

## Project layout

```
src/meson01/
  config.py           model sizes and every training/runtime setting
  types.py            batch data structures
  prompt.py           prompt format, metadata, dropout and sampling rules
  tokenizer.py        text tokenizer (byte-level or Gemma3) and discrete action tokenizer
  models/             vision encoder, transformer, attention masks, full model
  data/               normalization, synthetic dataset, sample builder, collation, LeRobot adapter
  training/           training loop, optimizer, EMA, checkpoints
  world_model/        subgoal image generator
  runtime/            runtime loop, high-level subtask policy, policy wrapper, websocket server
docs/DESIGN_NOTES.md  design decisions and their sources
docs/SPEC.md          module interfaces
```

## Limitations

- **No trained weights.** Loaders for Gemma3 and SigLIP pretrained weights exist but have not yet been
  run against the real checkpoints. Gemma weights carry their own license terms.
- **No real robot data.** Training uses a synthetic dataset. A LeRobot adapter is included but untested.
- **Subgoal generation is a small stand-in.** Large image generators can be plugged in through the
  `WorldModel` interface.
- **Unstated settings are guesses.** Learning rate, batch size, step counts and loss weights are reasonable
  defaults, not tuned values.

## Author

Created and maintained by [mkchoithani](https://github.com/mkchoithani).

## How to cite

If meson0.1 helps your learning or research, please cite it:

```bibtex
@software{meson01,
  author = {mkchoithani},
  title  = {meson0.1: a steerable vision-language-action model for education and research},
  year   = {2026},
  url    = {https://github.com/mkchoithani/robotics-model}
}
```

## Credits

meson0.1 is an independent, from-scratch educational implementation. Its design follows ideas published in:

- *π0.7: a Steerable Generalist Robotic Foundation Model with Emergent Capabilities*, Physical Intelligence,
  2026 (https://pi.website/pi07): context conditioning with metadata, subgoal images and prompt dropout.
- [openpi](https://github.com/Physical-Intelligence/openpi) (Apache-2.0): conventions for flow-matching
  action experts, normalization and the policy-server protocol. No openpi code is included.

meson0.1 is not affiliated with or endorsed by Physical Intelligence.
