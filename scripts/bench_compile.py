"""Latency of meson_full sample_actions with torch.compile on backbone + expert (GPU)."""

import sys
import time

import torch

sys.path.insert(0, "scripts")
from bench_full import make_obs  # noqa: E402

from meson01.config import meson_full  # noqa: E402
from meson01.models.meson import MesonModel  # noqa: E402

mode = sys.argv[1] if len(sys.argv) > 1 else "reduce-overhead"
device = torch.device("cuda")
cfg = meson_full()
with torch.device(device):
    model = MesonModel(cfg)
model = model.to(torch.bfloat16).eval()
# Backbone / vision run once per chunk: fused kernels without CUDA graphs (their outputs, e.g. the KV cache,
# outlive the call). The expert runs num_denoise_steps times per chunk: CUDA graphs remove launch overhead.
model.backbone.forward = torch.compile(model.backbone.forward, mode="max-autotune-no-cudagraphs", dynamic=False)
model.vision.encode_frames = torch.compile(model.vision.encode_frames, mode="max-autotune-no-cudagraphs",
                                           dynamic=False)
_expert = torch.compile(model.expert.forward, mode=mode, dynamic=False)


def _expert_step(*a, **k):
    torch.compiler.cudagraph_mark_step_begin()
    return _expert(*a, **k).clone()


model.expert.forward = _expert_step

for name, kw in {"minimal_3cam": dict(views=3, history=1, subgoals=0),
                 "worst_4cam_hist6_3sub": dict(views=4, history=6, subgoals=3)}.items():
    obs = make_obs(cfg, 1, device, **kw)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        t0 = time.perf_counter()
        for _ in range(4):
            model.sample_actions(obs)
        torch.cuda.synchronize()
        warm = time.perf_counter() - t0
        ts = []
        for _ in range(20):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            model.sample_actions(obs)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000)
    ts.sort()
    print(f"{mode} {name}: median {ts[10]:.1f} ms, min {ts[0]:.1f} ms (warmup {warm:.0f}s)", flush=True)
