"""Profile meson_full sample_actions on GPU: where does the time go?"""

import sys
import time

import torch

sys.path.insert(0, "scripts")
from bench_full import make_obs  # noqa: E402

from meson01.config import meson_full  # noqa: E402
from meson01.models.meson import MesonModel  # noqa: E402

device = torch.device("cuda")
cfg = meson_full()
with torch.device(device):
    model = MesonModel(cfg)
model = model.to(torch.bfloat16).eval()
obs = make_obs(cfg, 1, device, views=3, history=1, subgoals=0)


def t(fn, n=10):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return round((time.perf_counter() - t0) / n * 1000, 1)


with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    print("vision.forward all frames (ms):", t(lambda: model.vision(obs.images, obs.image_mask)))
    print("embed_prefix (ms):", t(lambda: model.embed_prefix(obs, include_fast=False)))
    print("sample_actions 5 steps (ms):", t(lambda: model.sample_actions(obs)))
    print("sample_actions 1 step (ms):", t(lambda: model.sample_actions(obs, num_steps=1)))
    x, seg, valid = model.embed_prefix(obs, include_fast=False)
    print("prefix tokens:", x.shape[1], "valid:", int(valid.sum()))
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        model.sample_actions(obs)
        torch.cuda.synchronize()
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))
    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=12))
