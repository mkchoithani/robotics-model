"""Full-scale (meson_full) GPU benchmark with random weights.

Measures parameter counts, action-sampling latency (paper: 38 ms minimal variant with 3 cameras and 5
denoising steps on one H100; up to 127 ms with history + subgoals) and one training forward/backward.

    python scripts/bench_full.py --device cuda
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from meson01.config import meson_full, meson_tiny
from meson01.models.meson import MesonModel
from meson01.types import Batch, Observation


def make_obs(cfg, B, device, *, views=3, history=1, subgoals=0, text_len=48, fast_len=0):
    V, T, S, G = cfg.num_views, cfg.history_len, cfg.image_size if hasattr(cfg, "image_size") else None, cfg.num_subgoal_views
    s = cfg.vision.image_size
    images = torch.rand(B, V, T, 3, s, s, device=device) * 2 - 1
    image_mask = torch.zeros(B, V, T, dtype=torch.bool, device=device)
    image_mask[:, :views, T - history:] = True
    state_mask = torch.zeros(B, T, dtype=torch.bool, device=device)
    state_mask[:, T - history:] = True
    L = cfg.max_text_len
    tokens = torch.randint(3, cfg.vocab_size - cfg.fast_vocab_size, (B, L), device=device)
    token_mask = torch.zeros(B, L, dtype=torch.bool, device=device)
    token_mask[:, :text_len] = True
    sub = torch.rand(B, G, 3, s, s, device=device) * 2 - 1
    sub_mask = torch.zeros(B, G, dtype=torch.bool, device=device)
    sub_mask[:, :subgoals] = True
    kw = {}
    if fast_len:
        F = cfg.max_fast_len
        kw["fast_tokens"] = torch.randint(cfg.vocab_size - cfg.fast_vocab_size, cfg.vocab_size, (B, F), device=device)
        fm = torch.zeros(B, F, dtype=torch.bool, device=device)
        fm[:, :fast_len] = True
        kw["fast_mask"] = fm
    return Observation(images=images, image_mask=image_mask, state=torch.randn(B, T, cfg.state_dim, device=device),
                       state_mask=state_mask, tokens=tokens, token_mask=token_mask, subgoal_images=sub,
                       subgoal_mask=sub_mask, token_loss_mask=torch.zeros_like(token_mask), **kw)


def timed(fn, device, iters):
    for _ in range(3):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    ts.sort()
    return {"median_ms": round(ts[len(ts) // 2], 1), "min_ms": round(ts[0], 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--config", default="full", choices=["full", "tiny"])
    args = ap.parse_args()
    device = torch.device(args.device)
    cfg = meson_full() if args.config == "full" else meson_tiny()
    torch.manual_seed(0)
    with torch.device(device):
        model = MesonModel(cfg)
    model = model.to(torch.bfloat16).eval()
    out = {"params_total_B": round(sum(p.numel() for p in model.parameters()) / 1e9, 3)}
    for name in ("vision", "backbone", "expert"):
        out[f"params_{name}_M"] = round(sum(p.numel() for p in getattr(model, name).parameters()) / 1e6, 1)

    def autocast():
        return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")

    variants = {
        "minimal_3cam_noHistory": dict(views=3, history=1, subgoals=0),
        "history6_3cam": dict(views=3, history=6, subgoals=0),
        "worst_4cam_history6_3subgoals": dict(views=4, history=6, subgoals=3),
    }
    for vname, kw in variants.items():
        obs = make_obs(cfg, 1, device, **kw)
        with torch.no_grad(), autocast():
            out[f"latency_{vname}"] = timed(lambda: model.sample_actions(obs), device, args.iters)
    obs = make_obs(cfg, 1, device, views=3, history=1)
    with torch.no_grad(), autocast():
        out["latency_minimal_with_CFG"] = timed(lambda: model.sample_actions(obs, uncond_obs=obs, cfg_beta=1.7),
                                                device, args.iters)
    if device.type == "cuda":
        out["peak_inference_mem_GB"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
        torch.cuda.reset_peak_memory_stats()

    print(json.dumps(out, indent=2), flush=True)

    # Training forward/backward with gradient checkpointing (bf16 weights; history 6, 3 cams, 3 subgoals, FAST).
    model.train().set_gradient_checkpointing(True)
    for bs in (1, 4, 8):
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        obs = make_obs(cfg, bs, device, views=3, history=6, subgoals=3, fast_len=40)
        batch = Batch(obs=obs, actions=torch.randn(bs, cfg.action_horizon, cfg.action_dim, device=device))
        try:
            def step():
                model.zero_grad(set_to_none=True)
                with autocast():
                    losses = model.compute_loss(batch)
                losses["loss"].backward()
                return losses
            losses = step()
            res = timed(step, device, 3)
            res["peak_mem_GB"] = round(torch.cuda.max_memory_allocated() / 1e9, 1) if device.type == "cuda" else None
            res["losses"] = {k: round(v.item(), 3) for k, v in losses.items()}
        except torch.OutOfMemoryError:
            res = "OOM"
        model.zero_grad(set_to_none=True)
        print(json.dumps({f"train_fwd_bwd_bs{bs}": res}), flush=True)



if __name__ == "__main__":
    main()
