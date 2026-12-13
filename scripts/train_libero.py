"""Train meson0.1 (small LIBERO config, from scratch) on LIBERO.

    python scripts/train_libero.py --data /workspace/libero --out /workspace/run --steps 30000 --batch-size 128

Writes to --out: checkpoints (step_N.pt, last.pt), log.jsonl, norm_stats.json, task_speeds.json.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import torch

from meson01 import prompt as P
from meson01.config import meson_small_libero
from meson01.data import normalize as N
from meson01.data.collate import collate
from meson01.data.dataset import MesonDataset, MesonSampleBuilder, make_tokenizers
from meson01.data.libero import LIBERO_VIEWS, LiberoDataset
from meson01.training.train import TrainConfig, train


def build_loader(cfg, data_root, batch_size, seed, num_workers, out_dir=None, max_episodes=None):
    ds = LiberoDataset(data_root, image_size=cfg.vision.image_size,
                       episode_indices=None if max_episodes is None else range(max_episodes))
    states, actions = ds.state_action_arrays()
    stats = N.compute_norm_stats({"state": states, "actions": actions})
    speeds = {t: P.test_time_metadata(ds.episode_lengths(t), bin_size=cfg.speed_bin).speed for t in ds.tasks()}
    if out_dir is not None:
        out = pathlib.Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        N.save(out / "norm_stats.json", stats)
        (out / "task_speeds.json").write_text(json.dumps(speeds, indent=1))
    views = tuple(LIBERO_VIEWS)
    builder = MesonSampleBuilder(cfg, make_tokenizers(cfg), stats, train=True, view_names=views,
                                 subgoal_view_names=views)
    dataset = MesonDataset(ds, builder, num_samples=10_000_000, seed=seed, p_high_level=0.0)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True, collate_fn=collate, num_workers=num_workers,
        drop_last=True, persistent_workers=num_workers > 0, prefetch_factor=2 if num_workers > 0 else None,
        generator=torch.Generator().manual_seed(seed))
    return loader, ds, speeds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=30_000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-episodes", type=int, default=None, help="debug: only the first N episodes")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--no-grad-ckpt", action="store_true", help="disable gradient checkpointing (needs much more memory)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = meson_small_libero()
    loader, ds, speeds = build_loader(cfg, args.data, args.batch_size, args.seed, args.workers, args.out,
                                      args.max_episodes)
    print(json.dumps({"episodes": len(ds), "tasks": len(speeds), "fps": ds.fps}), flush=True)
    resume = args.resume
    if resume is None:  # restart-safe: continue from the newest checkpoint automatically
        ckpts = sorted(pathlib.Path(args.out).glob("step_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
        if ckpts:
            resume = str(ckpts[-1])
    tcfg = TrainConfig(steps=args.steps, batch_size=args.batch_size, lr=args.lr, warmup_steps=args.warmup,
                       log_every=args.log_every, save_every=args.save_every, out_dir=args.out, resume=resume,
                       seed=args.seed, device=args.device, ema_decay=0.999,
                       gradient_checkpointing=not args.no_grad_ckpt)
    _, history = train(cfg, loader, tcfg)
    if history:
        first, last = history[0], history[-1]
        print(json.dumps({"done": True, "first_loss": first["loss"], "last_loss": last["loss"],
                          "last_flow_loss": last.get("flow_loss")}), flush=True)


if __name__ == "__main__":
    np.set_printoptions(precision=3)
    main()
