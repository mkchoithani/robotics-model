#!/usr/bin/env python
"""Train meson0.1 on the synthetic dataset (or resume).

    .venv/bin/python scripts/train.py --config tiny --steps 50 --device cpu
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meson01.config import meson_full, meson_tiny  # noqa: E402
from meson01.training.train import TrainConfig, make_synthetic_loader, train  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", choices=["tiny", "full"], default="tiny")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=None, help="peak LR (default: 1e-3 tiny, 2.5e-5 full)")
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--ema", type=float, default=None, help="EMA decay, e.g. 0.99 (off by default)")
    ap.add_argument("--device", default="auto", help="cpu | cuda | mps | auto")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--save-every", type=int, default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=0)
    args = ap.parse_args(argv)

    cfg = meson_tiny() if args.config == "tiny" else meson_full()
    tiny = args.config == "tiny"
    tcfg = TrainConfig(
        steps=args.steps, batch_size=args.batch_size,
        lr=args.lr if args.lr is not None else (1e-3 if tiny else 2.5e-5),
        warmup_steps=args.warmup if args.warmup is not None else (min(10, args.steps // 5) if tiny else 1000),
        ema_decay=args.ema, log_every=args.log_every, save_every=args.save_every, out_dir=args.out_dir,
        resume=args.resume, seed=args.seed, device=args.device,
    )
    loader = make_synthetic_loader(cfg, tcfg.batch_size, seed=args.seed, num_workers=args.num_workers)
    _, hist = train(cfg, loader, tcfg)
    if hist:
        k = max(1, len(hist) // 5)
        first = sum(h["loss"] for h in hist[:k]) / k
        last = sum(h["loss"] for h in hist[-k:]) / k
        print(f"loss: first {first:.4f} -> last {last:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
