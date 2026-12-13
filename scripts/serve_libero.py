"""Serve a LIBERO-trained meson0.1 checkpoint over the openpi websocket protocol.

Compatible with openpi's LIBERO evaluation client (``examples/libero/main.py``), which sends
``observation/image``, ``observation/wrist_image`` (224x224 uint8), ``observation/state`` (8) and ``prompt``,
and executes the first ``replan_steps`` of the returned ``actions``.

    python scripts/serve_libero.py --run /workspace/run [--ckpt last.pt] [--port 8000] [--cfg-beta 1.5]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib

import torch

from meson01.config import meson_small_libero
from meson01.data import normalize as N
from meson01.data.libero import LIBERO_CONTROL_MODE
from meson01.models.meson import MesonModel
from meson01.runtime.policy import Policy
from meson01.runtime.server import WebsocketPolicyServer
from meson01.tokenizer import TextTokenizer
from meson01.training.checkpoint import load_checkpoint
from meson01.training.ema import EMA
from meson01.world_model.base import make_metadata


def load_policy(run_dir: str | pathlib.Path, ckpt: str = "last.pt", device: str = "cuda",
                cfg_beta: float | None = None) -> Policy:
    run = pathlib.Path(run_dir)
    state = load_checkpoint(run / ckpt, None, map_location="cpu")
    cfg = state.get("config") or meson_small_libero()
    model = MesonModel(cfg)
    model.load_state_dict(state["model"])
    if state.get("ema") is not None:  # evaluate the EMA weights
        ema = EMA(model, 0.999)
        ema.load_state_dict(state["ema"])
        ema.copy_to(model)
    del state
    model = model.to(device).eval()
    stats = {k: dataclasses.asdict(v) for k, v in N.load(run / "norm_stats.json").items()}
    speeds = json.loads((run / "task_speeds.json").read_text())

    def libero_inputs(obs: dict) -> dict:
        task = obs.get("prompt", "")
        task = task.decode() if isinstance(task, bytes) else str(task)
        out = {
            "images": {"front": obs["observation/image"], "left_wrist": obs["observation/wrist_image"]},
            "state": obs["observation/state"],
            "prompt": task,
            # Steering metadata as in the paper: speed = 15th percentile of the task's demo lengths. LIBERO has no
            # quality/mistake labels, so those fields stay omitted (as in training).
            "speed": speeds.get(task),
            "control_mode": LIBERO_CONTROL_MODE,
        }
        if cfg_beta is not None:
            out["cfg_beta"] = cfg_beta
        return out

    return Policy(model, cfg, tokenizer=TextTokenizer.from_config(cfg), norm_stats=stats,
                  input_transforms=[libero_inputs], output_action_dim=7,
                  default_metadata=make_metadata(speed=None, quality=None, mistake=None),
                  default_control_mode=LIBERO_CONTROL_MODE, device=device,
                  metadata={"model": "meson0.1-small-libero", "checkpoint": str(run / ckpt)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="last.pt")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--cfg-beta", type=float, default=None)
    args = ap.parse_args()
    policy = load_policy(args.run, args.ckpt, args.device, args.cfg_beta)
    print(f"serving meson0.1 on 0.0.0.0:{args.port}", flush=True)
    WebsocketPolicyServer(policy, host="0.0.0.0", port=args.port, metadata=policy.metadata).serve_forever()


if __name__ == "__main__":
    main()
