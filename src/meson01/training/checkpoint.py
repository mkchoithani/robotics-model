"""Checkpoint save / load: model, optimizer, scheduler, EMA, step and config in a single ``.pt`` file."""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from typing import Any

import torch
from torch import nn

from meson01.config import MesonConfig, TransformerConfig, VisionConfig


def config_to_dict(cfg: MesonConfig) -> dict:
    return dataclasses.asdict(cfg)


def config_from_dict(d: dict) -> MesonConfig:
    d = dict(d)
    d["backbone"] = TransformerConfig(**d["backbone"])
    d["expert"] = TransformerConfig(**d["expert"])
    d["vision"] = VisionConfig(**d["vision"])
    known = {f.name for f in dataclasses.fields(MesonConfig)}
    return MesonConfig(**{k: v for k, v in d.items() if k in known})


def save_checkpoint(
    path: str | os.PathLike,
    model: nn.Module,
    *,
    step: int,
    config: MesonConfig | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    ema: Any | None = None,
    extra: dict | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "model": model.state_dict(),
        "step": int(step),
        "config": None if config is None else config_to_dict(config),
        "optimizer": None if optimizer is None else optimizer.state_dict(),
        "scheduler": None if scheduler is None else scheduler.state_dict(),
        "ema": None if ema is None else ema.state_dict(),
        "extra": extra or {},
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)  # atomic
    return path


def load_checkpoint(
    path: str | os.PathLike,
    model: nn.Module | None = None,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    ema: Any | None = None,
    map_location: str | torch.device = "cpu",
    strict: bool = True,
) -> dict:
    """Restores whatever objects are given; returns the raw dict with ``config`` rebuilt as MesonConfig."""
    state = torch.load(path, map_location=map_location, weights_only=True)
    if model is not None:
        model.load_state_dict(state["model"], strict=strict)
    if optimizer is not None and state.get("optimizer") is not None:
        optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None and state.get("scheduler") is not None:
        scheduler.load_state_dict(state["scheduler"])
    if ema is not None and state.get("ema") is not None:
        ema.load_state_dict(state["ema"])
    if state.get("config") is not None:
        state["config"] = config_from_dict(state["config"])
    return state
