"""Stack samples from ``MesonSampleBuilder`` into a ``meson01.types.Batch`` (fixed, padded shapes)."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from meson01.types import Batch, Observation

_FLOAT = ("images", "state", "subgoal_images", "actions")
_BOOL = ("image_mask", "state_mask", "token_mask", "token_loss_mask", "subgoal_mask", "fast_mask", "action_mask")
_LONG = ("tokens", "fast_tokens", "rtc_delay")


def _stack(samples: Sequence[dict], key: str, dtype: torch.dtype) -> torch.Tensor:
    return torch.from_numpy(np.stack([np.asarray(s[key]) for s in samples])).to(dtype)


def collate(samples: Sequence[dict]) -> Batch:
    if len(samples) == 0:
        raise ValueError("cannot collate an empty list")
    t = {}
    for k in _FLOAT:
        t[k] = _stack(samples, k, torch.float32)
    for k in _BOOL:
        t[k] = _stack(samples, k, torch.bool)
    for k in _LONG:
        t[k] = _stack(samples, k, torch.int64)
    obs = Observation(
        images=t["images"], image_mask=t["image_mask"], state=t["state"], state_mask=t["state_mask"],
        tokens=t["tokens"], token_mask=t["token_mask"], subgoal_images=t["subgoal_images"],
        subgoal_mask=t["subgoal_mask"], token_loss_mask=t["token_loss_mask"], fast_tokens=t["fast_tokens"],
        fast_mask=t["fast_mask"],
    )
    return Batch(obs=obs, actions=t["actions"], action_mask=t["action_mask"], rtc_delay=t["rtc_delay"])


def expected_shapes(cfg, batch_size: int) -> dict[str, tuple[int, ...]]:
    """Shapes every collated batch has for ``cfg`` (used by tests and as documentation)."""
    B, V, T, S = batch_size, cfg.num_views, cfg.history_len, cfg.vision.image_size
    return {
        "images": (B, V, T, 3, S, S), "image_mask": (B, V, T), "state": (B, T, cfg.state_dim), "state_mask": (B, T),
        "tokens": (B, cfg.max_text_len), "token_mask": (B, cfg.max_text_len),
        "token_loss_mask": (B, cfg.max_text_len),
        "subgoal_images": (B, cfg.num_subgoal_views, 3, S, S), "subgoal_mask": (B, cfg.num_subgoal_views),
        "fast_tokens": (B, cfg.max_fast_len), "fast_mask": (B, cfg.max_fast_len),
        "actions": (B, cfg.action_horizon, cfg.action_dim), "action_mask": (B, cfg.action_horizon),
        "rtc_delay": (B,),
    }
