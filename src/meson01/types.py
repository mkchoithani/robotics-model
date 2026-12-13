"""Batch data structures shared by every module. All tensors are batch-first and fixed-shape (padded + masks)."""

from __future__ import annotations

import dataclasses
from typing import Optional

import torch

# Fixed camera order. Index into Observation.images dim 1.
VIEW_NAMES = ("front", "left_wrist", "right_wrist", "rear")
SUBGOAL_VIEW_NAMES = ("front", "left_wrist", "right_wrist")


@dataclasses.dataclass
class Observation:
    """Model input for one batch.

    Shapes (B batch, V views, T history frames incl. current as the LAST index, G subgoal views,
    L text tokens, F FAST tokens, S state dim, H×W image):
    """

    images: torch.Tensor  # (B, V, T, 3, H, W) float32 in [-1, 1]
    image_mask: torch.Tensor  # (B, V, T) bool – view present AND frame present
    state: torch.Tensor  # (B, T, S) float32, normalized, zero padded to cfg.state_dim
    state_mask: torch.Tensor  # (B, T) bool – masked when the history frame is dropped
    tokens: torch.Tensor  # (B, L) int64 – tokenized text prompt (see prompt.py)
    token_mask: torch.Tensor  # (B, L) bool – valid (non-pad) prompt tokens
    subgoal_images: torch.Tensor  # (B, G, 3, H, W) float32 in [-1, 1]
    subgoal_mask: torch.Tensor  # (B, G) bool
    # Text-prediction targets inside ``tokens`` (VLM co-training / high-level subtask prediction).
    token_loss_mask: Optional[torch.Tensor] = None  # (B, L) bool
    # FAST discrete action tokens (training only, knowledge-insulation loss on the backbone).
    fast_tokens: Optional[torch.Tensor] = None  # (B, F) int64, already offset into the model vocab
    fast_mask: Optional[torch.Tensor] = None  # (B, F) bool

    def to(self, device: torch.device | str) -> "Observation":
        return dataclasses.replace(
            self, **{f.name: (getattr(self, f.name).to(device) if isinstance(getattr(self, f.name), torch.Tensor) else getattr(self, f.name))
                     for f in dataclasses.fields(self)}
        )

    @property
    def batch_size(self) -> int:
        return self.images.shape[0]


@dataclasses.dataclass
class Batch:
    obs: Observation
    actions: torch.Tensor  # (B, H, A) float32 normalized, padded to cfg.action_dim
    action_mask: Optional[torch.Tensor] = None  # (B, H) bool – False beyond episode end
    # Training-time RTC: number of leading actions given as clean prefix (0..rtc_max_delay). If None the
    # model samples it.
    rtc_delay: Optional[torch.Tensor] = None  # (B,) int64

    def to(self, device) -> "Batch":
        return Batch(
            obs=self.obs.to(device),
            actions=self.actions.to(device),
            action_mask=None if self.action_mask is None else self.action_mask.to(device),
            rtc_delay=None if self.rtc_delay is None else self.rtc_delay.to(device),
        )
