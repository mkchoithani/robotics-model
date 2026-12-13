"""meson0.1 prompt construction and the paper's context-sampling / dropout rules.

Paper (Sec. V-E / VI-B, see docs/DESIGN_NOTES.md §2-§4):

* Prompt text: ``Task: peel vegetables. Subtask: pick up the peeler. Speed: 8000. Quality: 5.
  Mistake: false. Control Mode: joint.`` – dropped components are simply omitted.
* Speed = episode length in timesteps, binned to 500 steps (1750..2249 -> 2000).
* Subgoal images present in 25% of training examples; given a subgoal, the subtask text is dropped 30%.
* Metadata dropped entirely 15%; otherwise each field (speed / quality / mistake) dropped 5% independently.
* Control mode is never dropped.
* Subgoal frame: p=0.25 end-of-segment frame, p=0.75 uniformly 0–4 s ahead.
* History: 6 frames at a 1 s stride (current frame last).
* Test-time metadata: speed = 15th percentile of the task's episode lengths (binned), quality 5, mistake false.
"""

from __future__ import annotations

import dataclasses
from typing import Literal, Sequence

import numpy as np

ControlMode = Literal["joint", "ee"]
CONTROL_MODES: tuple[str, ...] = ("joint", "ee")


@dataclasses.dataclass(frozen=True)
class EpisodeMetadata:
    speed: int | None = None  # binned episode length in timesteps
    quality: int | None = None  # 1..5, 5 best
    mistake: bool | None = None  # per action segment

    def is_empty(self) -> bool:
        return self.speed is None and self.quality is None and self.mistake is None


@dataclasses.dataclass(frozen=True)
class Prompt:
    task: str
    subtask: str | None = None
    metadata: EpisodeMetadata | None = None
    control_mode: ControlMode = "joint"


# --------------------------------------------------------------------------------------------------
# Formatting
# --------------------------------------------------------------------------------------------------


def bin_speed(num_steps: int | float, bin_size: int = 500) -> int:
    """Round to the nearest multiple of ``bin_size`` (half rounds up): 1750..2249 -> 2000, 2250 -> 2500."""
    n = int(round(float(num_steps))) if not isinstance(num_steps, (int, np.integer)) else int(num_steps)
    if n < 0:
        raise ValueError(f"num_steps must be >= 0, got {num_steps}")
    # exact integer round-half-up: floor((2n + b) / 2b) * b
    return ((2 * n + bin_size) // (2 * bin_size)) * bin_size


def _clean(text: str) -> str:
    text = " ".join(text.replace("_", " ").split())
    return text.rstrip(". ").strip()


def format_prompt(p: Prompt) -> str:
    """Render the prompt text. Components that are ``None`` (dropped) are omitted."""
    if p.control_mode not in CONTROL_MODES:
        raise ValueError(f"control_mode must be one of {CONTROL_MODES}, got {p.control_mode!r}")
    parts = [f"Task: {_clean(p.task)}."]
    if p.subtask is not None:
        parts.append(f"Subtask: {_clean(p.subtask)}.")
    m = p.metadata
    if m is not None:
        if m.speed is not None:
            parts.append(f"Speed: {int(m.speed)}.")
        if m.quality is not None:
            parts.append(f"Quality: {int(m.quality)}.")
        if m.mistake is not None:
            parts.append(f"Mistake: {'true' if m.mistake else 'false'}.")
    parts.append(f"Control Mode: {p.control_mode}.")
    return " ".join(parts)


def uncond_prompt(p: Prompt) -> Prompt:
    """Prompt used as the CFG unconditional branch: identical but without episode metadata."""
    return dataclasses.replace(p, metadata=None)


def test_time_metadata(episode_lengths: Sequence[int], bin_size: int = 500, percentile: float = 15.0) -> EpisodeMetadata:
    """Paper test-time metadata: speed = 15th percentile of the task's episode lengths (binned), quality 5,
    mistake false."""
    if len(episode_lengths) == 0:
        return EpisodeMetadata(speed=None, quality=5, mistake=False)
    speed = float(np.percentile(np.asarray(episode_lengths, dtype=np.float64), percentile))
    return EpisodeMetadata(speed=bin_speed(speed, bin_size), quality=5, mistake=False)


# High-level policy (task + past subtasks -> next subtask) -------------------------------------------


def format_high_level_prompt(task: str, past_subtasks: Sequence[str]) -> str:
    """Prompt of the high-level policy. The target (``high_level_target``) is appended by the tokenizer and
    marked in ``token_loss_mask``."""
    past = "; ".join(_clean(s) for s in past_subtasks) if past_subtasks else "none"
    return f"Task: {_clean(task)}. Past subtasks: {past}. Next subtask:"


def high_level_target(next_subtask: str) -> str:
    return f" {_clean(next_subtask)}."


def parse_high_level_output(text: str) -> str:
    """Inverse of ``high_level_target`` for decoded text (stops at the first period/newline)."""
    text = text.strip().split("\n")[0]
    if "." in text:
        text = text.split(".")[0]
    return text.strip()


# --------------------------------------------------------------------------------------------------
# Training-time sampling rules
# --------------------------------------------------------------------------------------------------


class PromptDropout:
    """Applies the paper's prompt dropout. ``cfg`` is a ``MesonConfig`` (or anything with the p_* fields).

    Draw order per call (fixed so results are reproducible for a given rng):
      1. subtask drop (only if ``has_subgoal``) with p_drop_subtask_given_subgoal (0.30)
      2. whole-metadata drop with p_drop_metadata (0.15)
      3. otherwise each of speed / quality / mistake dropped with p_drop_metadata_field (0.05)
    Control mode is never dropped. Without a subgoal the subtask is always kept (paper).
    """

    def __init__(self, cfg, enabled: bool = True):
        self.p_drop_subtask = float(cfg.p_drop_subtask_given_subgoal)
        self.p_drop_metadata = float(cfg.p_drop_metadata)
        self.p_drop_field = float(cfg.p_drop_metadata_field)
        self.enabled = enabled

    def __call__(self, prompt: Prompt, has_subgoal: bool, rng: np.random.Generator) -> Prompt:
        if not self.enabled:
            return prompt
        subtask = prompt.subtask
        if has_subgoal and rng.random() < self.p_drop_subtask:
            subtask = None
        metadata = prompt.metadata
        if rng.random() < self.p_drop_metadata:
            metadata = None
        elif metadata is not None:
            drop = rng.random(3) < self.p_drop_field
            metadata = EpisodeMetadata(
                speed=None if drop[0] else metadata.speed,
                quality=None if drop[1] else metadata.quality,
                mistake=None if drop[2] else metadata.mistake,
            )
            if metadata.is_empty():
                metadata = None
        return Prompt(task=prompt.task, subtask=subtask, metadata=metadata, control_mode=prompt.control_mode)


def sample_has_subgoal(cfg, rng: np.random.Generator) -> bool:
    """Subgoal images are present in ``cfg.p_subgoal`` (25%) of training examples."""
    return bool(rng.random() < cfg.p_subgoal)


def sample_subgoal_index(
    t: int,
    seg_end: int,
    fps: float,
    rng: np.random.Generator,
    ep_end: int | None = None,
    p_end_of_segment: float = 0.25,
    horizon_s: float = 4.0,
) -> int:
    """Frame index used as the (real) subgoal image.

    ``seg_end`` is the LAST frame index of the current segment (inclusive), ``ep_end`` the last frame index of
    the episode. With p=0.25 returns ``seg_end``; else uniform over ``[t, min(t + 4 s, ep_end)]`` (inclusive).
    """
    if rng.random() < p_end_of_segment:
        idx = seg_end
    else:
        hi = t + int(round(horizon_s * fps))
        if ep_end is not None:
            hi = min(hi, ep_end)
        hi = max(hi, t)
        idx = int(rng.integers(t, hi + 1))
    if ep_end is not None:
        idx = min(idx, ep_end)
    return int(max(idx, t))


def sample_history_indices(t: int, history_len: int, stride_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """History frame indices (oldest first, current frame ``t`` last) at a fixed stride.

    Returns ``(idx[T] int64, valid[T] bool)``; frames before the episode start are invalid and their index is
    clamped to 0.
    """
    offsets = stride_steps * np.arange(history_len - 1, -1, -1, dtype=np.int64)
    idx = t - offsets
    valid = idx >= 0
    return np.maximum(idx, 0), valid


def history_stride_steps(cfg, fps: float) -> int:
    return max(1, int(round(cfg.history_stride_s * fps)))


def sample_rtc_delay(cfg, rng: np.random.Generator) -> int:
    """Training-time RTC: delay d ~ Uniform{0, ..., rtc_max_delay}."""
    return int(rng.integers(0, cfg.rtc_max_delay + 1))
