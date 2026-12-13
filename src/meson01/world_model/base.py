"""World-model (subgoal image generator) interface + small shared helpers.

Paper Sec. 5 / Algorithm 1: ``g* ~ p(g* | o_t, ^l_t, m)`` produces multi-view *subgoal images* (desired
near-future frames, target = frame at the end of the current subtask segment) for the VLA prompt.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Protocol, Sequence, runtime_checkable

import torch


def _episode_metadata_cls():
    """``meson01.prompt.EpisodeMetadata`` if available, else a field-compatible local fallback."""
    try:
        from meson01.prompt import EpisodeMetadata  # noqa: PLC0415

        return EpisodeMetadata
    except Exception:  # pragma: no cover - only while prompt.py does not exist
        return _FallbackEpisodeMetadata


@dataclasses.dataclass
class _FallbackEpisodeMetadata:
    speed: int | None = None
    quality: int | None = None
    mistake: bool | None = None


def make_metadata(speed: int | None = None, quality: int | None = None, mistake: bool | None = None) -> Any:
    return _episode_metadata_cls()(speed=speed, quality=quality, mistake=mistake)


@runtime_checkable
class WorldModel(Protocol):
    """Generates G subgoal views from the current G views, the subtask text and (optional) metadata.

    obs_images: (B, G, 3, H, W) float in [-1, 1]. Returns (B, G, 3, H, W) float in [-1, 1].
    """

    def generate(self, obs_images: torch.Tensor, subtask: list[str], metadata: list[Any | None]) -> torch.Tensor: ...


# ---------------------------------------------------------------------------------------------------------------------
# Text / metadata encoding used by the tiny world model (no dependency on the VLA tokenizer).

BYTE_PAD, BYTE_BOS, BYTE_EOS = 0, 1, 2
BYTE_OFFSET = 3
BYTE_VOCAB = 256 + BYTE_OFFSET


def byte_tokenize(texts: Sequence[str | None], max_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    """UTF-8 byte tokenizer: returns (tokens Long[B, max_len], mask Bool[B, max_len]). ``None`` -> empty (all False)."""
    toks = torch.full((len(texts), max_len), BYTE_PAD, dtype=torch.long)
    mask = torch.zeros((len(texts), max_len), dtype=torch.bool)
    for i, t in enumerate(texts):
        if t is None:
            continue
        ids = [BYTE_BOS] + [b + BYTE_OFFSET for b in t.encode("utf-8")][: max_len - 2] + [BYTE_EOS]
        toks[i, : len(ids)] = torch.tensor(ids)
        mask[i, : len(ids)] = True
    return toks, mask


# Metadata -> 3 small categorical ids (0 = absent/dropped).
NUM_SPEED_BINS = 64  # speed // speed_bin, clipped; id 0 reserved for "absent"


def metadata_to_ids(metadata: Sequence[Any | None], speed_bin: int = 500) -> torch.Tensor:
    """List of EpisodeMetadata|None -> Long[B, 3] = (speed_id, quality_id, mistake_id), 0 meaning absent."""
    out = torch.zeros((len(metadata), 3), dtype=torch.long)
    for i, m in enumerate(metadata):
        if m is None:
            continue
        if getattr(m, "speed", None) is not None:
            out[i, 0] = 1 + min(max(int(round(m.speed / speed_bin)), 0), NUM_SPEED_BINS - 2)
        if getattr(m, "quality", None) is not None:
            out[i, 1] = min(max(int(m.quality), 1), 5)
        if getattr(m, "mistake", None) is not None:
            out[i, 2] = 2 if m.mistake else 1
    return out
