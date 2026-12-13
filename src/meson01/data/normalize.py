"""openpi-compatible normalization statistics.

JSON layout (same as ``openpi.shared.normalize``)::

    {"norm_stats": {"state": {"mean": [...], "std": [...], "q01": [...], "q99": [...]}, "actions": {...}}}

Formulas (``openpi.transforms.Normalize/Unnormalize``):
  * quantile:  x' = (x - q01) / (q99 - q01 + 1e-6) * 2 - 1        (no clipping)
  * z-score:   x' = (x - mean) / (std + 1e-6)
Stats are sliced to the data's last dim when normalizing; when unnormalizing padded data the extra dims
pass through (quantile) or use zero-padded stats (z-score), as in openpi.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
from typing import Iterable, Mapping

import numpy as np

EPS = 1e-6


@dataclasses.dataclass
class NormStats:
    mean: np.ndarray
    std: np.ndarray
    q01: np.ndarray | None = None
    q99: np.ndarray | None = None

    def to_dict(self) -> dict:
        d = {"mean": self.mean.tolist(), "std": self.std.tolist()}
        if self.q01 is not None:
            d["q01"] = self.q01.tolist()
        if self.q99 is not None:
            d["q99"] = self.q99.tolist()
        return d

    @classmethod
    def from_dict(cls, d: Mapping) -> "NormStats":
        arr = lambda k: None if d.get(k) is None else np.asarray(d[k], dtype=np.float64)  # noqa: E731
        return cls(mean=arr("mean"), std=arr("std"), q01=arr("q01"), q99=arr("q99"))


def compute_stats(x: np.ndarray | Iterable[np.ndarray]) -> NormStats:
    """Exact stats over all leading dims of ``x`` (or the concatenation of an iterable of (N_i, D) arrays)."""
    if not isinstance(x, np.ndarray):
        x = np.concatenate([np.asarray(a).reshape(-1, np.asarray(a).shape[-1]) for a in x], axis=0)
    x = np.asarray(x, dtype=np.float64).reshape(-1, x.shape[-1])
    if x.shape[0] < 2:
        raise ValueError("need at least 2 vectors to compute statistics")
    q01, q99 = np.quantile(x, [0.01, 0.99], axis=0)
    return NormStats(mean=x.mean(0), std=x.std(0), q01=q01, q99=q99)


def compute_norm_stats(arrays: Mapping[str, np.ndarray | Iterable[np.ndarray]]) -> dict[str, NormStats]:
    return {k: compute_stats(v) for k, v in arrays.items()}


# -- json ------------------------------------------------------------------------------------------


def serialize_json(stats: Mapping[str, NormStats]) -> str:
    return json.dumps({"norm_stats": {k: v.to_dict() for k, v in stats.items()}}, indent=2)


def deserialize_json(data: str) -> dict[str, NormStats]:
    d = json.loads(data)
    d = d.get("norm_stats", d)
    return {k: NormStats.from_dict(v) for k, v in d.items()}


def save(path: str | pathlib.Path, stats: Mapping[str, NormStats]) -> pathlib.Path:
    """``path`` may be a directory (writes ``norm_stats.json`` inside, like openpi) or a ``.json`` file."""
    path = pathlib.Path(path)
    if path.suffix != ".json":
        path = path / "norm_stats.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialize_json(stats))
    return path


def load(path: str | pathlib.Path) -> dict[str, NormStats]:
    path = pathlib.Path(path)
    if path.is_dir():
        path = path / "norm_stats.json"
    if not path.exists():
        raise FileNotFoundError(f"norm stats file not found: {path}")
    return deserialize_json(path.read_text())


# -- apply -----------------------------------------------------------------------------------------


def pad_to_dim(x: np.ndarray, dim: int, axis: int = -1, value: float = 0.0) -> np.ndarray:
    """Zero-pad (or leave unchanged if already >= dim) along ``axis``."""
    x = np.asarray(x)
    cur = x.shape[axis]
    if cur >= dim:
        return x
    pad = [(0, 0)] * x.ndim
    pad[axis] = (0, dim - cur)
    return np.pad(x, pad, constant_values=value)


def normalize(x: np.ndarray, stats: NormStats, use_quantiles: bool = True) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    d = x.shape[-1]
    if use_quantiles:
        if stats.q01 is None or stats.q99 is None:
            raise ValueError("quantile normalization requires q01/q99 stats")
        q01, q99 = stats.q01[..., :d], stats.q99[..., :d]
        return ((x - q01) / (q99 - q01 + EPS) * 2.0 - 1.0).astype(np.float32)
    mean, std = stats.mean[..., :d], stats.std[..., :d]
    return ((x - mean) / (std + EPS)).astype(np.float32)


def unnormalize(x: np.ndarray, stats: NormStats, use_quantiles: bool = True) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    d = x.shape[-1]
    if use_quantiles:
        q01, q99 = stats.q01, stats.q99
        sd = q01.shape[-1]
        if sd < d:
            head = (x[..., :sd] + 1.0) / 2.0 * (q99 - q01 + EPS) + q01
            return np.concatenate([head, x[..., sd:]], axis=-1).astype(np.float32)
        q01, q99 = q01[..., :d], q99[..., :d]
        return ((x + 1.0) / 2.0 * (q99 - q01 + EPS) + q01).astype(np.float32)
    mean = pad_to_dim(stats.mean, d)[..., :d]
    std = pad_to_dim(stats.std, d)[..., :d]
    return (x * (std + EPS) + mean).astype(np.float32)


def normalize_and_pad(x: np.ndarray, stats: NormStats | None, dim: int, use_quantiles: bool = True) -> np.ndarray:
    """Normalize (if stats given) then zero-pad the last axis to ``dim`` (openpi order: normalize, then pad)."""
    y = np.asarray(x, dtype=np.float32) if stats is None else normalize(x, stats, use_quantiles)
    if y.shape[-1] > dim:
        raise ValueError(f"data dim {y.shape[-1]} exceeds padded dim {dim}")
    return pad_to_dim(y, dim).astype(np.float32)
