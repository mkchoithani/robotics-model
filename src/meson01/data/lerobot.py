"""Optional LeRobot adapter (lazy import; untested in CI, ``lerobot`` is not a dependency).

Wraps a ``LeRobotDataset`` as an ``EpisodeDataset`` so ``MesonSampleBuilder`` can consume it. LeRobot datasets
have no subtask segments / quality / mistake labels by default: pass ``segments_fn`` / ``quality_fn`` to supply
them (otherwise one segment with ``subtask=None``, ``quality=None``, ``mistake=None`` -> those prompt fields are
simply omitted).
"""

from __future__ import annotations

from typing import Callable, Mapping

import numpy as np

from meson01.data.dataset import ArrayEpisode, Segment


def _import_lerobot_dataset():
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset  # lerobot >= 0.3
    except ImportError:
        try:
            from lerobot.common.datasets.lerobot_dataset import LeRobotDataset  # older layout
        except ImportError as e:
            raise ImportError("meson01.data.lerobot needs the optional `lerobot` package (pip install lerobot)") from e
    return LeRobotDataset


def _to_hwc_uint8(x) -> np.ndarray:
    x = np.asarray(x.numpy() if hasattr(x, "numpy") else x)
    if x.ndim == 3 and x.shape[0] in (1, 3) and x.shape[-1] not in (1, 3):
        x = x.transpose(1, 2, 0)
    if x.dtype != np.uint8:
        x = (np.clip(x, 0.0, 1.0) * 255).astype(np.uint8)
    return x


class LeRobotEpisodeDataset:
    def __init__(
        self,
        repo_id: str,
        camera_keys: Mapping[str, str],  # meson01 view name -> lerobot feature key, e.g. {"front": "observation.images.top"}
        state_key: str = "observation.state",
        action_key: str = "action",
        control_mode: str = "joint",
        default_task: str = "",
        segments_fn: Callable[[int, int], list[Segment]] | None = None,  # (episode_index, length) -> segments
        quality_fn: Callable[[int], int | None] | None = None,
        **lerobot_kwargs,
    ):
        LeRobotDataset = _import_lerobot_dataset()
        self.ds = LeRobotDataset(repo_id, **lerobot_kwargs)
        self.camera_keys = dict(camera_keys)
        self.state_key, self.action_key = state_key, action_key
        self.control_mode, self.default_task = control_mode, default_task
        self.segments_fn, self.quality_fn = segments_fn, quality_fn
        self.fps = float(self.ds.fps)
        idx = getattr(self.ds, "episode_data_index", None)
        if idx is not None:
            self._bounds = [(int(a), int(b)) for a, b in zip(idx["from"], idx["to"])]
        else:  # newer metadata layout
            eps = self.ds.meta.episodes
            self._bounds = [(int(e["dataset_from_index"]), int(e["dataset_to_index"])) for e in eps]

    def __len__(self) -> int:
        return len(self._bounds)

    def episode_lengths(self, task: str | None = None) -> list[int]:
        return [b - a for a, b in self._bounds] if task is None else [
            self.episode(i).length for i in range(len(self)) if self.episode(i).task == task]

    def episode(self, i: int) -> ArrayEpisode:
        a, b = self._bounds[i]
        hf = self.ds.hf_dataset
        rows = hf.select(range(a, b))
        state = np.stack([np.asarray(r) for r in rows[self.state_key]]).astype(np.float32)
        actions = np.stack([np.asarray(r) for r in rows[self.action_key]]).astype(np.float32)
        n = actions.shape[0]
        first = self.ds[a]
        task = first.get("task", self.default_task) if isinstance(first, dict) else self.default_task
        segments = self.segments_fn(i, n) if self.segments_fn else [Segment(0, n, None, None)]
        quality = self.quality_fn(i) if self.quality_fn else None
        ds, cams = self.ds, self.camera_keys

        def image_fn(view: str, t: int) -> np.ndarray | None:
            key = cams.get(view)
            return None if key is None else _to_hwc_uint8(ds[a + t][key])

        return ArrayEpisode(task=task, state=state, actions=actions, segments=segments, fps=self.fps,
                            quality=quality, control_mode=self.control_mode, views=tuple(cams), image_fn=image_fn)
