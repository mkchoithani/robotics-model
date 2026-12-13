"""LIBERO in LeRobot v2.0 format (e.g. Hugging Face ``physical-intelligence/libero``), read directly with pyarrow.

Layout::

    meta/info.json         fps, data_path template, features
    meta/episodes.jsonl    {"episode_index": i, "tasks": [...], "length": n}
    data/chunk-XXX/episode_XXXXXX.parquet   columns: image, wrist_image (PNG bytes), state (8), actions (7), ...

Each episode is one task with no subtask segments and no quality/mistake labels (all demos are successful
human demonstrations), so those prompt fields are omitted. Speed metadata comes from the episode length.
Optional dependencies: ``pyarrow``, ``pillow`` (and ``huggingface_hub`` for :func:`download_libero`).
"""

from __future__ import annotations

import collections
import io
import json
import pathlib
from typing import Iterable

import numpy as np

from meson01.data.dataset import Segment

# meson view name -> LIBERO column
LIBERO_VIEWS = {"front": "image", "left_wrist": "wrist_image"}
LIBERO_CONTROL_MODE = "ee"  # LIBERO actions are end-effector deltas + gripper


def download_libero(local_dir: str | pathlib.Path, repo_id: str = "physical-intelligence/libero",
                    max_workers: int = 16) -> pathlib.Path:
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    path = snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=str(local_dir),
                             max_workers=max_workers, allow_patterns=["meta/*", "data/*"])
    return pathlib.Path(path)


class LiberoEpisode:
    """One LIBERO episode. Images are decoded lazily (PNG → resized RGB uint8)."""

    def __init__(self, task: str, table, fps: float, image_size: int | None):
        self.task = task
        self.fps = fps
        self.quality = None
        self.control_mode = LIBERO_CONTROL_MODE
        self.state = np.asarray(table.column("state").to_pylist(), dtype=np.float32)
        self.actions = np.asarray(table.column("actions").to_pylist(), dtype=np.float32)
        self.segments = [Segment(0, len(self.actions), None, None)]
        self._images = {v: table.column(col) for v, col in LIBERO_VIEWS.items() if col in table.column_names}
        self._size = image_size

    @property
    def length(self) -> int:
        return int(self.actions.shape[0])

    def has_view(self, view: str) -> bool:
        return view in self._images

    def image(self, view: str, t: int) -> np.ndarray | None:
        col = self._images.get(view)
        if col is None:
            return None
        from PIL import Image  # noqa: PLC0415

        cell = col[int(t)].as_py()
        data = cell["bytes"] if isinstance(cell, dict) else cell
        img = Image.open(io.BytesIO(data)).convert("RGB")
        if self._size is not None and img.size != (self._size, self._size):
            img = img.resize((self._size, self._size), Image.BILINEAR)  # matches the eval client's resize
        return np.asarray(img, dtype=np.uint8)


class LiberoDataset:
    """``EpisodeDataset`` over a local LeRobot-v2.0 LIBERO copy. Keeps a small per-process LRU of parsed episodes."""

    def __init__(self, root: str | pathlib.Path, image_size: int | None = 224, cache_size: int = 32,
                 episode_indices: Iterable[int] | None = None):
        import pyarrow.parquet  # noqa: F401, PLC0415  (fail early if missing)

        self.root = pathlib.Path(root)
        info = json.loads((self.root / "meta" / "info.json").read_text())
        self.fps = float(info["fps"])
        self.data_path = info.get("data_path", "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet")
        self.chunks_size = int(info.get("chunks_size", 1000))
        eps = [json.loads(line) for line in (self.root / "meta" / "episodes.jsonl").read_text().splitlines() if line]
        if episode_indices is not None:
            keep = set(int(i) for i in episode_indices)
            eps = [e for e in eps if int(e["episode_index"]) in keep]
        self.meta = eps
        self.image_size = image_size
        self._cache: collections.OrderedDict[int, LiberoEpisode] = collections.OrderedDict()
        self._cache_size = cache_size

    def __len__(self) -> int:
        return len(self.meta)

    def task_of(self, i: int) -> str:
        return str(self.meta[i]["tasks"][0])

    def _path(self, ep_index: int) -> pathlib.Path:
        return self.root / self.data_path.format(episode_chunk=ep_index // self.chunks_size, episode_index=ep_index)

    def episode(self, i: int) -> LiberoEpisode:
        if i in self._cache:
            self._cache.move_to_end(i)
            return self._cache[i]
        import pyarrow.parquet as pq  # noqa: PLC0415

        m = self.meta[i]
        table = pq.read_table(self._path(int(m["episode_index"])))
        ep = LiberoEpisode(self.task_of(i), table, self.fps, self.image_size)
        self._cache[i] = ep
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return ep

    def episode_lengths(self, task: str | None = None) -> list[int]:
        return [int(m["length"]) for m in self.meta if task is None or m["tasks"][0] == task]

    def tasks(self) -> list[str]:
        return sorted({m["tasks"][0] for m in self.meta})

    def state_action_arrays(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """All states/actions (no images decoded) for normalization statistics."""
        import pyarrow.parquet as pq  # noqa: PLC0415

        states, actions = [], []
        for m in self.meta:
            t = pq.read_table(self._path(int(m["episode_index"])), columns=["state", "actions"])
            states.append(np.asarray(t.column("state").to_pylist(), dtype=np.float32))
            actions.append(np.asarray(t.column("actions").to_pylist(), dtype=np.float32))
        return states, actions


def write_fake_libero(root: str | pathlib.Path, num_episodes: int = 4, length: int = 40, size: int = 64,
                      seed: int = 0) -> pathlib.Path:
    """Tiny LeRobot-v2.0-format LIBERO look-alike for tests (PNG images in parquet, same columns)."""
    import pyarrow as pa  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    root = pathlib.Path(root)
    rng = np.random.default_rng(seed)
    (root / "meta").mkdir(parents=True, exist_ok=True)
    tasks = ["put the bowl on the plate", "open the top drawer"]
    info = {"fps": 10, "codebase_version": "v2.0", "chunks_size": 1000,
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"}
    (root / "meta" / "info.json").write_text(json.dumps(info))
    lines = []
    for e in range(num_episodes):
        n = length + 5 * e
        task = tasks[e % len(tasks)]
        lines.append(json.dumps({"episode_index": e, "tasks": [task], "length": n}))

        def png(t, ch):
            a = np.zeros((size, size, 3), np.uint8)
            a[..., ch] = (t * 255 // max(n - 1, 1))
            buf = io.BytesIO()
            Image.fromarray(a).save(buf, format="PNG")
            return {"bytes": buf.getvalue(), "path": None}

        state = rng.standard_normal((n, 8)).astype(np.float32)
        actions = rng.standard_normal((n, 7)).astype(np.float32)
        table = pa.table({
            "image": [png(t, 0) for t in range(n)],
            "wrist_image": [png(t, 1) for t in range(n)],
            "state": list(state), "actions": list(actions),
            "frame_index": list(range(n)), "episode_index": [e] * n, "task_index": [e % len(tasks)] * n,
        })
        out = root / info["data_path"].format(episode_chunk=0, episode_index=e)
        out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, out)
    (root / "meta" / "episodes.jsonl").write_text("\n".join(lines) + "\n")
    return root
