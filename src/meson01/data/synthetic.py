"""Deterministic tiny synthetic robot dataset.

Each episode is a point "end effector" (x, y, z, gripper) moving through one waypoint per labeled subtask
segment with cosine-eased motion. Episodes differ in speed (duration multiplier 0.6–2.0 -> lengths ≈ 300–2000
steps at 50 Hz), quality 1–5 (lower quality = more jitter and more mistakes), per-segment mistake flags (a
mistaken segment first heads to a wrong spot, then corrects), control mode, and whether the rear camera exists.

Images (rendered lazily, H=W=``image_size``, uint8) depend on the state and the current waypoint, so the
motion is visible and correlated with the actions (``actions[t] = state[t+1]`` absolute targets):
  * front       – target marker (green) + end-effector square (red open / yellow closed, size ~ z)
  * left_wrist  – end-effector-centered: target offset marker + gripper bar
  * right_wrist – end-effector-centered, mirrored, blue target + z-dependent horizon line
  * rear        – front view flipped horizontally on a different background (missing in some episodes)
"""

from __future__ import annotations

import functools

import numpy as np

from meson01.data.dataset import ArrayEpisode, Segment
from meson01.types import VIEW_NAMES

TASKS: dict[str, list[str]] = {
    "stack the blocks": ["pick up the red block", "place it on the blue block", "pick up the green block",
                         "place it on the red block"],
    "clean the table": ["pick up the sponge", "wipe the left side", "wipe the right side", "put the sponge down"],
    "peel vegetables": ["pick up the peeler", "peel the carrot", "put down the peeler"],
}

STATE_DIM = 6  # x, y, z, gripper, j1, j2
ACTION_DIM = 6


def _gripper_target(subtask: str, current: float) -> float:
    if subtask.startswith("pick up"):
        return 1.0
    if subtask.startswith(("place", "put")):
        return 0.0
    return current


def _ease(n: int) -> np.ndarray:
    """Cosine ease-in-out over n steps, ending exactly at 1."""
    return 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n + 1)[1:])


class SyntheticRobotDataset:
    def __init__(self, num_episodes: int = 32, fps: float = 50.0, image_size: int = 32, seed: int = 0,
                 rear_missing_prob: float = 0.3, p_ee_control: float = 0.3,
                 segment_seconds: tuple[float, float] = (2.5, 5.0), speed_range: tuple[float, float] = (0.6, 2.0)):
        self.num_episodes = num_episodes
        self.fps = fps
        self.image_size = image_size
        self.seed = seed
        self.rear_missing_prob = rear_missing_prob
        self.p_ee_control = p_ee_control
        self.segment_seconds = segment_seconds
        self.speed_range = speed_range
        self.tasks = list(TASKS)

    def __len__(self) -> int:
        return self.num_episodes

    def episode_lengths(self, task: str | None = None) -> list[int]:
        return [self.episode(i).length for i in range(len(self)) if task is None or self.episode(i).task == task]

    @functools.lru_cache(maxsize=128)  # noqa: B019 – deterministic, tiny
    def episode(self, i: int) -> ArrayEpisode:
        if not 0 <= i < self.num_episodes:
            raise IndexError(i)
        rng = np.random.default_rng((self.seed, i))
        task = self.tasks[i % len(self.tasks)]
        subtasks = TASKS[task]
        quality = int(rng.integers(1, 6))
        control_mode = "ee" if rng.random() < self.p_ee_control else "joint"
        has_rear = bool(rng.random() >= self.rear_missing_prob)
        speed = float(rng.uniform(*self.speed_range))
        p_mistake = 0.05 + 0.08 * (5 - quality)

        pos = np.array([*rng.uniform(-0.5, 0.5, 2), 0.5])
        grip = 0.0
        chunks, targets, segments = [], [], []
        start = 0
        for sub in subtasks:
            n = max(int(round(rng.uniform(*self.segment_seconds) * speed * self.fps)), 10)
            goal = np.array([*rng.uniform(-0.8, 0.8, 2), rng.uniform(0.1, 0.9)])
            g_goal = _gripper_target(sub, grip)
            mistake = bool(rng.random() < p_mistake)
            if mistake:  # head to a wrong spot first, then correct
                wrong = np.clip(goal + rng.normal(0, 0.5, 3), [-1, -1, 0], [1, 1, 1])
                h = n // 2
                path = np.concatenate([pos + _ease(h)[:, None] * (wrong - pos),
                                       wrong + _ease(n - h)[:, None] * (goal - wrong)])
            else:
                path = pos + _ease(n)[:, None] * (goal - pos)
            g = grip + _ease(n) * (g_goal - grip)
            chunks.append(np.concatenate([path, g[:, None]], axis=1))
            targets.append(np.repeat(goal[None], n, axis=0))
            segments.append(Segment(start=start, end=start + n, subtask=sub, mistake=mistake))
            start += n
            pos, grip = goal, g_goal
        xyzg = np.concatenate(chunks)
        n_total = xyzg.shape[0]
        # quality-dependent smooth jitter
        noise_std = 0.01 * (5 - quality)
        if noise_std > 0:
            k = 15
            noise = rng.normal(0, noise_std, (n_total + k - 1, 3))
            noise = np.stack([np.convolve(noise[:, d], np.ones(k) / np.sqrt(k), mode="valid") for d in range(3)], 1)
            xyzg[:, :3] += noise
        xyzg[:, :2] = np.clip(xyzg[:, :2], -1, 1)
        xyzg[:, 2] = np.clip(xyzg[:, 2], 0, 1)
        x, y = xyzg[:, 0], xyzg[:, 1]
        j1 = np.arctan2(y, x + 1.5) / np.pi
        j2 = np.sqrt((x + 1.5) ** 2 + y ** 2) / 2.0
        state = np.concatenate([xyzg, j1[:, None], j2[:, None]], axis=1).astype(np.float32)
        actions = np.concatenate([state[1:], state[-1:]], axis=0)  # absolute next-state targets
        target_xyz = np.concatenate(targets).astype(np.float32)

        views = tuple(v for v in VIEW_NAMES if v != "rear" or has_rear)
        S = self.image_size

        def image_fn(view: str, t: int, _state=state, _target=target_xyz) -> np.ndarray:
            return render(view, _state[t], _target[t], S)

        return ArrayEpisode(task=task, state=state, actions=actions.astype(np.float32), segments=segments,
                            fps=self.fps, quality=quality, control_mode=control_mode, views=views, image_fn=image_fn)


# ---------------------------------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------------------------------

_BG = {"front": (40, 40, 60), "left_wrist": (60, 40, 40), "right_wrist": (40, 60, 40), "rear": (50, 50, 50)}


def _px(c: float, S: int) -> int:
    return int(np.clip(round((c + 1.0) / 2.0 * (S - 1)), 0, S - 1))


def _box(img: np.ndarray, cx: int, cy: int, r: int, color) -> None:
    S = img.shape[0]
    img[max(cy - r, 0): min(cy + r + 1, S), max(cx - r, 0): min(cx + r + 1, S)] = color


def render(view: str, state: np.ndarray, target: np.ndarray, S: int) -> np.ndarray:
    img = np.empty((S, S, 3), dtype=np.uint8)
    img[:] = _BG[view]
    x, y, z, g = (float(v) for v in state[:4])
    tx, ty = float(target[0]), float(target[1])
    r = max(1, S // 32)
    ee_r = max(1, int(round(S / 16 * (0.5 + z))))
    ee_col = (230, 220, 40) if g > 0.5 else (220, 40, 40)
    if view in ("front", "rear"):
        sx = -1.0 if view == "rear" else 1.0
        _box(img, _px(sx * tx, S), _px(ty, S), r, (40, 220, 40))
        _box(img, _px(sx * x, S), _px(y, S), ee_r, ee_col)
    elif view == "left_wrist":
        _box(img, _px((tx - x) / 2, S), _px((ty - y) / 2, S), r + 1, (40, 220, 40))
        w = int(round(g * (S - 1)))
        img[S - max(1, S // 16):, : w + 1] = (240, 240, 240)
    else:  # right_wrist
        h = _px(z * 2 - 1, S)
        img[h, :] = (200, 200, 200)
        _box(img, _px(-(tx - x) / 2, S), _px((ty - y) / 2, S), r + 1, (40, 40, 230))
        _box(img, S // 2, S // 2, max(1, ee_r // 2), ee_col)
    return img
