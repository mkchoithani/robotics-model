"""Episode containers and the meson0.1 training-sample builder.

``MesonSampleBuilder.build(episode, t, rng)`` applies every sampling rule of the paper (DESIGN_NOTES §2-§3):

* history: ``cfg.history_len`` frames per view at a ``cfg.history_stride_s`` (1 s) stride, current frame last;
  frames before the episode start are masked;
* history dropout (p=0.3): all past frames of all views AND their state tokens are masked (current kept);
* rear-view dropout (p=0.3): the rear view is masked entirely (also masked when the episode has no rear camera);
* subgoal images present with p=0.25 (3 views, no rear). Real subgoal frame: p=0.25 end of the current segment,
  p=0.75 uniform 0–4 s ahead; optionally replaced by a world-model-generated subgoal (``subgoal_generator``);
* prompt: task + current subtask + metadata (binned speed, quality, per-segment mistake) + control mode, with
  PromptDropout (subtask 30% given subgoal; metadata 15% whole + 5% per field; control mode never dropped);
* FAST tokens of the normalized action chunk (offset into the top of the model vocab);
* training-time RTC delay d ~ U{0..rtc_max_delay}.

A sample is a dict of numpy arrays with exactly the per-example shapes of ``meson01.types.Observation`` / ``Batch``
plus a ``"meta"`` dict (python objects, ignored by ``collate``).
"""

from __future__ import annotations

import dataclasses
from typing import Callable, Protocol, Sequence, runtime_checkable

import numpy as np

from meson01 import prompt as P
from meson01.data import normalize as N
from meson01.tokenizer import FastTokenizer, TextTokenizer
from meson01.types import SUBGOAL_VIEW_NAMES, VIEW_NAMES

# --------------------------------------------------------------------------------------------------
# Episodes
# --------------------------------------------------------------------------------------------------


@dataclasses.dataclass
class Segment:
    start: int  # first frame (inclusive)
    end: int  # last frame + 1 (exclusive)
    subtask: str | None
    mistake: bool | None = False


@runtime_checkable
class Episode(Protocol):
    task: str
    fps: float
    quality: int | None
    control_mode: str
    segments: list[Segment]
    state: np.ndarray  # (N, S_raw) float
    actions: np.ndarray  # (N, A_raw) float; actions[t] is the command issued at step t

    @property
    def length(self) -> int: ...

    def has_view(self, view: str) -> bool: ...

    def image(self, view: str, t: int) -> np.ndarray | None:  # (H, W, 3) uint8, None if view missing
        ...


@dataclasses.dataclass
class ArrayEpisode:
    """Concrete episode. Images come either from ``images[view]`` arrays (N, H, W, 3) uint8 or lazily from
    ``image_fn(view, t)``."""

    task: str
    state: np.ndarray
    actions: np.ndarray
    segments: list[Segment]
    fps: float = 50.0
    quality: int | None = None
    control_mode: str = "joint"
    views: tuple[str, ...] = VIEW_NAMES
    images: dict[str, np.ndarray] | None = None
    image_fn: Callable[[str, int], np.ndarray] | None = None

    @property
    def length(self) -> int:
        return int(self.actions.shape[0])

    def has_view(self, view: str) -> bool:
        return view in self.views

    def image(self, view: str, t: int) -> np.ndarray | None:
        if view not in self.views:
            return None
        if self.images is not None and view in self.images:
            return self.images[view][t]
        if self.image_fn is not None:
            return self.image_fn(view, t)
        return None

    def segment_at(self, t: int) -> Segment | None:
        return segment_at(self, t)


def segment_at(episode: Episode, t: int) -> Segment | None:
    for s in episode.segments:
        if s.start <= t < s.end:
            return s
    return None


class EpisodeDataset(Protocol):
    def __len__(self) -> int: ...

    def episode(self, i: int) -> Episode: ...


def task_episode_lengths(dataset: EpisodeDataset, task: str | None = None) -> list[int]:
    """Episode lengths (optionally for one task), for ``prompt.test_time_metadata``."""
    fn = getattr(dataset, "episode_lengths", None)
    if fn is not None:
        return list(fn(task))
    out = []
    for i in range(len(dataset)):
        ep = dataset.episode(i)
        if task is None or ep.task == task:
            out.append(ep.length)
    return out


def compute_dataset_norm_stats(dataset: EpisodeDataset, max_episodes: int | None = None) -> dict[str, N.NormStats]:
    n = len(dataset) if max_episodes is None else min(len(dataset), max_episodes)
    eps = [dataset.episode(i) for i in range(n)]
    return N.compute_norm_stats({"state": [e.state for e in eps], "actions": [e.actions for e in eps]})


# --------------------------------------------------------------------------------------------------
# Sample builder
# --------------------------------------------------------------------------------------------------

# (current subgoal-view images (G,3,H,W) float32 in [-1,1], subtask, metadata) -> generated (G,3,H,W)
SubgoalGenerator = Callable[[np.ndarray, "str | None", "P.EpisodeMetadata | None"], np.ndarray]


@dataclasses.dataclass
class Tokenizers:
    text: TextTokenizer
    fast: FastTokenizer | None = None


def make_tokenizers(cfg, text_model_path: str | None = None, fast_backend: str = "dct") -> Tokenizers:
    return Tokenizers(
        text=TextTokenizer.from_config(cfg, model_path=text_model_path),
        fast=FastTokenizer.from_config(cfg, backend=fast_backend),
    )


def to_model_image(img: np.ndarray | None, size: int) -> np.ndarray:
    """(H, W, 3) uint8 (or float in [0,1]) -> (3, size, size) float32 in [-1, 1]; nearest resize."""
    if img is None:
        return np.zeros((3, size, size), dtype=np.float32)
    img = np.asarray(img)
    h, w = img.shape[:2]
    if (h, w) != (size, size):
        ys = (np.arange(size) * h // size).clip(0, h - 1)
        xs = (np.arange(size) * w // size).clip(0, w - 1)
        img = img[ys][:, xs]
    x = img.astype(np.float32)
    x = x / 127.5 - 1.0 if img.dtype == np.uint8 else x * 2.0 - 1.0
    return np.ascontiguousarray(x.transpose(2, 0, 1))


class MesonSampleBuilder:
    def __init__(
        self,
        cfg,
        tokenizers: Tokenizers,
        norm_stats: dict[str, N.NormStats] | None = None,
        *,
        train: bool = True,
        use_quantile_norm: bool = True,
        subgoal_generator: SubgoalGenerator | None = None,
        p_generated_subgoal: float = 0.5,
        include_fast: bool = True,
        view_names: Sequence[str] = VIEW_NAMES,
        subgoal_view_names: Sequence[str] = SUBGOAL_VIEW_NAMES,
    ):
        self.cfg = cfg
        self.tok = tokenizers
        self.norm_stats = norm_stats
        self.train = train
        self.use_quantile_norm = use_quantile_norm
        self.subgoal_generator = subgoal_generator
        self.p_generated_subgoal = float(p_generated_subgoal)
        self.include_fast = include_fast and tokenizers.fast is not None
        self.view_names = tuple(view_names)
        self.subgoal_view_names = tuple(subgoal_view_names)
        assert len(self.view_names) == cfg.num_views and len(self.subgoal_view_names) == cfg.num_subgoal_views
        self.prompt_dropout = P.PromptDropout(cfg, enabled=train)
        self.image_size = cfg.vision.image_size

    # -- pieces ---------------------------------------------------------------------------------------
    def base_prompt(self, episode: Episode, t: int) -> P.Prompt:
        seg = segment_at(episode, t)
        meta = P.EpisodeMetadata(
            speed=P.bin_speed(episode.length, self.cfg.speed_bin),
            quality=None if episode.quality is None else int(episode.quality),
            mistake=None if seg is None or seg.mistake is None else bool(seg.mistake),
        )
        return P.Prompt(task=episode.task, subtask=None if seg is None else seg.subtask, metadata=meta,
                        control_mode=episode.control_mode)  # type: ignore[arg-type]

    def _state(self, x: np.ndarray) -> np.ndarray:
        s = None if self.norm_stats is None else self.norm_stats.get("state")
        return N.normalize_and_pad(x, s, self.cfg.state_dim, self.use_quantile_norm)

    def _actions(self, x: np.ndarray) -> np.ndarray:
        s = None if self.norm_stats is None else self.norm_stats.get("actions")
        return N.normalize_and_pad(x, s, self.cfg.action_dim, self.use_quantile_norm)

    def _observation(self, episode: Episode, t: int, rng: np.random.Generator, out: dict, meta: dict) -> None:
        cfg = self.cfg
        V, T, S = cfg.num_views, cfg.history_len, self.image_size
        stride = P.history_stride_steps(cfg, episode.fps)
        idx, frame_valid = P.sample_history_indices(t, T, stride)
        drop_history = self.train and rng.random() < cfg.p_drop_history
        drop_rear = self.train and rng.random() < cfg.p_drop_rear_view
        if drop_history:
            frame_valid = frame_valid.copy()
            frame_valid[:-1] = False
        images = np.zeros((V, T, 3, S, S), dtype=np.float32)
        image_mask = np.zeros((V, T), dtype=bool)
        for v, name in enumerate(self.view_names):
            if not episode.has_view(name) or (name == "rear" and drop_rear):
                continue
            for k in range(T):
                if frame_valid[k]:
                    img = episode.image(name, int(idx[k]))
                    if img is not None:
                        images[v, k] = to_model_image(img, S)
                        image_mask[v, k] = True
        state = self._state(np.asarray(episode.state)[idx])
        state[~frame_valid] = 0.0
        out.update(images=images, image_mask=image_mask, state=state, state_mask=frame_valid.astype(bool))
        meta.update(history_idx=idx, drop_history=bool(drop_history), drop_rear=bool(drop_rear))

    def _subgoal(self, episode: Episode, t: int, has_subgoal: bool, prompt: P.Prompt, rng, out: dict, meta: dict,
                 use_generated: bool | None) -> None:
        G, S = self.cfg.num_subgoal_views, self.image_size
        sub = np.zeros((G, 3, S, S), dtype=np.float32)
        sub_mask = np.zeros(G, dtype=bool)
        meta.update(subgoal_index=None, subgoal_source=None)
        if has_subgoal:
            if use_generated is None:
                use_generated = self.subgoal_generator is not None and rng.random() < self.p_generated_subgoal
            if use_generated:
                if self.subgoal_generator is None:
                    raise ValueError("use_generated_subgoal=True but no subgoal_generator was given")
                cur = np.stack([to_model_image(episode.image(n, t), S) for n in self.subgoal_view_names])
                sub = np.asarray(self.subgoal_generator(cur, prompt.subtask, prompt.metadata), dtype=np.float32)
                sub_mask = np.array([episode.has_view(n) for n in self.subgoal_view_names])
                meta.update(subgoal_source="generated")
            else:
                seg = segment_at(episode, t)
                seg_last = (seg.end - 1) if seg is not None else episode.length - 1
                gi = P.sample_subgoal_index(t, seg_last, episode.fps, rng, ep_end=episode.length - 1)
                for g, name in enumerate(self.subgoal_view_names):
                    img = episode.image(name, gi)
                    if img is not None:
                        sub[g] = to_model_image(img, S)
                        sub_mask[g] = True
                meta.update(subgoal_index=gi, subgoal_source="real")
            sub[~sub_mask] = 0.0
        out.update(subgoal_images=sub, subgoal_mask=sub_mask)

    def _action_chunk(self, episode: Episode, t: int, rng, out: dict) -> None:
        cfg = self.cfg
        H = cfg.action_horizon
        n = episode.length
        idx = np.arange(t, t + H)
        action_mask = idx < n
        acts = np.asarray(episode.actions)[np.minimum(idx, n - 1)]  # pad with last action
        actions = self._actions(acts)
        out.update(actions=actions, action_mask=action_mask)
        if self.include_fast:
            fast, fast_mask = self.tok.fast.tokenize(actions, cfg.vocab_size, cfg.max_fast_len)
        else:
            fast = np.zeros(cfg.max_fast_len, dtype=np.int64)
            fast_mask = np.zeros(cfg.max_fast_len, dtype=bool)
        out.update(fast_tokens=fast, fast_mask=fast_mask)
        out["rtc_delay"] = np.int64(P.sample_rtc_delay(cfg, rng) if self.train else 0)

    # -- public -----------------------------------------------------------------------------------------
    def build(
        self,
        episode: Episode,
        t: int,
        rng: np.random.Generator,
        *,
        prompt_override: P.Prompt | None = None,
        has_subgoal: bool | None = None,
        use_generated_subgoal: bool | None = None,
    ) -> dict:
        """One low-level (action) training sample. ``has_subgoal`` / ``use_generated_subgoal`` override the
        random draws (e.g. to force world-model subgoals)."""
        if not 0 <= t < episode.length:
            raise IndexError(f"t={t} outside episode of length {episode.length}")
        out: dict = {}
        meta: dict = {}
        self._observation(episode, t, rng, out, meta)
        if has_subgoal is None:
            has_subgoal = P.sample_has_subgoal(self.cfg, rng) if self.train else False
        base = prompt_override or self.base_prompt(episode, t)
        prompt = self.prompt_dropout(base, has_subgoal, rng)
        self._subgoal(episode, t, has_subgoal, prompt, rng, out, meta, use_generated_subgoal)
        text = P.format_prompt(prompt)
        tokens, token_mask, loss_mask = self.tok.text.tokenize_prompt(text, self.cfg.max_text_len)
        out.update(tokens=tokens, token_mask=token_mask, token_loss_mask=loss_mask)
        self._action_chunk(episode, t, rng, out)
        meta.update(prompt=prompt, text=text, has_subgoal=bool(has_subgoal), t=int(t))
        out["meta"] = meta
        return out

    def build_high_level(self, episode: Episode, t: int, rng: np.random.Generator) -> dict:
        """High-level-policy sample: obs + task + past subtasks -> next (current) subtask as LM target.

        tokens = ``[BOS] format_high_level_prompt(...) target [EOS]`` with ``token_loss_mask`` on the target;
        no subgoal, no FAST, ``action_mask`` all False (no flow loss)."""
        out: dict = {}
        meta: dict = {}
        self._observation(episode, t, rng, out, meta)
        seg = segment_at(episode, t)
        past = [s.subtask for s in episode.segments if s.end <= t and s.subtask]
        target = seg.subtask if seg is not None and seg.subtask else "done"
        text = P.format_high_level_prompt(episode.task, past)
        tokens, token_mask, loss_mask = self.tok.text.tokenize_prompt(
            text, self.cfg.max_text_len, target=P.high_level_target(target))
        out.update(tokens=tokens, token_mask=token_mask, token_loss_mask=loss_mask)
        G, S = self.cfg.num_subgoal_views, self.image_size
        out.update(subgoal_images=np.zeros((G, 3, S, S), np.float32), subgoal_mask=np.zeros(G, bool))
        H = self.cfg.action_horizon
        out.update(
            actions=np.zeros((H, self.cfg.action_dim), np.float32), action_mask=np.zeros(H, bool),
            fast_tokens=np.zeros(self.cfg.max_fast_len, np.int64), fast_mask=np.zeros(self.cfg.max_fast_len, bool),
            rtc_delay=np.int64(0),
        )
        meta.update(text=text, target=target, t=int(t), high_level=True)
        out["meta"] = meta
        return out


class MesonDataset:
    """Map-style dataset (usable with ``torch.utils.data.DataLoader`` + ``collate``) that deterministically
    samples ``(episode, t)`` from index ``i``: rng = default_rng((seed, epoch, i)). ``p_high_level`` mixes in
    high-level subtask-prediction samples."""

    def __init__(self, episodes: EpisodeDataset, builder: MesonSampleBuilder, num_samples: int = 10_000,
                 seed: int = 0, p_high_level: float = 0.0):
        self.episodes, self.builder = episodes, builder
        self.num_samples, self.seed, self.p_high_level = num_samples, seed, p_high_level
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, i: int) -> dict:
        rng = np.random.default_rng((self.seed, self.epoch, int(i)))
        ep = self.episodes.episode(int(rng.integers(len(self.episodes))))
        t = int(rng.integers(ep.length))
        if self.p_high_level > 0 and rng.random() < self.p_high_level:
            return self.builder.build_high_level(ep, t, rng)
        return self.builder.build(ep, t, rng)
