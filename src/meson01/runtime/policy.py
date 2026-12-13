"""openpi-like ``Policy``: raw robot dict -> transforms -> ``model.sample_actions`` -> unnormalize -> dict.

Raw observation dict accepted by ``Policy.infer`` (all numpy; images uint8 HWC or float CHW in [-1, 1]):
  "images":          {view_name: (H,W,3) or (T,H,W,3) [or CHW variants]} with view names from ``VIEW_NAMES``,
                     or an array (V, [T,] ...) in VIEW_NAMES order. Missing views are masked.
  "image_mask":      optional (V,) / (V,T) bool (only with array images)
  "state":           (S,) or (T, S) raw proprioception (history frames oldest -> current)
  "prompt" | "task": task string;  optional "subtask", "speed", "quality", "mistake", "control_mode"
  "subgoal_images":  optional {view_name: image} / array (G, ...) for front/left/right wrist
  "action_prefix":   optional (d, A) raw actions already committed (client-side real-time chunking)
  "cfg_beta":        optional float, enables metadata CFG for this call
Output: {"actions": (H, A_out) float32, "policy_timing": {"infer_ms": ...}} (+ "server_timing" added by server).

``ObservationBuilder`` (also used by ``MesonRuntime``) turns *canonical* obs (images already (V,T,3,H,W) in [-1, 1],
state normalized) + a prompt + optional subgoal images into a ``meson01.types.Observation`` with batch size 1.
"""

from __future__ import annotations

import dataclasses
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from meson01.config import MesonConfig
from meson01.types import SUBGOAL_VIEW_NAMES, VIEW_NAMES, Observation

Transform = Callable[[dict], dict]


# ---------------------------------------------------------------------------------------------------------------- prompt
def make_prompt(task: str, subtask: str | None = None, metadata: Any | None = None, control_mode: str = "joint") -> Any:
    """``meson01.prompt.Prompt`` if available, else a field-compatible dataclass."""
    try:
        from meson01.prompt import Prompt  # noqa: PLC0415

        return Prompt(task=task, subtask=subtask, metadata=metadata, control_mode=control_mode)
    except Exception:
        return _FallbackPrompt(task=task, subtask=subtask, metadata=metadata, control_mode=control_mode)


@dataclasses.dataclass
class _FallbackPrompt:
    task: str
    subtask: str | None = None
    metadata: Any | None = None
    control_mode: str = "joint"


def _fallback_format(p: Any) -> str:
    parts = [f"Task: {p.task}."]
    if p.subtask:
        parts.append(f"Subtask: {p.subtask}.")
    m = p.metadata
    if m is not None:
        if m.speed is not None:
            parts.append(f"Speed: {m.speed}.")
        if m.quality is not None:
            parts.append(f"Quality: {m.quality}.")
        if m.mistake is not None:
            parts.append(f"Mistake: {str(bool(m.mistake)).lower()}.")
    parts.append(f"Control Mode: {p.control_mode}.")
    return " ".join(parts)


def prompt_to_text(prompt: Any) -> str:
    if isinstance(prompt, str):
        return prompt
    try:
        from meson01.prompt import format_prompt  # noqa: PLC0415

        return format_prompt(prompt)
    except ImportError:
        return _fallback_format(prompt)


def tokenize_text(tokenizer: Any, text: str, max_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    """-> (tokens Long[max_len], mask Bool[max_len]). Uses ``tokenizer.tokenize_prompt`` if present, else ``encode``.
    ``tokenizer=None`` falls back to UTF-8 bytes (ids 3..258; only valid for small test vocabularies)."""
    if tokenizer is not None and hasattr(tokenizer, "tokenize_prompt"):
        out = tokenizer.tokenize_prompt(text, max_len)
        toks = torch.as_tensor(np.asarray(out[0]), dtype=torch.long).reshape(-1)[:max_len]
        mask = torch.as_tensor(np.asarray(out[1]), dtype=torch.bool).reshape(-1)[:max_len]
        if toks.numel() < max_len:
            toks = F.pad(toks, (0, max_len - toks.numel()))
            mask = F.pad(mask, (0, max_len - mask.numel()))
        return toks, mask
    if tokenizer is None:
        from meson01.world_model.base import byte_tokenize  # noqa: PLC0415

        t, m = byte_tokenize([text], max_len)
        return t[0], m[0]
    ids = list(tokenizer.encode(text))[:max_len]
    toks = torch.zeros(max_len, dtype=torch.long)
    mask = torch.zeros(max_len, dtype=torch.bool)
    toks[: len(ids)] = torch.tensor(ids, dtype=torch.long)
    mask[: len(ids)] = True
    return toks, mask


def speed_from_episode_lengths(lengths: Sequence[int], percentile: float = 15.0, bin_size: int = 500) -> int:
    """Paper test-time Speed metadata: 15th percentile of the task's episode lengths, binned to ``bin_size``."""
    if len(lengths) == 0:
        raise ValueError("need at least one episode length")
    v = float(np.percentile(np.asarray(lengths, dtype=np.float64), percentile))
    try:
        from meson01.prompt import bin_speed  # noqa: PLC0415

        return int(bin_speed(int(round(v)), bin_size))
    except ImportError:
        return int(np.floor(v / bin_size + 0.5) * bin_size)


def steering_metadata(episode_lengths: Sequence[int] | None = None, speed: int | None = None, bin_size: int = 500):
    """EpisodeMetadata(speed=15th-pct, quality=5, mistake=False) — the paper's steering metadata."""
    from meson01.world_model.base import make_metadata  # noqa: PLC0415

    if speed is None and episode_lengths is not None:
        speed = speed_from_episode_lengths(episode_lengths, bin_size=bin_size)
    return make_metadata(speed=speed, quality=5, mistake=False)


# ---------------------------------------------------------------------------------------------------------------- images
def to_model_image(img: Any, size: int) -> torch.Tensor:
    """(..., H, W, 3) uint8/float or (..., 3, H, W) -> float32 (..., 3, size, size) in [-1, 1].

    openpi-style resize-with-pad (keep aspect ratio, pad with -1 = black)."""
    x = torch.from_numpy(np.array(img)) if not isinstance(img, torch.Tensor) else img
    is_uint8 = x.dtype == torch.uint8
    if x.shape[-1] == 3 and x.shape[-3] != 3:
        x = x.movedim(-1, -3)
    x = x.float()
    if is_uint8:
        x = x / 127.5 - 1.0
    lead = x.shape[:-3]
    x = x.reshape(-1, 3, *x.shape[-2:])
    h, w = x.shape[-2:]
    if (h, w) != (size, size):
        scale = size / max(h, w)
        nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
        x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False, antialias=True)
        ph, pw = size - nh, size - nw
        x = F.pad(x, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2), value=-1.0)
    return x.clamp(-1, 1).reshape(*lead, 3, size, size)


def _stack_views(images: Any, names: Sequence[str], size: int, T: int | None) -> tuple[torch.Tensor, torch.Tensor]:
    """dict/array of views -> (V, T, 3, s, s), mask (V, T); T=None -> (V, 3, s, s), mask (V,)."""
    V = len(names)
    shape = (V, 3, size, size) if T is None else (V, T, 3, size, size)
    out = torch.full(shape, -1.0)
    mask = torch.zeros(shape[: 1 if T is None else 2], dtype=torch.bool)
    if isinstance(images, Mapping):
        items = [(i, images.get(n)) for i, n in enumerate(names)]
    else:
        items = list(enumerate(images))[:V]
    for i, im in items:
        if im is None:
            continue
        x = to_model_image(im, size)
        if T is None:
            out[i] = x.reshape(-1, 3, size, size)[-1]
            mask[i] = True
        else:
            x = x.reshape(-1, 3, size, size)[-T:]  # keep the last T frames, current = last
            out[i, T - x.shape[0]:] = x
            mask[i, T - x.shape[0]:] = True
    return out, mask


# ---------------------------------------------------------------------------------------------------- normalization
def normalize(x: np.ndarray, stats: Mapping[str, Any] | None, use_quantiles: bool = True) -> np.ndarray:
    if stats is None:
        return x
    d = x.shape[-1]
    if use_quantiles and "q01" in stats:
        lo, hi = np.asarray(stats["q01"])[..., :d], np.asarray(stats["q99"])[..., :d]
        return (x - lo) / (hi - lo + 1e-6) * 2.0 - 1.0
    return (x - np.asarray(stats["mean"])[..., :d]) / (np.asarray(stats["std"])[..., :d] + 1e-6)


def unnormalize(x: np.ndarray, stats: Mapping[str, Any] | None, use_quantiles: bool = True) -> np.ndarray:
    if stats is None:
        return x
    d = x.shape[-1]
    if use_quantiles and "q01" in stats:
        lo, hi = np.asarray(stats["q01"])[..., :d], np.asarray(stats["q99"])[..., :d]
        return (x + 1.0) / 2.0 * (hi - lo + 1e-6) + lo
    return x * (np.asarray(stats["std"])[..., :d] + 1e-6) + np.asarray(stats["mean"])[..., :d]


def pad_last(x: np.ndarray, dim: int) -> np.ndarray:
    if x.shape[-1] > dim:
        raise ValueError(f"dim {x.shape[-1]} > padded dim {dim}")
    return np.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, dim - x.shape[-1])])


# --------------------------------------------------------------------------------------------- observation builder
class ObservationBuilder:
    """Canonical obs dict + prompt (+ subgoal) -> ``Observation`` (B=1).

    canonical obs: "images" (V,T,3,H,W) | (V,3,H,W) in [-1, 1] (uint8 HWC also accepted), optional "image_mask",
    "state" (S,) | (T,S) already normalized.
    """

    def __init__(self, cfg: MesonConfig, tokenizer: Any | None = None):
        self.cfg = cfg
        self.tokenizer = tokenizer

    def images(self, raw: Mapping[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        imgs = raw["images"]
        if isinstance(imgs, Mapping):
            return _stack_views(imgs, VIEW_NAMES[: cfg.num_views], cfg.vision.image_size, cfg.history_len)
        x = torch.as_tensor(np.asarray(imgs)) if not isinstance(imgs, torch.Tensor) else imgs
        if x.ndim == 4:
            x = x.unsqueeze(1)  # (V, [3,]H, W[,3]) -> (V, 1, ...)
        V, T = x.shape[:2]
        x = to_model_image(x, cfg.vision.image_size)
        out = torch.full((cfg.num_views, cfg.history_len, 3, cfg.vision.image_size, cfg.vision.image_size), -1.0)
        mask = torch.zeros((cfg.num_views, cfg.history_len), dtype=torch.bool)
        T_ = min(T, cfg.history_len)
        V_ = min(V, cfg.num_views)
        out[:V_, cfg.history_len - T_:] = x[:V_, T - T_:]
        given = raw.get("image_mask")
        m = torch.ones((V, T), dtype=torch.bool) if given is None else torch.as_tensor(np.asarray(given), dtype=torch.bool)
        if m.ndim == 1:
            m = m[:, None].expand(V, T)
        mask[:V_, cfg.history_len - T_:] = m[:V_, T - T_:]
        return out, mask

    def state(self, raw: Mapping[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        s = np.asarray(raw["state"], dtype=np.float32)
        if s.ndim == 1:
            s = s[None]
        s = pad_last(s, cfg.state_dim)[-cfg.history_len:]
        out = torch.zeros((cfg.history_len, cfg.state_dim))
        mask = torch.zeros(cfg.history_len, dtype=torch.bool)
        out[cfg.history_len - len(s):] = torch.from_numpy(s)
        mask[cfg.history_len - len(s):] = True
        return out, mask

    def subgoal_context(self, raw: Mapping[str, Any]) -> torch.Tensor:
        """Current frames of the subgoal views (front, left wrist, right wrist): (1, G, 3, s, s) for the world model."""
        imgs, _ = self.images(raw)
        return imgs[: self.cfg.num_subgoal_views, -1][None]

    def __call__(self, raw: Mapping[str, Any], prompt: Any, subgoal: torch.Tensor | None = None) -> Observation:
        cfg = self.cfg
        imgs, img_mask = self.images(raw)
        state, state_mask = self.state(raw)
        toks, tmask = tokenize_text(self.tokenizer, prompt_to_text(prompt), cfg.max_text_len)
        G, s = cfg.num_subgoal_views, cfg.vision.image_size
        sg = torch.full((G, 3, s, s), -1.0)
        sg_mask = torch.zeros(G, dtype=torch.bool)
        if subgoal is not None:
            if isinstance(subgoal, Mapping):
                sg, sg_mask = _stack_views(subgoal, SUBGOAL_VIEW_NAMES[:G], s, None)
            else:
                x = to_model_image(subgoal, s).reshape(-1, 3, s, s)[:G]
                sg[: len(x)] = x
                sg_mask[: len(x)] = True
        return Observation(
            images=imgs[None], image_mask=img_mask[None], state=state[None], state_mask=state_mask[None],
            tokens=toks[None], token_mask=tmask[None], subgoal_images=sg[None], subgoal_mask=sg_mask[None],
        )


# ----------------------------------------------------------------------------------------------------------- policy
class Policy:
    """Same ``infer(obs) -> dict`` API as openpi's ``Policy``; wraps any model with ``sample_actions``."""

    def __init__(
        self,
        model: Any,
        cfg: MesonConfig,
        *,
        tokenizer: Any | None = None,
        norm_stats: Mapping[str, Mapping[str, Any]] | None = None,
        use_quantiles: bool = True,
        input_transforms: Sequence[Transform] = (),
        output_transforms: Sequence[Transform] = (),
        output_action_dim: int | None = None,
        default_metadata: Any | None = None,
        default_control_mode: str = "joint",
        sample_kwargs: Mapping[str, Any] | None = None,
        device: str | torch.device | None = None,
        metadata: Mapping[str, Any] | None = None,
    ):
        self.model = model
        self.cfg = cfg
        self.builder = ObservationBuilder(cfg, tokenizer)
        self.norm_stats = dict(norm_stats or {})
        self.use_quantiles = use_quantiles
        self.input_transforms = list(input_transforms)
        self.output_transforms = list(output_transforms)
        self.output_action_dim = output_action_dim
        self.default_metadata = default_metadata if default_metadata is not None else steering_metadata()
        self.default_control_mode = default_control_mode
        self.sample_kwargs = dict(sample_kwargs or {})
        self.device = torch.device(device) if device is not None else _model_device(model)
        self._metadata = dict(metadata or {})

    @property
    def metadata(self) -> dict:
        return self._metadata

    def _prompt(self, obs: Mapping[str, Any], drop_metadata: bool = False) -> Any:
        from meson01.world_model.base import make_metadata  # noqa: PLC0415

        md = self.default_metadata
        if any(k in obs for k in ("speed", "quality", "mistake")):
            g = lambda k, d: obs[k] if k in obs else d  # noqa: E731
            md = make_metadata(
                speed=None if g("speed", md.speed) is None else int(g("speed", md.speed)),
                quality=None if g("quality", md.quality) is None else int(g("quality", md.quality)),
                mistake=None if g("mistake", md.mistake) is None else bool(g("mistake", md.mistake)),
            )
        task = obs.get("prompt", obs.get("task", ""))
        task = task.decode() if isinstance(task, bytes) else str(task)
        sub = obs.get("subtask")
        sub = sub.decode() if isinstance(sub, bytes) else sub
        return make_prompt(task, None if sub is None else str(sub), None if drop_metadata else md,
                           str(obs.get("control_mode", self.default_control_mode)))

    def infer(self, obs: dict) -> dict:
        t0 = time.monotonic()
        obs = dict(obs)
        for tf in self.input_transforms:
            obs = tf(obs)
        cfg = self.cfg
        canon = {"images": obs["images"], "image_mask": obs.get("image_mask")}
        state = np.asarray(obs["state"], dtype=np.float32)
        canon["state"] = normalize(state, self.norm_stats.get("state"), self.use_quantiles)
        prompt = self._prompt(obs)
        model_obs = self.builder(canon, prompt, obs.get("subgoal_images")).to(self.device)

        kwargs = dict(self.sample_kwargs)
        beta = obs.get("cfg_beta", kwargs.pop("cfg_beta", None))
        if beta is not None:
            kwargs["cfg_beta"] = float(beta)
            kwargs["uncond_obs"] = self.builder(canon, self._prompt(obs, drop_metadata=True),
                                                obs.get("subgoal_images")).to(self.device)
        prefix = obs.get("action_prefix")
        if prefix is not None and len(prefix) > 0:
            p = normalize(np.asarray(prefix, dtype=np.float32), self.norm_stats.get("actions"), self.use_quantiles)
            p = pad_last(p, cfg.action_dim)
            kwargs["action_prefix"] = torch.from_numpy(p)[None].to(self.device)
            kwargs["prefix_len"] = torch.tensor([p.shape[0]], device=self.device)

        t1 = time.monotonic()
        actions = self.model.sample_actions(model_obs, **kwargs)
        t2 = time.monotonic()
        actions = actions[0].detach().float().cpu().numpy()
        out_dim = self.output_action_dim
        if out_dim is None and "actions" in self.norm_stats:
            out_dim = len(np.asarray(self.norm_stats["actions"].get("q01", self.norm_stats["actions"].get("mean"))))
        if out_dim is not None:
            actions = actions[..., :out_dim]
        actions = unnormalize(actions, self.norm_stats.get("actions"), self.use_quantiles)
        out = {"actions": actions.astype(np.float32), "state": state}
        for tf in self.output_transforms:
            out = tf(out)
        out["policy_timing"] = {"infer_ms": (t2 - t1) * 1000, "total_ms": (time.monotonic() - t0) * 1000}
        return out

    def reset(self) -> None:
        pass


def _model_device(model: Any) -> torch.device:
    try:
        return next(model.parameters()).device
    except (AttributeError, StopIteration, TypeError):
        return torch.device("cpu")
