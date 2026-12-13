"""High-level policies producing the subtask instruction ^l_t (paper Sec. 3 / Algorithm 1).

* ``ScriptedCoach``     – a human "coach" / fixed script: list of subtasks advanced by step count or by an external call.
* ``ModelHighLevelPolicy`` – the VLA itself (same architecture, fine-tuned to map obs + task + past subtasks to the
  next subtask) decoding text with ``model.generate_text``.
"""

from __future__ import annotations

import dataclasses
import threading
from typing import Any, Callable, Protocol, Sequence, runtime_checkable

import torch


@runtime_checkable
class HighLevelPolicy(Protocol):
    def next_subtask(self, obs: Any, task: str, history: list[str]) -> str: ...


class ScriptedCoach:
    """Returns subtasks from a fixed list.

    The current index is ``max(manual_index, step // steps_per_subtask)`` (clipped to the list). The runtime calls
    ``notify_step(step)`` every control step; humans/tests call ``advance()`` or ``set_subtask(text)`` at any time
    (thread-safe). ``set_subtask`` overrides the script until the next ``advance``.
    """

    def __init__(self, subtasks: Sequence[str], steps_per_subtask: int | None = None):
        if not subtasks:
            raise ValueError("ScriptedCoach needs at least one subtask")
        self.subtasks = list(subtasks)
        self.steps_per_subtask = steps_per_subtask
        self._manual_index = 0
        self._step = 0
        self._override: str | None = None
        self._lock = threading.Lock()

    def notify_step(self, step: int) -> None:
        with self._lock:
            self._step = step

    def advance(self) -> None:
        with self._lock:
            self._manual_index = self._index_locked() + 1
            self._override = None

    def set_subtask(self, text: str) -> None:
        with self._lock:
            self._override = text

    def _index_locked(self) -> int:
        idx = self._manual_index
        if self.steps_per_subtask:
            idx = max(idx, self._step // self.steps_per_subtask)
        return min(idx, len(self.subtasks) - 1)

    @property
    def index(self) -> int:
        with self._lock:
            return self._index_locked()

    def next_subtask(self, obs: Any, task: str, history: list[str]) -> str:
        with self._lock:
            return self._override if self._override is not None else self.subtasks[self._index_locked()]


def default_high_level_prompt(task: str, history: list[str]) -> str:
    """Prompt for subtask prediction (``meson01.prompt.format_high_level_prompt`` — the training format — if present)."""
    try:
        from meson01.prompt import format_high_level_prompt  # noqa: PLC0415

        return format_high_level_prompt(task, history)
    except ImportError:
        prev = "; ".join(history) if history else "none"
        return f"Task: {task}. Past subtasks: {prev}. Next subtask:"


def parse_subtask(text: str) -> str:
    try:
        from meson01.prompt import parse_high_level_output  # noqa: PLC0415

        return parse_high_level_output(text)
    except ImportError:
        return text.strip().split("\n")[0].split(".")[0].strip()


class ModelHighLevelPolicy:
    """Decodes the next subtask with ``model.generate_text(obs, max_new_tokens) -> list[list[int]]``.

    Model input: ``obs_builder(raw_obs, prompt_text, None)`` (e.g. the runtime's ``ObservationBuilder``) if given;
    else ``obs_fn(raw_obs, prompt_tokens Long[1,L], prompt_mask Bool[1,L])``; else ``raw_obs`` must already be an
    ``Observation`` (B=1) whose tokens are replaced.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        max_text_len: int = 48,
        max_new_tokens: int = 24,
        obs_fn: Callable[[Any, torch.Tensor, torch.Tensor], Any] | None = None,
        obs_builder: Callable[[Any, str, Any], Any] | None = None,
        prompt_fn: Callable[[str, list[str]], str] = default_high_level_prompt,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.max_text_len = max_text_len
        self.max_new_tokens = max_new_tokens
        self.obs_fn = obs_fn
        self.obs_builder = obs_builder
        self.prompt_fn = prompt_fn

    def next_subtask(self, obs: Any, task: str, history: list[str]) -> str:
        from meson01.runtime.policy import tokenize_text  # noqa: PLC0415

        text = self.prompt_fn(task, history)
        tokens, mask = tokenize_text(self.tokenizer, text, self.max_text_len)
        tokens, mask = tokens[None], mask[None]
        if self.obs_builder is not None:
            model_obs = self.obs_builder(obs, text, None)
        elif self.obs_fn is not None:
            model_obs = self.obs_fn(obs, tokens, mask)
        else:
            if not hasattr(obs, "tokens"):
                raise TypeError("ModelHighLevelPolicy got a raw obs; pass obs_builder= or obs_fn=")
            model_obs = dataclasses.replace(obs, tokens=tokens.to(obs.tokens.device), token_mask=mask.to(obs.tokens.device),
                                            token_loss_mask=None, fast_tokens=None, fast_mask=None)
        ids = self.model.generate_text(model_obs, self.max_new_tokens)[0]
        text = parse_subtask(self.tokenizer.decode(list(ids)))
        return text or (history[-1] if history else task)
