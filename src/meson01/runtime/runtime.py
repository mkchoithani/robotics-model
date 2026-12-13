"""MesonRuntime — Algorithm 1 of the paper.

    ^l <- high-level policy / coach;  g* ~ p(g* | o_0, ^l, m);  a_{0:H} ~ pi(a | o_0, C)
    for t = 0, 1, 2, ...:
        if ^l changed or Delta (=4 s) elapsed:  g* ~ p(g* | o_t, ^l, m)          (non-blocking)
        if H_hat steps elapsed since last inference:  a ~ pi(a | o_t, C, a_prev)  (async, real-time chunking)
        execute a_t

Design
  * The caller drives the loop: ``action = runtime.step(obs)`` once per control tick (or use ``run``).
  * Subtask queries, subgoal generation and action inference are *jobs* submitted to an ``Executor``:
    ``ThreadExecutor`` runs each job kind on its own worker thread (paper: separate threads, VLA uses the latest
    available context); ``SimExecutor`` runs jobs synchronously but makes their result *visible* only after a
    configured latency on a ``SimClock`` — fully deterministic, used by tests and offline replays.
  * Real-time chunking (RTC): when a new chunk is requested at step t, the inference delay
    d = ceil(latency_estimate * control_hz) (clipped to ``rtc_max_delay`` and to the remaining actions) is
    estimated from measured latencies; the d actions of the current chunk that will execute while inference runs
    are passed to ``sample_actions(action_prefix=(1,d,A), prefix_len=[d])``. The new chunk's index 0 is step t,
    so when it arrives at step t' the runtime continues at index t' - t (the first d entries are overwritten
    with the exact prefix to guarantee a continuous action stream).
  * Prompt always carries metadata (paper test-time steering: Speed = 15th percentile of episode lengths,
    Quality = 5, Mistake = false) and the control mode; optional metadata CFG with ``cfg_beta`` (uncond = same
    prompt without metadata).
"""

from __future__ import annotations

import collections
import concurrent.futures
import dataclasses
import logging
import math
import threading
import time
from typing import Any, Callable, Mapping, Protocol, Sequence

import numpy as np
import torch

from meson01.runtime.high_level import HighLevelPolicy
from meson01.runtime.policy import make_prompt, steering_metadata

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------------------------------------ clocks
class Clock(Protocol):
    def now(self) -> float: ...


class RealClock:
    def now(self) -> float:
        return time.monotonic()


class SimClock:
    """Deterministic clock advanced explicitly: ``now() = ticks * dt + offset`` (integer ticks, no float drift)."""

    def __init__(self, dt: float = 0.02):
        self.dt = dt
        self.ticks = 0
        self.offset = 0.0

    def now(self) -> float:
        return self.ticks * self.dt + self.offset

    def tick(self, n: int = 1) -> None:
        self.ticks += n

    def advance(self, seconds: float) -> None:
        self.offset += seconds


# --------------------------------------------------------------------------------------------------------- executors
class _Job(Protocol):
    latency: float | None

    def done(self) -> bool: ...
    def result(self) -> Any: ...


class _ThreadJob:
    def __init__(self, fut: concurrent.futures.Future):
        self._fut = fut
        self.latency: float | None = None

    def done(self) -> bool:
        return self._fut.done()

    def result(self) -> Any:
        value, self.latency = self._fut.result()
        return value


class ThreadExecutor:
    """One single-worker thread pool per job kind ("subtask", "subgoal", "action")."""

    def __init__(self, clock: Clock | None = None):
        self.clock = clock or RealClock()
        self._pools: dict[str, concurrent.futures.ThreadPoolExecutor] = {}
        self._lock = threading.Lock()

    def submit(self, kind: str, fn: Callable[[], Any]) -> _ThreadJob:
        with self._lock:
            pool = self._pools.get(kind)
            if pool is None:
                pool = self._pools[kind] = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix=f"meson01-{kind}")

        def run():
            t0 = self.clock.now()
            out = fn()
            return out, self.clock.now() - t0

        return _ThreadJob(pool.submit(run))

    def shutdown(self) -> None:
        for p in self._pools.values():
            p.shutdown(wait=True, cancel_futures=True)


class _SimJob:
    def __init__(self, clock: Clock, value: Any, latency: float):
        self._clock = clock
        self._value = value
        self.latency = latency
        self.ready_at = clock.now() + latency

    def done(self) -> bool:
        return self._clock.now() >= self.ready_at - 1e-9

    def result(self) -> Any:
        return self._value


class SimExecutor:
    """Runs jobs synchronously at submit time; the result becomes visible ``latency[kind]`` seconds later on the
    (simulated) clock. ``latency`` values may be floats or zero-arg callables (for jittered latencies)."""

    def __init__(self, clock: Clock, latency: Mapping[str, float | Callable[[], float]] | None = None):
        self.clock = clock
        self.latency = dict(latency or {})

    def submit(self, kind: str, fn: Callable[[], Any]) -> _SimJob:
        lat = self.latency.get(kind, 0.0)
        lat = float(lat() if callable(lat) else lat)
        return _SimJob(self.clock, fn(), lat)

    def shutdown(self) -> None:
        pass


# ------------------------------------------------------------------------------------------------------------ config
@dataclasses.dataclass
class RuntimeConfig:
    control_hz: float = 50.0
    action_horizon: int = 50  # H
    execute_horizon: int = 25  # H_hat: request a new chunk every H_hat steps
    subgoal_refresh_s: float = 4.0  # Delta
    subtask_period_s: float = 0.5  # [impl] how often the high-level policy is queried
    rtc: bool = True
    rtc_max_delay: int = 12
    initial_latency_s: float = 0.0  # latency estimate before any measurement
    latency_window: int = 5  # estimate = max of the last N measured latencies (conservative)
    cfg_beta: float | None = None  # metadata CFG (paper beta in {1.3, 1.7, 2.2}); None = off
    control_mode: str = "joint"
    num_denoise_steps: int | None = None
    drop_stale_subgoal: bool = False  # True: hide the subgoal while it belongs to an older subtask

    @classmethod
    def from_model_config(cfg_cls, cfg: Any, **overrides) -> "RuntimeConfig":
        base = dict(
            control_hz=cfg.control_hz, action_horizon=cfg.action_horizon, execute_horizon=cfg.execute_horizon,
            subgoal_refresh_s=cfg.subgoal_refresh_s, rtc_max_delay=cfg.rtc_max_delay,
            num_denoise_steps=cfg.num_denoise_steps,
        )
        base.update(overrides)
        return cfg_cls(**base)


ObsBuilder = Callable[[Any, Any, "torch.Tensor | None"], Any]  # (raw_obs, prompt, subgoal[G,3,H,W]|None) -> Observation


# ----------------------------------------------------------------------------------------------------------- runtime
class MesonRuntime:
    def __init__(
        self,
        model: Any,
        task: str,
        *,
        obs_builder: ObsBuilder,
        config: RuntimeConfig | None = None,
        high_level: HighLevelPolicy | None = None,
        world_model: Any | None = None,
        subgoal_context_fn: Callable[[Any], torch.Tensor] | None = None,
        metadata: Any | None = None,
        episode_lengths: Sequence[int] | None = None,
        clock: Clock | None = None,
        executor: Any | None = None,
        action_postprocess: Callable[[np.ndarray], np.ndarray] | None = None,
    ):
        self.model = model
        self.task = task
        self.cfg = config or RuntimeConfig()
        assert self.cfg.execute_horizon <= self.cfg.action_horizon
        self.obs_builder = obs_builder
        self.high_level = high_level
        self.world_model = world_model
        if subgoal_context_fn is None and world_model is not None:
            subgoal_context_fn = getattr(obs_builder, "subgoal_context", None)
            if subgoal_context_fn is None:
                raise ValueError("world_model given but no subgoal_context_fn (raw obs -> Tensor[1,G,3,H,W])")
        self.subgoal_context_fn = subgoal_context_fn
        self.metadata = metadata if metadata is not None else steering_metadata(episode_lengths)
        if getattr(self.metadata, "speed", None) is None:
            logger.warning("Runtime metadata has no speed; pass episode_lengths= (15th percentile) or metadata=")
        self.clock = clock or RealClock()
        self.executor = executor or ThreadExecutor(self.clock)
        self.action_postprocess = action_postprocess
        self.reset()

    # -------------------------------------------------------------------------------------------------- state
    def reset(self) -> None:
        self.t = 0
        self.started = False
        self.subtask: str | None = None
        self.subtask_history: list[str] = []
        self.subgoal: torch.Tensor | None = None
        self.subgoal_subtask: str | None = None
        self.chunk: np.ndarray | None = None  # (H, A) model-space actions
        self.chunk_start = 0  # global step of chunk[0]
        self.underruns = 0
        self._latencies: collections.deque[float] = collections.deque(maxlen=self.cfg.latency_window)
        self._subtask_job = self._subgoal_job = self._action_job = None
        self._subtask_dirty = False
        self._last_subtask_query = -math.inf
        self._last_subgoal_request = -math.inf
        self._last_infer_step = 0
        # Logs (for tests / diagnostics).
        self.subtask_log: list[tuple[int, str]] = []  # (step, new subtask)
        self.subgoal_log: list[dict] = []  # request_step, time, subtask, reason, arrive_step
        self.inference_log: list[dict] = []  # request_step, delay, prefix, latency, switch_step

    @property
    def latency_estimate(self) -> float:
        return max(self._latencies) if self._latencies else self.cfg.initial_latency_s

    def estimate_delay(self, steps_left: int | None = None) -> int:
        if not self.cfg.rtc:
            return 0
        d = math.ceil(self.latency_estimate * self.cfg.control_hz - 1e-6)
        d = max(0, min(d, self.cfg.rtc_max_delay))
        return d if steps_left is None else min(d, max(steps_left, 0))

    def prompt(self, with_metadata: bool = True) -> Any:
        return make_prompt(self.task, self.subtask, self.metadata if with_metadata else None, self.cfg.control_mode)

    def _current_subgoal(self) -> torch.Tensor | None:
        if self.subgoal is None:
            return None
        if self.cfg.drop_stale_subgoal and self.subgoal_subtask != self.subtask:
            return None
        return self.subgoal

    # -------------------------------------------------------------------------------------------------- jobs
    def _subtask_fn(self, raw: Any) -> Callable[[], str]:
        history = list(self.subtask_history)
        return lambda: self.high_level.next_subtask(raw, self.task, history)

    def _subgoal_fn(self, raw: Any) -> Callable[[], tuple[torch.Tensor, str | None]]:
        subtask, md = self.subtask, self.metadata
        ctx = self.subgoal_context_fn(raw)

        def run():
            out = self.world_model.generate(ctx, [subtask or self.task], [md])
            return out[0].detach(), subtask

        return run

    def _action_fn(self, raw: Any, prefix: np.ndarray | None) -> Callable[[], np.ndarray]:
        subgoal = self._current_subgoal()
        obs = self.obs_builder(raw, self.prompt(True), subgoal)
        kwargs: dict[str, Any] = {}
        if self.cfg.num_denoise_steps is not None:
            kwargs["num_steps"] = self.cfg.num_denoise_steps
        if self.cfg.cfg_beta is not None:
            kwargs["uncond_obs"] = self.obs_builder(raw, self.prompt(False), subgoal)
            kwargs["cfg_beta"] = self.cfg.cfg_beta
        if prefix is not None and len(prefix) > 0:
            kwargs["action_prefix"] = torch.as_tensor(prefix, dtype=torch.float32)[None]
            kwargs["prefix_len"] = torch.tensor([len(prefix)], dtype=torch.long)

        def run():
            a = self.model.sample_actions(obs, **kwargs)
            return a[0].detach().float().cpu().numpy()

        return run

    # -------------------------------------------------------------------------------------------------- loop
    def _bootstrap(self, raw: Any, now: float) -> None:
        """Algorithm 1 preamble (blocking): initial subtask, subgoal and action chunk."""
        if self.high_level is not None:
            self._set_subtask(self.executor.submit("subtask", self._subtask_fn(raw)).result())
            self._last_subtask_query = now
        if self.world_model is not None:
            self.subgoal_log.append(dict(request_step=0, time=now, subtask=self.subtask, reason="init", arrive_step=0))
            self.subgoal, self.subgoal_subtask = self.executor.submit("subgoal", self._subgoal_fn(raw)).result()
            self._last_subgoal_request = now
            self._subtask_dirty = False
        job = self.executor.submit("action", self._action_fn(raw, None))
        self.chunk = job.result()
        if job.latency is not None:
            self._latencies.append(job.latency)
        self.chunk_start = 0
        self._last_infer_step = 0
        self.inference_log.append(dict(request_step=0, delay=0, prefix=None, latency=job.latency, switch_step=0))
        self.started = True

    def _set_subtask(self, new: str) -> None:
        if new != self.subtask:
            if self.subtask is not None:
                self.subtask_history.append(self.subtask)
            self.subtask = new
            self._subtask_dirty = True
            self.subtask_log.append((self.t, new))

    def step(self, raw_obs: Any) -> np.ndarray:
        """One control tick: update context asynchronously, return the action to execute now."""
        now = self.clock.now()
        t = self.t
        notify = getattr(self.high_level, "notify_step", None)
        if notify is not None:
            notify(t)
        if not self.started:
            self._bootstrap(raw_obs, now)
        cfg = self.cfg

        # --- subtask thread
        if self.high_level is not None:
            if self._subtask_job is None and now - self._last_subtask_query >= cfg.subtask_period_s - 1e-9:
                self._subtask_job = self.executor.submit("subtask", self._subtask_fn(raw_obs))
                self._last_subtask_query = now
            if self._subtask_job is not None and self._subtask_job.done():
                self._set_subtask(self._subtask_job.result())
                self._subtask_job = None

        # --- subgoal thread
        if self.world_model is not None:
            if self._subgoal_job is not None and self._subgoal_job.done():
                self.subgoal, self.subgoal_subtask = self._subgoal_job.result()
                self.subgoal_log[-1]["arrive_step"] = t
                self._subgoal_job = None
            if self._subgoal_job is None:
                reason = None
                if self._subtask_dirty:
                    reason = "subtask_changed"
                elif now - self._last_subgoal_request >= cfg.subgoal_refresh_s - 1e-9:
                    reason = "timer"
                if reason is not None:
                    self.subgoal_log.append(dict(request_step=t, time=now, subtask=self.subtask, reason=reason,
                                                 arrive_step=None))
                    self._subgoal_job = self.executor.submit("subgoal", self._subgoal_fn(raw_obs))
                    self._last_subgoal_request = now
                    self._subtask_dirty = False

        # --- action inference (async, RTC)
        if self._action_job is not None and self._action_job.done():
            self._switch_chunk(t)
        if self._action_job is None and t - self._last_infer_step >= cfg.execute_horizon:
            idx = t - self.chunk_start
            d = self.estimate_delay(steps_left=len(self.chunk) - idx)
            prefix = self.chunk[idx: idx + d].copy() if d > 0 else None
            self._action_job = self.executor.submit("action", self._action_fn(raw_obs, prefix))
            self._pending = dict(request_step=t, delay=d, prefix=prefix, latency=None, switch_step=None)
            self.inference_log.append(self._pending)
            self._last_infer_step = t
            if self._action_job.done():  # zero-latency job: use it immediately
                self._switch_chunk(t)

        # --- execute a_t
        idx = t - self.chunk_start
        if idx >= len(self.chunk):
            self.underruns += 1
            idx = len(self.chunk) - 1
        action = self.chunk[idx]
        self.t += 1
        return self.action_postprocess(action) if self.action_postprocess is not None else action

    def _switch_chunk(self, t: int) -> None:
        job, info = self._action_job, self._pending
        new = np.array(job.result(), copy=True)
        if job.latency is not None:
            self._latencies.append(job.latency)
        if info["prefix"] is not None:
            new[: len(info["prefix"])] = info["prefix"]  # guarantee continuity of the executed stream
        info["latency"] = job.latency
        info["switch_step"] = t
        self.chunk = new
        self.chunk_start = info["request_step"]
        self._action_job = None

    # -------------------------------------------------------------------------------------------------- driver
    def run(
        self,
        get_obs: Callable[[], Any],
        apply_action: Callable[[np.ndarray], None],
        num_steps: int | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        """Real-time loop at ``control_hz`` (with a ``SimClock`` it ticks the clock instead of sleeping)."""
        period = 1.0 / self.cfg.control_hz
        next_t = self.clock.now()
        n = 0
        while (num_steps is None or n < num_steps) and not (stop_event is not None and stop_event.is_set()):
            apply_action(self.step(get_obs()))
            n += 1
            if isinstance(self.clock, SimClock):
                self.clock.tick()
                continue
            next_t += period
            sleep = next_t - self.clock.now()
            if sleep > 0:
                time.sleep(sleep)
            else:
                next_t = self.clock.now()

    def close(self) -> None:
        self.executor.shutdown()
