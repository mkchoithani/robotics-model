import dataclasses
import time

import numpy as np
import pytest
import torch

from meson01.config import meson_tiny
from meson01.runtime import (
    ModelHighLevelPolicy, ObservationBuilder, MesonRuntime, Policy, RuntimeConfig, ScriptedCoach, SimClock,
    SimExecutor, ThreadExecutor, speed_from_episode_lengths,
)
from meson01.runtime.server import WebsocketClientPolicy, WebsocketPolicyServer, packb, unpackb

CFG = dataclasses.replace(meson_tiny(), action_horizon=20, execute_horizon=8, control_hz=50.0, rtc_max_delay=5)
A = CFG.action_dim


def decode(tokens, mask):
    return bytes([int(t) - 3 for t, m in zip(tokens, mask) if m and int(t) >= 3]).decode()


class FakeModel:
    """sample_actions signature of MesonModel. Chunk row i = [obs_step + i, call_index, 0...]."""

    def __init__(self, sleep_s: float = 0.0):
        self.calls = []
        self.sleep_s = sleep_s

    def sample_actions(self, obs, *, num_steps=None, noise=None, action_prefix=None, prefix_len=None,
                       uncond_obs=None, cfg_beta=None):
        if self.sleep_s:
            time.sleep(self.sleep_s)
        step = float(obs.state[0, -1, 0])
        a = torch.zeros(obs.batch_size, CFG.action_horizon, A)
        a[:, :, 0] = step + torch.arange(CFG.action_horizon)
        a[:, :, 1] = len(self.calls)
        self.calls.append(dict(step=step, obs=obs, action_prefix=action_prefix, prefix_len=prefix_len,
                               uncond_obs=uncond_obs, cfg_beta=cfg_beta, num_steps=num_steps))
        return a


class FakeWorldModel:
    def __init__(self):
        self.calls = []

    def generate(self, obs_images, subtask, metadata):
        self.calls.append((list(subtask), list(metadata)))
        return torch.zeros_like(obs_images)


def raw_obs(step):
    s = np.zeros(4, np.float32)
    s[0] = step
    return {"images": np.zeros((4, 1, 3, 32, 32), np.float32), "state": s}


def make_runtime(model, latency, rcfg=None, **kw):
    clock = SimClock(1.0 / CFG.control_hz)
    rcfg = rcfg or RuntimeConfig.from_model_config(CFG, subtask_period_s=0.0)
    rt = MesonRuntime(model, "fold the shirt", obs_builder=ObservationBuilder(CFG), config=rcfg, clock=clock,
                     executor=SimExecutor(clock, latency), episode_lengths=[1800, 2000, 2200, 2500, 3000], **kw)
    return rt, clock


def drive(rt, clock, n):
    out = []
    for t in range(n):
        out.append(rt.step(raw_obs(t)).copy())
        clock.tick()
    return np.stack(out)


def test_inference_cadence_and_rtc_prefix():
    model = FakeModel()
    rt, clock = make_runtime(model, {"action": 0.06})  # 0.06 s * 50 Hz = 3 steps of delay
    acts = drive(rt, clock, 60)
    log = rt.inference_log
    assert [e["request_step"] for e in log] == list(range(0, 60, CFG.execute_horizon))
    for e, call in zip(log[1:], model.calls[1:]):
        t = e["request_step"]
        assert e["delay"] == 3 and e["switch_step"] == t + 3
        assert call["step"] == t  # inference uses the observation at request time
        assert call["prefix_len"].tolist() == [3]
        assert tuple(call["action_prefix"].shape) == (1, 3, A)
        # prefix = the old chunk's actions for steps t..t+2 (those executed during inference)
        np.testing.assert_allclose(call["action_prefix"][0, :, 0].numpy(), [t, t + 1, t + 2])
        np.testing.assert_allclose(call["action_prefix"][0, :, 1].numpy(), log.index(e) - 1)
    assert model.calls[0]["action_prefix"] is None
    # continuous action stream: dim0 is the absolute step, across every chunk switch
    np.testing.assert_allclose(acts[:, 0], np.arange(60))
    # and the switch happens at request + delay
    for k, e in enumerate(log[1:], start=1):
        s = e["switch_step"]
        assert acts[s, 1] == k and acts[s - 1, 1] == k - 1
    assert rt.underruns == 0


def test_rtc_delay_clipped_and_late_chunks():
    model = FakeModel()
    rt, clock = make_runtime(model, {"action": 0.2})  # 10 steps > rtc_max_delay=5 and > H_hat
    acts = drive(rt, clock, 80)
    log = rt.inference_log
    assert all(e["delay"] == CFG.rtc_max_delay for e in log[1:])
    steps = [e["request_step"] for e in log]
    assert steps[:3] == [0, 8, 18]  # in-flight request blocks the next one; then requested on arrival
    np.testing.assert_allclose(acts[:, 0], np.arange(80))
    assert rt.underruns == 0


def test_subgoal_refresh_on_subtask_change_and_timer():
    model, wm = FakeModel(), FakeWorldModel()
    coach = ScriptedCoach(["pick up shirt", "fold left", "fold right"], steps_per_subtask=210)
    rt, clock = make_runtime(model, {"subgoal": 0.5, "action": 0.0}, high_level=coach, world_model=wm)
    drive(rt, clock, 450)
    got = [(e["request_step"], e["reason"], e["subtask"]) for e in rt.subgoal_log]
    assert got == [
        (0, "init", "pick up shirt"),
        (200, "timer", "pick up shirt"),  # Δ = 4 s = 200 steps
        (225, "subtask_changed", "fold left"),  # change at 210 while a request was in flight (arrives 225)
        (420, "subtask_changed", "fold right"),
    ]
    assert [c[0][0] for c in wm.calls] == ["pick up shirt", "pick up shirt", "fold left", "fold right"]
    assert rt.subtask_log == [(0, "pick up shirt"), (210, "fold left"), (420, "fold right")]
    assert rt.subtask_history == ["pick up shirt", "fold left"]
    # VLA always uses the latest available subgoal + subtask
    last = model.calls[-1]["obs"]
    assert bool(last.subgoal_mask.all())
    assert "Subtask: fold right." in decode(last.tokens[0], last.token_mask[0])


def test_prompt_metadata_control_mode_and_cfg():
    model = FakeModel()
    rcfg = RuntimeConfig.from_model_config(CFG, cfg_beta=1.7, control_mode="ee", num_denoise_steps=3)
    rt, clock = make_runtime(model, {"action": 0.0}, rcfg=rcfg)
    drive(rt, clock, 10)
    speed = speed_from_episode_lengths([1800, 2000, 2200, 2500, 3000])
    assert speed == 2000  # 15th pct = 1920 -> bin 2000
    for c in model.calls:
        text = decode(c["obs"].tokens[0], c["obs"].token_mask[0])
        assert "Task: fold the shirt." in text and f"Speed: {speed}." in text
        assert "Quality: 5." in text and "Mistake: false." in text and "Control Mode: ee." in text
        utext = decode(c["uncond_obs"].tokens[0], c["uncond_obs"].token_mask[0])
        assert "Speed" not in utext and "Quality" not in utext and "Control Mode: ee." in utext
        assert c["cfg_beta"] == 1.7 and c["num_steps"] == 3


def test_threaded_runtime_smoke():
    model, wm = FakeModel(sleep_s=0.004), FakeWorldModel()
    rcfg = RuntimeConfig.from_model_config(CFG, control_hz=200.0, initial_latency_s=0.01, subtask_period_s=0.01,
                                           subgoal_refresh_s=0.05)
    rt = MesonRuntime(model, "t", obs_builder=ObservationBuilder(CFG), config=rcfg, world_model=wm,
                     high_level=ScriptedCoach(["a", "b"], steps_per_subtask=20), executor=ThreadExecutor(),
                     metadata=None, episode_lengths=[1000])
    acts, step = [], [0]

    def get_obs():
        return raw_obs(step[0])

    def apply(a):
        acts.append(a.copy())
        step[0] += 1

    rt.run(get_obs, apply, num_steps=40)
    rt.close()
    acts = np.stack(acts)
    assert len(rt.inference_log) >= 3
    switched = [e for e in rt.inference_log[1:] if e["switch_step"] is not None]
    assert switched and all(e["latency"] > 0 for e in switched)
    # continuity holds as long as chunks arrived within their RTC window or the stream simply held position
    assert np.all(np.diff(acts[:, 0]) >= 0)
    assert len(wm.calls) >= 2 and rt.subtask == "b"


def test_scripted_coach():
    c = ScriptedCoach(["a", "b", "c"])
    assert c.next_subtask(None, "t", []) == "a"
    c.advance()
    assert c.next_subtask(None, "t", []) == "b"
    c.set_subtask("human says: wipe")
    assert c.next_subtask(None, "t", []) == "human says: wipe"
    c.advance()
    c.advance()
    c.advance()
    assert c.next_subtask(None, "t", []) == "c"


def test_model_high_level_policy():
    class Tok:
        def encode(self, s):
            return [b + 3 for b in s.encode()]

        def decode(self, ids):
            return bytes(i - 3 for i in ids if i >= 3).decode()

    class M:
        def generate_text(self, obs, max_new_tokens):
            self.text = decode(obs.tokens[0], obs.token_mask[0])
            return [Tok().encode(" grasp the towel.")]

    m = M()
    obs = ObservationBuilder(CFG)(raw_obs(0), "x")
    hl = ModelHighLevelPolicy(m, Tok(), max_text_len=CFG.max_text_len)
    assert hl.next_subtask(obs, "fold", ["pick"]) == "grasp the towel"
    assert m.text.startswith("Task: fold.") and "pick" in m.text


def _policy():
    stats = {"state": {"q01": np.full(4, -2.0), "q99": np.full(4, 2.0)},
             "actions": {"q01": np.zeros(6), "q99": np.full(6, 10.0)}}
    return Policy(FakeModel(), CFG, norm_stats=stats, metadata={"robot": "aloha", "action_horizon": 20})


def _client_obs():
    rng = np.random.default_rng(0)
    return {
        "images": {"front": rng.integers(0, 255, (48, 64, 3), dtype=np.uint8),
                   "left_wrist": rng.integers(0, 255, (2, 48, 64, 3), dtype=np.uint8)},
        "state": np.array([0.0, 1.0, -1.0, 2.0], np.float32),
        "prompt": "fold the shirt",
        "action_prefix": np.ones((3, 6), np.float32),
    }


def test_policy_infer():
    pol = _policy()
    out = pol.infer(_client_obs())
    assert out["actions"].shape == (CFG.action_horizon, 6) and out["actions"].dtype == np.float32
    assert "infer_ms" in out["policy_timing"]
    call = pol.model.calls[0]
    obs = call["obs"]
    assert obs.images.shape == (1, CFG.num_views, CFG.history_len, 3, 32, 32)
    assert obs.image_mask[0].tolist() == [[False, False, True], [False, True, True], [False] * 3, [False] * 3]
    assert float(obs.images.min()) >= -1 and float(obs.images.max()) <= 1
    assert obs.state.shape == (1, CFG.history_len, CFG.state_dim)
    np.testing.assert_allclose(obs.state[0, -1, :4].numpy(), [0.0, 0.5, -0.5, 1.0], atol=1e-5)
    assert call["prefix_len"].tolist() == [3] and call["action_prefix"].shape == (1, 3, A)
    np.testing.assert_allclose(call["action_prefix"][0, :, :6].numpy(), -0.8, atol=1e-5)  # 1.0 in [0,10] -> -0.8
    # unnormalize: model output row 0 dim 0 = state[0] (normalized 0) -> 5.0
    np.testing.assert_allclose(out["actions"][0, 0], 5.0, atol=1e-4)
    text = decode(obs.tokens[0], obs.token_mask[0])
    assert "Quality: 5." in text and "Mistake: false." in text and "Control Mode: joint." in text


def test_msgpack_numpy_roundtrip():
    data = {"a": np.arange(12, dtype=np.float32).reshape(3, 4), "b": np.int64(7), "c": [np.zeros(2, np.uint8), "x"],
            "d": {"e": np.float16(1.5), "f": True}}
    out = unpackb(packb(data))
    np.testing.assert_array_equal(out["a"], data["a"])
    assert out["a"].dtype == np.float32 and out["b"] == 7 and isinstance(out["b"], np.int64)
    assert out["c"][0].dtype == np.uint8 and out["c"][1] == "x"
    assert out["d"]["e"].dtype == np.float16 and out["d"]["f"] is True
    with pytest.raises(ValueError):
        packb({"x": np.array([object()])})


def test_server_client_roundtrip():
    pol = _policy()
    server = WebsocketPolicyServer(pol, host="127.0.0.1", port=0, metadata=pol.metadata)
    port = server.start_in_thread(timeout=5)
    try:
        client = WebsocketClientPolicy("127.0.0.1", port, timeout=5)
        assert client.get_server_metadata() == {"robot": "aloha", "action_horizon": 20}
        for _ in range(2):
            out = client.infer(_client_obs())
        assert out["actions"].shape == (CFG.action_horizon, 6)
        assert "infer_ms" in out["server_timing"] and "prev_total_ms" in out["server_timing"]
        assert "infer_ms" in out["policy_timing"]
        with pytest.raises(RuntimeError, match="Error in inference server"):
            client.infer({"bad": 1})  # missing keys -> traceback frame
        client.close()
    finally:
        server.stop()
