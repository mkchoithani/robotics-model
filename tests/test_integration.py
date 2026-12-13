"""End-to-end: train tiny model -> checkpoint -> reload -> Policy.infer -> Algorithm-1 runtime with world model."""

import numpy as np
import torch

from meson01.config import meson_tiny
from meson01.models.meson import MesonModel
from meson01.runtime.high_level import ScriptedCoach
from meson01.runtime.policy import ObservationBuilder, Policy
from meson01.runtime.runtime import MesonRuntime, RuntimeConfig, SimClock, SimExecutor
from meson01.tokenizer import TextTokenizer
from meson01.training.checkpoint import load_checkpoint, save_checkpoint
from meson01.training.train import TrainConfig, make_synthetic_loader, train
from meson01.world_model.tiny_flow import TinyFlowWMConfig, TinyFlowWorldModel


def _raw_obs(cfg, rng):
    s = cfg.vision.image_size
    return {
        "images": {n: rng.integers(0, 255, (s, s, 3), dtype=np.uint8) for n in ("front", "left_wrist", "right_wrist")},
        "state": rng.standard_normal(6).astype(np.float32),
    }


def test_train_checkpoint_policy_runtime(tmp_path):
    torch.manual_seed(0)
    cfg = meson_tiny()
    loader = make_synthetic_loader(cfg, batch_size=4, seed=0)
    tcfg = TrainConfig(steps=5, lr=1e-3, warmup_steps=1, out_dir=str(tmp_path), log_every=1)
    model, history = train(cfg, loader, tcfg)
    assert all(np.isfinite(h["loss"]) for h in history)

    ckpt = tmp_path / "e2e.pt"
    save_checkpoint(ckpt, model, step=5, config=cfg)
    model2 = MesonModel(cfg)
    info = load_checkpoint(ckpt, model2)
    assert info["step"] == 5
    model2.eval()

    tok = TextTokenizer.from_config(cfg)
    rng = np.random.default_rng(0)

    # openpi-style policy API with steering metadata + CFG + RTC prefix.
    policy = Policy(model2, cfg, tokenizer=tok, output_action_dim=6)
    obs = _raw_obs(cfg, rng)
    prefix = np.zeros((2, 6), np.float32)
    out = policy.infer({**obs, "prompt": "pick up the cube", "subtask": "reach the cube", "speed": 1000,
                        "quality": 5, "mistake": False, "cfg_beta": 1.7, "action_prefix": prefix})
    assert out["actions"].shape == (cfg.action_horizon, 6)
    assert np.isfinite(out["actions"]).all()

    # Algorithm 1 on a simulated clock: coach -> subtask, world model -> subgoals, async RTC inference.
    wm = TinyFlowWorldModel(TinyFlowWMConfig(image_hw=(cfg.vision.image_size,) * 2, width=32, depth=1, num_heads=2,
                                             num_steps=2))
    clock = SimClock(dt=1.0 / cfg.control_hz)
    rcfg = RuntimeConfig.from_model_config(cfg, cfg_beta=1.7)
    rt = MesonRuntime(
        model2, "pick up the cube", obs_builder=ObservationBuilder(cfg, tok), config=rcfg,
        high_level=ScriptedCoach(["reach the cube", "grasp the cube", "lift"], steps_per_subtask=60),
        world_model=wm, episode_lengths=[900, 1000, 1200], clock=clock,
        executor=SimExecutor(clock, {"subtask": 0.0, "subgoal": 0.5, "action": 0.04}),
    )
    actions = []
    for _ in range(450):  # 9 s at 50 Hz
        actions.append(rt.step({"images": np.stack([o for o in _raw_obs(cfg, rng)["images"].values()]),
                                "state": rng.standard_normal(6).astype(np.float32)}))
        clock.tick()
    rt.close()
    actions = np.stack(actions)
    assert np.isfinite(actions).all()
    assert len(rt.inference_log) >= 450 // cfg.execute_horizon - 2
    assert len({s for _, s in rt.subtask_log}) == 3
    reasons = [g["reason"] for g in rt.subgoal_log]
    assert reasons.count("subtask_changed") == 2 and len(reasons) >= 4, reasons  # + Δ=4 s timer refresh
