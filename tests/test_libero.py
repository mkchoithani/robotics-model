"""LIBERO pipeline on a tiny fake LeRobot-format dataset: load -> train -> checkpoint -> openpi-style server."""

import dataclasses
import importlib.util
import pathlib
import sys

import numpy as np
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("PIL")

from meson01.config import TransformerConfig, VisionConfig, meson_small_libero  # noqa: E402
from meson01.data.libero import LiberoDataset, write_fake_libero  # noqa: E402

SCRIPTS = pathlib.Path(__file__).resolve().parents[1] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def tiny_libero_cfg():
    return dataclasses.replace(
        meson_small_libero(),
        backbone=TransformerConfig(width=64, depth=2, num_heads=4, num_kv_heads=2, head_dim=16, mlp_dim=128),
        expert=TransformerConfig(width=48, depth=2, num_heads=4, num_kv_heads=2, head_dim=16, mlp_dim=96, cond_dim=48),
        vision=VisionConfig(image_size=32, patch_size=8, width=32, depth=2, num_heads=2, mlp_dim=64,
                            temporal_every=1, tokens_per_image=4),
    )


def test_libero_dataset_reads_lerobot_format(tmp_path):
    root = write_fake_libero(tmp_path / "libero", num_episodes=3, length=20, size=48)
    ds = LiberoDataset(root, image_size=32)
    assert len(ds) == 3 and ds.fps == 10
    ep = ds.episode(1)
    assert ep.length == 25 and ep.state.shape == (25, 8) and ep.actions.shape == (25, 7)
    img = ep.image("front", 3)
    assert img.shape == (32, 32, 3) and img.dtype == np.uint8
    assert ep.has_view("left_wrist") and not ep.has_view("rear")
    assert ds.episode_lengths("open the top drawer") == [25]


def test_train_then_serve_openpi_protocol(tmp_path, monkeypatch):
    root = write_fake_libero(tmp_path / "libero", num_episodes=4, length=30, size=48)
    train_libero = _load("train_libero")
    serve_libero = _load("serve_libero")
    monkeypatch.setattr(train_libero, "meson_small_libero", tiny_libero_cfg)
    run = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["train_libero", "--data", str(root), "--out", str(run), "--steps", "4",
                                      "--batch-size", "2", "--workers", "0", "--save-every", "2", "--warmup", "1",
                                      "--log-every", "1", "--device", "cpu"])
    train_libero.main()
    assert (run / "last.pt").exists() and (run / "norm_stats.json").exists() and (run / "task_speeds.json").exists()

    policy = serve_libero.load_policy(run, "last.pt", device="cpu")
    from meson01.runtime.server import WebsocketClientPolicy, WebsocketPolicyServer

    server = WebsocketPolicyServer(policy, host="127.0.0.1", port=0, metadata=policy.metadata)
    port = server.start_in_thread()
    try:
        client = WebsocketClientPolicy("127.0.0.1", port, timeout=10)
        obs = {  # exactly what openpi's examples/libero/main.py sends
            "observation/image": np.zeros((224, 224, 3), np.uint8),
            "observation/wrist_image": np.zeros((224, 224, 3), np.uint8),
            "observation/state": np.zeros(8, np.float32),
            "prompt": "put the bowl on the plate",
        }
        out = client.infer(obs)
        client.close()
    finally:
        server.stop()
    assert out["actions"].shape == (10, 7) and np.isfinite(out["actions"]).all()
