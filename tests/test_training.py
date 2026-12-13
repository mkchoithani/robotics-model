"""Training utilities: LR schedule, optimizer, EMA, checkpoint round trip, train loop."""

from __future__ import annotations

import json

import pytest
import torch

from meson01.config import meson_tiny
from meson01.models.meson import MesonModel
from meson01.training.checkpoint import config_from_dict, config_to_dict, load_checkpoint, save_checkpoint
from meson01.training.ema import EMA
from meson01.training.optim import make_optimizer, make_scheduler, warmup_cosine_factor
from meson01.training.train import TrainConfig, train

from test_meson_model import make_batch


def test_warmup_cosine():
    f = [warmup_cosine_factor(s, warmup_steps=10, decay_steps=110, end_ratio=0.1) for s in range(120)]
    assert f[0] < f[5] < f[9] < 1.0
    assert f[10] == pytest.approx(1.0)
    assert all(a >= b for a, b in zip(f[10:], f[11:]))
    assert f[110] == pytest.approx(0.1) and f[119] == pytest.approx(0.1)


def test_optimizer_groups():
    m = MesonModel(meson_tiny())
    opt = make_optimizer(m, lr=1e-3)
    assert opt.defaults["betas"] == (0.9, 0.95)
    wd = {g["weight_decay"] for g in opt.param_groups}
    assert wd == {1e-10, 0.0}
    n = sum(p.numel() for g in opt.param_groups for p in g["params"])
    assert n == sum(p.numel() for p in m.parameters())


def test_ema():
    lin = torch.nn.Linear(3, 3)
    ema = EMA(lin, decay=0.5)
    w0 = lin.weight.detach().clone()
    with torch.no_grad():
        lin.weight.add_(2.0)
    ema.update(lin)
    torch.testing.assert_close(ema.shadow["weight"], w0 + 1.0)
    with ema.swapped(lin):
        torch.testing.assert_close(lin.weight, w0 + 1.0)
    torch.testing.assert_close(lin.weight, w0 + 2.0)


def test_config_roundtrip():
    cfg = meson_tiny()
    assert config_from_dict(json.loads(json.dumps(config_to_dict(cfg)))) == cfg


def test_checkpoint_roundtrip(tmp_path):
    cfg = meson_tiny()
    torch.manual_seed(0)
    m = MesonModel(cfg)
    opt = make_optimizer(m, lr=1e-3)
    sched = make_scheduler(opt, 2, 10)
    ema = EMA(m, 0.9)
    batch = make_batch(cfg)
    for _ in range(2):
        opt.zero_grad()
        m.compute_loss(batch)["loss"].backward()
        opt.step()
        sched.step()
        ema.update(m)
    path = save_checkpoint(tmp_path / "ck.pt", m, step=2, config=cfg, optimizer=opt, scheduler=sched, ema=ema)

    torch.manual_seed(1)
    m2 = MesonModel(cfg)
    opt2 = make_optimizer(m2, lr=1e-3)
    sched2 = make_scheduler(opt2, 2, 10)
    ema2 = EMA(m2, 0.5)
    state = load_checkpoint(path, m2, optimizer=opt2, scheduler=sched2, ema=ema2)
    assert state["step"] == 2 and state["config"] == cfg
    for (n, a), b in zip(m.state_dict().items(), m2.state_dict().values()):
        assert torch.equal(a, b), n
    assert ema2.decay == 0.9 and all(torch.equal(ema.shadow[k], ema2.shadow[k]) for k in ema.shadow)
    assert sched2.last_epoch == 2 and opt2.param_groups[0]["lr"] == opt.param_groups[0]["lr"]
    # Identical outputs after restore.
    m.eval(), m2.eval()
    noise = torch.randn(2, cfg.action_horizon, cfg.action_dim)
    obs = make_batch(cfg, with_fast=False).obs
    torch.testing.assert_close(m.sample_actions(obs, noise=noise), m2.sample_actions(obs, noise=noise))
    # Optimizer continues identically.
    for mm, oo in ((m, opt), (m2, opt2)):
        mm.train()
        oo.zero_grad()
        mm.compute_loss(batch, generator=torch.Generator().manual_seed(0))["loss"].backward()
        oo.step()
    for a, b in zip(m.parameters(), m2.parameters()):
        torch.testing.assert_close(a, b)


def test_train_loop_decreases_loss_and_resumes(tmp_path):
    cfg = meson_tiny()
    batch = make_batch(cfg)
    tcfg = TrainConfig(steps=30, lr=3e-3, warmup_steps=3, log_every=1, ema_decay=0.9,
                       out_dir=str(tmp_path / "run"), save_every=15, device="cpu")
    model, hist = train(cfg, [batch], tcfg, log_fn=lambda r: None)
    assert len(hist) == 30
    first = sum(h["loss"] for h in hist[:5]) / 5
    last = sum(h["loss"] for h in hist[-5:]) / 5
    assert last < first
    lines = (tmp_path / "run" / "log.jsonl").read_text().strip().splitlines()
    assert len(lines) == 30 and json.loads(lines[0])["step"] == 0
    assert (tmp_path / "run" / "step_15.pt").exists() and (tmp_path / "run" / "last.pt").exists()
    # Resume from step 15 and run to 20.
    tcfg2 = TrainConfig(steps=20, lr=3e-3, warmup_steps=3, log_every=1, ema_decay=0.9,
                        resume=str(tmp_path / "run" / "step_15.pt"), device="cpu")
    _, hist2 = train(cfg, [batch], tcfg2, log_fn=lambda r: None)
    assert [h["step"] for h in hist2] == list(range(15, 20))


def test_train_on_synthetic_dataset():
    pytest.importorskip("meson01.data.synthetic")
    from meson01.training.train import make_synthetic_loader

    cfg = meson_tiny()
    loader = make_synthetic_loader(cfg, batch_size=4, seed=0)
    batch = next(iter(loader))
    out = MesonModel(cfg).compute_loss(batch)
    assert all(torch.isfinite(v) for v in out.values())
