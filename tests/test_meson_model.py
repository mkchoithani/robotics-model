"""MesonModel tests (CPU, meson_tiny)."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from meson01.config import meson_tiny
from meson01.models.meson import MesonModel
from meson01.types import Batch, Observation


def make_batch(cfg, B: int = 2, seed: int = 0, L: int = 12, F: int = 6, with_fast: bool = True) -> Batch:
    g = torch.Generator().manual_seed(seed)
    V, T, G, S = cfg.num_views, cfg.history_len, cfg.num_subgoal_views, cfg.vision.image_size
    text_vocab = cfg.vocab_size - cfg.fast_vocab_size
    token_mask = torch.ones(B, L, dtype=torch.bool)
    token_mask[1:, L - 3:] = False  # padding on later examples
    token_loss_mask = torch.zeros(B, L, dtype=torch.bool)
    token_loss_mask[:, L - 6:L - 3] = True
    image_mask = torch.ones(B, V, T, dtype=torch.bool)
    image_mask[0, 3] = False  # rear view dropped
    image_mask[1, :, :-1] = False  # history dropped
    state_mask = torch.ones(B, T, dtype=torch.bool)
    state_mask[1, :-1] = False
    subgoal_mask = torch.zeros(B, G, dtype=torch.bool)
    subgoal_mask[0] = True
    obs = Observation(
        images=torch.rand(B, V, T, 3, S, S, generator=g) * 2 - 1,
        image_mask=image_mask,
        state=torch.randn(B, T, cfg.state_dim, generator=g),
        state_mask=state_mask,
        tokens=torch.randint(0, text_vocab, (B, L), generator=g) * token_mask,
        token_mask=token_mask,
        subgoal_images=torch.rand(B, G, 3, S, S, generator=g) * 2 - 1,
        subgoal_mask=subgoal_mask,
        token_loss_mask=token_loss_mask,
        fast_tokens=(text_vocab + torch.randint(0, cfg.fast_vocab_size, (B, F), generator=g)) if with_fast else None,
        fast_mask=torch.ones(B, F, dtype=torch.bool) if with_fast else None,
    )
    action_mask = torch.ones(B, cfg.action_horizon, dtype=torch.bool)
    action_mask[1, -2:] = False
    return Batch(obs=obs, actions=torch.randn(B, cfg.action_horizon, cfg.action_dim, generator=g),
                 action_mask=action_mask)


@pytest.fixture(scope="module")
def cfg():
    return meson_tiny()


def perturb_zero_init(m: torch.nn.Module, std: float = 0.05) -> torch.nn.Module:
    """adaRMS modulation / gates are zero-initialised (expert == identity w.r.t. the prefix at init). Give
    those parameters small random values so tests exercise the conditioning paths of a 'trained' model."""
    g = torch.Generator().manual_seed(123)
    with torch.no_grad():
        for p in m.parameters():
            if p.abs().sum() == 0:
                p.add_(torch.randn(p.shape, generator=g) * std)
    return m


@pytest.fixture()
def model(cfg):
    torch.manual_seed(0)
    return perturb_zero_init(MesonModel(cfg))


def _grad_norm(module):
    gs = [p.grad.norm() for p in module.parameters() if p.grad is not None]
    return float(torch.stack(gs).norm()) if gs else 0.0


def test_embed_prefix_shapes(cfg, model):
    batch = make_batch(cfg)
    x, seg, valid = model.embed_prefix(batch.obs, include_fast=True)
    P = cfg.vision.tokens_per_image
    n = cfg.num_views * P + cfg.history_len + 12 + cfg.num_subgoal_views * P + 6
    assert x.shape == (2, n, cfg.backbone.width)
    assert seg.shape == valid.shape == (2, n)
    assert seg.tolist()[0] == sorted(seg.tolist()[0])  # OBS < STATE < TEXT < SUBGOAL < FAST order
    x2, _, _ = model.embed_prefix(batch.obs, include_fast=False)
    assert x2.shape[1] == n - 6


def test_loss_finite_and_keys(cfg, model):
    out = model.compute_loss(make_batch(cfg), generator=torch.Generator().manual_seed(0))
    assert set(out) == {"loss", "flow_loss", "fast_loss", "text_loss"}
    for k, v in out.items():
        assert v.ndim == 0 and torch.isfinite(v), k
    assert out["fast_loss"] > 0 and out["text_loss"] > 0 and out["flow_loss"] > 0


def test_gradients_reach_all_parts(cfg, model):
    batch = make_batch(cfg)
    model.compute_loss(batch)["loss"].backward()
    for name in ("vision", "state_proj", "backbone", "expert", "action_in_proj", "action_out_proj"):
        assert _grad_norm(getattr(model, name)) > 0, name
    # adaRMS modulation is zero-initialised, so the time MLP only receives gradient after one update.
    torch.optim.SGD(model.parameters(), lr=1e-2).step()
    model.zero_grad()
    model.compute_loss(batch)["loss"].backward()
    assert _grad_norm(model.time_mlp_in) > 0 and _grad_norm(model.time_mlp_out) > 0


@pytest.mark.parametrize("ki", [True, False])
def test_knowledge_insulation(cfg, ki):
    torch.manual_seed(0)
    m = perturb_zero_init(MesonModel(dataclasses.replace(cfg, knowledge_insulation=ki)))
    m.compute_loss(make_batch(cfg))["flow_loss"].backward()
    bb = _grad_norm(m.backbone) + _grad_norm(m.vision) + _grad_norm(m.state_proj)
    assert _grad_norm(m.expert) > 0
    if ki:
        assert bb == 0.0
    else:
        assert bb > 0.0


def test_rtc_prefix_excluded_from_loss(cfg, model):
    batch = make_batch(cfg)
    batch.rtc_delay = torch.tensor([3, 1])
    captured = {}

    def in_hook(mod, args):
        captured["x_t"] = args[0].detach().clone()

    def out_hook(mod, args, out):
        out.retain_grad()
        captured["v"] = out

    h1 = model.action_in_proj.register_forward_pre_hook(in_hook)
    h2 = model.action_out_proj.register_forward_hook(out_hook)
    try:
        model.compute_loss(batch, generator=torch.Generator().manual_seed(1))["flow_loss"].backward()
    finally:
        h1.remove()
        h2.remove()
    x_t, grad = captured["x_t"], captured["v"].grad
    # Prefix tokens are fed clean (t=0 -> x_t == a) ...
    torch.testing.assert_close(x_t[0, :3], batch.actions[0, :3])
    torch.testing.assert_close(x_t[1, :1], batch.actions[1, :1])
    assert not torch.allclose(x_t[0, 3:], batch.actions[0, 3:])
    # ... and get no loss gradient; masked-out (beyond episode end) tokens neither.
    assert grad[0, :3].abs().sum() == 0 and grad[1, :1].abs().sum() == 0
    assert grad[1, -2:].abs().sum() == 0
    assert (grad[0, 3:].abs().sum(-1) > 0).all() and (grad[1, 1:-2].abs().sum(-1) > 0).all()


def test_sample_actions_shape_and_determinism(cfg, model):
    model.eval()
    obs = make_batch(cfg, with_fast=False).obs
    noise = torch.randn(2, cfg.action_horizon, cfg.action_dim, generator=torch.Generator().manual_seed(3))
    a1 = model.sample_actions(obs, noise=noise)
    a2 = model.sample_actions(obs, noise=noise.clone())
    assert a1.shape == (2, cfg.action_horizon, cfg.action_dim)
    assert torch.isfinite(a1).all()
    assert torch.equal(a1, a2)
    a3 = model.sample_actions(obs, noise=noise, num_steps=2)
    assert not torch.allclose(a1, a3)


def test_sample_actions_ignores_fast_tokens(cfg, model):
    model.eval()
    b = make_batch(cfg)
    noise = torch.randn(2, cfg.action_horizon, cfg.action_dim)
    a1 = model.sample_actions(b.obs, noise=noise)
    a2 = model.sample_actions(dataclasses.replace(b.obs, fast_tokens=None, fast_mask=None), noise=noise)
    torch.testing.assert_close(a1, a2)


def test_rtc_prefix_preserved(cfg, model):
    model.eval()
    obs = make_batch(cfg, with_fast=False).obs
    H, A = cfg.action_horizon, cfg.action_dim
    prefix = torch.randn(2, 4, A)
    plen = torch.tensor([4, 2])
    out = model.sample_actions(obs, noise=torch.randn(2, H, A), action_prefix=prefix, prefix_len=plen)
    assert torch.equal(out[0, :4], prefix[0, :4])
    assert torch.equal(out[1, :2], prefix[1, :2])
    assert not torch.allclose(out[1, 2:4], prefix[1, 2:4])


def test_cfg_beta_zero_equals_conditional(cfg, model):
    model.eval()
    obs = make_batch(cfg, with_fast=False).obs
    uncond = dataclasses.replace(obs, tokens=obs.tokens[:, :8], token_mask=obs.token_mask[:, :8],
                                 token_loss_mask=None)
    noise = torch.randn(2, cfg.action_horizon, cfg.action_dim)
    a_c = model.sample_actions(obs, noise=noise)
    a_0 = model.sample_actions(obs, noise=noise, uncond_obs=uncond, cfg_beta=0.0)
    torch.testing.assert_close(a_0, a_c, atol=1e-5, rtol=1e-5)
    a_g = model.sample_actions(obs, noise=noise, uncond_obs=uncond, cfg_beta=1.7)
    assert not torch.allclose(a_g, a_c, atol=1e-5)


def test_generate_text(cfg, model):
    model.eval()
    obs = make_batch(cfg, with_fast=False).obs
    out = model.generate_text(obs, max_new_tokens=4)
    assert len(out) == 2 and all(len(o) == 4 for o in out)
    text_vocab = cfg.vocab_size - cfg.fast_vocab_size
    assert all(0 <= t < text_vocab for o in out for t in o)
    assert model.generate_text(obs, max_new_tokens=4) == out


def test_overfit_single_batch(cfg):
    torch.manual_seed(0)
    m = MesonModel(cfg)
    batch = make_batch(cfg)
    batch.rtc_delay = torch.zeros(2, dtype=torch.long)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    first = None
    for step in range(100):
        out = m.compute_loss(batch, generator=torch.Generator().manual_seed(step))
        opt.zero_grad()
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if step < 5:
            first = out["flow_loss"].item() if first is None else first + out["flow_loss"].item()
    first /= 5
    last = sum(m.compute_loss(batch, generator=torch.Generator().manual_seed(1000 + i))["flow_loss"].item()
               for i in range(5)) / 5
    assert last < 0.5 * first, (first, last)


def test_gradient_checkpointing_matches():
    import copy

    from meson01.config import meson_tiny
    from meson01.training.train import make_synthetic_loader

    cfg = meson_tiny()
    torch.manual_seed(0)
    m1 = MesonModel(cfg).train()
    for p in m1.parameters():  # move off the zero-init so every path carries gradient
        p.data.add_(0.01 * torch.randn_like(p))
    m2 = copy.deepcopy(m1).set_gradient_checkpointing(True)
    batch = next(iter(make_synthetic_loader(cfg, batch_size=2, seed=0)))
    l1 = m1.compute_loss(batch, generator=torch.Generator().manual_seed(1))["loss"]
    l2 = m2.compute_loss(batch, generator=torch.Generator().manual_seed(1))["loss"]
    l1.backward()
    l2.backward()
    torch.testing.assert_close(l1, l2)
    for (n, p1), p2 in zip(m1.named_parameters(), m2.parameters()):
        if p1.grad is not None:
            torch.testing.assert_close(p1.grad, p2.grad, atol=1e-5, rtol=1e-4, msg=n)


def test_skip_empty_slots_is_exact():
    """Vision frame skipping + prefix compaction depend on the batch; results for one example must not."""
    from meson01.config import meson_tiny
    from meson01.training.train import make_synthetic_loader

    cfg = meson_tiny()
    torch.manual_seed(0)
    model = MesonModel(cfg).eval()
    for p in model.parameters():
        p.data.add_(0.02 * torch.randn_like(p))
    obs = next(iter(make_synthetic_loader(cfg, batch_size=2, seed=3))).obs
    # Example 0: front view + current frame only, no subgoals. Example 1: everything.
    obs.image_mask[0] = False
    obs.image_mask[0, 0, -1] = True
    obs.state_mask[0, :-1] = False
    obs.subgoal_mask[0] = False
    obs.image_mask[1] = True
    obs.state_mask[1] = True
    obs.subgoal_mask[1] = True
    noise = torch.randn(2, cfg.action_horizon, cfg.action_dim)
    both = model.sample_actions(obs, noise=noise)
    single = dataclasses.replace(obs, **{f.name: getattr(obs, f.name)[:1] for f in dataclasses.fields(obs)
                                         if isinstance(getattr(obs, f.name), torch.Tensor)})
    alone = model.sample_actions(single, noise=noise[:1])
    torch.testing.assert_close(both[:1], alone, atol=1e-5, rtol=1e-4)
