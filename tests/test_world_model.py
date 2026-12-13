import pytest
import torch

from meson01.world_model import BagelWorldModel, TinyFlowWMConfig, TinyFlowWorldModel, WorldModel
from meson01.world_model.base import make_metadata, metadata_to_ids

CFG = TinyFlowWMConfig(image_hw=(16, 16), patch_size=4, width=64, depth=2, num_heads=4, max_text_len=24, num_steps=4)


def _toy_batch(b=4, g=3, hw=16):
    torch.manual_seed(0)
    obs = torch.rand(b, g, 3, hw, hw) * 2 - 1
    # Toy target: subtask "flip" -> negated image, "keep" -> same image.
    subtasks = ["flip" if i % 2 else "keep" for i in range(b)]
    sign = torch.tensor([-1.0 if s == "flip" else 1.0 for s in subtasks]).view(b, 1, 1, 1, 1)
    return obs, subtasks, obs * sign


def test_tiny_flow_loss_decreases():
    torch.manual_seed(0)
    wm = TinyFlowWorldModel(CFG)
    obs, subtasks, target = _toy_batch()
    toks, mask = wm.tokenize(subtasks)
    meta = [make_metadata(2000, 5, False)] * len(subtasks)
    opt = torch.optim.AdamW(wm.parameters(), lr=2e-3)
    gen = torch.Generator().manual_seed(0)
    eval_gen = lambda: torch.Generator().manual_seed(123)  # noqa: E731
    with torch.no_grad():
        l0 = sum(wm.loss(obs, toks, target, subtask_mask=mask, metadata=meta, generator=eval_gen()) for _ in range(4))
    for _ in range(30):
        loss = wm.loss(obs, toks, target, subtask_mask=mask, metadata=meta, generator=gen)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        l1 = sum(wm.loss(obs, toks, target, subtask_mask=mask, metadata=meta, generator=eval_gen()) for _ in range(4))
    assert torch.isfinite(l1)
    assert l1 < 0.8 * l0, (l0.item(), l1.item())


def test_tiny_flow_generate_shape_and_range():
    wm = TinyFlowWorldModel(CFG)
    assert isinstance(wm, WorldModel)
    obs = torch.rand(2, 3, 3, 24, 20) * 2 - 1  # non-native resolution -> resized in and out
    out = wm.generate(obs, ["pick up the cup", "open drawer"], [make_metadata(1500, 5, False), None],
                      generator=torch.Generator().manual_seed(0))
    assert out.shape == obs.shape
    assert out.min() >= -1 and out.max() <= 1 and torch.isfinite(out).all()
    # no-CFG path + string-free path
    toks, mask = wm.tokenize(["a", "b"])
    out2 = wm.generate(obs, toks, None, subtask_mask=mask, text_cfg=1.0, image_cfg=1.0, num_steps=2)
    assert out2.shape == obs.shape


def test_metadata_ids():
    ids = metadata_to_ids([make_metadata(2000, 5, False), None, make_metadata(None, 3, True)])
    assert ids[0].tolist() == [5, 5, 1]
    assert ids[1].tolist() == [0, 0, 0]
    assert ids[2].tolist() == [0, 3, 2]


def test_bagel_stub():
    wm = BagelWorldModel()
    obs = torch.rand(1, 3, 3, 48, 64) * 2 - 1
    with pytest.raises(RuntimeError, match="inferencer"):
        wm.generate(obs, ["x"], [None])
    with pytest.raises(RuntimeError, match="bagel"):
        BagelWorldModel(checkpoint_path="/nonexistent").generate(obs, ["x"], [None])
    pre = BagelWorldModel.preprocess(obs)
    assert pre["vit"].shape == (1, 3, 3, 336, 448) and pre["vae"].shape == (1, 3, 3, 384, 512)
    assert 336 % 14 == 0 and 448 % 14 == 0 and 384 % 16 == 0 and 512 % 16 == 0

    calls = []

    def fake_inferencer(vit_images, vae_images, prompt, num_steps, text_cfg, image_cfg):
        calls.append(prompt)
        return -vae_images

    out = BagelWorldModel(inferencer=fake_inferencer).generate(obs, ["pick"], [make_metadata(2000, 5, False)])
    assert out.shape == obs.shape
    assert "Subtask: pick." in calls[0] and "Quality: 5." in calls[0]
