import math

import pytest
import torch

from meson01.config import meson_full, meson_tiny
from meson01.models.vision import MemVisionEncoder, StateProjector, load_siglip_weights

OUT_W = 64


def _make(seed=0, randomize_temporal=False):
    torch.manual_seed(seed)
    cfg = meson_tiny().vision
    enc = MemVisionEncoder(cfg, OUT_W).eval()
    if randomize_temporal:
        # Break the zero-init so the temporal blocks actually mix frames.
        with torch.no_grad():
            for blk in enc.temporal_blocks:
                blk.self_attn.out_proj.weight.normal_(std=0.2)
                blk.self_attn.out_proj.bias.normal_(std=0.2)
    return cfg, enc


def _images(b, v, t, size, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(b, v, t, 3, size, size, generator=g) * 2 - 1


def test_shapes_and_validity():
    cfg, enc = _make()
    b, v, t = 2, 4, 3
    imgs = _images(b, v, t, cfg.image_size)
    mask = torch.ones(b, v, t, dtype=torch.bool)
    mask[0, 3, -1] = False  # current frame of rear view missing → view invalid
    mask[1, 1, 0] = False  # missing history frame → still valid
    tok, valid = enc(imgs, mask)
    assert tok.shape == (b, v, cfg.tokens_per_image, OUT_W)
    assert valid.shape == (b, v, cfg.tokens_per_image) and valid.dtype == torch.bool
    assert not valid[0, 3].any()
    assert valid[1, 1].all() and valid[0, :3].all()
    assert torch.all(tok[0, 3] == 0)
    assert torch.isfinite(tok).all()


def test_encode_single():
    cfg, enc = _make()
    imgs = _images(2, 3, 1, cfg.image_size)[:, :, 0]
    mask = torch.tensor([[True, True, False], [True, False, False]])
    tok, valid = enc.encode_single(imgs, mask)
    assert tok.shape == (2, 3, cfg.tokens_per_image, OUT_W)
    assert torch.equal(valid, mask[..., None].expand_as(valid))
    tok2, _ = enc(imgs[:, :, None], mask[:, :, None])
    torch.testing.assert_close(tok, tok2)


@pytest.mark.parametrize("t", [1, 2, 3, 6])
def test_token_count_independent_of_history(t):
    cfg, enc = _make(randomize_temporal=True)
    tok, valid = enc(_images(1, 2, t, cfg.image_size), torch.ones(1, 2, t, dtype=torch.bool))
    assert tok.shape == (1, 2, cfg.tokens_per_image, OUT_W)
    assert valid.shape == (1, 2, cfg.tokens_per_image)


def test_masked_frames_do_not_influence_output():
    cfg, enc = _make(randomize_temporal=True)
    b, v, t = 2, 2, 3
    imgs = _images(b, v, t, cfg.image_size)
    mask = torch.ones(b, v, t, dtype=torch.bool)
    mask[:, :, 0] = False
    mask[0, 1, 1] = False
    out1, _ = enc(imgs, mask)
    imgs2 = imgs.clone()
    imgs2[~mask] = torch.randn_like(imgs2[~mask]) * 100.0
    out2, _ = enc(imgs2, mask)
    torch.testing.assert_close(out1, out2, rtol=0, atol=1e-6)
    # Sanity: an unmasked history frame does influence the output once temporal blocks are active.
    imgs3 = imgs.clone()
    imgs3[1, 0, 1] = -imgs3[1, 0, 1]
    out3, _ = enc(imgs3, mask)
    assert (out3[1, 0] - out1[1, 0]).abs().max() > 1e-4
    # Also: all history masked == encoding the current frame alone.
    only_cur = torch.zeros_like(mask)
    only_cur[:, :, -1] = True
    out4, _ = enc(imgs, only_cur)
    out5, _ = enc(imgs[:, :, -1:], only_cur[:, :, -1:])
    torch.testing.assert_close(out4, out5, rtol=1e-5, atol=1e-5)


def test_temporal_causality():
    cfg, enc = _make(randomize_temporal=True)
    t = 4
    imgs = _images(1, 1, t, cfg.image_size)
    mask = torch.ones(1, 1, t, dtype=torch.bool)
    base = enc.encode_frames(imgs, mask)
    k = 1
    imgs2 = imgs.clone()
    imgs2[:, :, k] = _images(1, 1, 1, cfg.image_size, seed=7)[:, :, 0]
    pert = enc.encode_frames(imgs2, mask)
    diff = (pert - base).abs().amax(dim=(0, 1, 3, 4))  # per frame
    assert torch.all(diff[:k] == 0), diff
    assert torch.all(diff[k:] > 1e-4), diff


def test_zero_init_equals_per_frame_encoder():
    cfg, enc = _make()  # fresh init: temporal out_proj is zero
    imgs = _images(2, 2, 3, cfg.image_size)
    mask = torch.ones(2, 2, 3, dtype=torch.bool)
    out_hist, _ = enc(imgs, mask)
    out_cur, _ = enc(imgs[:, :, -1:], mask[:, :, -1:])
    torch.testing.assert_close(out_hist, out_cur, rtol=1e-5, atol=1e-5)


def test_gradients_flow():
    cfg, enc = _make()
    enc.train()
    imgs = _images(1, 2, 3, cfg.image_size)
    mask = torch.ones(1, 2, 3, dtype=torch.bool)
    tok, _ = enc(imgs, mask)
    tok.square().mean().backward()
    for name, p in enc.named_parameters():
        assert p.grad is not None, name
    # Zero-init out_proj still gets a gradient so temporal mixing can be learned.
    assert enc.temporal_blocks[0].self_attn.out_proj.weight.grad.abs().sum() > 0
    assert enc.embeddings.patch_embedding.weight.grad.abs().sum() > 0


def test_gradient_checkpointing_matches():
    cfg, enc = _make(randomize_temporal=True)
    enc.train()
    imgs = _images(1, 1, 2, cfg.image_size)
    mask = torch.ones(1, 1, 2, dtype=torch.bool)
    a, _ = enc(imgs, mask)
    enc.gradient_checkpointing = True
    b, _ = enc(imgs, mask)
    b.sum().backward()
    torch.testing.assert_close(a, b)


def test_pos_embedding_interpolation():
    cfg, enc = _make()
    tok, _ = enc(_images(1, 1, 2, 48), torch.ones(1, 1, 2, dtype=torch.bool))  # 6x6 grid vs 4x4
    assert tok.shape == (1, 1, cfg.tokens_per_image, OUT_W)


def test_state_projector():
    torch.manual_seed(0)
    sp = StateProjector(8, 32)
    s = torch.randn(2, 3, 8)
    out = sp(s)
    assert out.shape == (2, 3, 32)
    # current state (last) embedding is the same regardless of history length
    torch.testing.assert_close(sp(s[:, -1:])[:, 0], out[:, -1])
    out.sum().backward()
    assert sp.proj.weight.grad is not None and sp.pos_embedding.grad is not None


def test_full_vision_param_count():
    cfg = meson_full()
    with torch.device("meta"):
        enc = MemVisionEncoder(cfg.vision, cfg.backbone.width)
    spatial = sum(p.numel() for n, p in enc.named_parameters()
                  if not n.startswith(("temporal_blocks.", "mm_")))
    total = sum(p.numel() for p in enc.parameters())
    # SigLIP-So400m vision tower without head: ~412M.
    assert 400e6 < spatial < 420e6, spatial
    assert len(enc.temporal_blocks) == cfg.vision.depth // cfg.vision.temporal_every
    assert total < 460e6, total
    assert enc.pool_side ** 2 == cfg.vision.tokens_per_image


def test_load_siglip_weights_roundtrip():
    cfg, enc = _make(seed=0)
    _, src = _make(seed=5)
    hf = {}
    for name, p in src.state_dict().items():
        if name.startswith("temporal_blocks."):
            continue
        if name == "mm_norm.weight":
            hf["multi_modal_projector.mm_soft_emb_norm.weight"] = p
        elif name == "mm_proj.weight":
            hf["multi_modal_projector.mm_input_projection_weight"] = p.t()
        else:
            hf["vision_tower.vision_model." + name] = p
    # A checkpoint trained at a different resolution: interpolate pos-emb (2x2 → 4x4).
    info = load_siglip_weights(enc, hf)
    assert info["missing"] == []
    for name, p in src.state_dict().items():
        if not name.startswith("temporal_blocks."):
            torch.testing.assert_close(enc.state_dict()[name], p)
    pos = hf["vision_tower.vision_model.embeddings.position_embedding.weight"]
    hf["vision_tower.vision_model.embeddings.position_embedding.weight"] = pos[:4]
    load_siglip_weights(enc, hf)
    assert enc.embeddings.position_embedding.weight.shape == (16, cfg.width)
    assert math.isfinite(enc.embeddings.position_embedding.weight.sum().item())
