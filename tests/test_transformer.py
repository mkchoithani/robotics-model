import dataclasses
import math

import pytest
import torch

from meson01.config import meson_full, meson_tiny
from meson01.models.attention import (
    FAST, OBS, STATE, SUBGOAL, TEXT,
    build_prefix_mask, build_suffix_mask, prefix_positions, suffix_positions,
)
from meson01.models.transformer import (
    ActionExpert, AdaRMSNorm, Backbone, KVCache, RMSNorm, apply_rope, count_parameters, is_global_layer,
    rope_cos_sin,
)

B, H = 2, 4
SEG = [OBS] * 4 + [STATE] * 2 + [TEXT] * 4 + [SUBGOAL] * 2 + [FAST] * 3


def _prefix(cfg, with_padding=True):
    seg = torch.tensor([SEG] * B)
    valid = torch.ones(B, len(SEG), dtype=torch.bool)
    if with_padding:
        valid[1, 8:10] = False  # padded text in example 1
        valid[1, 14] = False  # padded FAST
        valid[0, 0:2] = False  # missing obs tokens in example 0
    x = torch.randn(B, len(SEG), cfg.backbone.width)
    return seg, valid, x


def _models(seed=0):
    torch.manual_seed(seed)
    cfg = meson_tiny()
    bb = Backbone(cfg.backbone, cfg.vocab_size)
    ex = ActionExpert(cfg.expert)
    # Break the zero-inits so every path (norm scales, adaRMS modulation, gates) is exercised.
    with torch.no_grad():
        for m in list(bb.modules()) + list(ex.modules()):
            if isinstance(m, RMSNorm):
                m.weight.normal_(0, 0.1)
            if isinstance(m, AdaRMSNorm):
                m.dense.weight.normal_(0, 0.1)
                m.dense.bias.normal_(0, 0.1).add_(torch.tensor([0.0] * (2 * m.dense.out_features // 3) +
                                                               [1.0] * (m.dense.out_features // 3)))
    return cfg, bb, ex


def _run(cfg, bb, ex, seg, valid, x, detach=True):
    mask = build_prefix_mask(seg, valid)
    pos = prefix_positions(valid)
    hidden, kv = bb(x, mask, pos)
    sx = torch.randn(B, H, cfg.expert.width)
    cond = torch.randn(B, H, cfg.expert.cond_dim)
    smask = build_suffix_mask(seg, valid, H)
    spos = suffix_positions(seg, valid, H)
    out = ex(sx, cond, kv, smask, spos, detach_prefix=detach)
    return hidden, kv, out, (sx, cond, smask, spos, mask, pos)


def test_norms():
    x = torch.randn(3, 5, 8)
    n = RMSNorm(8)
    ref = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    torch.testing.assert_close(n(x), ref)
    ada = AdaRMSNorm(8, 6)
    y, gate = ada(x, torch.randn(3, 5, 6))
    torch.testing.assert_close(y, ref)  # zero-init: plain RMSNorm
    assert torch.all(gate == 0)
    y2, _ = ada(x, torch.randn(3, 6))  # per-example cond broadcast over tokens
    assert y2.shape == x.shape


def test_rope_relative():
    q = torch.randn(1, 1, 1, 16)
    k = torch.randn(1, 1, 1, 16)

    def score(pq, pk):
        cq, sq = rope_cos_sin(torch.tensor([[pq]]), 16, 10_000.0)
        ck, sk = rope_cos_sin(torch.tensor([[pk]]), 16, 10_000.0)
        return (apply_rope(q, cq, sq) * apply_rope(k, ck, sk)).sum()

    torch.testing.assert_close(score(5, 2), score(13, 10))


def test_shapes_and_logits():
    cfg, bb, ex = _models()
    seg, valid, x = _prefix(cfg)
    hidden, kv, out, _ = _run(cfg, bb, ex, seg, valid, x)
    n = len(SEG)
    assert hidden.shape == (B, n, cfg.backbone.width)
    assert isinstance(kv, KVCache) and len(kv) == cfg.backbone.depth
    for k, v in kv:
        assert k.shape == v.shape == (B, cfg.backbone.num_kv_heads, n, cfg.backbone.head_dim)
    assert out.shape == (B, H, cfg.expert.width)
    assert bb.logits(hidden).shape == (B, n, cfg.vocab_size)
    tok = torch.randint(0, cfg.vocab_size, (B, 5))
    e = bb.embed(tok)
    torch.testing.assert_close(e, bb.embed_tokens(tok) * math.sqrt(cfg.backbone.width))


def test_no_nan_with_padding():
    cfg, bb, ex = _models()
    seg, valid, x = _prefix(cfg)
    valid[1, :] = False  # an example with no valid prefix at all
    hidden, kv, out, _ = _run(cfg, bb, ex, seg, valid, x)
    assert torch.isfinite(hidden).all() and torch.isfinite(out).all()
    # A user mask with fully-masked rows must not produce NaNs either.
    pos = prefix_positions(valid)
    h2, _ = bb(x, torch.zeros(B, len(SEG), len(SEG), dtype=torch.bool), pos)
    assert torch.isfinite(h2).all()


def test_padding_does_not_affect_valid_tokens():
    cfg, bb, ex = _models()
    seg, valid, x = _prefix(cfg)
    hidden, _, out, (sx, cond, smask, spos, *_ ) = _run(cfg, bb, ex, seg, valid, x)
    x2 = x.clone()
    x2[~valid] = 1e3 * torch.randn_like(x2[~valid])
    hidden2, kv2 = bb(x2, build_prefix_mask(seg, valid), prefix_positions(valid))
    torch.testing.assert_close(hidden[valid], hidden2[valid])
    out2 = ex(sx, cond, kv2, smask, spos, detach_prefix=True)
    torch.testing.assert_close(out, out2)


def test_fast_tokens_do_not_affect_actions_or_earlier_prefix():
    cfg, bb, ex = _models()
    seg, valid, x = _prefix(cfg)
    hidden, kv, out, (sx, cond, *_ ) = _run(cfg, bb, ex, seg, valid, x)
    keep = seg[0] != FAST
    seg2, valid2, xx = seg[:, keep], valid[:, keep], x[:, keep]
    hidden2, kv2 = bb(xx, build_prefix_mask(seg2, valid2), prefix_positions(valid2))
    torch.testing.assert_close(hidden[:, keep][valid2], hidden2[valid2])
    out2 = ex(sx, cond, kv2, build_suffix_mask(seg2, valid2, H), suffix_positions(seg2, valid2, H), True)
    torch.testing.assert_close(out, out2)


@pytest.mark.parametrize("detach", [True, False])
def test_knowledge_insulation(detach):
    cfg, bb, ex = _models()
    seg, valid, x = _prefix(cfg)
    x.requires_grad_(True)
    _, _, out, _ = _run(cfg, bb, ex, seg, valid, x, detach=detach)
    out.pow(2).mean().backward()
    bb_grads = [p.grad for p in bb.parameters() if p.grad is not None]
    bb_norm = sum(g.abs().sum() for g in bb_grads) if bb_grads else torch.tensor(0.0)
    ex_norm = sum(p.grad.abs().sum() for p in ex.parameters() if p.grad is not None)
    assert ex_norm > 0
    if detach:
        assert bb_norm == 0 and (x.grad is None or x.grad.abs().sum() == 0)
    else:
        assert bb_norm > 0 and x.grad.abs().sum() > 0


def _reference_joint(cfg, bb, ex, x, sx, cond, mask, pos, smask, spos):
    """π0-style joint forward over concat(prefix, suffix) with one combined (N+H)² mask, explicit softmax."""
    n, h = x.shape[1], sx.shape[1]
    full = torch.zeros(B, n + h, n + h, dtype=torch.bool)
    full[:, :n, :n] = mask
    full[:, n:, :] = smask
    full |= torch.eye(n + h, dtype=torch.bool)
    for i in range(cfg.backbone.depth):
        lb, le = bb.layers[i], ex.layers[i]
        rope = bb.layer_rope[i]
        hb = lb.input_layernorm(x)
        he, g1 = le.input_layernorm(sx, cond)
        qb, kb, vb = lb.self_attn.qkv(hb, pos, rope)
        qe, ke, ve = le.self_attn.qkv(he, spos, rope)
        q, k, v = (torch.cat(t, dim=2) for t in ((qb, qe), (kb, ke), (vb, ve)))
        rep = q.shape[1] // k.shape[1]
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        s = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
        s = s.masked_fill(~full[:, None], float("-inf"))
        o = (s.softmax(-1) @ v).transpose(1, 2).reshape(B, n + h, -1)
        x = x + lb.post_attention_layernorm(lb.self_attn.o_proj(o[:, :n]))
        sx = sx + le.post_attention_layernorm(le.self_attn.o_proj(o[:, n:])) * g1
        x = x + lb.post_feedforward_layernorm(lb.mlp(lb.pre_feedforward_layernorm(x)))
        he, g2 = le.pre_feedforward_layernorm(sx, cond)
        sx = sx + le.post_feedforward_layernorm(le.mlp(he)) * g2
    return bb.norm(x), ex.norm(sx, cond)[0]


def test_kv_cache_matches_joint_reference():
    cfg, bb, ex = _models()
    seg, valid, x = _prefix(cfg)
    hidden, _, out, (sx, cond, smask, spos, mask, pos) = _run(cfg, bb, ex, seg, valid, x)
    ref_hidden, ref_out = _reference_joint(cfg, bb, ex, x, sx, cond, mask, pos, smask, spos)
    torch.testing.assert_close(hidden[valid], ref_hidden[valid], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(out, ref_out, atol=1e-5, rtol=1e-4)


def test_incremental_decoding_matches_full():
    cfg, bb, _ = _models()
    n = 6
    x = torch.randn(1, n, cfg.backbone.width)
    causal = torch.tril(torch.ones(n, n, dtype=torch.bool))[None]
    pos = torch.arange(n)[None]
    full, _ = bb(x, causal, pos)
    h1, kv = bb(x[:, :4], causal[:, :4, :4], pos[:, :4])
    h2, kv2 = bb(x[:, 4:], causal[:, 4:, :], pos[:, 4:], past_kv=kv)
    torch.testing.assert_close(torch.cat([h1, h2], 1), full, atol=1e-5, rtol=1e-4)
    assert kv2[0][0].shape[2] == n


def test_sliding_window_layers():
    cfg = dataclasses.replace(meson_tiny().backbone, depth=3, sliding_window=2, global_every=3)
    assert [is_global_layer(cfg, i) for i in range(3)] == [False, False, True]
    torch.manual_seed(0)
    bb = Backbone(cfg, 32)
    assert bb.layer_rope[0][0] == 10_000.0 and bb.layer_rope[2][0] == cfg.rope_theta
    n = 8
    x = torch.randn(1, n, cfg.width)
    mask = torch.ones(1, n, n, dtype=torch.bool)
    h, _ = bb(x, mask, torch.arange(n)[None])
    assert torch.isfinite(h).all()
    full = dataclasses.replace(cfg, sliding_window=None)
    bb2 = Backbone(full, 32)
    bb2.load_state_dict(bb.state_dict())
    bb2.layer_rope = bb.layer_rope
    h2, _ = bb2(x, mask, torch.arange(n)[None])
    assert not torch.allclose(h, h2)  # the window changed the computation


def test_param_counts_full_on_meta():
    cfg = meson_full()
    with torch.device("meta"):
        bb = Backbone(cfg.backbone, cfg.vocab_size)
        ex = ActionExpert(cfg.expert)
    n_ex = count_parameters(ex)
    n_bb = count_parameters(bb, exclude=("embed_tokens",))
    assert 0.80e9 <= n_ex <= 0.95e9, n_ex
    # Gemma3-4B text decoder without embeddings ≈ 3.2B (262k×2560 embeddings ≈ 0.67B on top).
    assert 3.0e9 <= n_bb <= 3.5e9, n_bb
    assert count_parameters(bb) - n_bb == cfg.vocab_size * cfg.backbone.width
