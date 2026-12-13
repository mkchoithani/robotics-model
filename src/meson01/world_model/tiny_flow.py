"""TinyFlowWorldModel: a small conditional flow-matching subgoal-image generator (patch DiT with adaLN-Zero).

Stand-in for the paper's BAGEL-initialised world model (Sec. 5) with the same contract:
  inputs  : current multi-view images o_t (B, G, 3, H, W), subtask text ^l_t, optional episode metadata m
  output  : G subgoal images g*_t (frame at the end of the subtask segment)
  training: conditional flow matching  L_CFM(g*_t ; g_psi(o_t, ^l_t, m))
  sampling: Euler integration (paper: 25 steps) with text + image classifier-free guidance.

Flow convention (same as the VLA, openpi style): x_t = t*eps + (1-t)*x, u = eps - x, integrate t: 1 -> 0.

Architecture: one transformer over [noisy target patches | clean context patches | text tokens]. Every token
type gets its own input projection + learned position / view embeddings; the global condition vector
c = time_emb + pooled_text + metadata_emb drives adaLN-Zero modulation in every block (DiT). Conditioning
dropout (text / image / metadata) during training enables CFG.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from meson01.world_model.base import BYTE_VOCAB, NUM_SPEED_BINS, byte_tokenize, metadata_to_ids


@dataclasses.dataclass(frozen=True)
class TinyFlowWMConfig:
    image_hw: tuple[int, int] = (32, 32)  # (H, W) the generator works at; inputs are resized to it
    patch_size: int = 8
    num_views: int = 3  # G (front, left wrist, right wrist)
    width: int = 128
    depth: int = 4
    num_heads: int = 4
    mlp_ratio: float = 4.0
    text_vocab_size: int = BYTE_VOCAB
    max_text_len: int = 48
    # Conditioning dropout (CFG). Paper doesn't state values; [impl] InstructPix2Pix-like.
    p_drop_text: float = 0.1
    p_drop_image: float = 0.1
    p_drop_metadata: float = 0.15
    # Sampling (paper: 25 denoising steps with text+image CFG).
    num_steps: int = 25
    text_cfg: float = 3.0
    image_cfg: float = 1.5
    speed_bin: int = 500

    @property
    def patches_per_view(self) -> int:
        h, w = self.image_hw
        return (h // self.patch_size) * (w // self.patch_size)


def _timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10_000.0) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = (t.float() * 1000.0)[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale[:, None]) + shift[:, None]


class _DiTBlock(nn.Module):
    def __init__(self, width: int, num_heads: int, mlp_ratio: float):
        super().__init__()
        self.num_heads = num_heads
        self.norm1 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        hidden = int(width * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(width, hidden), nn.GELU(approximate="tanh"), nn.Linear(hidden, width))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor, key_valid: torch.Tensor) -> torch.Tensor:
        b, n, w = x.shape
        sh1, sc1, g1, sh2, sc2, g2 = self.ada(c).chunk(6, dim=-1)
        h = _modulate(self.norm1(x), sh1, sc1)
        q, k, v = self.qkv(h).view(b, n, 3, self.num_heads, w // self.num_heads).permute(2, 0, 3, 1, 4)
        mask = key_valid[:, None, None, :]  # (B, 1, 1, N) True = attend
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + g1[:, None] * self.proj(a.transpose(1, 2).reshape(b, n, w))
        x = x + g2[:, None] * self.mlp(_modulate(self.norm2(x), sh2, sc2))
        return x


class TinyFlowWorldModel(nn.Module):
    """Small conditional flow-matching world model. Implements the ``WorldModel`` protocol.

    tokenizer: optional object with ``encode(str) -> list[int]`` (e.g. ``meson01.tokenizer.TextTokenizer``); its ids
    must be < ``cfg.text_vocab_size``. Default: built-in UTF-8 byte tokenizer.
    """

    def __init__(self, cfg: TinyFlowWMConfig | None = None, tokenizer: Any | None = None):
        super().__init__()
        self.cfg = cfg = cfg or TinyFlowWMConfig()
        self.tokenizer = tokenizer
        h, w = cfg.image_hw
        assert h % cfg.patch_size == 0 and w % cfg.patch_size == 0, "image_hw must be divisible by patch_size"
        pdim = 3 * cfg.patch_size**2
        W = cfg.width
        P = cfg.patches_per_view
        self.target_in = nn.Linear(pdim, W)
        self.context_in = nn.Linear(pdim, W)
        self.patch_pos = nn.Parameter(torch.randn(P, W) * 0.02)
        self.view_emb = nn.Parameter(torch.randn(cfg.num_views, W) * 0.02)
        self.type_emb = nn.Parameter(torch.randn(3, W) * 0.02)  # target / context / text
        self.text_emb = nn.Embedding(cfg.text_vocab_size, W)
        self.text_pos = nn.Parameter(torch.randn(cfg.max_text_len, W) * 0.02)
        self.null_text = nn.Parameter(torch.zeros(W))
        self.meta_emb = nn.ModuleList([nn.Embedding(NUM_SPEED_BINS, W), nn.Embedding(6, W), nn.Embedding(3, W)])
        self.time_mlp = nn.Sequential(nn.Linear(W, W), nn.SiLU(), nn.Linear(W, W))
        self.blocks = nn.ModuleList([_DiTBlock(W, cfg.num_heads, cfg.mlp_ratio) for _ in range(cfg.depth)])
        self.final_norm = nn.LayerNorm(W, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(W, 2 * W))
        self.out = nn.Linear(W, pdim)
        for m in (self.final_ada[1], self.out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------ helpers
    def tokenize(self, subtask: Sequence[str | None]) -> tuple[torch.Tensor, torch.Tensor]:
        L = self.cfg.max_text_len
        if self.tokenizer is None:
            return byte_tokenize(subtask, L)
        toks = torch.zeros((len(subtask), L), dtype=torch.long)
        mask = torch.zeros((len(subtask), L), dtype=torch.bool)
        for i, s in enumerate(subtask):
            if s is None:
                continue
            ids = list(self.tokenizer.encode(s))[:L]
            toks[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            mask[i, : len(ids)] = True
        return toks, mask

    def _patchify(self, img: torch.Tensor) -> torch.Tensor:
        """(B, G, 3, H, W) -> (B, G*P, 3*p*p)."""
        b, g, c, h, w = img.shape
        p = self.cfg.patch_size
        x = img.reshape(b, g, c, h // p, p, w // p, p).permute(0, 1, 3, 5, 2, 4, 6)
        return x.reshape(b, g * (h // p) * (w // p), c * p * p)

    def _unpatchify(self, x: torch.Tensor, g: int) -> torch.Tensor:
        b = x.shape[0]
        h, w = self.cfg.image_hw
        p = self.cfg.patch_size
        x = x.reshape(b, g, h // p, w // p, 3, p, p).permute(0, 1, 4, 2, 5, 3, 6)
        return x.reshape(b, g, 3, h, w)

    def _resize(self, img: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
        if tuple(img.shape[-2:]) == tuple(hw):
            return img
        b, g = img.shape[:2]
        out = F.interpolate(img.flatten(0, 1).float(), size=hw, mode="bilinear", align_corners=False, antialias=True)
        return out.view(b, g, 3, *hw)

    # ------------------------------------------------------------------ network
    def velocity(
        self,
        x_t: torch.Tensor,  # (B, G, 3, h, w) at cfg.image_hw
        t: torch.Tensor,  # (B,)
        context: torch.Tensor,  # (B, G, 3, h, w)
        text_tokens: torch.Tensor,  # (B, L)
        text_mask: torch.Tensor,  # (B, L) bool
        meta_ids: torch.Tensor,  # (B, 3) long
        drop_text: torch.Tensor | None = None,  # (B,) bool
        drop_image: torch.Tensor | None = None,  # (B,) bool
    ) -> torch.Tensor:
        cfg = self.cfg
        b, g = x_t.shape[:2]
        P = cfg.patches_per_view
        dev = x_t.device
        drop_text = torch.zeros(b, dtype=torch.bool, device=dev) if drop_text is None else drop_text
        drop_image = torch.zeros(b, dtype=torch.bool, device=dev) if drop_image is None else drop_image

        pos = self.patch_pos.repeat(g, 1) + self.view_emb[:g].repeat_interleave(P, dim=0)  # (G*P, W)
        tgt = self.target_in(self._patchify(x_t)) + pos + self.type_emb[0]
        ctx = self.context_in(self._patchify(context)) + pos + self.type_emb[1]
        L = text_tokens.shape[1]
        txt = self.text_emb(text_tokens) + self.text_pos[:L] + self.type_emb[2]
        text_valid = text_mask & ~drop_text[:, None]

        x = torch.cat([tgt, ctx, txt], dim=1)
        key_valid = torch.cat(
            [
                torch.ones(b, g * P, dtype=torch.bool, device=dev),
                (~drop_image)[:, None].expand(b, g * P),
                text_valid,
            ],
            dim=1,
        )

        # Global condition: time + pooled text (or learned null) + metadata.
        tv = text_valid.float()[..., None]
        pooled = (self.text_emb(text_tokens) * tv).sum(1) / tv.sum(1).clamp(min=1.0)
        pooled = torch.where(text_valid.any(1, keepdim=True), pooled, self.null_text.expand(b, -1))
        c = self.time_mlp(_timestep_embedding(t, cfg.width)) + pooled
        for i, emb in enumerate(self.meta_emb):
            c = c + emb(meta_ids[:, i])

        for blk in self.blocks:
            x = blk(x, c, key_valid)
        shift, scale = self.final_ada(c).chunk(2, dim=-1)
        v = self.out(_modulate(self.final_norm(x[:, : g * P]), shift, scale))
        return self._unpatchify(v, g)

    def _prep_text(self, subtask, subtask_mask, b, dev):
        if isinstance(subtask, torch.Tensor):
            toks = subtask.long()
            mask = (toks != 0) if subtask_mask is None else subtask_mask.bool()
            if toks.shape[1] > self.cfg.max_text_len:
                toks, mask = toks[:, : self.cfg.max_text_len], mask[:, : self.cfg.max_text_len]
        else:
            toks, mask = self.tokenize(list(subtask))
        assert toks.shape[0] == b
        return toks.to(dev), mask.to(dev)

    def _prep_meta(self, metadata, b, dev):
        if metadata is None:
            return torch.zeros((b, 3), dtype=torch.long, device=dev)
        if isinstance(metadata, torch.Tensor):
            return metadata.long().to(dev)
        return metadata_to_ids(metadata, self.cfg.speed_bin).to(dev)

    # ------------------------------------------------------------------ training
    def loss(
        self,
        obs_images: torch.Tensor,  # (B, G, 3, H, W) in [-1, 1]
        subtask_tokens: torch.Tensor | Sequence[str],  # (B, L) long ids, or list of strings
        target_images: torch.Tensor,  # (B, G, 3, H, W) in [-1, 1]
        *,
        subtask_mask: torch.Tensor | None = None,
        metadata: Sequence[Any | None] | torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Conditional flow-matching loss (MSE between predicted and target velocity) with conditioning dropout."""
        cfg = self.cfg
        b = obs_images.shape[0]
        dev = obs_images.device
        ctx = self._resize(obs_images, cfg.image_hw)
        x0 = self._resize(target_images, cfg.image_hw)
        toks, mask = self._prep_text(subtask_tokens, subtask_mask, b, dev)
        meta = self._prep_meta(metadata, b, dev)

        def rand(*shape):
            return torch.rand(*shape, generator=generator, device="cpu").to(dev)

        # t ~ Beta(1.5, 1) * 0.999 + 0.001 (Beta(a,1) via inverse CDF u^(1/a)).
        t = rand(b).pow(1.0 / 1.5) * 0.999 + 0.001
        eps = torch.randn(x0.shape, generator=generator, device="cpu").to(dev)
        x_t = t.view(b, 1, 1, 1, 1) * eps + (1 - t.view(b, 1, 1, 1, 1)) * x0
        u = eps - x0
        drop_text = rand(b) < cfg.p_drop_text
        drop_image = rand(b) < cfg.p_drop_image
        drop_meta = rand(b) < cfg.p_drop_metadata
        meta = torch.where(drop_meta[:, None], torch.zeros_like(meta), meta)
        v = self.velocity(x_t, t, ctx, toks, mask, meta, drop_text, drop_image)
        return F.mse_loss(v, u)

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def generate(
        self,
        obs_images: torch.Tensor,
        subtask: Sequence[str] | torch.Tensor,
        metadata: Sequence[Any | None] | torch.Tensor | None = None,
        *,
        num_steps: int | None = None,
        text_cfg: float | None = None,
        image_cfg: float | None = None,
        noise: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
        subtask_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Euler sampling t: 1 -> 0 with InstructPix2Pix-style text+image CFG:
        v = v(∅,∅) + s_img (v(img,∅) - v(∅,∅)) + s_txt (v(img,txt) - v(img,∅)).
        Returns images at the input resolution, clipped to [-1, 1]."""
        cfg = self.cfg
        num_steps = num_steps or cfg.num_steps
        s_txt = cfg.text_cfg if text_cfg is None else text_cfg
        s_img = cfg.image_cfg if image_cfg is None else image_cfg
        b, g = obs_images.shape[:2]
        in_hw = tuple(obs_images.shape[-2:])
        dev = obs_images.device
        ctx = self._resize(obs_images, cfg.image_hw)
        toks, mask = self._prep_text(subtask, subtask_mask, b, dev)
        meta = self._prep_meta(metadata, b, dev)
        x = noise if noise is not None else torch.randn(ctx.shape, generator=generator, device="cpu").to(dev)

        use_cfg = not (s_txt == 1.0 and s_img == 1.0)
        if use_cfg:  # 3 branches in one batch: full, image-only, unconditional
            ctx3, toks3, mask3, meta3 = ctx.repeat(3, 1, 1, 1, 1), toks.repeat(3, 1), mask.repeat(3, 1), meta.repeat(3, 1)
            f = torch.zeros(b, dtype=torch.bool, device=dev)
            tr = torch.ones(b, dtype=torch.bool, device=dev)
            drop_text = torch.cat([f, tr, tr])
            drop_image = torch.cat([f, f, tr])
        dt = -1.0 / num_steps
        for i in range(num_steps):
            t = torch.full((b,), 1.0 + i * dt, device=dev)
            if use_cfg:
                v3 = self.velocity(x.repeat(3, 1, 1, 1, 1), t.repeat(3), ctx3, toks3, mask3, meta3, drop_text, drop_image)
                v_full, v_img, v_unc = v3.chunk(3)
                v = v_unc + s_img * (v_img - v_unc) + s_txt * (v_full - v_img)
            else:
                v = self.velocity(x, t, ctx, toks, mask, meta)
            x = x + dt * v
        x = x.clamp(-1.0, 1.0)
        if in_hw != tuple(cfg.image_hw):
            x = self._resize(x, in_hw).clamp(-1.0, 1.0)
        return x
