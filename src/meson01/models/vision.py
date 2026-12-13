"""Vision tower for meson0.1: SigLIP-So400m ViT (Gemma3 vision tower) + MEM-style video-history compression.

Layout of the encoder (module names mirror HF ``SiglipVisionModel`` so pretrained weights map 1:1):

    embeddings.patch_embedding      Conv2d(3, W, k=p, s=p)
    embeddings.position_embedding   Embedding(num_patches, W)       (bicubically interpolated if the grid differs)
    encoder.layers[i]               pre-LN block: LN → MHA → +res, LN → MLP(GELU-tanh) → +res
    post_layernorm                  LayerNorm(W)

MEM-style space-time compression (our reading of the paper; internals are unpublished):
  * every frame of a view is encoded by the shared *spatial* blocks (B·V·T folded into the batch);
  * after every ``temporal_every`` spatial blocks a **causal temporal self-attention** block mixes the T
    frames at each patch position (B·V·P folded into the batch).  Keys of missing frames are masked out;
    frame t only sees frames ≤ t.  A learned temporal position embedding (indexed by "frames ago", so the
    current frame always has index 0) is added to the temporal block's normalized input only, and the
    block's output projection is zero-initialised → at init the encoder is exactly a per-frame SigLIP
    encoder and pretrained weights keep working;
  * at the output only the **current (last) frame's** tokens are kept, so the token count is
    independent of T; patches are 2-D average-pooled to ``tokens_per_image`` (Gemma3 style) and then
    projected with RMSNorm + Linear to the backbone width (Gemma3 ``multi_modal_projector``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from meson01.config import VisionConfig

__all__ = [
    "MemVisionEncoder",
    "StateProjector",
    "load_siglip_weights",
]

_LN_EPS = 1e-6


class _RMSNorm(nn.Module):
    """Gemma-style RMSNorm: ``x / rms(x) * (1 + weight)`` (weight zero-initialised)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x32 * (1.0 + self.weight.float())).to(dtype)


class SiglipAttention(nn.Module):
    def __init__(self, width: int, num_heads: int):
        super().__init__()
        assert width % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = width // num_heads
        self.q_proj = nn.Linear(width, width)
        self.k_proj = nn.Linear(width, width)
        self.v_proj = nn.Linear(width, width)
        self.out_proj = nn.Linear(width, width)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None,
                qk_extra: torch.Tensor | None = None) -> torch.Tensor:
        """x: (N, L, W). attn_mask: bool, broadcastable to (N, heads, L, L), True = attend.
        qk_extra: optional (L, W) added to the query/key input only (temporal position embedding)."""
        n, l, _ = x.shape
        qk_in = x if qk_extra is None else x + qk_extra
        q = self.q_proj(qk_in).view(n, l, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(qk_in).view(n, l, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(n, l, self.num_heads, self.head_dim).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.out_proj(o.transpose(1, 2).reshape(n, l, -1))


class SiglipMLP(nn.Module):
    def __init__(self, width: int, mlp_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(width, mlp_dim)
        self.fc2 = nn.Linear(mlp_dim, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class SiglipEncoderLayer(nn.Module):
    """Spatial (per-frame) pre-LN transformer block."""

    def __init__(self, width: int, num_heads: int, mlp_dim: int):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(width, eps=_LN_EPS)
        self.self_attn = SiglipAttention(width, num_heads)
        self.layer_norm2 = nn.LayerNorm(width, eps=_LN_EPS)
        self.mlp = SiglipMLP(width, mlp_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.layer_norm1(x))
        return x + self.mlp(self.layer_norm2(x))


class TemporalAttentionBlock(nn.Module):
    """Causal self-attention across the T frames at one patch position (MEM-style)."""

    def __init__(self, width: int, num_heads: int, max_frames: int):
        super().__init__()
        self.layer_norm = nn.LayerNorm(width, eps=_LN_EPS)
        self.self_attn = SiglipAttention(width, num_heads)
        self.time_embedding = nn.Parameter(torch.empty(max_frames, width))
        self.max_frames = max_frames

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        """x: (N, T, W) with N = B·V·P; attn_mask: (N or 1, 1, T, T) bool."""
        t = x.shape[1]
        if t > self.max_frames:
            raise ValueError(f"T={t} frames exceeds max_frames={self.max_frames}")
        # index by "frames ago": the current (last) frame always gets embedding 0.
        pos = self.time_embedding[:t].flip(0)
        return x + self.self_attn(self.layer_norm(x), attn_mask=attn_mask, qk_extra=pos)


class SiglipVisionEmbeddings(nn.Module):
    def __init__(self, cfg: VisionConfig):
        super().__init__()
        self.patch_size = cfg.patch_size
        self.grid = cfg.image_size // cfg.patch_size
        self.patch_embedding = nn.Conv2d(3, cfg.width, kernel_size=cfg.patch_size, stride=cfg.patch_size)
        self.position_embedding = nn.Embedding(self.grid * self.grid, cfg.width)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """pixels: (N, 3, H, W) → (N, gh·gw, width)."""
        x = self.patch_embedding(pixels.to(self.patch_embedding.weight.dtype))
        gh, gw = x.shape[-2:]
        x = x.flatten(2).transpose(1, 2)
        pos = self.position_embedding.weight
        if (gh, gw) != (self.grid, self.grid):
            pos = _interpolate_pos_embed(pos, (self.grid, self.grid), (gh, gw))
        return x + pos.to(x.dtype)


def _interpolate_pos_embed(pos: torch.Tensor, src_grid: tuple[int, int], dst_grid: tuple[int, int]) -> torch.Tensor:
    """Bicubic interpolation of a (gh·gw, W) learned position table to a new grid."""
    w = pos.shape[-1]
    grid = pos.reshape(1, *src_grid, w).permute(0, 3, 1, 2).float()
    grid = F.interpolate(grid, size=dst_grid, mode="bicubic", align_corners=False)
    return grid.permute(0, 2, 3, 1).reshape(dst_grid[0] * dst_grid[1], w).to(pos.dtype)


class SiglipEncoder(nn.Module):
    def __init__(self, cfg: VisionConfig):
        super().__init__()
        self.layers = nn.ModuleList(
            [SiglipEncoderLayer(cfg.width, cfg.num_heads, cfg.mlp_dim) for _ in range(cfg.depth)]
        )


class MemVisionEncoder(nn.Module):
    """SigLIP ViT with MEM-style causal temporal compression of a per-view frame history.

    forward(images[B,V,T,3,H,W], frame_mask[B,V,T]) -> (tokens[B,V,P,out_width], token_valid[B,V,P])
    with P = cfg.tokens_per_image, independent of T.  The current frame is the LAST index along T.
    """

    def __init__(self, cfg: VisionConfig, out_width: int, max_frames: int = 16):
        super().__init__()
        self.cfg = cfg
        self.out_width = out_width
        self.max_frames = max_frames
        self.embeddings = SiglipVisionEmbeddings(cfg)
        self.encoder = SiglipEncoder(cfg)
        self.post_layernorm = nn.LayerNorm(cfg.width, eps=_LN_EPS)
        # temporal_blocks[j] runs after spatial block (j+1)*temporal_every - 1.
        every = cfg.temporal_every
        n_temporal = cfg.depth // every if every > 0 else 0
        self.temporal_blocks = nn.ModuleList(
            [TemporalAttentionBlock(cfg.width, cfg.num_heads, max_frames) for _ in range(n_temporal)]
        )
        # Gemma3 multi_modal_projector: RMSNorm (1+w) + bias-free linear.
        self.mm_norm = _RMSNorm(cfg.width)
        self.mm_proj = nn.Linear(cfg.width, out_width, bias=False)

        grid = cfg.image_size // cfg.patch_size
        side = math.isqrt(cfg.tokens_per_image)
        if side * side != cfg.tokens_per_image:
            raise ValueError(f"tokens_per_image={cfg.tokens_per_image} must be a perfect square")
        if side > grid:
            raise ValueError(f"tokens_per_image side {side} exceeds patch grid {grid}")
        self.pool_side = side
        self.gradient_checkpointing = False
        self.reset_parameters()

    # ------------------------------------------------------------------ init
    def reset_parameters(self) -> None:
        w = self.cfg.width
        nn.init.normal_(self.embeddings.position_embedding.weight, std=1.0 / math.sqrt(w))
        nn.init.trunc_normal_(self.embeddings.patch_embedding.weight, std=0.02)
        nn.init.zeros_(self.embeddings.patch_embedding.bias)
        attn_modules = [layer.self_attn for layer in self.encoder.layers] + [b.self_attn for b in self.temporal_blocks]
        for attn in attn_modules:
            for lin in (attn.q_proj, attn.k_proj, attn.v_proj, attn.out_proj):
                nn.init.xavier_uniform_(lin.weight)
                nn.init.zeros_(lin.bias)
        for layer in self.encoder.layers:
            nn.init.xavier_uniform_(layer.mlp.fc1.weight)
            nn.init.xavier_uniform_(layer.mlp.fc2.weight)
            nn.init.normal_(layer.mlp.fc1.bias, std=1e-6)
            nn.init.normal_(layer.mlp.fc2.bias, std=1e-6)
        for block in self.temporal_blocks:
            # zero-init residual branch → identity at init (encoder == per-frame image encoder).
            nn.init.zeros_(block.self_attn.out_proj.weight)
            nn.init.zeros_(block.self_attn.out_proj.bias)
            nn.init.normal_(block.time_embedding, std=0.02)
        nn.init.zeros_(self.mm_norm.weight)
        nn.init.normal_(self.mm_proj.weight, std=1.0 / math.sqrt(w))

    # --------------------------------------------------------------- helpers
    def _temporal_mask(self, frame_mask: torch.Tensor) -> torch.Tensor:
        """frame_mask: (N, T) bool → (N, 1, T, T): causal ∧ key-valid, always allowing self (no NaNs)."""
        t = frame_mask.shape[-1]
        causal = torch.ones(t, t, dtype=torch.bool, device=frame_mask.device).tril()
        eye = torch.eye(t, dtype=torch.bool, device=frame_mask.device)
        return ((causal & frame_mask[:, None, :]) | eye)[:, None]

    def _run(self, fn, *args):
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def encode_frames(self, images: torch.Tensor, frame_mask: torch.Tensor) -> torch.Tensor:
        """Run the space-time ViT. images (B,V,T,3,H,W), frame_mask (B,V,T) →
        post-LN patch features of every frame, (B, V, T, N_patches, width).

        Missing frames are zeroed at the input and masked as temporal keys, so they cannot influence
        any valid frame. Frame t depends only on frames ≤ t (causal)."""
        b, v, t = images.shape[:3]
        if t > self.max_frames:
            raise ValueError(f"T={t} exceeds max_frames={self.max_frames}")
        frame_mask = frame_mask.to(torch.bool)
        pixels = torch.where(frame_mask[..., None, None, None], images, torch.zeros((), dtype=images.dtype,
                                                                                     device=images.device))
        x = self.embeddings(pixels.reshape(b * v * t, *images.shape[3:]))  # (BVT, N, W)
        n, w = x.shape[1], x.shape[2]

        every = self.cfg.temporal_every
        tmask = None
        if len(self.temporal_blocks) > 0:
            # NB: temporal blocks also run at T=1 (self-attention to the frame itself = out_proj(v)), so
            # the single-frame path stays consistent with the history path after training.
            tmask = self._temporal_mask(frame_mask.reshape(b * v, t))  # (BV, 1, T, T)
            tmask = tmask[:, None].expand(b * v, n, 1, t, t).reshape(b * v * n, 1, t, t)
        for i, layer in enumerate(self.encoder.layers):
            x = self._run(layer, x)
            if every > 0 and (i + 1) % every == 0:
                j = (i + 1) // every - 1
                if j < len(self.temporal_blocks):
                    # (BV, T, N, W) → (BV, N, T, W) → (BV·N, T, W)
                    xt = x.view(b * v, t, n, w).transpose(1, 2).reshape(b * v * n, t, w)
                    xt = self._run(self.temporal_blocks[j], xt, tmask)
                    x = xt.view(b * v, n, t, w).transpose(1, 2).reshape(b * v * t, n, w)
        x = self.post_layernorm(x)
        return x.view(b, v, t, n, w)

    def _pool_project(self, feats: torch.Tensor) -> torch.Tensor:
        """feats (M, N, W) → (M, tokens_per_image, out_width). Gemma3-style 2-D average pool."""
        m, n, w = feats.shape
        g = math.isqrt(n)
        grid = feats.transpose(1, 2).reshape(m, w, g, g)
        s = self.pool_side
        if g % s == 0:
            grid = F.avg_pool2d(grid, kernel_size=g // s, stride=g // s)
        else:
            grid = F.adaptive_avg_pool2d(grid, s)
        pooled = grid.flatten(2).transpose(1, 2)  # (M, s·s, W)
        return self.mm_proj(self.mm_norm(pooled))

    # --------------------------------------------------------------- public
    def forward(self, images: torch.Tensor, frame_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, v, t = images.shape[:3]
        frame_mask = frame_mask.to(torch.bool)
        if t > 1 and len(self.temporal_blocks) == 0:
            # No temporal mixing: only the current frame matters, skip the history entirely.
            images, frame_mask, t = images[:, :, -1:], frame_mask[:, :, -1:], 1
        valid = frame_mask[:, :, -1, None].expand(b, v, self.cfg.tokens_per_image)
        # Skip work that cannot affect valid outputs: views whose current frame is missing for every example,
        # and leading history slots missing for every example (time positions count back from the current
        # frame, and masked frames never influence valid ones, so the result is unchanged).
        view_keep = frame_mask[:, :, -1].any(0)
        t_any = frame_mask.any(dim=(0, 1))
        t0 = int(t_any.int().argmax()) if bool(t_any.any()) else t - 1
        vidx = view_keep.nonzero(as_tuple=True)[0]
        tokens = images.new_zeros(b, v, self.cfg.tokens_per_image, self.out_width,
                                  dtype=self.mm_proj.weight.dtype)
        if vidx.numel() > 0:
            sub_img, sub_mask = images[:, vidx, t0:], frame_mask[:, vidx, t0:]
            feats = self.encode_frames(sub_img, sub_mask)[:, :, -1]  # current frame only (B, V', N, W)
            sub_tok = self._pool_project(feats.reshape(b * len(vidx), *feats.shape[2:]))
            tokens = tokens.to(sub_tok.dtype)
            tokens[:, vidx] = sub_tok.view(b, len(vidx), self.cfg.tokens_per_image, self.out_width)
        tokens = tokens * valid[..., None].to(tokens.dtype)
        return tokens, valid.clone()

    def encode_single(self, images: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Subgoal images (B, G, 3, H, W), mask (B, G) → (tokens[B,G,P,out_width], valid[B,G,P])."""
        return self.forward(images[:, :, None], mask[:, :, None])


class StateProjector(nn.Module):
    """One backbone token per history state: Linear(state_dim → width) + learned history-position embedding.

    Positions are indexed by "steps ago" (current state = 0), so the current state's embedding does not
    depend on how many history states are given.
    """

    def __init__(self, state_dim: int, out_width: int, max_history: int = 16):
        super().__init__()
        self.proj = nn.Linear(state_dim, out_width)
        self.pos_embedding = nn.Parameter(torch.empty(max_history, out_width))
        self.max_history = max_history
        nn.init.normal_(self.pos_embedding, std=0.02)
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        t = state.shape[1]
        if t > self.max_history:
            raise ValueError(f"T={t} exceeds max_history={self.max_history}")
        x = self.proj(state.to(self.proj.weight.dtype))
        return x + self.pos_embedding[:t].flip(0).to(x.dtype)


# ---------------------------------------------------------------------------------------------- weights
_HF_PREFIXES = (
    "model.vision_tower.vision_model.",  # Gemma3ForConditionalGeneration (transformers ≥ 4.50 layout)
    "vision_tower.vision_model.",  # Gemma3 / PaliGemma
    "vision_model.",  # SiglipVisionModel / SiglipModel
    "",
)
_HF_PROJ_PREFIXES = ("model.multi_modal_projector.", "multi_modal_projector.")


def load_siglip_weights(encoder: MemVisionEncoder, hf_state_dict: Mapping[str, torch.Tensor],
                        strict: bool = True) -> dict[str, list[str]]:
    """Copy HF SigLIP vision-tower weights (and, if present, the Gemma3 ``multi_modal_projector``) into
    ``encoder``. Temporal blocks are left untouched (zero-init output → pretrained behaviour preserved).

    Accepts state dicts from ``SiglipVisionModel``, ``SiglipModel`` or ``Gemma3ForConditionalGeneration``.
    Position embeddings are bicubically interpolated if the patch grid differs. Returns
    ``{"loaded": [...], "missing": [...]}`` (encoder parameter names). With ``strict=True`` raises if any
    spatial ViT parameter is missing or has a mismatched shape.
    """
    sd = dict(hf_state_dict)
    prefix = None
    for p in _HF_PREFIXES:
        if f"{p}embeddings.patch_embedding.weight" in sd:
            prefix = p
            break
    if prefix is None:
        raise KeyError("could not find SigLIP vision weights (embeddings.patch_embedding.weight) in state dict")

    own = encoder.state_dict()
    loaded, missing = [], []

    def _copy(dst: str, src: torch.Tensor) -> None:
        tgt = own[dst]
        if dst == "embeddings.position_embedding.weight" and src.shape != tgt.shape:
            sg = math.isqrt(src.shape[0])
            dg = math.isqrt(tgt.shape[0])
            src = _interpolate_pos_embed(src, (sg, sg), (dg, dg))
        if src.shape != tgt.shape:
            raise ValueError(f"shape mismatch for {dst}: checkpoint {tuple(src.shape)} vs model {tuple(tgt.shape)}")
        with torch.no_grad():
            tgt.copy_(src.to(dtype=tgt.dtype, device=tgt.device))
        loaded.append(dst)

    for name in own:
        if name.startswith(("temporal_blocks.", "mm_")):
            continue
        key = prefix + name
        if key in sd:
            _copy(name, sd[key])
        else:
            missing.append(name)

    # Gemma3 projector: mm_soft_emb_norm.weight (RMSNorm, 1+w convention) and
    # mm_input_projection_weight of shape (vision_width, text_width), applied as x @ W.
    for pp in _HF_PROJ_PREFIXES:
        nk, wk = f"{pp}mm_soft_emb_norm.weight", f"{pp}mm_input_projection_weight"
        if nk in sd and wk in sd:
            _copy("mm_norm.weight", sd[nk])
            _copy("mm_proj.weight", sd[wk].t())
            break
    else:
        missing += ["mm_norm.weight", "mm_proj.weight"]

    if strict:
        core_missing = [m for m in missing if not m.startswith("mm_")]
        if core_missing:
            raise KeyError(f"missing SigLIP weights: {core_missing[:8]}{'...' if len(core_missing) > 8 else ''}")
    return {"loaded": loaded, "missing": missing}
