"""Gemma3-style VLM backbone and the meson0.1 action expert with shared (π0-style) attention.

Gemma3 decoder layer (4 norms)::

    h = x + post_attention_layernorm(attn(input_layernorm(x)))
    y = h + post_feedforward_layernorm(mlp(pre_feedforward_layernorm(h)))

with GQA, RoPE (local layers: theta=10k; global layers: ``cfg.rope_theta`` with optional linear scaling), q/k
RMSNorm, GeGLU(tanh) MLP, ``(1 + w)`` RMSNorm, embeddings scaled by ``sqrt(width)``, tied output embedding,
and sliding-window attention on all layers except every ``global_every``-th one (disabled when
``sliding_window is None``).

Action expert layer: identical layout, but the two *pre* norms are adaptive RMSNorms conditioned on the
(per-token) flow-time embedding, and the residual branches are gated (π0.5 / adaLN-Zero style). In layer
``i`` the expert's queries attend ``concat(prefix_k_i, own_k_i)``, where ``prefix_k_i`` / ``prefix_v_i`` come
from the backbone's KV cache (``.detach()``-ed for knowledge insulation).

Module names in ``Backbone`` mirror Hugging Face ``Gemma3TextModel`` so ``load_gemma3_weights`` is a rename.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import re
from collections.abc import Iterable, Mapping

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _checkpoint
from torch import nn

from meson01.config import TransformerConfig

LOCAL_ROPE_THETA = 10_000.0  # Gemma3 ``rope_local_base_freq``

Rope = tuple[float, float]  # (theta, linear scaling factor)


class KVCache(list):
    """Per-layer ``(k, v)`` list; k/v: ``Tensor[B, num_kv_heads, N, head_dim]`` (k already RoPE'd + k-normed).

    Extra (optional) metadata used by the action expert and incremental decoding:
      * ``positions``: ``Long[B, N]`` RoPE positions of the cached keys.
      * ``rope``: per-layer ``(theta, scaling)`` used to rotate the cached keys, so expert queries in layer ``i``
        are rotated consistently with the backbone's keys in layer ``i``.
    A plain ``list`` of ``(k, v)`` is also accepted everywhere a ``KVCache`` is expected.
    """

    def __init__(self, layers: Iterable = (), *, positions: torch.Tensor | None = None,
                 rope: list[Rope] | None = None):
        super().__init__(layers)
        self.positions = positions
        self.rope = rope


# ----------------------------------------------------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------------------------------------------------


def _rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)


class RMSNorm(nn.Module):
    """Gemma RMSNorm: ``x / rms(x) * (1 + weight)``, weight zero-initialised, computed in float32."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (_rms(x, self.eps) * (1.0 + self.weight.float())).to(x.dtype)


class AdaRMSNorm(nn.Module):
    """Adaptive RMSNorm (π0.5): ``(x / rms(x)) * (1 + scale) + shift`` and a residual ``gate``.

    ``scale, shift, gate = Linear(cond_dim → 3·width)(cond)``. The modulation is zero-initialised, so at init the
    norm is a plain (unit-scale) RMSNorm and the gate is 0 (residual branches start closed, adaLN-Zero).
    ``cond`` is ``[B, cond_dim]`` (broadcast over tokens) or ``[B, N, cond_dim]`` (per token).
    """

    def __init__(self, width: int, cond_dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.dense = nn.Linear(cond_dim, 3 * width, bias=True)
        nn.init.zeros_(self.dense.weight)
        nn.init.zeros_(self.dense.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if cond.dim() == x.dim() - 1:
            cond = cond.unsqueeze(-2)
        mod = self.dense(cond)
        scale, shift, gate = mod.chunk(3, dim=-1)
        out = _rms(x, self.eps) * (1.0 + scale.float()) + shift.float()
        return out.to(x.dtype), gate.to(x.dtype)


class GeGLU(nn.Module):
    """Gemma MLP: ``down(gelu_tanh(gate(x)) * up(x))``."""

    def __init__(self, width: int, mlp_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(width, mlp_dim, bias=False)
        self.up_proj = nn.Linear(width, mlp_dim, bias=False)
        self.down_proj = nn.Linear(mlp_dim, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.gelu(self.gate_proj(x), approximate="tanh") * self.up_proj(x))


def rope_cos_sin(positions: torch.Tensor, head_dim: int, theta: float, scaling: float = 1.0,
                 dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
    """``cos, sin`` of shape ``[B, N, head_dim]`` (HF rotate-half convention)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=positions.device, dtype=torch.float32) / head_dim))
    freqs = (positions.float() / scaling)[..., None] * inv_freq
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: ``[B, heads, N, head_dim]``; cos/sin: ``[B, N, head_dim]``."""
    cos, sin = cos[:, None], sin[:, None]
    return x * cos + _rotate_half(x) * sin


class Attention(nn.Module):
    """GQA projections + q/k RMSNorm + RoPE. Attention itself is done by the caller (to allow shared attention)."""

    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        if cfg.num_heads % cfg.num_kv_heads:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        self.q_proj = nn.Linear(cfg.width, cfg.num_heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.width, cfg.num_kv_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.width, cfg.num_kv_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.num_heads * cfg.head_dim, cfg.width, bias=False)
        self.qk_norm = cfg.qk_norm
        if cfg.qk_norm:
            self.q_norm = RMSNorm(cfg.head_dim)
            self.k_norm = RMSNorm(cfg.head_dim)

    def qkv(self, x: torch.Tensor, positions: torch.Tensor, rope: Rope):
        b, n, _ = x.shape
        q = self.q_proj(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, n, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, n, self.num_kv_heads, self.head_dim).transpose(1, 2)
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        cos, sin = rope_cos_sin(positions, self.head_dim, rope[0], rope[1], dtype=q.dtype)
        return apply_rope(q, cos, sin), apply_rope(k, cos, sin), v

    def attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """q: ``[B, Hq, Nq, D]``, k/v: ``[B, Hkv, Nk, D]``, mask: ``Bool[B, Nq, Nk]`` (True = attend)."""
        if k.shape[1] != self.num_heads:
            rep = self.num_heads // k.shape[1]
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None], scale=self.head_dim ** -0.5)
        b, _, n, _ = out.shape
        return self.o_proj(out.transpose(1, 2).reshape(b, n, self.num_heads * self.head_dim))


def is_global_layer(cfg: TransformerConfig, layer_idx: int) -> bool:
    """Gemma3: layer ``i`` is global iff ``(i + 1) % global_every == 0``; all layers global without a window."""
    return cfg.sliding_window is None or (layer_idx + 1) % cfg.global_every == 0


def _force_self(mask: torch.Tensor) -> torch.Tensor:
    """Let query ``i`` of ``Nq`` attend key ``Nk - Nq + i`` (itself) so no row is fully masked."""
    nq, nk = mask.shape[-2], mask.shape[-1]
    eye = torch.zeros(nq, nk, dtype=torch.bool, device=mask.device)
    idx = torch.arange(nq, device=mask.device)
    eye[idx, nk - nq + idx] = True
    return mask | eye


class DecoderLayer(nn.Module):
    """Gemma3 decoder layer; with ``cond_dim > 0`` the pre-norms are AdaRMSNorm and residuals are gated."""

    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.adaptive = cfg.cond_dim > 0
        self.self_attn = Attention(cfg)
        self.mlp = GeGLU(cfg.width, cfg.mlp_dim)
        if self.adaptive:
            self.input_layernorm = AdaRMSNorm(cfg.width, cfg.cond_dim)
            self.pre_feedforward_layernorm = AdaRMSNorm(cfg.width, cfg.cond_dim)
        else:
            self.input_layernorm = RMSNorm(cfg.width)
            self.pre_feedforward_layernorm = RMSNorm(cfg.width)
        self.post_attention_layernorm = RMSNorm(cfg.width)
        self.post_feedforward_layernorm = RMSNorm(cfg.width)

    def _norm(self, norm: nn.Module, x: torch.Tensor, cond: torch.Tensor | None):
        if self.adaptive:
            if cond is None:
                raise ValueError("adaptive layer requires `cond`")
            return norm(x, cond)
        return norm(x), None

    def forward(self, x, positions, rope: Rope, mask, cond=None, prefix_kv=None, past_kv=None):
        """Returns ``(x_out, (k, v))`` where ``(k, v)`` are this layer's *own* new keys/values (plus ``past_kv``)."""
        h, gate = self._norm(self.input_layernorm, x, cond)
        q, k, v = self.self_attn.qkv(h, positions, rope)
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        k_all, v_all = k, v
        if prefix_kv is not None:
            k_all = torch.cat([prefix_kv[0], k], dim=2)
            v_all = torch.cat([prefix_kv[1], v], dim=2)
        attn = self.post_attention_layernorm(self.self_attn.attend(q, k_all, v_all, mask))
        x = x + (attn if gate is None else attn * gate)
        h, gate = self._norm(self.pre_feedforward_layernorm, x, cond)
        ff = self.post_feedforward_layernorm(self.mlp(h))
        x = x + (ff if gate is None else ff * gate)
        return x, (k, v)


# ----------------------------------------------------------------------------------------------------------------
# Backbone
# ----------------------------------------------------------------------------------------------------------------


class Backbone(nn.Module):
    """Gemma3 text decoder (the VLM backbone). Input is already-embedded tokens (images/state/text/FAST)."""

    def __init__(self, cfg: TransformerConfig, vocab_size: int, *, rope_local_theta: float = LOCAL_ROPE_THETA,
                 rope_scaling: float = 1.0):
        super().__init__()
        self.cfg = cfg
        self.vocab_size = vocab_size
        self.embed_tokens = nn.Embedding(vocab_size, cfg.width)
        nn.init.normal_(self.embed_tokens.weight, std=cfg.width ** -0.5)
        self.layers = nn.ModuleList([DecoderLayer(dataclasses.replace(cfg, cond_dim=0)) for _ in range(cfg.depth)])
        self.norm = RMSNorm(cfg.width)
        self.gradient_checkpointing = False
        self.layer_rope: list[Rope] = [
            (cfg.rope_theta, rope_scaling) if is_global_layer(cfg, i) else (rope_local_theta, 1.0)
            for i in range(cfg.depth)
        ]

    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        e = self.embed_tokens(tokens)
        return e * torch.tensor(math.sqrt(self.cfg.width), dtype=e.dtype, device=e.device)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor, positions: torch.Tensor,
                past_kv: KVCache | None = None) -> tuple[torch.Tensor, KVCache]:
        """x: ``[B, N, W]``; attn_mask: ``Bool[B, N, N_past + N]``; positions: ``Long[B, N]``.

        Returns the final-normed hidden states and the KV cache of all ``N_past + N`` keys.
        ``past_kv`` (optional, for incremental decoding) must carry ``positions``.
        """
        if past_kv is not None and len(past_kv) and past_kv.positions is None:
            raise ValueError("past_kv must carry positions")
        k_positions = positions if past_kv is None else torch.cat([past_kv.positions, positions], dim=1)
        if attn_mask.shape != (x.shape[0], x.shape[1], k_positions.shape[1]):
            raise ValueError(f"attn_mask shape {tuple(attn_mask.shape)} does not match "
                             f"{(x.shape[0], x.shape[1], k_positions.shape[1])}")
        global_mask = _force_self(attn_mask.bool())
        local_mask = None
        if self.cfg.sliding_window is not None:
            window = (positions[:, :, None] - k_positions[:, None, :]).abs() < self.cfg.sliding_window
            local_mask = _force_self(attn_mask.bool() & window)
        kv = KVCache(positions=k_positions, rope=list(self.layer_rope))
        for i, layer in enumerate(self.layers):
            mask = global_mask if is_global_layer(self.cfg, i) else local_mask
            pkv = None if past_kv is None else past_kv[i]
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled() and pkv is None:
                x, layer_kv = _checkpoint(layer, x, positions, self.layer_rope[i], mask, use_reentrant=False)
            else:
                x, layer_kv = layer(x, positions, self.layer_rope[i], mask, past_kv=pkv)
            kv.append(layer_kv)
        return self.norm(x), kv

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden, self.embed_tokens.weight)


# ----------------------------------------------------------------------------------------------------------------
# Action expert
# ----------------------------------------------------------------------------------------------------------------


class ActionExpert(nn.Module):
    """Flow-matching action expert. Same depth / kv-head layout as the backbone; adaRMS time conditioning.

    Input/output projections and the time embedding live in the model assembler (``meson01.models.meson``).
    """

    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        if cfg.cond_dim <= 0:
            raise ValueError("ActionExpert requires cfg.cond_dim > 0 (adaRMS conditioning)")
        self.cfg = cfg
        self.layers = nn.ModuleList([DecoderLayer(cfg) for _ in range(cfg.depth)])
        self.norm = AdaRMSNorm(cfg.width, cfg.cond_dim)
        self.gradient_checkpointing = False

    def forward(self, x: torch.Tensor, cond: torch.Tensor, prefix_kv: KVCache | list, attn_mask: torch.Tensor,
                positions: torch.Tensor, detach_prefix: bool) -> torch.Tensor:
        """x: ``[B, H, We]``; cond: ``[B, H, cond_dim]`` (or ``[B, cond_dim]``); attn_mask: ``Bool[B, H, N + H]``;
        positions: ``Long[B, H]``. ``detach_prefix=True`` stops all gradients into the prefix K/V (knowledge
        insulation)."""
        if len(prefix_kv) != self.cfg.depth:
            raise ValueError(f"prefix_kv has {len(prefix_kv)} layers, expert has {self.cfg.depth}")
        b, h, _ = x.shape
        n = prefix_kv[0][0].shape[2]
        if attn_mask.shape != (b, h, n + h):
            raise ValueError(f"attn_mask shape {tuple(attn_mask.shape)} != {(b, h, n + h)}")
        pk0 = prefix_kv[0][0]
        if pk0.shape[1] != self.cfg.num_kv_heads or pk0.shape[3] != self.cfg.head_dim:
            raise ValueError("prefix KV head layout does not match the expert (num_kv_heads / head_dim)")
        rope = getattr(prefix_kv, "rope", None)
        prefix_pos = getattr(prefix_kv, "positions", None)
        mask = _force_self(attn_mask.bool())
        local_mask = None
        if self.cfg.sliding_window is not None and prefix_pos is not None:
            kpos = torch.cat([prefix_pos, positions], dim=1)
            local_mask = _force_self(mask & ((positions[:, :, None] - kpos[:, None, :]).abs() < self.cfg.sliding_window))
        for i, layer in enumerate(self.layers):
            pk, pv = prefix_kv[i]
            if detach_prefix:
                pk, pv = pk.detach(), pv.detach()
            layer_rope = rope[i] if rope is not None else (self.cfg.rope_theta, 1.0)
            m = mask if (local_mask is None or is_global_layer(self.cfg, i)) else local_mask
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                x, _ = _checkpoint(functools.partial(layer, cond=cond, prefix_kv=(pk, pv)), x, positions, layer_rope, m,
                                   use_reentrant=False)
            else:
                x, _ = layer(x, positions, layer_rope, m, cond=cond, prefix_kv=(pk, pv))
        return self.norm(x, cond)[0]


# ----------------------------------------------------------------------------------------------------------------
# Weight loading
# ----------------------------------------------------------------------------------------------------------------

_LAYER_RE = re.compile(r"(?:^|\.)(layers\.\d+\..+)$")
_EMBED_RE = re.compile(r"(?:^|\.)(embed_tokens\.weight)$")
_NORM_RE = re.compile(r"(?:^|\.)(norm\.weight)$")


def load_gemma3_weights(backbone: Backbone, hf_state_dict: Mapping[str, torch.Tensor],
                        strict: bool = False) -> tuple[list[str], list[str]]:
    """Copy HF Gemma3 text-decoder weights into ``backbone``.

    Accepts keys from ``Gemma3ForConditionalGeneration`` (``model.language_model.*`` or
    ``language_model.model.*``), ``Gemma3ForCausalLM`` (``model.*``) or a bare ``Gemma3TextModel``. Vision tower
    and projector keys are ignored. The embedding matrix is copied row-wise for ``min(vocab)`` rows (Gemma3-4B
    has 262208 rows incl. image special tokens; our vocab is 262144). Note: HF Gemma3 RMSNorm also uses the
    ``(1 + w)`` convention, so norm weights copy verbatim.

    Returns ``(missing, unexpected)`` parameter names.
    """
    own = backbone.state_dict()
    loaded: set[str] = set()
    unexpected: list[str] = []
    with torch.no_grad():
        for key, value in hf_state_dict.items():
            if "vision" in key or "multi_modal_projector" in key or key.endswith("lm_head.weight"):
                continue
            name = None
            if m := _LAYER_RE.search(key):
                name = m.group(1)
            elif m := _EMBED_RE.search(key):
                name = m.group(1)
            elif m := _NORM_RE.search(key):
                name = m.group(1)
            if name is None or name not in own:
                unexpected.append(key)
                continue
            target = own[name]
            value = value.to(dtype=target.dtype, device=target.device)
            if name == "embed_tokens.weight" and value.shape != target.shape:
                rows = min(value.shape[0], target.shape[0])
                target[:rows].copy_(value[:rows])
            else:
                if value.shape != target.shape:
                    raise ValueError(f"shape mismatch for {key}: {tuple(value.shape)} vs {tuple(target.shape)}")
                target.copy_(value)
            loaded.add(name)
    missing = [k for k in own if k not in loaded]
    if strict and (missing or unexpected):
        raise KeyError(f"missing={missing[:10]} unexpected={unexpected[:10]}")
    return missing, unexpected


def count_parameters(module: nn.Module, exclude: tuple[str, ...] = ()) -> int:
    """Number of parameters (works on meta-device modules), skipping names containing any of ``exclude``."""
    return sum(p.numel() for name, p in module.named_parameters() if not any(e in name for e in exclude))


__all__ = [
    "KVCache", "RMSNorm", "AdaRMSNorm", "GeGLU", "Attention", "DecoderLayer", "Backbone", "ActionExpert",
    "load_gemma3_weights", "rope_cos_sin", "apply_rope", "is_global_layer", "count_parameters", "LOCAL_ROPE_THETA",
]
