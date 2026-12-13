"""meson0.1 model assembly: MEM vision encoder + state projector + Gemma3-style backbone + flow-matching action expert.

Prefix (backbone) layout: ``[OBS images][STATE][TEXT (causal)][SUBGOAL images][FAST (train only, causal)]``.
Suffix (expert): ``action_horizon`` ACTION tokens attending to the non-FAST prefix and to each other.

Losses (``compute_loss``):
  * FAST next-token cross-entropy on the backbone (knowledge insulation: this is the backbone's action loss);
  * text next-token cross-entropy where ``obs.token_loss_mask`` (VLM co-training / subtask prediction);
  * flow matching on the action expert (openpi convention ``x_t = t·ε + (1−t)·a``, target ``ε − a``) with
    per-token time so that training-time RTC can give the first ``d`` actions clean (t=0) and exclude them
    from the loss. With ``cfg.knowledge_insulation`` the prefix K/V seen by the expert are detached.
"""

from __future__ import annotations

import dataclasses
import math

import torch
import torch.nn.functional as F
from torch import nn

from meson01.config import MesonConfig
from meson01.models import attention as attn
from meson01.models.attention import FAST, OBS, STATE, SUBGOAL, TEXT, build_prefix_mask, build_suffix_mask
from meson01.models.transformer import ActionExpert, Backbone
from meson01.models.vision import MemVisionEncoder, StateProjector
from meson01.types import Batch, Observation


def sincos_time_embedding(t: torch.Tensor, dim: int, min_period: float = 4e-3, max_period: float = 4.0) -> torch.Tensor:
    """openpi ``create_sinusoidal_pos_embedding`` for arbitrary-shaped ``t`` → ``t.shape + (dim,)`` (float32)."""
    if dim % 2 != 0:
        raise ValueError(f"time embedding dim must be even, got {dim}")
    fraction = torch.linspace(0.0, 1.0, dim // 2, dtype=torch.float64)  # on CPU: MPS has no float64
    period = min_period * (max_period / min_period) ** fraction
    scale = (2 * math.pi / period).to(device=t.device, dtype=torch.float32)
    ang = t.to(torch.float32)[..., None] * scale
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


def _rand(shape, generator: torch.Generator | None, device, kind: str = "rand") -> torch.Tensor:
    gdev = generator.device if generator is not None else device
    fn = torch.rand if kind == "rand" else torch.randn
    return fn(shape, generator=generator, device=gdev).to(device)


def _sample_beta(a: float, b: float, n: int, generator, device) -> torch.Tensor:
    if b == 1.0:  # inverse CDF of Beta(a, 1): u^(1/a)
        return _rand((n,), generator, device).pow(1.0 / a)
    if a == 1.0:
        return 1.0 - _rand((n,), generator, device).pow(1.0 / b)
    return torch.distributions.Beta(torch.tensor(a, device=device), torch.tensor(b, device=device)).sample((n,))


def _pad_last(t: torch.Tensor, length: int, value) -> torch.Tensor:
    if t.shape[1] >= length:
        return t
    return F.pad(t, (0, length - t.shape[1]), value=value)


def cat_observations(a: Observation, b: Observation) -> Observation:
    """Concatenate two observations along the batch (text padded to a common length; FAST dropped)."""
    L = max(a.tokens.shape[1], b.tokens.shape[1])
    out = {}
    for f in dataclasses.fields(Observation):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if f.name in ("fast_tokens", "fast_mask"):
            out[f.name] = None
            continue
        if f.name == "token_loss_mask":
            if x is None and y is None:
                out[f.name] = None
                continue
            x = torch.zeros_like(a.token_mask) if x is None else x
            y = torch.zeros_like(b.token_mask) if y is None else y
        if f.name in ("tokens", "token_mask", "token_loss_mask"):
            x, y = _pad_last(x, L, 0 if f.name == "tokens" else False), _pad_last(y, L, 0 if f.name == "tokens" else False)
        out[f.name] = torch.cat([x, y], dim=0)
    return Observation(**out)


class MesonModel(nn.Module):
    def __init__(self, cfg: MesonConfig):
        super().__init__()
        self.cfg = cfg
        W, We = cfg.backbone.width, cfg.expert.width
        cond_dim = cfg.expert.cond_dim or We
        self.vision = MemVisionEncoder(cfg.vision, W)
        self.state_proj = StateProjector(cfg.state_dim, W)
        self.backbone = Backbone(cfg.backbone, cfg.vocab_size)
        self.expert = ActionExpert(cfg.expert)
        self.action_in_proj = nn.Linear(cfg.action_dim, We)
        self.action_out_proj = nn.Linear(We, cfg.action_dim)
        self.time_dim = We if We % 2 == 0 else We + 1
        self.time_mlp_in = nn.Linear(self.time_dim, We)
        self.time_mlp_out = nn.Linear(We, cond_dim)

    # ------------------------------------------------------------------ prefix
    def _embed_prefix(self, obs: Observation, include_fast: bool):
        """Returns x, segment_ids, valid, token ids (−1 where not a token) and LM-target mask, all (B, N[, W])."""
        B = obs.batch_size
        device = obs.images.device
        xs, segs, valids, ids, tgts = [], [], [], [], []

        def add(x, seg, valid, tok=None, tgt=None):
            n = x.shape[1]
            xs.append(x)
            segs.append(torch.full((B, n), seg, dtype=torch.long, device=device))
            valids.append(valid.bool())
            ids.append(tok if tok is not None else torch.full((B, n), -1, dtype=torch.long, device=device))
            tgts.append(tgt.bool() & valid.bool() if tgt is not None else torch.zeros((B, n), dtype=torch.bool, device=device))

        # Observation images (all views, history compressed into the current frame's tokens).
        img_tok, img_valid = self.vision(obs.images, obs.image_mask)  # (B, V, P, W), (B, V, P)
        add(img_tok.flatten(1, 2), OBS, img_valid.flatten(1, 2))
        # Proprioception: one token per history state.
        add(self.state_proj(obs.state), STATE, obs.state_mask)
        # Text prompt.
        txt = self.backbone.embed(obs.tokens)
        add(txt, TEXT, obs.token_mask, obs.tokens, obs.token_loss_mask)
        # Subgoal images (same encoder, no history).
        if obs.subgoal_images is not None and obs.subgoal_images.shape[1] > 0:
            sg_tok, sg_valid = self.vision.encode_single(obs.subgoal_images, obs.subgoal_mask)
            add(sg_tok.flatten(1, 2), SUBGOAL, sg_valid.flatten(1, 2))
        # FAST discrete action tokens (training only).
        if include_fast and obs.fast_tokens is not None and obs.fast_tokens.shape[1] > 0:
            fmask = obs.fast_mask if obs.fast_mask is not None else torch.ones_like(obs.fast_tokens, dtype=torch.bool)
            add(self.backbone.embed(obs.fast_tokens), FAST, fmask, obs.fast_tokens, fmask)

        dtype = txt.dtype
        x = torch.cat([t.to(dtype) for t in xs], dim=1)
        return x, torch.cat(segs, 1), torch.cat(valids, 1), torch.cat(ids, 1), torch.cat(tgts, 1)

    def embed_prefix(self, obs: Observation, include_fast: bool):
        x, seg, valid, _, _ = self._embed_prefix(obs, include_fast)
        return x, seg, valid

    @staticmethod
    def prefix_positions(valid: torch.Tensor) -> torch.Tensor:
        return attn.prefix_positions(valid)

    def suffix_positions(self, segment_ids: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        return attn.suffix_positions(segment_ids, valid, self.cfg.action_horizon)

    def _run_prefix(self, obs: Observation, include_fast: bool):
        x, seg, valid, ids, tgt = self._embed_prefix(obs, include_fast)
        # Drop token slots that are padding for every example (empty views, unused subgoal / text / FAST slots).
        # Equivalent: padding is never attended and positions are a cumsum over valid tokens only.
        keep = valid.any(0)
        if not bool(keep.all()):
            cols = keep.nonzero(as_tuple=True)[0]
            x, seg, valid, ids, tgt = x[:, cols], seg[:, cols], valid[:, cols], ids[:, cols], tgt[:, cols]
        mask = build_prefix_mask(seg, valid)
        hidden, kv = self.backbone(x, mask, self.prefix_positions(valid))
        return hidden, kv, seg, valid, ids, tgt

    # ------------------------------------------------------------------ expert
    def time_cond(self, t: torch.Tensor) -> torch.Tensor:
        emb = sincos_time_embedding(t, self.time_dim).to(self.time_mlp_in.weight.dtype)
        return F.silu(self.time_mlp_out(F.silu(self.time_mlp_in(emb))))

    def velocity(self, x_t, t, prefix_kv, suffix_mask, suffix_pos, detach_prefix: bool) -> torch.Tensor:
        """Expert forward: noisy actions (B,H,A) + per-token time (B,H) → velocity (B,H,A)."""
        h = self.action_in_proj(x_t.to(self.action_in_proj.weight.dtype))
        out = self.expert(h, self.time_cond(t), prefix_kv, suffix_mask, suffix_pos, detach_prefix=detach_prefix)
        return self.action_out_proj(out)

    # ------------------------------------------------------------------ training
    def set_gradient_checkpointing(self, enabled: bool = True) -> "MesonModel":
        """Recompute activations of vision / backbone / expert layers in backward (needed at full scale)."""
        for m in (self.vision, self.backbone, self.expert):
            m.gradient_checkpointing = enabled
        return self

    def compute_loss(self, batch: Batch, generator: torch.Generator | None = None) -> dict[str, torch.Tensor]:
        cfg = self.cfg
        obs = batch.obs
        actions = batch.actions
        B, H, A = actions.shape
        device = actions.device

        hidden, kv, seg, valid, ids, tgt = self._run_prefix(obs, include_fast=True)

        # ---- backbone next-token CE (FAST + text). Predictor of token j = previous *valid* prefix token.
        N = valid.shape[1]
        idx = torch.arange(N, device=device)[None].expand(B, N)
        last_valid = torch.cummax(torch.where(valid, idx, torch.full_like(idx, -1)), dim=1).values
        prev = torch.cat([torch.full((B, 1), -1, device=device, dtype=torch.long), last_valid[:, :-1]], dim=1)
        sel = tgt & (prev >= 0)
        bi, ji = sel.nonzero(as_tuple=True)
        zero = hidden.new_zeros((), dtype=torch.float32)
        fast_loss, text_loss = zero, zero
        if bi.numel() > 0:
            logits = self.backbone.logits(hidden[bi, prev[bi, ji]]).float()
            ce = F.cross_entropy(logits, ids[bi, ji], reduction="none")
            is_fast = seg[bi, ji] == FAST
            if is_fast.any():
                fast_loss = ce[is_fast].mean()
            if (~is_fast).any():
                text_loss = ce[~is_fast].mean()

        # ---- flow matching on the action expert with training-time RTC.
        noise = _rand((B, H, A), generator, device, "randn").to(actions.dtype)
        t = _sample_beta(cfg.time_beta_a, cfg.time_beta_b, B, generator, device) * 0.999 + 0.001
        if batch.rtc_delay is not None:
            delay = batch.rtc_delay.to(device).long()
        elif cfg.rtc_max_delay > 0:
            delay = (_rand((B,), generator, device) * (cfg.rtc_max_delay + 1)).floor().long()
        else:
            delay = torch.zeros(B, dtype=torch.long, device=device)
        delay = delay.clamp(0, H - 1)
        is_prefix = torch.arange(H, device=device)[None] < delay[:, None]  # (B, H)
        t_tok = torch.where(is_prefix, torch.zeros_like(t)[:, None], t[:, None].expand(B, H))
        x_t = t_tok[..., None] * noise + (1.0 - t_tok[..., None]) * actions
        u_t = noise - actions

        suffix_mask = build_suffix_mask(seg, valid, H)
        v_t = self.velocity(x_t, t_tok, kv, suffix_mask, self.suffix_positions(seg, valid),
                            detach_prefix=cfg.knowledge_insulation)
        per_tok = (v_t.float() - u_t.float()).pow(2).mean(-1)  # (B, H)
        w = ~is_prefix
        if batch.action_mask is not None:
            w = w & batch.action_mask.to(device).bool()
        w = w.float()
        flow_loss = (per_tok * w).sum() / w.sum().clamp(min=1.0)

        loss = cfg.flow_loss_weight * flow_loss + cfg.fast_loss_weight * fast_loss + cfg.text_loss_weight * text_loss
        return {"loss": loss, "flow_loss": flow_loss, "fast_loss": fast_loss, "text_loss": text_loss}

    def forward(self, batch: Batch, generator: torch.Generator | None = None) -> dict[str, torch.Tensor]:
        return self.compute_loss(batch, generator)

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def sample_actions(
        self,
        obs: Observation,
        *,
        num_steps: int | None = None,
        noise: torch.Tensor | None = None,
        action_prefix: torch.Tensor | None = None,
        prefix_len: torch.Tensor | None = None,
        uncond_obs: Observation | None = None,
        cfg_beta: float | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Euler-integrates the expert from t=1 (noise) to t=0 (actions) on a cached prefix.

        * RTC: the first ``prefix_len[b]`` actions are fixed to ``action_prefix`` (clean, t=0) and copied
          into the output, exactly like training-time RTC.
        * CFG: if ``uncond_obs`` is given, v = v_c + β(v_c − v_u) with β = ``cfg_beta`` (default
          ``cfg.cfg_beta``); cond and uncond run as one 2B batch. Without ``uncond_obs`` no guidance is applied.
        """
        cfg = self.cfg
        B, H, A = obs.batch_size, cfg.action_horizon, cfg.action_dim
        device = obs.images.device
        steps = num_steps or cfg.num_denoise_steps
        use_cfg = uncond_obs is not None
        beta = cfg.cfg_beta if cfg_beta is None else cfg_beta

        full_obs = cat_observations(obs, uncond_obs) if use_cfg else obs
        _, kv, seg, valid, _, _ = self._run_prefix(full_obs, include_fast=False)
        suffix_mask = build_suffix_mask(seg, valid, H)
        suffix_pos = self.suffix_positions(seg, valid)

        if noise is None:
            noise = _rand((B, H, A), generator, device, "randn")
        x = noise.to(device=device, dtype=torch.float32)

        clean = torch.zeros(B, H, A, device=device)
        is_prefix = torch.zeros(B, H, dtype=torch.bool, device=device)
        if action_prefix is not None:
            ap = action_prefix.to(device=device, dtype=torch.float32)[:, :H, :A]
            d = ap.shape[1]
            clean[:, :d, : ap.shape[2]] = ap
            if prefix_len is None:
                prefix_len = torch.full((B,), d, dtype=torch.long, device=device)
            is_prefix = torch.arange(H, device=device)[None] < prefix_len.to(device).long().clamp(0, d)[:, None]
            x = torch.where(is_prefix[..., None], clean, x)

        dt = -1.0 / steps
        for i in range(steps):
            t_val = 1.0 + i * dt
            t_tok = torch.where(is_prefix, 0.0, torch.full((B, H), t_val, device=device))
            if use_cfg:
                v = self.velocity(torch.cat([x, x]), torch.cat([t_tok, t_tok]), kv, suffix_mask, suffix_pos, False).float()
                v_c, v_u = v.chunk(2)
                v = v_c + beta * (v_c - v_u)
            else:
                v = self.velocity(x, t_tok, kv, suffix_mask, suffix_pos, False).float()
            x = x + dt * v
            x = torch.where(is_prefix[..., None], clean, x)
        return x

    @torch.no_grad()
    def generate_text(self, obs: Observation, max_new_tokens: int, eos_id: int | None = None) -> list[list[int]]:
        """Greedy decoding with the backbone (high-level subtask policy). Re-runs the prefix every step.

        Generated tokens are appended after the (possibly padded) prompt and marked valid; since positions
        are the cumulative sum of ``valid`` and the text mask is causal, padding in between is harmless.
        Only text-vocabulary ids (not FAST ids) can be generated.
        """
        cfg = self.cfg
        B = obs.batch_size
        device = obs.images.device
        text_vocab = cfg.vocab_size - cfg.fast_vocab_size
        out: list[list[int]] = [[] for _ in range(B)]
        done = torch.zeros(B, dtype=torch.bool, device=device)
        cur = dataclasses.replace(obs, fast_tokens=None, fast_mask=None, token_loss_mask=None)
        for _ in range(max_new_tokens):
            hidden, _, seg, valid, _, _ = self._run_prefix(cur, include_fast=False)
            N = valid.shape[1]
            idx = torch.arange(N, device=device)[None].expand(B, N)
            last = torch.where(valid & (seg == TEXT), idx, torch.full_like(idx, -1)).max(dim=1).values.clamp(min=0)
            logits = self.backbone.logits(hidden[torch.arange(B, device=device), last]).float()
            logits[:, text_vocab:] = float("-inf")
            nxt = logits.argmax(-1)
            for b in range(B):
                if not done[b]:
                    out[b].append(int(nxt[b]))
            if eos_id is not None:
                done = done | (nxt == eos_id)
            if bool(done.all()):
                break
            cur = dataclasses.replace(
                cur,
                tokens=torch.cat([cur.tokens, nxt[:, None]], dim=1),
                token_mask=torch.cat([cur.token_mask, torch.ones(B, 1, dtype=torch.bool, device=device)], dim=1),
            )
        return out
