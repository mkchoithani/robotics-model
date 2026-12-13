"""Block-causal attention masks and RoPE positions for the meson0.1 prefix (backbone) and suffix (action expert).

Prefix layout (see docs/SPEC.md)::

    [OBS images][STATE][TEXT (causal)][SUBGOAL images][FAST (causal, train only)]   +   [ACTION × H] (expert)

Rules (True = query may attend key):

==========  ==============================================================
query       keys
==========  ==============================================================
OBS/STATE   OBS, STATE                         (bidirectional)
TEXT        OBS, STATE, TEXT with k <= q       (causal)
SUBGOAL     OBS, STATE, TEXT, SUBGOAL          (bidirectional within)
FAST        OBS, STATE, TEXT, SUBGOAL, FAST with k <= q  (causal)
ACTION      OBS, STATE, TEXT, SUBGOAL (not FAST), all ACTION (bidirectional)
==========  ==============================================================

Prefix tokens never attend ACTION tokens. Invalid (padding) keys are never attended. Every query attends at
least itself so that SDPA never sees a fully-masked row (which would produce NaNs).
"""

from __future__ import annotations

import torch

OBS, STATE, TEXT, SUBGOAL, FAST, ACTION = range(6)
NUM_SEGMENT_TYPES = 6

# _ALLOWED[q, k]: query segment q may attend key segment k (subject to _CAUSAL).
_ALLOWED = torch.zeros(NUM_SEGMENT_TYPES, NUM_SEGMENT_TYPES, dtype=torch.bool)
for _q, _ks in {
    OBS: (OBS, STATE),
    STATE: (OBS, STATE),
    TEXT: (OBS, STATE, TEXT),
    SUBGOAL: (OBS, STATE, TEXT, SUBGOAL),
    FAST: (OBS, STATE, TEXT, SUBGOAL, FAST),
    ACTION: (OBS, STATE, TEXT, SUBGOAL, ACTION),
}.items():
    for _k in _ks:
        _ALLOWED[_q, _k] = True

# _CAUSAL[q, k]: the (q, k) pair is only allowed when key index <= query index.
_CAUSAL = torch.zeros(NUM_SEGMENT_TYPES, NUM_SEGMENT_TYPES, dtype=torch.bool)
_CAUSAL[TEXT, TEXT] = True
_CAUSAL[FAST, FAST] = True


def build_prefix_mask(segment_ids: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Backbone self-attention mask.

    Args:
        segment_ids: (B, N) int64 segment type per prefix token.
        valid: (B, N) bool, False for padding.
    Returns:
        (B, N, N) bool, True = query (dim 1) may attend key (dim 2).
    """
    if segment_ids.shape != valid.shape:
        raise ValueError(f"segment_ids {tuple(segment_ids.shape)} != valid {tuple(valid.shape)}")
    device = segment_ids.device
    n = segment_ids.shape[1]
    allowed = _ALLOWED.to(device)
    causal = _CAUSAL.to(device)
    sq = segment_ids[:, :, None]
    sk = segment_ids[:, None, :]
    rule = allowed[sq, sk]  # (B, N, N)
    idx = torch.arange(n, device=device)
    lower = idx[None, :, None] >= idx[None, None, :]  # key index <= query index
    rule = rule & (~causal[sq, sk] | lower)
    valid = valid.bool()
    mask = rule & valid[:, None, :] & valid[:, :, None]
    # Every query (including padding queries) attends itself -> no fully masked rows.
    eye = torch.eye(n, dtype=torch.bool, device=device)[None]
    return mask | eye


def build_suffix_mask(
    prefix_segment_ids: torch.Tensor, prefix_valid: torch.Tensor, num_action_tokens: int
) -> torch.Tensor:
    """Action-expert mask over ``concat(prefix, suffix)`` keys.

    Returns:
        (B, H, N + H) bool. Action tokens attend valid non-FAST prefix tokens and all action tokens.
    """
    b, n = prefix_segment_ids.shape
    h = num_action_tokens
    device = prefix_segment_ids.device
    allowed = _ALLOWED.to(device)[ACTION][prefix_segment_ids]  # (B, N)
    prefix_part = (allowed & prefix_valid.bool())[:, None, :].expand(b, h, n)
    suffix_part = torch.ones(b, h, h, dtype=torch.bool, device=device)
    return torch.cat([prefix_part, suffix_part], dim=-1)


def prefix_positions(valid: torch.Tensor) -> torch.Tensor:
    """RoPE positions for the prefix: cumulative count of valid tokens minus one (padding repeats a position)."""
    return (torch.cumsum(valid.long(), dim=-1) - 1).clamp_min(0)


def suffix_positions(
    prefix_segment_ids: torch.Tensor, prefix_valid: torch.Tensor, num_action_tokens: int
) -> torch.Tensor:
    """RoPE positions for the action tokens: continue after the last valid non-FAST prefix position.

    The result is identical whether or not FAST tokens are present in the prefix (train vs. inference).
    """
    pos = prefix_positions(prefix_valid)
    keep = prefix_valid.bool() & (prefix_segment_ids != FAST) & (prefix_segment_ids != ACTION)
    last = torch.where(keep, pos, torch.full_like(pos, -1)).amax(dim=-1)  # (B,)
    start = last + 1
    return start[:, None] + torch.arange(num_action_tokens, device=prefix_valid.device)[None, :]


def sliding_window_mask(q_positions: torch.Tensor, k_positions: torch.Tensor, window: int) -> torch.Tensor:
    """(B, Nq, Nk) bool, True where |pos_q - pos_k| < window (Gemma3 local layers, symmetric for bidirectional blocks)."""
    diff = q_positions[:, :, None] - k_positions[:, None, :]
    return diff.abs() < window


__all__ = [
    "OBS", "STATE", "TEXT", "SUBGOAL", "FAST", "ACTION", "NUM_SEGMENT_TYPES",
    "build_prefix_mask", "build_suffix_mask", "prefix_positions", "suffix_positions", "sliding_window_mask",
]
