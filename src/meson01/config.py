"""Configuration for the meson0.1 reimplementation.

Two presets:
  * ``meson_full()`` – paper-scale dims (Gemma3-4B backbone, ~860M action expert, SigLIP-400M vision).
  * ``meson_tiny()`` – a few-million-parameter model with identical structure, used by tests and CPU demos.
"""

from __future__ import annotations

import dataclasses
from typing import Literal


@dataclasses.dataclass(frozen=True)
class TransformerConfig:
    width: int
    depth: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    mlp_dim: int
    rope_theta: float = 10_000.0
    # Gemma3 style: every ``global_every``-th layer is global, others use a sliding window.
    sliding_window: int | None = None
    global_every: int = 6
    qk_norm: bool = True
    # adaRMSNorm conditioning width (action expert only; 0 = plain RMSNorm).
    cond_dim: int = 0


@dataclasses.dataclass(frozen=True)
class VisionConfig:
    image_size: int = 448
    patch_size: int = 14
    width: int = 1152
    depth: int = 27
    num_heads: int = 16
    mlp_dim: int = 4304
    # MEM-style space-time compression: temporal attention is inserted every ``temporal_every`` blocks.
    temporal_every: int = 4
    # Output tokens per view after pooling (Gemma3 pools 4096 patches -> 256 tokens).
    tokens_per_image: int = 256


@dataclasses.dataclass(frozen=True)
class MesonConfig:
    backbone: TransformerConfig
    expert: TransformerConfig
    vision: VisionConfig

    vocab_size: int = 262_144  # Gemma3 vocab; FAST tokens occupy the top ``fast_vocab_size`` ids
    fast_vocab_size: int = 2048
    max_text_len: int = 200
    max_fast_len: int = 256

    # Robot I/O
    action_dim: int = 32  # padded action dim (openpi convention)
    state_dim: int = 32  # padded state dim
    action_horizon: int = 50  # H, number of action tokens of the expert
    num_views: int = 4  # front, left wrist, right wrist, rear
    history_len: int = 6  # T, frames per view incl. current
    history_stride_s: float = 1.0
    num_subgoal_views: int = 3  # no rear view
    control_hz: float = 50.0

    # Flow matching
    num_denoise_steps: int = 5
    time_beta_a: float = 1.5
    time_beta_b: float = 1.0

    # Training-time RTC
    rtc_max_delay: int = 12

    # Losses
    fast_loss_weight: float = 1.0
    flow_loss_weight: float = 1.0
    text_loss_weight: float = 1.0

    # Prompt dropout (Sec. V-E / VI-B)
    p_subgoal: float = 0.25
    p_drop_subtask_given_subgoal: float = 0.30
    p_drop_metadata: float = 0.15
    p_drop_metadata_field: float = 0.05
    p_drop_history: float = 0.30
    p_drop_rear_view: float = 0.30

    # Runtime
    speed_bin: int = 500
    subgoal_refresh_s: float = 4.0
    execute_horizon: int = 25  # Ĥ ∈ {15, 25}
    cfg_beta: float = 1.7  # β ∈ {1.3, 1.7, 2.2}

    knowledge_insulation: bool = True
    tokenizer: Literal["gemma3", "byte"] = "gemma3"


def meson_full() -> MesonConfig:
    # Gemma3-4B text decoder dims.
    backbone = TransformerConfig(
        width=2560, depth=34, num_heads=8, num_kv_heads=4, head_dim=256, mlp_dim=10240,
        rope_theta=1_000_000.0, sliding_window=1024, global_every=6,
    )
    # Action expert: must share depth / head layout with backbone (shared attention per layer).
    # width 1024, mlp 4096, adaRMS (2 norms × width→3·width) ≈ 25M params/layer × 34 ≈ 860M.
    expert = TransformerConfig(
        width=1024, depth=34, num_heads=8, num_kv_heads=4, head_dim=256, mlp_dim=4096,
        rope_theta=1_000_000.0, cond_dim=1024,
    )
    vision = VisionConfig()
    return MesonConfig(backbone=backbone, expert=expert, vision=vision)


def meson_tiny() -> MesonConfig:
    backbone = TransformerConfig(width=64, depth=2, num_heads=2, num_kv_heads=1, head_dim=16, mlp_dim=128,
                                 sliding_window=None)
    expert = TransformerConfig(width=48, depth=2, num_heads=2, num_kv_heads=1, head_dim=16, mlp_dim=96, cond_dim=48)
    vision = VisionConfig(image_size=32, patch_size=8, width=32, depth=2, num_heads=2, mlp_dim=64,
                          temporal_every=1, tokens_per_image=4)
    return MesonConfig(
        backbone=backbone, expert=expert, vision=vision,
        vocab_size=512, fast_vocab_size=128, max_text_len=160, max_fast_len=32,
        action_dim=8, state_dim=8, action_horizon=10, num_views=4, history_len=3,
        num_denoise_steps=5, rtc_max_delay=3, tokenizer="byte", execute_horizon=5,
    )


def meson_small_libero() -> MesonConfig:
    """~200M-parameter meson0.1 sized for the LIBERO benchmark (trained from scratch).

    LIBERO: 2 cameras (front "image", "wrist_image") at 256x256 → resized to 224, 8-D state, 7-D end-effector
    delta actions (padded to 8), 10 Hz. Byte-level text tokenizer (no Gemma weights needed).
    """
    backbone = TransformerConfig(width=768, depth=12, num_heads=12, num_kv_heads=4, head_dim=64, mlp_dim=3072,
                                 sliding_window=None)
    expert = TransformerConfig(width=512, depth=12, num_heads=12, num_kv_heads=4, head_dim=64, mlp_dim=2048,
                               cond_dim=512)
    vision = VisionConfig(image_size=224, patch_size=16, width=384, depth=12, num_heads=6, mlp_dim=1536,
                          temporal_every=4, tokens_per_image=49)
    return MesonConfig(
        backbone=backbone, expert=expert, vision=vision,
        vocab_size=1024, fast_vocab_size=512, max_text_len=192, max_fast_len=64,
        action_dim=8, state_dim=8, action_horizon=10, num_views=2, history_len=4, num_subgoal_views=2,
        control_hz=10.0, rtc_max_delay=2, execute_horizon=5, speed_bin=50, tokenizer="byte",
    )
