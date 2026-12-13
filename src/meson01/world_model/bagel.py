"""Adapter stub around an external BAGEL world model (paper Sec. 5).

The paper's subgoal generator is initialised from BAGEL (14B MoT: 7B understanding + 7B generation) and fine-tuned
with conditional flow matching on multi-view robot data. Neither the fine-tuned weights nor the multi-view
training code are public, so this module only fixes the I/O contract and the preprocessing:

  * 3 camera views (front, left wrist, right wrist) — ``meson01.types.SUBGOAL_VIEW_NAMES``
  * understanding branch (SigLIP ViT): each view resized to 448x336 (W x H), patch 14  -> 32x24 patches
  * generation branch (VAE latent DiT): each view resized to 512x384 (W x H), patch 16 -> 32x24 latent patches
  * prompt = subtask text (+ optional metadata string); output = 3 subgoal images
  * inference: 25 denoising steps with text + image CFG (paper: 1.25 s on 4xH100, TP=4, 8-bit matmuls)

Plug a real model in either by passing ``inferencer=`` (a callable with the contract documented on
``BagelInferencer``) or by having an importable ``bagel`` package exposing ``load_meson01_world_model(path, device)``
that returns such a callable. Nothing is imported until the first ``generate`` call.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Protocol, Sequence

import torch
import torch.nn.functional as F

VIT_SIZE_WH = (448, 336)
VIT_PATCH = 14
VAE_SIZE_WH = (512, 384)
VAE_PATCH = 16
NUM_VIEWS = 3


class BagelInferencer(Protocol):
    def __call__(
        self,
        vit_images: torch.Tensor,  # (G, 3, 336, 448) float in [-1, 1]
        vae_images: torch.Tensor,  # (G, 3, 384, 512) float in [-1, 1]
        prompt: str,
        num_steps: int,
        text_cfg: float,
        image_cfg: float,
    ) -> torch.Tensor:  # (G, 3, 384, 512) float in [-1, 1]
        ...


def _format_condition(subtask: str, metadata: Any | None) -> str:
    parts = [f"Subtask: {subtask}."]
    if metadata is not None:
        if getattr(metadata, "speed", None) is not None:
            parts.append(f"Speed: {metadata.speed}.")
        if getattr(metadata, "quality", None) is not None:
            parts.append(f"Quality: {metadata.quality}.")
        if getattr(metadata, "mistake", None) is not None:
            parts.append(f"Mistake: {str(bool(metadata.mistake)).lower()}.")
    return " ".join(parts)


@dataclasses.dataclass
class BagelWorldModel:
    """``WorldModel`` adapter for a BAGEL-based multi-view subgoal generator (external checkpoint)."""

    checkpoint_path: str | None = None
    inferencer: Callable[..., torch.Tensor] | None = None
    device: str = "cuda"
    num_steps: int = 25
    text_cfg: float = 4.0  # [impl] BAGEL defaults; the paper does not give the values
    image_cfg: float = 2.0

    @staticmethod
    def preprocess(obs_images: torch.Tensor) -> dict[str, torch.Tensor]:
        """(B, G, 3, H, W) in [-1, 1] -> {"vit": (B,G,3,336,448), "vae": (B,G,3,384,512)}."""
        b, g = obs_images.shape[:2]
        if g != NUM_VIEWS:
            raise ValueError(f"BAGEL world model expects {NUM_VIEWS} views, got {g}")
        flat = obs_images.flatten(0, 1).float()

        def rs(wh):
            out = F.interpolate(flat, size=(wh[1], wh[0]), mode="bilinear", align_corners=False, antialias=True)
            return out.clamp(-1, 1).view(b, g, 3, wh[1], wh[0])

        return {"vit": rs(VIT_SIZE_WH), "vae": rs(VAE_SIZE_WH)}

    def _get_inferencer(self) -> Callable[..., torch.Tensor]:
        if self.inferencer is not None:
            return self.inferencer
        if self.checkpoint_path is None:
            raise RuntimeError(
                "BagelWorldModel needs either `inferencer=` (see BagelInferencer) or `checkpoint_path=` pointing at a "
                "multi-view fine-tuned BAGEL checkpoint. For tests/CPU demos use meson01.world_model.TinyFlowWorldModel."
            )
        try:
            import bagel  # noqa: PLC0415  (external: https://github.com/ByteDance-Seed/Bagel)
        except ImportError as e:
            raise RuntimeError(
                "BagelWorldModel: the external `bagel` package is not importable. Install BAGEL "
                "(https://github.com/ByteDance-Seed/Bagel) and expose `bagel.load_meson01_world_model(path, device)` "
                "returning a callable with the BagelInferencer contract (3 views; ViT 448x336 patch 14; "
                "VAE 512x384 patch 16), or pass `inferencer=` directly."
            ) from e
        loader = getattr(bagel, "load_meson01_world_model", None)
        if loader is None:
            raise RuntimeError("`bagel` is installed but has no `load_meson01_world_model(path, device)` entry point.")
        self.inferencer = loader(self.checkpoint_path, self.device)
        return self.inferencer

    @torch.no_grad()
    def generate(
        self, obs_images: torch.Tensor, subtask: Sequence[str], metadata: Sequence[Any | None] | None = None
    ) -> torch.Tensor:
        infer = self._get_inferencer()
        b, g, _, h, w = obs_images.shape
        pre = self.preprocess(obs_images)
        metadata = metadata if metadata is not None else [None] * b
        outs = []
        for i in range(b):
            out = infer(
                vit_images=pre["vit"][i],
                vae_images=pre["vae"][i],
                prompt=_format_condition(subtask[i], metadata[i]),
                num_steps=self.num_steps,
                text_cfg=self.text_cfg,
                image_cfg=self.image_cfg,
            )
            out = F.interpolate(out.float(), size=(h, w), mode="bilinear", align_corners=False, antialias=True)
            outs.append(out.clamp(-1, 1).to(obs_images.device))
        return torch.stack(outs)
