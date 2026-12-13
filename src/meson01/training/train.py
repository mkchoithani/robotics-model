"""Training loop: AdamW + warmup/cosine, grad clip, optional EMA, bf16 autocast on CUDA, checkpoints, JSONL logs."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import time
from pathlib import Path
from typing import Callable, Iterable, Iterator

import torch

from meson01.config import MesonConfig
from meson01.models.meson import MesonModel
from meson01.training.checkpoint import load_checkpoint, save_checkpoint
from meson01.training.ema import EMA
from meson01.training.optim import make_optimizer, make_scheduler
from meson01.types import Batch


@dataclasses.dataclass
class TrainConfig:
    steps: int = 1000
    batch_size: int = 32
    lr: float = 2.5e-5
    warmup_steps: int = 1000
    decay_steps: int | None = None  # default: ``steps``
    end_lr_ratio: float = 0.1
    weight_decay: float = 1e-10
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    ema_decay: float | None = None  # e.g. 0.99; None disables EMA
    gradient_checkpointing: bool = False  # recompute layer activations in backward (needed for meson_full)
    log_every: int = 10
    save_every: int | None = None  # None: only save at the end (if out_dir)
    out_dir: str | None = None
    resume: str | None = None  # checkpoint path to resume from
    seed: int = 0
    device: str = "cpu"
    bf16: bool = True  # autocast to bf16 (CUDA only)


def resolve_device(name: str | None) -> torch.device:
    if name in (None, "auto"):
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def _autocast(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _infinite(data: Iterable[Batch] | Callable[[int], Batch]) -> Iterator[Batch]:
    if callable(data) and not hasattr(data, "__iter__"):
        step = 0
        while True:
            yield data(step)
            step += 1
    while True:
        it = iter(data)
        got = False
        for b in it:
            got = True
            yield b
        if not got:
            raise ValueError("training data iterable is empty")


def train(
    cfg: MesonConfig,
    data: Iterable[Batch] | Callable[[int], Batch],
    tcfg: TrainConfig,
    model: MesonModel | None = None,
    log_fn: Callable[[dict], None] | None = None,
) -> tuple[MesonModel, list[dict]]:
    """Trains ``model`` (built from ``cfg`` if None) on ``data`` (iterable of Batch, re-iterated when exhausted,
    or a ``step -> Batch`` callable). Returns the model and the list of logged records."""
    device = resolve_device(tcfg.device)
    torch.manual_seed(tcfg.seed)
    model = (model or MesonModel(cfg)).to(device)
    model.train()
    if tcfg.gradient_checkpointing:
        model.set_gradient_checkpointing(True)
    opt = make_optimizer(model, lr=tcfg.lr, weight_decay=tcfg.weight_decay, betas=tcfg.betas)
    sched = make_scheduler(opt, tcfg.warmup_steps, tcfg.decay_steps or tcfg.steps, tcfg.end_lr_ratio)
    ema = EMA(model, tcfg.ema_decay) if tcfg.ema_decay else None
    gen = torch.Generator(device="cpu").manual_seed(tcfg.seed)

    start = 0
    if tcfg.resume:
        state = load_checkpoint(tcfg.resume, model, optimizer=opt, scheduler=sched, ema=ema, map_location=device)
        start = state["step"]

    out_dir = Path(tcfg.out_dir) if tcfg.out_dir else None
    log_file = None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        log_file = open(out_dir / "log.jsonl", "a")

    history: list[dict] = []
    batches = _infinite(data)
    t0 = time.perf_counter()
    try:
        for step in range(start, tcfg.steps):
            batch = next(batches).to(device)
            with _autocast(device, tcfg.bf16):
                losses = model.compute_loss(batch, generator=gen)
            loss = losses["loss"]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}: {loss.item()}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
            opt.step()
            sched.step()
            if ema is not None:
                ema.update(model)

            if step % tcfg.log_every == 0 or step == tcfg.steps - 1:
                rec = {"step": step, **{k: float(v.detach()) for k, v in losses.items()},
                       "grad_norm": float(gnorm), "lr": opt.param_groups[0]["lr"],
                       "time_s": round(time.perf_counter() - t0, 3)}
                history.append(rec)
                if log_file is not None:
                    log_file.write(json.dumps(rec) + "\n")
                    log_file.flush()
                (log_fn or (lambda r: print(json.dumps(r), flush=True)))(rec)

            if out_dir is not None and tcfg.save_every and (step + 1) % tcfg.save_every == 0:
                save_checkpoint(out_dir / f"step_{step + 1}.pt", model, step=step + 1, config=cfg,
                                optimizer=opt, scheduler=sched, ema=ema)
        if out_dir is not None:
            save_checkpoint(out_dir / "last.pt", model, step=tcfg.steps, config=cfg,
                            optimizer=opt, scheduler=sched, ema=ema)
    finally:
        if log_file is not None:
            log_file.close()
    return model, history


def make_synthetic_loader(
    cfg: MesonConfig,
    batch_size: int,
    seed: int = 0,
    num_episodes: int = 16,
    num_samples: int = 100_000,
    p_high_level: float = 0.1,
    num_workers: int = 0,
) -> torch.utils.data.DataLoader:
    """DataLoader over ``SyntheticRobotDataset`` with every paper sampling rule applied (``MesonSampleBuilder``)."""
    from meson01.data.collate import collate
    from meson01.data.dataset import MesonDataset, MesonSampleBuilder, compute_dataset_norm_stats, make_tokenizers
    from meson01.data.synthetic import SyntheticRobotDataset

    episodes = SyntheticRobotDataset(num_episodes=num_episodes, fps=cfg.control_hz,
                                     image_size=cfg.vision.image_size, seed=seed)
    stats = compute_dataset_norm_stats(episodes)
    builder = MesonSampleBuilder(cfg, make_tokenizers(cfg), stats, train=True)
    ds = MesonDataset(episodes, builder, num_samples=num_samples, seed=seed, p_high_level=p_high_level)
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=collate,
                                       num_workers=num_workers, drop_last=True,
                                       generator=torch.Generator().manual_seed(seed))


__all__ = ["TrainConfig", "train", "resolve_device", "make_synthetic_loader"]
