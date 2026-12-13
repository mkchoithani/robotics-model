"""Text and FAST action tokenizers.

Id layout of the model vocabulary (SPEC conventions)::

    [0, vocab_size - fast_vocab_size)          text ids (TextTokenizer)
    [vocab_size - fast_vocab_size, vocab_size)  FAST token k  ->  vocab_size - fast_vocab_size + k

TextTokenizer backends
  * ``"byte"``   – UTF-8 bytes; PAD=0, BOS=1, EOS=2, byte b -> b + 3 (259 ids). Used by tests / tiny config.
  * ``"gemma3"`` – sentencepiece model file (Gemma3 ``tokenizer.model``), loaded lazily from ``model_path``.

FastTokenizer backends
  * ``"dct"`` (default) – FAST without BPE: DCT-II (orthonormal) along time per action dim, multiply by
    ``scale``, round, clip; flatten frequency-major (all dims of the lowest frequency first, as in FAST);
    run-length-code zero runs and drop trailing zeros. Decode inverts it (missing / truncated tokens = zero
    coefficients, so truncation only removes high frequencies).
  * ``"hf"`` – the HuggingFace ``physical-intelligence/fast`` processor (lazy import of ``transformers``).
"""

from __future__ import annotations

import logging
from typing import Literal, Sequence

import numpy as np

logger = logging.getLogger(__name__)


# ==================================================================================================
# Text
# ==================================================================================================


class TextTokenizer:
    BYTE_PAD, BYTE_BOS, BYTE_EOS, BYTE_OFFSET = 0, 1, 2, 3

    def __init__(
        self,
        vocab_size: int,
        fast_vocab_size: int,
        backend: Literal["byte", "gemma3"] = "byte",
        model_path: str | None = None,
    ):
        self.vocab_size = int(vocab_size)
        self.fast_vocab_size = int(fast_vocab_size)
        self.text_vocab_limit = self.vocab_size - self.fast_vocab_size
        self.backend = backend
        self._sp = None
        self._warned_truncation = False
        if backend == "byte":
            if self.BYTE_OFFSET + 256 > self.text_vocab_limit:
                raise ValueError(
                    f"byte tokenizer needs 259 text ids but vocab_size - fast_vocab_size = {self.text_vocab_limit}"
                )
            self.pad_id, self.bos_id, self.eos_id = self.BYTE_PAD, self.BYTE_BOS, self.BYTE_EOS
        elif backend == "gemma3":
            if model_path is None:
                raise ValueError("gemma3 backend needs model_path= path to the Gemma3 sentencepiece tokenizer.model")
            import sentencepiece  # lazy

            self._sp = sentencepiece.SentencePieceProcessor(model_file=str(model_path))
            self.pad_id = max(self._sp.pad_id(), 0)
            self.bos_id = self._sp.bos_id()
            self.eos_id = self._sp.eos_id()
        else:
            raise ValueError(f"unknown text tokenizer backend {backend!r}")

    @classmethod
    def from_config(cls, cfg, model_path: str | None = None) -> "TextTokenizer":
        return cls(cfg.vocab_size, cfg.fast_vocab_size, backend=cfg.tokenizer, model_path=model_path)

    # -- raw encode / decode (no specials) --------------------------------------------------------
    def encode(self, text: str) -> list[int]:
        if self.backend == "byte":
            return [b + self.BYTE_OFFSET for b in text.encode("utf-8")]
        ids = list(self._sp.encode(text))
        bad = [i for i in ids if i >= self.text_vocab_limit]
        if bad:
            raise ValueError(f"text ids {bad[:5]} collide with the FAST id range (>= {self.text_vocab_limit})")
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        ids = [int(i) for i in ids]
        if self.backend == "byte":
            out = bytes(i - self.BYTE_OFFSET for i in ids if self.BYTE_OFFSET <= i < self.BYTE_OFFSET + 256)
            return out.decode("utf-8", errors="replace")
        ids = [i for i in ids if i < self.text_vocab_limit and i not in (self.pad_id, self.bos_id, self.eos_id)]
        return self._sp.decode(ids)

    # -- model input ------------------------------------------------------------------------------
    def tokenize_prompt(
        self, text: str, max_len: int, target: str | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``[BOS] text [target EOS]`` padded to ``max_len``.

        Returns ``(tokens int64[max_len], mask bool[max_len], loss_mask bool[max_len])``. ``loss_mask[i]`` is
        True iff token ``i`` is a prediction target (the target tokens and the closing EOS), i.e. it is
        predicted from the logits at position ``i - 1``. If too long, the prompt is truncated before the target.
        """
        prompt_ids = [self.bos_id] + self.encode(text)
        target_ids = [] if target is None else self.encode(target) + [self.eos_id]
        total = len(prompt_ids) + len(target_ids)
        if total > max_len:
            if not self._warned_truncation:
                logger.warning("prompt of %d tokens exceeds max_len=%d, truncating (warning shown once): %r",
                               total, max_len, text)
                self._warned_truncation = True
            keep = max(1, max_len - len(target_ids))
            prompt_ids = prompt_ids[:keep]
        ids = (prompt_ids + target_ids)[:max_len]
        loss = ([False] * len(prompt_ids) + [True] * len(target_ids))[:max_len]
        n = len(ids)
        tokens = np.full(max_len, self.pad_id, dtype=np.int64)
        tokens[:n] = ids
        mask = np.zeros(max_len, dtype=bool)
        mask[:n] = True
        loss_mask = np.zeros(max_len, dtype=bool)
        loss_mask[:n] = loss
        return tokens, mask, loss_mask


# ==================================================================================================
# FAST
# ==================================================================================================


class FastTokenizer:
    """Action chunk (H, A) <-> FAST token ids in ``[0, fast_vocab_size)``.

    DCT backend token layout: ids ``[0, R)`` encode a run of ``id + 1`` zero coefficients
    (``R = fast_vocab_size // 4``); ids ``[R, fast_vocab_size)`` encode non-zero quantized coefficients
    ``v ∈ [-vmax, -1] ∪ [1, vmax]`` with ``vmax = (fast_vocab_size - R) // 2`` (values are clipped).
    """

    def __init__(
        self,
        action_horizon: int,
        action_dim: int,
        fast_vocab_size: int,
        scale: float = 10.0,
        backend: Literal["dct", "hf"] = "dct",
        hf_path: str = "physical-intelligence/fast",
    ):
        self.action_horizon = int(action_horizon)
        self.action_dim = int(action_dim)
        self.fast_vocab_size = int(fast_vocab_size)
        self.scale = float(scale)
        self.backend = backend
        self.num_run_ids = max(1, self.fast_vocab_size // 4)
        self.vmax = (self.fast_vocab_size - self.num_run_ids) // 2
        if self.vmax < 1:
            raise ValueError("fast_vocab_size too small")
        self._hf = None
        if backend == "hf":
            from transformers import AutoProcessor  # lazy, optional

            self._hf = AutoProcessor.from_pretrained(hf_path, trust_remote_code=True)
            hf_vocab = int(getattr(self._hf, "vocab_size", fast_vocab_size))
            if hf_vocab > self.fast_vocab_size:
                raise ValueError(f"HF FAST vocab {hf_vocab} > fast_vocab_size {self.fast_vocab_size}")
        elif backend != "dct":
            raise ValueError(f"unknown FAST backend {backend!r}")

    @classmethod
    def from_config(cls, cfg, **kw) -> "FastTokenizer":
        return cls(cfg.action_horizon, cfg.action_dim, cfg.fast_vocab_size, **kw)

    # -- DCT helpers --------------------------------------------------------------------------------
    def _quantize(self, actions: np.ndarray) -> np.ndarray:
        from scipy.fft import dct

        coef = dct(np.asarray(actions, dtype=np.float64), type=2, norm="ortho", axis=0)
        return np.clip(np.round(coef * self.scale), -self.vmax, self.vmax).astype(np.int64)

    def encode(self, actions: np.ndarray) -> list[int]:
        actions = np.asarray(actions, dtype=np.float64)
        if actions.shape != (self.action_horizon, self.action_dim):
            raise ValueError(f"expected actions of shape {(self.action_horizon, self.action_dim)}, got {actions.shape}")
        if self._hf is not None:
            return [int(i) for i in self._hf(actions[None])[0]]
        flat = self._quantize(actions).reshape(-1)  # frequency-major: row k = DCT freq k of all dims
        nz = np.flatnonzero(flat)
        flat = flat[: (nz[-1] + 1) if nz.size else 0]  # trailing zeros are implicit
        ids: list[int] = []
        run = 0
        for v in flat.tolist():
            if v == 0:
                run += 1
                if run == self.num_run_ids:
                    ids.append(run - 1)
                    run = 0
                continue
            if run:
                ids.append(run - 1)
                run = 0
            ids.append(self.num_run_ids + (v + self.vmax if v < 0 else v + self.vmax - 1))
        return ids

    def decode(self, ids: Sequence[int]) -> np.ndarray:
        """Never raises on model output: out-of-range ids are skipped, extra coefficients are dropped and
        missing ones are zero."""
        if self._hf is not None:
            return np.asarray(
                self._hf.decode([list(map(int, ids))], time_horizon=self.action_horizon, action_dim=self.action_dim)[0],
                dtype=np.float32,
            )
        n = self.action_horizon * self.action_dim
        flat = np.zeros(n, dtype=np.float64)
        pos = 0
        for i in ids:
            i = int(i)
            if pos >= n:
                break
            if 0 <= i < self.num_run_ids:
                pos += i + 1
            elif self.num_run_ids <= i < self.fast_vocab_size:
                k = i - self.num_run_ids
                v = k - self.vmax if k < self.vmax else k - self.vmax + 1
                flat[pos] = v
                pos += 1
        from scipy.fft import idct

        coef = flat.reshape(self.action_horizon, self.action_dim) / self.scale
        return idct(coef, type=2, norm="ortho", axis=0).astype(np.float32)

    # -- model vocab mapping ------------------------------------------------------------------------
    def to_model_ids(self, ids: Sequence[int] | np.ndarray, vocab_size: int) -> np.ndarray:
        return np.asarray(ids, dtype=np.int64) + (vocab_size - self.fast_vocab_size)

    def from_model_ids(self, ids: Sequence[int] | np.ndarray, vocab_size: int) -> np.ndarray:
        return np.asarray(ids, dtype=np.int64) - (vocab_size - self.fast_vocab_size)

    def tokenize(self, actions: np.ndarray, vocab_size: int, max_len: int) -> tuple[np.ndarray, np.ndarray]:
        """Encode, offset into the model vocab, truncate/pad to ``max_len``. Returns ``(ids int64, mask bool)``."""
        ids = self.encode(actions)
        if len(ids) > max_len:
            logger.debug("FAST sequence of %d tokens truncated to %d", len(ids), max_len)
            ids = ids[:max_len]
        out = np.zeros(max_len, dtype=np.int64)
        mask = np.zeros(max_len, dtype=bool)
        out[: len(ids)] = self.to_model_ids(ids, vocab_size)
        mask[: len(ids)] = True
        return out, mask

    def detokenize(self, model_ids: Sequence[int] | np.ndarray, vocab_size: int) -> np.ndarray:
        return self.decode(self.from_model_ids(model_ids, vocab_size).tolist())
