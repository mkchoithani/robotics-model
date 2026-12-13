import numpy as np
import pytest

from meson01.config import meson_full, meson_tiny
from meson01.tokenizer import FastTokenizer, TextTokenizer


def test_byte_roundtrip_and_range():
    cfg = meson_tiny()
    tok = TextTokenizer.from_config(cfg)
    text = "Task: peel vegetables. Control Mode: joint. ünï"
    ids = tok.encode(text)
    assert all(3 <= i < cfg.vocab_size - cfg.fast_vocab_size for i in ids)
    assert tok.decode(ids) == text
    assert tok.decode([tok.bos_id] + ids + [tok.eos_id, 0, 0]) == text


def test_tokenize_prompt_padding_and_loss_mask():
    cfg = meson_tiny()
    tok = TextTokenizer.from_config(cfg)
    tokens, mask, loss = tok.tokenize_prompt("Task: a.", 16)
    assert tokens.dtype == np.int64 and tokens.shape == (16,) and mask.dtype == bool
    assert tokens[0] == tok.bos_id and mask.sum() == 1 + len("Task: a.") and not loss.any()
    assert (tokens[~mask] == tok.pad_id).all()

    tokens, mask, loss = tok.tokenize_prompt("Task: a. Next subtask:", 64, target=" b.")
    n = int(mask.sum())
    assert n == 1 + len("Task: a. Next subtask:") + 3 + 1
    assert loss.sum() == 4 and loss[n - 4:n].all() and tokens[n - 1] == tok.eos_id
    assert tok.decode(tokens[loss]) == " b."


def test_tokenize_prompt_truncation_keeps_target():
    tok = TextTokenizer.from_config(meson_tiny())
    tokens, mask, loss = tok.tokenize_prompt("x" * 100, 20, target=" ok.")
    assert mask.all() and loss.sum() == 5 and tokens[0] == tok.bos_id and tokens[-1] == tok.eos_id


def test_byte_backend_requires_room():
    with pytest.raises(ValueError):
        TextTokenizer(vocab_size=300, fast_vocab_size=128, backend="byte")


def _smooth_actions(H, A, seed):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, H)[:, None]
    a = rng.uniform(-1, 1, (1, A)) + rng.uniform(-0.5, 0.5, (1, A)) * np.sin(2 * np.pi * t * rng.uniform(0.2, 1.0, (1, A)))
    return np.clip(a, -1, 1)


@pytest.mark.parametrize("cfg_fn", [meson_tiny, meson_full])
def test_fast_roundtrip(cfg_fn):
    cfg = cfg_fn()
    ft = FastTokenizer.from_config(cfg)
    for seed in range(10):
        a = _smooth_actions(cfg.action_horizon, cfg.action_dim, seed)
        ids = ft.encode(a)
        assert all(0 <= i < cfg.fast_vocab_size for i in ids)
        rec = ft.decode(ids)
        assert rec.shape == a.shape
        err = np.abs(rec - a)
        assert err.max() < 0.1 and np.sqrt((err ** 2).mean()) < 0.03


def test_fast_zero_and_extreme_and_garbage():
    cfg = meson_tiny()
    ft = FastTokenizer.from_config(cfg)
    z = np.zeros((cfg.action_horizon, cfg.action_dim))
    assert ft.encode(z) == [] and np.allclose(ft.decode([]), 0)
    big = np.full_like(z, 50.0)  # clipped, still valid ids
    assert all(0 <= i < cfg.fast_vocab_size for i in ft.encode(big))
    rng = np.random.default_rng(0)
    out = ft.decode(rng.integers(-5, cfg.fast_vocab_size + 5, 500).tolist())  # never raises
    assert out.shape == z.shape and np.isfinite(out).all()


def test_fast_model_vocab_mapping_and_truncation():
    cfg = meson_tiny()
    ft = FastTokenizer.from_config(cfg)
    a = _smooth_actions(cfg.action_horizon, cfg.action_dim, 3)
    ids, mask = ft.tokenize(a, cfg.vocab_size, cfg.max_fast_len)
    assert ids.shape == (cfg.max_fast_len,) and ids.dtype == np.int64
    lo = cfg.vocab_size - cfg.fast_vocab_size
    assert ((ids[mask] >= lo) & (ids[mask] < cfg.vocab_size)).all()
    np.testing.assert_allclose(ft.detokenize(ids[mask], cfg.vocab_size), ft.decode(ft.encode(a)))
    # truncation drops only high frequencies: still a reasonable reconstruction
    short, m2 = ft.tokenize(a, cfg.vocab_size, 4)
    assert m2.all() and np.abs(ft.detokenize(short, cfg.vocab_size) - a).mean() < 1.0
