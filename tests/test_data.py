import dataclasses

import numpy as np
import pytest
import torch

from meson01 import prompt as P
from meson01.config import meson_tiny
from meson01.data import normalize as N
from meson01.data.collate import collate, expected_shapes
from meson01.data.dataset import (MesonDataset, MesonSampleBuilder, compute_dataset_norm_stats, make_tokenizers,
                               segment_at, task_episode_lengths)
from meson01.data.synthetic import SyntheticRobotDataset
from meson01.types import Batch, Observation


@pytest.fixture(scope="module")
def ds():
    return SyntheticRobotDataset(num_episodes=24, seed=0)


@pytest.fixture(scope="module")
def stats(ds):
    return compute_dataset_norm_stats(ds)


def _sem_cfg():
    # byte tokenizer: full prompts are ~80-120 bytes, longer than meson_tiny's max_text_len=48
    return dataclasses.replace(meson_tiny(), max_text_len=160)


@pytest.fixture(scope="module")
def samples(ds, stats):
    """600 training samples with full history available (t >= 2 s)."""
    cfg = _sem_cfg()
    b = MesonSampleBuilder(cfg, make_tokenizers(cfg), stats)
    rng = np.random.default_rng(123)
    out = []
    for k in range(600):
        ep = ds.episode(k % len(ds))
        t = int(rng.integers(120, ep.length))
        out.append((ep, b.build(ep, t, rng)))
    return cfg, out


def _close(freq, p, n, k=4.5):
    return abs(freq - p) < k * np.sqrt(p * (1 - p) / n)


# ---------------------------------------------------------------- synthetic


def test_synthetic_deterministic_and_varied(ds):
    ds2 = SyntheticRobotDataset(num_episodes=24, seed=0)
    e1, e2 = ds.episode(5), ds2.episode(5)
    np.testing.assert_array_equal(e1.actions, e2.actions)
    np.testing.assert_array_equal(e1.image("front", 37), e2.image("front", 37))
    eps = [ds.episode(i) for i in range(len(ds))]
    lengths = [e.length for e in eps]
    assert len({P.bin_speed(n) for n in lengths}) >= 3
    assert {e.quality for e in eps} <= {1, 2, 3, 4, 5} and len({e.quality for e in eps}) >= 3
    assert {e.control_mode for e in eps} == {"joint", "ee"}
    assert any(not e.has_view("rear") for e in eps) and any(e.has_view("rear") for e in eps)
    assert any(s.mistake for e in eps for s in e.segments)
    for e in eps:
        assert e.segments[0].start == 0 and e.segments[-1].end == e.length
        assert all(a.end == b.start for a, b in zip(e.segments, e.segments[1:]))
        assert e.image("front", 0).shape == (32, 32, 3) and e.image("front", 0).dtype == np.uint8
        np.testing.assert_allclose(e.actions[:-1], e.state[1:])
    assert task_episode_lengths(ds, eps[0].task) == [e.length for e in eps if e.task == eps[0].task]


def test_synthetic_images_follow_motion(ds):
    e = ds.episode(0)
    t0, t1 = 0, 60
    assert np.abs(e.state[t1, :2] - e.state[t0, :2]).max() > 0.05
    assert (e.image("front", t0) != e.image("front", t1)).any()


# ---------------------------------------------------------------- normalize


def test_normalize_roundtrip_and_json(tmp_path, stats):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(100, 6)) * 3 + 1
    s = N.compute_stats(x)
    for q in (True, False):
        y = N.normalize(x, s, use_quantiles=q)
        np.testing.assert_allclose(N.unnormalize(y, s, use_quantiles=q), x, atol=1e-4)
    yq = N.normalize(x, s)
    assert np.quantile(yq, 0.01, axis=0) == pytest.approx(-1, abs=1e-3)
    # padded data: extra dims pass through
    padded = N.normalize_and_pad(x, s, 8)
    assert padded.shape == (100, 8) and (padded[:, 6:] == 0).all()
    np.testing.assert_allclose(N.unnormalize(padded, s)[:, :6], x, atol=1e-4)
    path = N.save(tmp_path, {"custom": s, **stats})
    assert path.name == "norm_stats.json" and '"norm_stats"' in path.read_text()
    loaded = N.load(tmp_path)
    np.testing.assert_allclose(loaded["custom"].q99, s.q99)
    np.testing.assert_allclose(loaded["actions"].mean, stats["actions"].mean)


# ---------------------------------------------------------------- sample builder rules


def test_history_dropout_masks_images_and_states_together(samples):
    cfg, ss = samples
    dropped = []
    for ep, s in ss:
        past_img = s["image_mask"][:, :-1]
        past_state = s["state_mask"][:-1]
        assert s["state_mask"][-1] and s["image_mask"][0, -1]  # current frame always present (front)
        # a present view has its past frames exactly where the state tokens are present
        for v in range(cfg.num_views):
            if s["image_mask"][v, -1]:
                np.testing.assert_array_equal(past_img[v], past_state)
        assert (s["state"][~s["state_mask"]] == 0).all()
        assert (s["images"][~s["image_mask"]] == 0).all()
        dropped.append(not past_state.any())
        assert s["meta"]["drop_history"] == (not past_state.any())
    assert _close(np.mean(dropped), cfg.p_drop_history, len(ss))


def test_rear_view_dropout(samples):
    cfg, ss = samples
    with_rear = [s for ep, s in ss if ep.has_view("rear")]
    without = [s for ep, s in ss if not ep.has_view("rear")]
    assert all(not s["image_mask"][3].any() for s in without)
    rear_dropped = np.mean([not s["image_mask"][3].any() for s in with_rear])
    assert _close(rear_dropped, cfg.p_drop_rear_view, len(with_rear))
    assert all(s["image_mask"][:3, -1].all() for _, s in ss)  # non-rear current frames always present


def test_subgoal_and_prompt_rules(samples):
    cfg, ss = samples
    has = np.array([s["meta"]["has_subgoal"] for _, s in ss])
    assert _close(has.mean(), cfg.p_subgoal, len(ss))
    for ep, s in ss:
        m = s["meta"]
        assert s["subgoal_mask"].any() == m["has_subgoal"]
        if not m["has_subgoal"]:
            assert (s["subgoal_images"] == 0).all()
            assert m["prompt"].subtask is not None  # subtask only dropped when a subgoal is present
        else:
            gi = m["subgoal_index"]
            seg = segment_at(ep, m["t"])
            assert m["t"] <= gi <= ep.length - 1
            assert gi == seg.end - 1 or gi <= m["t"] + int(4 * ep.fps)
        assert m["text"].endswith(f"Control Mode: {ep.control_mode}.")
        assert m["text"].startswith(f"Task: {ep.task}.")
        md = m["prompt"].metadata
        if md is not None and md.speed is not None:
            assert md.speed == P.bin_speed(ep.length) and md.speed % 500 == 0
        if md is not None and md.mistake is not None:
            assert md.mistake == segment_at(ep, m["t"]).mistake
        tok = s["tokens"][s["token_mask"]]
        assert make_tokenizers(cfg).text.decode(tok) == m["text"]
    sub_dropped = np.mean([s["meta"]["prompt"].subtask is None for _, s in ss if s["meta"]["has_subgoal"]])
    assert 0.1 < sub_dropped < 0.5  # 0.3 on ~150 draws


def test_actions_fast_rtc(samples, ds, stats):
    cfg, ss = samples
    for ep, s in ss:
        assert 0 <= s["rtc_delay"] <= cfg.rtc_max_delay
        n = s["fast_mask"].sum()
        assert n > 0
        f = s["fast_tokens"][s["fast_mask"]]
        assert ((f >= cfg.vocab_size - cfg.fast_vocab_size) & (f < cfg.vocab_size)).all()
    assert len({int(s["rtc_delay"]) for _, s in ss}) == cfg.rtc_max_delay + 1
    # chunk past the episode end is padded and masked
    b = MesonSampleBuilder(cfg, make_tokenizers(cfg), stats)
    ep = ds.episode(0)
    s = b.build(ep, ep.length - 3, np.random.default_rng(0))
    assert s["action_mask"].tolist() == [True] * 3 + [False] * (cfg.action_horizon - 3)
    expect = N.normalize_and_pad(ep.actions[-1:], stats["actions"], cfg.action_dim)[0]
    np.testing.assert_allclose(s["actions"][-1], expect, atol=1e-6)


def test_generated_subgoal_callback(ds, stats):
    cfg = _sem_cfg()
    calls = []

    def gen(cur, subtask, metadata):
        calls.append((cur.shape, subtask))
        return np.full_like(cur, 0.5)

    b = MesonSampleBuilder(cfg, make_tokenizers(cfg), stats, subgoal_generator=gen, p_generated_subgoal=1.0)
    s = b.build(ds.episode(1), 200, np.random.default_rng(0), has_subgoal=True)
    assert s["meta"]["subgoal_source"] == "generated" and calls[0][0] == (3, 3, 32, 32)
    assert np.allclose(s["subgoal_images"][s["subgoal_mask"]], 0.5)
    s = b.build(ds.episode(1), 200, np.random.default_rng(0), has_subgoal=True, use_generated_subgoal=False)
    assert s["meta"]["subgoal_source"] == "real"


def test_eval_mode_no_dropout(ds, stats):
    cfg = _sem_cfg()
    b = MesonSampleBuilder(cfg, make_tokenizers(cfg), stats, train=False)
    rng = np.random.default_rng(0)
    ep = ds.episode(1)
    assert ep.has_view("rear")
    for _ in range(30):
        s = b.build(ep, 300, rng)
        assert s["image_mask"].all() and s["state_mask"].all() and not s["subgoal_mask"].any()
        assert s["rtc_delay"] == 0 and s["meta"]["prompt"] == b.base_prompt(ep, 300)


def test_high_level_sample(ds, stats):
    cfg = _sem_cfg()
    tok = make_tokenizers(cfg)
    b = MesonSampleBuilder(cfg, tok, stats)
    ep = ds.episode(0)
    t = ep.segments[2].start + 5
    s = b.build_high_level(ep, t, np.random.default_rng(0))
    assert s["meta"]["text"] == P.format_high_level_prompt(ep.task, [ep.segments[0].subtask, ep.segments[1].subtask])
    assert tok.text.decode(s["tokens"][s["token_loss_mask"]]) == P.high_level_target(ep.segments[2].subtask)
    assert not s["action_mask"].any() and not s["fast_mask"].any()


# ---------------------------------------------------------------- collate


def test_collate_shapes_tiny(ds, stats):
    cfg = meson_tiny()  # the real tiny config (text truncated to 48 tokens)
    b = MesonSampleBuilder(cfg, make_tokenizers(cfg), stats)
    dset = MesonDataset(ds, b, num_samples=16, seed=0, p_high_level=0.25)
    loader = torch.utils.data.DataLoader(dset, batch_size=4, collate_fn=collate)
    batch = next(iter(loader))
    assert isinstance(batch, Batch) and isinstance(batch.obs, Observation)
    shapes = expected_shapes(cfg, 4)
    flat = {**{f.name: getattr(batch.obs, f.name) for f in dataclasses.fields(Observation)},
            "actions": batch.actions, "action_mask": batch.action_mask, "rtc_delay": batch.rtc_delay}
    for k, shp in shapes.items():
        assert tuple(flat[k].shape) == shp, k
    for k in ("images", "state", "subgoal_images", "actions"):
        assert flat[k].dtype == torch.float32, k
    for k in ("tokens", "fast_tokens", "rtc_delay"):
        assert flat[k].dtype == torch.int64, k
    for k in ("image_mask", "state_mask", "token_mask", "token_loss_mask", "subgoal_mask", "fast_mask", "action_mask"):
        assert flat[k].dtype == torch.bool, k
    assert batch.obs.images.min() >= -1 and batch.obs.images.max() <= 1
    assert (batch.obs.tokens < cfg.vocab_size - cfg.fast_vocab_size).all()
    # deterministic
    b2 = collate([dset[i] for i in range(4)])
    assert torch.equal(b2.obs.tokens, batch.obs.tokens) and torch.equal(b2.actions, batch.actions)
    batch.to("cpu")
