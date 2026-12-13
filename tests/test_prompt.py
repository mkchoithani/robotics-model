import numpy as np
import pytest

from meson01 import prompt as P
from meson01.config import meson_tiny


def _full_prompt():
    return P.Prompt(task="peel vegetables", subtask="pick up the peeler",
                    metadata=P.EpisodeMetadata(speed=8000, quality=5, mistake=False), control_mode="joint")


def test_format_prompt_exact():
    assert P.format_prompt(_full_prompt()) == (
        "Task: peel vegetables. Subtask: pick up the peeler. Speed: 8000. Quality: 5. Mistake: false. "
        "Control Mode: joint.")


def test_format_prompt_omits_dropped_parts():
    p = P.Prompt(task="peel vegetables", subtask=None, metadata=None, control_mode="ee")
    assert P.format_prompt(p) == "Task: peel vegetables. Control Mode: ee."
    p = P.Prompt(task="peel vegetables.", subtask="pick up the peeler",
                 metadata=P.EpisodeMetadata(speed=None, quality=3, mistake=True))
    assert P.format_prompt(p) == "Task: peel vegetables. Subtask: pick up the peeler. Quality: 3. Mistake: true. Control Mode: joint."
    assert P.format_prompt(P.uncond_prompt(_full_prompt())) == (
        "Task: peel vegetables. Subtask: pick up the peeler. Control Mode: joint.")
    with pytest.raises(ValueError):
        P.format_prompt(P.Prompt(task="x", control_mode="cartesian"))  # type: ignore[arg-type]


@pytest.mark.parametrize("n,expected", [(1750, 2000), (2000, 2000), (2249, 2000), (2250, 2500), (1749, 1500),
                                        (0, 0), (249, 0), (250, 500), (8000, 8000)])
def test_bin_speed(n, expected):
    assert P.bin_speed(n) == expected


def test_test_time_metadata():
    lengths = list(range(1000, 3001, 10))  # 15th percentile = 1300
    m = P.test_time_metadata(lengths)
    assert m == P.EpisodeMetadata(speed=1500, quality=5, mistake=False)
    assert P.test_time_metadata([2240] * 5).speed == 2000


def test_high_level_prompt():
    assert P.format_high_level_prompt("peel vegetables", []) == "Task: peel vegetables. Past subtasks: none. Next subtask:"
    assert P.format_high_level_prompt("peel vegetables", ["pick up the peeler", "peel the carrot"]) == (
        "Task: peel vegetables. Past subtasks: pick up the peeler; peel the carrot. Next subtask:")
    assert P.high_level_target("put down the peeler") == " put down the peeler."
    assert P.parse_high_level_output(" put down the peeler.\nxx") == "put down the peeler"


def _dropout_stats(n=40000, has_subgoal=True, seed=0):
    cfg = meson_tiny()
    drop = P.PromptDropout(cfg)
    rng = np.random.default_rng(seed)
    base = _full_prompt()
    res = [drop(base, has_subgoal, rng) for _ in range(n)]
    return cfg, res


def _close(freq, p, n, k=5.0):
    return abs(freq - p) < k * np.sqrt(p * (1 - p) / n)


def test_prompt_dropout_frequencies():
    n = 40000
    cfg, res = _dropout_stats(n)
    sub_drop = np.mean([r.subtask is None for r in res])
    meta_none = np.mean([r.metadata is None for r in res])
    assert _close(sub_drop, cfg.p_drop_subtask_given_subgoal, n)
    # metadata None only via whole drop (or all 3 fields dropped: 0.05^3, negligible)
    p_none = cfg.p_drop_metadata + (1 - cfg.p_drop_metadata) * cfg.p_drop_metadata_field ** 3
    assert _close(meta_none, p_none, n)
    kept = [r.metadata for r in res if r.metadata is not None]
    for field in ("speed", "quality", "mistake"):
        f = np.mean([getattr(m, field) is None for m in kept])
        assert _close(f, cfg.p_drop_metadata_field, len(kept), k=6), (field, f)
    # control mode never dropped
    assert all(r.control_mode == "joint" for r in res)
    assert all(P.format_prompt(r).endswith("Control Mode: joint.") for r in res[:2000])


def test_no_subtask_drop_without_subgoal():
    _, res = _dropout_stats(5000, has_subgoal=False)
    assert all(r.subtask == "pick up the peeler" for r in res)


def test_dropout_disabled_is_identity():
    cfg = meson_tiny()
    d = P.PromptDropout(cfg, enabled=False)
    rng = np.random.default_rng(0)
    assert all(d(_full_prompt(), True, rng) == _full_prompt() for _ in range(100))


def test_sample_has_subgoal_frequency():
    cfg = meson_tiny()
    rng = np.random.default_rng(1)
    n = 40000
    f = np.mean([P.sample_has_subgoal(cfg, rng) for _ in range(n)])
    assert _close(f, cfg.p_subgoal, n)


def test_subgoal_index_distribution():
    rng = np.random.default_rng(2)
    fps, t, seg_end, ep_end = 50.0, 1000, 1400, 5000
    n = 20000
    idx = np.array([P.sample_subgoal_index(t, seg_end, fps, rng, ep_end=ep_end) for _ in range(n)])
    assert idx.min() >= t and set(idx[idx > t + 200].tolist()) == {seg_end}
    # P(idx == seg_end) = 0.25 exactly from the end-of-segment branch (seg_end > t + 4 s here)
    assert _close(np.mean(idx == seg_end), 0.25, n)
    uni = idx[idx != seg_end]
    assert abs(np.mean(uni) - (t + 100)) < 2.0  # uniform over [t, t + 200]
    assert uni.min() == t and uni.max() == t + 200  # inclusive range 0..4 s
    # clipping at episode end
    idx2 = [P.sample_subgoal_index(10, 12, fps, rng, ep_end=15) for _ in range(500)]
    assert min(idx2) >= 10 and max(idx2) <= 15


def test_history_indices():
    idx, valid = P.sample_history_indices(t=120, history_len=6, stride_steps=50)
    np.testing.assert_array_equal(idx, [0, 0, 0, 20, 70, 120])
    np.testing.assert_array_equal(valid, [False, False, False, True, True, True])
    idx, valid = P.sample_history_indices(t=300, history_len=6, stride_steps=50)
    np.testing.assert_array_equal(idx, [50, 100, 150, 200, 250, 300])
    assert valid.all()
    assert P.history_stride_steps(meson_tiny(), 50.0) == 50  # 1 s stride at 50 Hz


def test_rtc_delay_uniform():
    cfg = meson_tiny()
    rng = np.random.default_rng(3)
    d = np.array([P.sample_rtc_delay(cfg, rng) for _ in range(8000)])
    assert d.min() == 0 and d.max() == cfg.rtc_max_delay
    counts = np.bincount(d, minlength=cfg.rtc_max_delay + 1) / len(d)
    assert np.all(np.abs(counts - 1 / (cfg.rtc_max_delay + 1)) < 0.03)
