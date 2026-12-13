import torch

from meson01.models.attention import (
    ACTION, FAST, OBS, STATE, SUBGOAL, TEXT,
    build_prefix_mask, build_suffix_mask, prefix_positions, suffix_positions,
)

# OBS×3, STATE×2, TEXT×3 (last padded), SUBGOAL×2, FAST×3 (last padded)
SEG = [OBS] * 3 + [STATE] * 2 + [TEXT] * 3 + [SUBGOAL] * 2 + [FAST] * 3
VALID = [1] * 3 + [1] * 2 + [1, 1, 0] + [1] * 2 + [1, 1, 0]


def _layout(batch=1):
    seg = torch.tensor([SEG] * batch)
    valid = torch.tensor([VALID] * batch, dtype=torch.bool)
    return seg, valid


def _reference(q, k, sq, sk, vq, vk):
    """Plain-python statement of the SPEC table."""
    if q == k:
        return True
    if not (vq and vk):
        return False
    if sq in (OBS, STATE):
        return sk in (OBS, STATE)
    if sq == TEXT:
        return sk in (OBS, STATE) or (sk == TEXT and k <= q)
    if sq == SUBGOAL:
        return sk in (OBS, STATE, TEXT, SUBGOAL)
    if sq == FAST:
        return sk in (OBS, STATE, TEXT, SUBGOAL) or (sk == FAST and k <= q)
    raise AssertionError


def test_prefix_mask_matches_table():
    seg, valid = _layout(2)
    m = build_prefix_mask(seg, valid)
    assert m.shape == (2, len(SEG), len(SEG)) and m.dtype == torch.bool
    for q in range(len(SEG)):
        for k in range(len(SEG)):
            assert bool(m[0, q, k]) == _reference(q, k, SEG[q], SEG[k], VALID[q], VALID[k]), (q, k)
    assert torch.equal(m[0], m[1])


def _idx(t):
    return [i for i, s in enumerate(SEG) if s == t and VALID[i]]


def test_prefix_mask_specific_rules():
    m = build_prefix_mask(*_layout())[0]
    obs, st, txt, sg, fast = (_idx(t) for t in (OBS, STATE, TEXT, SUBGOAL, FAST))
    # OBS/STATE bidirectional among themselves, nothing later.
    for q in obs + st:
        assert all(m[q, k] for k in obs + st)
        assert not any(m[q, k] for k in txt + sg + fast)
    # TEXT causal.
    assert m[txt[1], txt[0]] and not m[txt[0], txt[1]]
    assert not any(m[q, k] for q in txt for k in sg + fast)
    # SUBGOAL: obs + text + self block, not FAST.
    for q in sg:
        assert all(m[q, k] for k in obs + st + txt + sg)
        assert not any(m[q, k] for k in fast)
    # FAST causal and sees everything earlier.
    assert m[fast[1], fast[0]] and not m[fast[0], fast[1]]
    assert all(m[q, k] for q in fast for k in obs + st + txt + sg)


def test_padding_never_attended_and_rows_nonempty():
    seg, valid = _layout()
    m = build_prefix_mask(seg, valid)[0]
    pads = [i for i, v in enumerate(VALID) if not v]
    for p in pads:
        others = [q for q in range(len(SEG)) if q != p]
        assert not m[others, p].any()
        assert m[p].sum() == 1 and m[p, p]  # padding query only sees itself
    assert m.any(-1).all()


def test_suffix_mask():
    seg, valid = _layout(2)
    h = 4
    m = build_suffix_mask(seg, valid, h)
    n = len(SEG)
    assert m.shape == (2, h, n + h)
    for k in range(n):
        expected = VALID[k] and SEG[k] != FAST
        assert bool(m[0, :, k].all()) == expected and bool(m[0, :, k].any()) == expected
    assert m[:, :, n:].all()  # bidirectional among actions
    # Prefix never attends ACTION: prefix mask has no action columns at all, and ACTION isn't a prefix type.
    assert build_prefix_mask(seg, valid).shape[-1] == n


def test_positions():
    seg, valid = _layout()
    pos = prefix_positions(valid)[0].tolist()
    assert pos[:8] == [0, 1, 2, 3, 4, 5, 6, 6]  # padding repeats the previous position
    assert pos[8:10] == [7, 8]
    sp = suffix_positions(seg, valid, 3)[0].tolist()
    assert sp == [9, 10, 11]  # continue after the last valid non-FAST token
    # Same suffix positions without FAST tokens (inference).
    keep = seg[0] != FAST
    sp2 = suffix_positions(seg[:, keep], valid[:, keep], 3)[0].tolist()
    assert sp == sp2
    assert ACTION == 5
