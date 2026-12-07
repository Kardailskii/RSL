import numpy as np

from rsl2.segment import Segmenter, min_motion, motion_of


def st(x=0.5, y=0.5, present=1.0):
    hands = np.zeros((2, 21, 3), np.float32)
    hands[0, 0] = (x * 960, y * 540, 0.0)
    hands[1, 0] = (x * 960, y * 540, 0.0)
    return {"present": np.array([present, present], np.float32), "hands": hands}


def test_closes_on_still():
    s = Segmenter(min_len=3, still_after=3, still_min_len=3)
    out = None
    for _ in range(6):
        out = s.push(st(), None, True, 960, 540) or out
    assert out is not None, "сегмент не закрылся по статике"
    seg, reason = out
    assert reason == "still" and len(seg) >= 3


def test_still_waits_for_min_length():
    s = Segmenter(min_len=3, still_after=3, still_min_len=20)
    out = None
    for _ in range(12):
        out = s.push(st(), None, True, 960, 540) or out
    assert out is None, "сегмент не должен закрываться на 12 кадрах"
    for _ in range(10):
        out = s.push(st(), None, True, 960, 540) or out
    assert out is not None
    seg, reason = out
    assert reason == "still" and len(seg) >= 20


def test_closes_on_pause():
    s = Segmenter(min_len=3, end_pause=3)
    for i in range(4):
        s.push(st(0.3 + i * 0.1), None, True, 960, 540)
    out = None
    for _ in range(3):
        out = s.push(None, None, False, 960, 540) or out
    assert out is not None
    seg, reason = out
    assert reason == "pause" and len(seg) == 4


def test_closes_on_max_len():
    s = Segmenter(min_len=2, max_len=4, still_after=99)
    out = None
    for i in range(5):
        out = s.push(st(0.2 + 0.1 * i), None, True, 960, 540) or out
    assert out is not None
    seg, reason = out
    assert reason == "max_len" and len(seg) == 4


def test_drops_short_segment():
    s = Segmenter(min_len=5, end_pause=1)
    s.push(st(), None, True, 960, 540)
    assert s.push(None, None, False, 960, 540) is None


def test_flush_returns_tail():
    s = Segmenter(min_len=2, still_after=99)
    s.push(st(), None, True, 960, 540)
    s.push(st(0.6), None, True, 960, 540)
    out = s.flush()
    assert out is not None and out[1] == "" and len(out[0]) == 2
    assert s.flush() is None


def feats(xs):
    out = []
    for x in xs:
        h = np.zeros((2, 48), np.float32)
        m = np.zeros(2, np.float32)
        h[0, 42] = x
        h[0, 43] = 0.0
        m[0] = 1.0
        out.append((h, m))
    return out


def test_motion_helpers():
    still = feats([0.5] * 6)
    moving = feats([0.2, 0.3, 0.4, 0.5, 0.6])
    assert motion_of(still) < 0.01
    assert motion_of(moving) > 0.3
    assert min_motion(moving, 3) > 0.05
