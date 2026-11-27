import numpy as np

import pose_tokens as pt
from rsl2.word_live import WordLive


def make(**kw):
    w = WordLive.__new__(WordLive)
    w.z_mode = kw.get("z_mode", "none")
    w.use_face = kw.get("use_face", True)
    w.min_hand_ratio = kw.get("min_hand_ratio", 0.5)
    w.min_motion = kw.get("min_motion", 0.04)
    w.buf = kw.get("buf", [])
    return w


def hand(x=300.0):
    k = np.zeros((21, 3), np.float32)
    k[:, 0] = x + np.linspace(-20, 20, 21)
    k[:, 1] = 300.0 - np.linspace(0, 80, 21)
    k[0] = (x, 300.0, 0.0)
    k[9] = (x, 230.0, 0.0)
    return k


def st(present=1.0):
    hands = np.zeros((2, 21, 3), np.float32)
    hands[0] = hand()
    return {"present": np.array([present, 0.0], np.float32), "hands": hands,
            "world": np.zeros((2, 21, 3), np.float32),
            "body": np.zeros((17, 3), np.float32), "body_present": 0.0,
            "face": None}


def feat(x=0.5, present=1.0):
    hf = np.zeros((2, 48), np.float32)
    hm = np.zeros(2, np.float32)
    if present:
        hf[0, 42] = x
        hm[0] = 1.0
    return (hf, hm, np.zeros(35, np.float32), 0.0,
            np.zeros(57, np.float32), 0.0)


def test_features_without_hands():
    pt.HAND_FEAT_DIM = 48
    w = make()
    hf, hm, bf, bm, ff, fm = w._features(st(present=0.0), 960, 540)
    assert hf.shape == (2, 48) and not hf.any() and not hm.any()
    assert bf.shape == (pt.BODY_FEAT_DIM,) and ff.shape == (pt.FACE_FEAT_DIM,)


def test_features_with_hand():
    pt.HAND_FEAT_DIM = 48
    w = make()
    hf, hm, *_ = w._features(st(), 960, 540)
    assert hm[0] == 1.0 and hf[0].any()


def test_features_z_mode():
    pt.HAND_FEAT_DIM = 69
    w = make(z_mode="image")
    hf, hm, *_ = w._features(st(), 960, 540)
    assert hf.shape == (2, 69) and hm[0] == 1.0
    pt.HAND_FEAT_DIM = 48


def test_gate_rejects_empty_and_static():
    assert not make()._gesture_present()
    static = make(buf=[feat(0.5) for _ in range(10)])
    assert not static._gesture_present()


def test_gate_accepts_motion():
    moving = make(buf=[feat(0.1 + 0.05 * i) for i in range(10)])
    assert moving._gesture_present()


def test_gate_rejects_low_hand_ratio():
    buf = [feat(0.1 + 0.05 * i, present=1.0 if i < 2 else 0.0) for i in range(10)]
    assert not make(buf=buf)._gesture_present()
