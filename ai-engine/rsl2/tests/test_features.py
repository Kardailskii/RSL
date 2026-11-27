import numpy as np

from rsl2 import features as F


def hand(x=100.0, y=300.0):
    k = np.zeros((21, 3), np.float32)
    k[:, 0] = x + np.linspace(-30, 30, 21)
    k[:, 1] = y - np.linspace(0, 100, 21)
    k[:, 2] = np.linspace(-0.05, 0.05, 21)
    k[0] = (x, y, 0.0)
    k[9] = (x, y - 80.0, 0.0)
    return k


def body():
    b = np.zeros((17, 3), np.float32)
    b[:, 0] = np.linspace(100, 300, 17)
    b[:, 1] = np.linspace(100, 400, 17)
    b[:, 2] = 1.0
    return b


def test_hand_block_dims():
    out = F.hand_block(hand(), True)
    assert out.shape == (F.HAND_DIM,), out.shape
    assert out[F.HAND_DIM - 1] == 1.0


def test_hand_block_absent_is_zero():
    out = F.hand_block(None, False)
    assert out.shape == (F.HAND_DIM,) and not out.any()


def test_z_block_relative_to_wrist():
    out = F.z_block(hand(), True)
    assert out.shape == (F.Z_DIM,)
    assert abs(float(out[0])) < 1e-6


def test_body_block_present():
    out = F.body_block(body(), 1.0)
    assert out.shape == (F.BODY_DIM,)
    assert out[-1] == 1.0
    assert not F.body_block(body(), 0.0).any()


def test_frame_feature_dims():
    h = np.stack([hand(), hand(400.0)])
    p = np.ones(2, np.float32)
    out = F.frame_feature(h, p, body(), size=(960, 540))
    assert out.shape == (F.FRAME_DIM,), out.shape
    assert out.any()


def test_clip_features_and_velocity():
    T = 5
    hands = np.stack([np.stack([hand(), hand(400.0)]) for _ in range(T)])
    mask = np.ones((T, 2), np.float32)
    feats = F.clip_features(hands, mask, body=np.stack([body()] * T))
    assert feats is not None and feats.shape == (T, F.FRAME_DIM)
    vel = F.with_velocity(feats)
    assert vel.shape == (T, F.FEATURE_DIM)
    assert not vel[0, F.BASE_DIM:F.FEATURE_DIM - 1].any()


def test_clip_features_none_without_hands():
    hands = np.zeros((4, 2, 21, 3), np.float32)
    mask = np.zeros((4, 2), np.float32)
    assert F.clip_features(hands, mask) is None
