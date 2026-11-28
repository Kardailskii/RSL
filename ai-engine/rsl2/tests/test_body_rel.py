"""Тесты body-relative признаков."""

import numpy as np

from rsl2 import body_rel


def _body():
    b = np.zeros((17, 3), np.float32)
    b[:, 2] = 1.0
    b[body_rel.NOSE] = (200, 80, 1)
    b[body_rel.L_EAR] = (160, 90, 1)
    b[body_rel.R_EAR] = (240, 90, 1)
    b[body_rel.L_SHOULDER] = (120, 200, 1)
    b[body_rel.R_SHOULDER] = (280, 200, 1)
    return b


def _hand(wrist=(200, 300), tip=(200, 300)):
    k = np.zeros((21, 3), np.float32)
    k[:, 0] = wrist[0]
    k[:, 1] = wrist[1]
    k[8, :2] = tip
    k[12, :2] = tip
    return k


def test_mouth_zone():
    hands = np.zeros((2, 21, 3), np.float32)
    hands[0] = _hand(wrist=(205, 95), tip=(205, 95))
    f = body_rel.zone_features(hands, np.array([1.0, 0.0]), _body(), 1.0, 640, 480)
    assert f.shape == (2, body_rel.FEAT_PER_HAND)
    assert f[0, 8] == 1.0, "рука у рта должна попасть в зону"
    assert f[0, 9] == 0.0
    assert f[1, 11] == 0.0, "отсутствующая рука — нули"


def test_chest_zone():
    hands = np.zeros((2, 21, 3), np.float32)
    hands[1] = _hand(wrist=(200, 300), tip=(200, 300))
    f = body_rel.zone_features(hands, np.array([0.0, 1.0]), _body(), 1.0, 640, 480)
    assert f[1, 9] == 1.0, "рука на груди"
    assert f[1, 8] == 0.0
    assert f[1, 11] == 1.0


def test_no_body_is_zero():
    hands = np.ones((2, 21, 3), np.float32)
    f = body_rel.zone_features(hands, np.array([1.0, 1.0]), np.zeros((17, 3)), 0.0, 640, 480)
    assert np.allclose(f, 0.0)
