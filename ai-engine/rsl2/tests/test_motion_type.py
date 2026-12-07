import numpy as np

from rsl2 import motion_type


def series(n=20, move=0.01):
    hf = np.zeros((n, 48), np.float32)
    hm = np.ones(n, np.float32)
    for i in range(n):
        hf[i, 42] = 0.5 + move * i
        hf[i, 43] = 0.5
        hf[i, 44] = 0.1
        hf[i, 47] = 1.0
    return hf, hm


def model(kind="word", intercept=10.0):
    return {
        "letter": "З", "other": "ты", "kind": kind,
        "mean": [0.0] * len(motion_type.FEATURE_NAMES),
        "scale": [1.0] * len(motion_type.FEATURE_NAMES),
        "coef": [0.0] * len(motion_type.FEATURE_NAMES),
        "intercept": intercept, "threshold": 0.5,
    }


def test_features_shape():
    vec = motion_type.features_from_hf(*series())
    assert vec is not None and len(vec) == len(motion_type.FEATURE_NAMES)


def test_tail_features_shape():
    vec = motion_type.features_from_hf(*series(), tail_only=True)
    assert vec is not None and len(vec) == 13


def test_short_series_rejected():
    assert motion_type.features_from_hf(*series(n=3)) is None


def test_resolve_prefers_letter_on_motion():
    feats = [({"x": 0}, {}) for _ in range(1)]
    # segment_features ждёт feats из classify; соберём минимальный корректный
    hf = np.zeros((2, 48), np.float32)
    hm = np.zeros(2, np.float32)
    hf[0, 47] = 1.0
    hm[0] = 1.0
    feats = [(hf, hm, np.zeros(35, np.float32), 0.0,
              np.zeros(57, np.float32), 0.0)] * 12
    for i, f in enumerate(feats):
        f[0][0, 42] = 0.3 + 0.02 * i
        f[0][0, 43] = 0.5
        f[0][0, 44] = 0.1
    kind, top = motion_type.resolve([("З", 0.8)], [("ты", 0.9)], feats,
                                    models=[model(intercept=10.0)])
    assert kind == "letter" and top[0][0] == "З"


def test_resolve_keeps_word_without_motion():
    hf = np.zeros((2, 48), np.float32)
    hm = np.zeros(2, np.float32)
    hf[0, 47] = 1.0
    hm[0] = 1.0
    feats = [(hf, hm, np.zeros(35, np.float32), 0.0,
              np.zeros(57, np.float32), 0.0)] * 12
    kind, top = motion_type.resolve([("З", 0.8)], [("ты", 0.9)], feats,
                                    models=[model(intercept=-10.0)])
    assert kind == "word" and top[0][0] == "ты"
