import numpy as np

import pose_tokens as pt
from rsl2.letter_live import LetterLive


def make(z="none", frames=4):
    obj = LetterLive.__new__(LetterLive)
    obj.z_mode = z
    obj.frames = frames
    return obj


def hand(x=300.0):
    k = np.zeros((21, 3), np.float32)
    k[:, 0] = x + np.linspace(-20, 20, 21)
    k[:, 1] = 300.0 - np.linspace(0, 80, 21)
    k[:, 2] = np.linspace(-0.1, 0.1, 21)
    k[0] = (x, 300.0, 0.0)
    k[9] = (x, 230.0, 0.0)
    return k


def test_features_without_hand():
    pt.HAND_FEAT_DIM = 48
    hf, hm = make().features(None, 960, 540)
    assert hf.shape == (2, 48) and not hf.any() and not hm.any()


def test_features_with_hand():
    pt.HAND_FEAT_DIM = 48
    hf, hm = make().features(hand(), 960, 540)
    assert hm[0] == 1.0 and hf[0].any()


def test_features_z_mode():
    pt.HAND_FEAT_DIM = 48
    hf, hm = make("image").features(hand(), 960, 540)
    assert hf.shape == (2, 69) and hm[0] == 1.0


def test_avg_vote_averages_probabilities():
    obj = make(frames=4)
    raws = [[("А", 0.6)], [("А", 0.4)], [("Б", 0.3)]]
    obj.predict_raw = lambda seq: raws.pop(0)
    top = obj.predict_stable([None] * 10, k=3, mode="avg")
    assert top[0][0] == "А" and abs(top[0][1] - 1.0 / 3.0) < 1e-6, top


def test_majority_requires_two_of_three():
    obj = make(frames=4)
    raws = [[("А", 0.6)], [("А", 0.5)], [("Б", 0.9)]]
    obj.predict_raw = lambda seq: list(raws.pop(0))
    top = obj.predict_stable([None] * 10, k=3, mode="majority")
    assert top[0][0] == "А", top


def test_majority_rejects_split_vote():
    obj = make(frames=4)
    raws = [[("А", 0.6)], [("Б", 0.9)], [("В", 0.5)]]
    obj.predict_raw = lambda seq: list(raws.pop(0))
    assert obj.predict_stable([None] * 10, k=3, mode="majority") == []


def test_null_letter_is_rejected():
    obj = make(frames=4)
    obj.predict_raw = lambda seq: [("нет буквы", 0.99)]
    assert obj.predict_stable([None] * 10, k=3, mode="avg") == []
    assert obj.predict([None] * 10) == []


def test_window_without_hand_is_empty():
    obj = make(frames=4)
    hf, hm = obj.features(None, 960, 540)
    assert obj._predict_window([(hf, hm)] * 4) == []


def test_full_without_hand_is_empty():
    obj = make(frames=4)
    hf, hm = obj.features(None, 960, 540)
    assert obj.predict_full([(hf, hm)] * 10) == []
