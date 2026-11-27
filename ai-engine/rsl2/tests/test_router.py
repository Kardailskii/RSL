from types import SimpleNamespace

import numpy as np

from rsl2.segment import classify

NULL = "нет жеста"


class Rec:
    frames = 4
    labels = ["слово", NULL]

    def __init__(self, probs):
        self.probs = np.array(probs, np.float32)
        self.buf = []
        self.ema = None

    def _features(self, st, w, h):
        hf = np.zeros((2, 48), np.float32)
        hf[0, 42] = st.get("x", 0.5)
        hf[0, 43] = 0.5
        hm = np.zeros(2, np.float32)
        hm[0] = 1.0
        return (hf, hm, np.zeros(35, np.float32), 1.0, np.zeros(57, np.float32), 0.0)

    def _infer(self):
        return self.probs


class Let:
    def __init__(self, res):
        self.res = res

    def features(self, lm, w, h):
        return None

    def predict_stable(self, seq, mode="avg"):
        return list(self.res)

    def predict_full(self, seq):
        return list(self.res)


ARGS = SimpleNamespace(letter_vote="avg", letter_conf=0.4, conf=0.5)
LM = object()


def seg(n=12, moving=False):
    return [{"st": {"x": 0.3 + 0.05 * i if moving else 0.5}, "lm": LM} for i in range(n)]


def test_still_prefers_letter():
    kind, top = classify(seg(), "still", 960, 540, Rec([0.6, 0.1]), Let([("А", 0.8)]), ARGS)
    assert kind == "letter" and top[0][0] == "А"


def test_pause_moving_prefers_word():
    kind, top = classify(seg(moving=True), "pause", 960, 540,
                         Rec([0.9, 0.05]), Let([("А", 0.8)]), ARGS)
    assert kind == "word" and top[0][0] == "слово"


def test_static_letter_beats_weak_word():
    kind, top = classify(seg(), "pause", 960, 540,
                         Rec([0.5, 0.1]), Let([("С", 0.8)]), ARGS)
    assert kind == "letter" and top[0][0] == "С"


def test_confident_word_beats_weak_static_letter():
    kind, top = classify(seg(), "pause", 960, 540,
                         Rec([0.9, 0.05]), Let([("С", 0.6)]), ARGS)
    assert kind == "word" and top[0][0] == "слово"


def test_null_word_gives_letter():
    kind, top = classify(seg(), "max_len", 960, 540,
                         Rec([0.05, 0.9]), Let([("Ж", 0.7)]), ARGS)
    assert kind == "letter" and top[0][0] == "Ж"


def test_no_letter_gives_word():
    kind, top = classify(seg(moving=True), "pause", 960, 540,
                         Rec([0.8, 0.1]), Let([]), ARGS)
    assert kind == "word" and top[0][0] == "слово"


def test_weak_letter_loses_to_confident_word():
    kind, top = classify(seg(moving=True), "pause", 960, 540,
                         Rec([0.9, 0.05]), Let([("А", 0.45)]), ARGS)
    assert kind == "word", (kind, top)


def test_no_hand_returns_none():
    frames = [{"st": {"x": 0.5}, "lm": None} for _ in range(12)]
    kind, top = classify(frames, "still", 960, 540,
                         Rec([0.9, 0.05]), Let([("Б", 0.9)]), ARGS)
    assert kind == "none" and top == []
