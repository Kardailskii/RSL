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
        return (np.zeros((2, 48), np.float32), np.zeros(2, np.float32),
                np.zeros(35, np.float32), 0.0, np.zeros(57, np.float32), 0.0)

    def _infer(self):
        return self.probs


class Let:
    def __init__(self, res):
        self.res = res

    def features(self, lm, w, h):
        return None

    def predict_stable(self, seq, mode="avg"):
        return list(self.res)


ARGS = SimpleNamespace(letter_vote="avg", letter_conf=0.4, conf=0.5)


def test_still_prefers_letter():
    rec = Rec([0.6, 0.1])
    let = Let([("А", 0.8)])
    kind, top = classify([{"st": {}, "lm": None}], "still", 960, 540, rec, let, ARGS)
    assert kind == "letter" and top[0][0] == "А"


def test_pause_prefers_word():
    rec = Rec([0.9, 0.05])
    let = Let([("А", 0.8)])
    kind, top = classify([{"st": {}, "lm": None}], "pause", 960, 540, rec, let, ARGS)
    assert kind == "word" and top[0][0] == "слово"


def test_null_word_gives_letter():
    rec = Rec([0.05, 0.9])
    let = Let([("Ж", 0.7)])
    kind, top = classify([{"st": {}, "lm": None}], "max_len", 960, 540, rec, let, ARGS)
    assert kind == "letter" and top[0][0] == "Ж"


def test_no_letter_gives_word():
    rec = Rec([0.8, 0.1])
    let = Let([])
    kind, top = classify([{"st": {}, "lm": None}], "still", 960, 540, rec, let, ARGS)
    assert kind == "word" and top[0][0] == "слово"


def test_weak_letter_loses_to_confident_word():
    rec = Rec([0.9, 0.05])
    let = Let([("А", 0.45)])
    kind, top = classify([{"st": {}, "lm": None}], "pause", 960, 540, rec, let, ARGS)
    assert kind == "word", (kind, top)
