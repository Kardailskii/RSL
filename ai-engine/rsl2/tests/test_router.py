from types import SimpleNamespace

import numpy as np

from rsl2.segment import DYNAMIC_LETTERS, classify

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


class RecFace(Rec):
    def _features(self, st, w, h):
        hf, hm, bf, bm, ff, fm = super()._features(st, w, h)
        bf = np.zeros(35, np.float32)
        bf[0], bf[1] = 0.5, 0.10        # нос
        bf[10], bf[11] = 0.4, 0.30      # плечо L
        bf[12], bf[13] = 0.6, 0.30      # плечо R
        hf = hf.copy()
        hf[0, 43] = 0.11                # запястье у лица
        return (hf, hm, bf, 1.0, ff, fm)


class Gate:
    def features(self, lm, w, h):
        return None

    def predict_raw(self, seq):
        return [("нет буквы", 0.9)]


def test_near_face_forces_word():
    kind, top = classify(seg(), "still", 960, 540,
                         RecFace([0.85, 0.02]), Let([("С", 0.9)]), ARGS)
    assert kind == "word" and top[0][0] == "слово"


def test_gate_blocks_letter():
    kind, top = classify(seg(), "still", 960, 540,
                         Rec([0.5, 0.1]), Let([("С", 0.8)]), ARGS, gate=Gate())
    assert kind == "word", (kind, top)


def test_six_frame_hold_is_letter():
    kind, top = classify(seg(n=6), "still", 960, 540,
                         Rec([0.4, 0.1]), Let([("А", 0.7)]), ARGS)
    assert kind == "letter" and top[0][0] == "А"


class Pair:
    def features(self, lm, w, h):
        return None

    def predict_raw(self, seq):
        return [("Ш/Щ", 0.93)]


def test_pair_specialist_merges_shch():
    kind, top = classify(seg(), "still", 960, 540,
                         Rec([0.5, 0.1]), Let([("Ш", 0.40), ("Щ", 0.35)]), ARGS, pair=Pair())
    assert kind == "letter" and top[0][0] == "Ш/Щ", (kind, top)


def test_moving_dynamic_letter_beats_weak_word():
    kind, top = classify(seg(moving=True), "pause", 960, 540,
                         Rec([0.50, 0.10]), Let([("Д", 0.80)]), ARGS)
    assert kind == "letter" and top[0][0] == "Д", (kind, top)


def test_moving_dynamic_letter_loses_to_confident_word():
    kind, top = classify(seg(moving=True), "pause", 960, 540,
                         Rec([0.95, 0.02]), Let([("Д", 0.80)]), ARGS)
    assert kind == "word" and top[0][0] == "слово", (kind, top)


def test_moving_static_letter_still_prefers_word():
    kind, top = classify(seg(moving=True), "pause", 960, 540,
                         Rec([0.50, 0.10]), Let([("А", 0.80)]), ARGS)
    assert kind == "word", (kind, top)


def test_dynamic_set_matches_dactyl():
    assert DYNAMIC_LETTERS == {"Д", "Ё", "З", "Й", "К", "Щ", "Ъ", "Ь"}


def test_all_dynamic_letters_pass_while_moving():
    for ch in sorted(DYNAMIC_LETTERS - {"З"}):  # З требует движения или режима дактиля
        kind, top = classify(seg(moving=True), "pause", 960, 540,
                             Rec([0.50, 0.10]), Let([(ch, 0.80)]), ARGS)
        assert kind == "letter" and top[0][0] == ch, (ch, kind, top)


def test_letter_priority_lets_z_beat_ty():
    kind, top = classify(seg(moving=True), "pause", 960, 540,
                         Rec([0.94, 0.02]), Let([("З", 0.88)]), ARGS,
                         letter_priority=True)
    assert kind == "letter" and top[0][0] == "З", (kind, top)


def test_without_priority_ty_stays_word():
    kind, top = classify(seg(moving=True), "pause", 960, 540,
                         Rec([0.94, 0.02]), Let([("З", 0.88)]), ARGS)
    assert kind == "word" and top[0][0] == "слово", (kind, top)


class RecTy(Rec):
    labels = ["ты", NULL]


def test_static_z_without_motion_keeps_ty_word():
    kind, top = classify(seg(), "still", 960, 540,
                         RecTy([0.58, 0.02]), Let([("З", 0.90)]), ARGS,
                         motion_models=[])
    assert kind == "word" and top[0][0] == "ты", (kind, top)
