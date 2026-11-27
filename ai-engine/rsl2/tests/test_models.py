import os

import numpy as np
import torch

import pose_tokens as pt
from rsl2.letter_live import LetterLive
from rsl2.word_live import WordLive

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS = os.path.join(ROOT, "models")


def hand(x=300.0):
    k = np.zeros((21, 3), np.float32)
    k[:, 0] = x + np.linspace(-20, 20, 21)
    k[:, 1] = 300.0 - np.linspace(0, 80, 21)
    k[:, 2] = np.linspace(-0.1, 0.1, 21)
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


def ckpt(name):
    return torch.load(os.path.join(MODELS, name), map_location="cpu", weights_only=False)


def test_word_checkpoints_meta():
    for name, n in (("rsl2_words_a44s.pt", 44), ("rsl2_words_a45.pt", 45)):
        ck = ckpt(name)
        assert len(ck["labels"]) == n, (name, len(ck["labels"]))
        assert ck["state_dict"]["word_head.3.weight"].shape[0] == n
        assert ck["config"]["frames"] in (32, 48, 128)


def test_letter_checkpoints_meta():
    ck3 = ckpt("rsl2_letters3.pt")
    assert len(ck3["labels"]) == 34
    assert "Ш" in ck3["labels"] and "Щ" in ck3["labels"]
    assert "нет буквы" in ck3["labels"]
    assert ck3["state_dict"]["letter_head.3.weight"].shape[0] == 34

    ck4 = ckpt("rsl2_letters4.pt")
    assert len(ck4["labels"]) == 33
    assert "Ш/Щ" in ck4["labels"]
    assert "Ш" not in ck4["labels"] and "Щ" not in ck4["labels"]
    assert ck4["state_dict"]["letter_head.3.weight"].shape[0] == 33


def test_word_forward():
    w = WordLive(os.path.join(MODELS, "rsl2_words_a44s.pt"), window=0, device="cpu")
    w.buf = [w._features(st(), 960, 540) for _ in range(w.frames)]
    probs = w._infer()
    assert probs.shape == (44,)
    assert abs(float(probs.sum()) - 1.0) < 1e-4


def test_letters_forward():
    let = LetterLive(os.path.join(MODELS, "rsl2_letters4.pt"), device="cpu")
    seq = [let.features(hand(), 960, 540) for _ in range(let.frames)]
    top = let.predict_raw(seq)
    assert top and len(top) == 5
    assert 0.0 <= top[0][1] <= 1.0
    assert top[0][0] in let.labels
