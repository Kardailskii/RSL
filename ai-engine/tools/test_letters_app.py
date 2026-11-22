# -*- coding: utf-8 -*-
"""Автотест распознавания букв ВНУТРИ pose_hands.py (без камеры).

Берём реальный клип Slovo, подменяем камеру и детекторы (detect_mp_hands /
detect_hand_boxes) его кадрами и проверяем, что встроенный HUD распознаёт букву.

Запуск: python tools/test_letters_app.py
"""
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2  # noqa: E402
import pose_hands as ph  # noqa: E402
import train as tr  # noqa: E402
import letter_features as lf  # noqa: E402
import letter_model as lm  # noqa: E402


# ---------- 1) выбираем тестовый клип, который модель уверенно знает ----------
rows, labels_all = tr.load_datasets([tr.DATA_DIR])
test_rows = [r for r in rows if r["split"] == "test"]
test_samples, _ = tr.build_samples(test_rows)
m_hand, labels, cfg = lm.load_letter_model(
    os.path.join(ROOT, "models", "letter_classifier_hand.pt"), "cpu")
m_body, _, cfg_body = lm.load_letter_model(
    os.path.join(ROOT, "models", "letter_classifier_body.pt"), "cpu")
m_body_hard, _, cfg_hard = lm.load_letter_model(
    os.path.join(ROOT, "models", "letter_classifier_body_hard.pt"), "cpu")
m_trf, _, cfg_trf = lm.load_letter_model(
    os.path.join(ROOT, "models", "letter_classifier_transformer.pt"), "cpu")
m_trf2, _, cfg_trf2 = lm.load_letter_model(
    os.path.join(ROOT, "models", "letter_classifier_transformer_patch2.pt"), "cpu")
cfg = cfg_trf2 or cfg_trf or cfg_hard or cfg_body or cfg


def ens_probs(window):
    """То же, что делает приложение: 1+2+2+3+3 сетей и веса из pose_hands."""
    return (ph.LETTER_WEIGHT_HAND * lm.predict_proba(
                m_hand[:ph.LETTER_NETS_HAND], lf.to_hand_window(window), "cpu")
            + ph.LETTER_WEIGHT_BODY * lm.predict_proba(
                m_body[:ph.LETTER_NETS_BODY], window, "cpu")
            + ph.LETTER_WEIGHT_BODY_HARD * lm.predict_proba(
                m_body_hard[:ph.LETTER_NETS_BODY_HARD], window, "cpu")
            + ph.LETTER_WEIGHT_TRANSFORMER * lm.predict_proba(
                m_trf[:ph.LETTER_NETS_TRANSFORMER], window, "cpu")
            + ph.LETTER_WEIGHT_TRANSFORMER2 * lm.predict_proba(
                m_trf2[:ph.LETTER_NETS_TRANSFORMER2], window, "cpu"))

DYNAMIC = set("ДЁЗЙЦЩЪЬ")   # у динамических букв поза удержания похожа на другую букву
pick = None
for raw, label, user, vid, _ds in test_samples:
    if labels[label] in DYNAMIC:
        continue
    if raw.shape[0] < cfg["frames"]:
        continue
    full = ens_probs(lf.with_velocity(lf.resample(raw, cfg["frames"])))
    last = ens_probs(lf.with_velocity(raw[-cfg["frames"]:]))
    # клип должен быть уверенно и одинаково распознан и на полном окне, и на последнем
    if (int(full.argmax()) == label and full.max() > 0.45
            and int(last.argmax()) == label and last.max() > 0.40):
        row = next(r for r in test_rows if r["id"] == vid)
        pick = (row, labels[label], float(min(full.max(), last.max())))
        break
if pick is None:
    raise SystemExit("не нашли уверенно распознаваемый тестовый клип")

row, expect, conf = pick
print(f"тестовый клип: {row['id'][:8]} | буква: {expect} | conf {conf:.2f}")

z = np.load(row["path"])
hands, mask = z["hands"], z["mask"]
w, h = int(row["width"]), int(row["height"])
slot = 0 if (mask[:, 0] > 0.5).sum() >= (mask[:, 1] > 0.5).sum() else 1
T = hands.shape[0]
state = {"i": 0, "kpts": None}


def fake_detect_mp_hands(frame):
    t = min(state["i"], T - 1)      # после клипа удерживаем последнюю позу
    state["i"] += 1
    if mask[t, slot] < 0.5:
        return []
    k = hands[t, slot, :, :2] * np.array([w, h], np.float32)
    kpts = np.concatenate([k, np.ones((21, 1), np.float32)], axis=1)
    state["kpts"] = kpts
    return [{"kpts": kpts, "label": "RIGHT", "score": 1.0, "box": ph.points_box(kpts)}]


def fake_detect_hand_boxes(frame):
    if state["kpts"] is None:
        return []
    return [{"box": ph.points_box(state["kpts"]), "conf": 1.0, "kpts": None}]


ph.detect_mp_hands = fake_detect_mp_hands
ph.detect_hand_boxes = fake_detect_hand_boxes


# ---------- 2) фейковая камера + UI ----------
class FakeCap:
    def __init__(self, *a, **k):
        self.n = 0

    def isOpened(self):
        return True

    def set(self, *a):
        pass

    def get(self, *a):
        return 30.0

    def read(self):
        self.n += 1
        if self.n > T + 70:
            return False, None
        return True, np.zeros((ph.FRAME_HEIGHT, ph.FRAME_WIDTH, 3), np.uint8)

    def release(self):
        pass


cv2.VideoCapture = lambda *a, **k: FakeCap()
for _n in ("namedWindow", "resizeWindow", "setWindowProperty", "destroyAllWindows"):
    setattr(cv2, _n, lambda *a, **k: None)
cv2.imshow = lambda *a, **k: None
cv2.waitKey = lambda *a, **k: -1

print("\n=== ТЕСТ 1: встроенное распознавание включено (--letters) ===")
state["i"] = 0
t0 = time.perf_counter()
ph.main(["--no-coords"])
t_on = time.perf_counter() - t0
pred_on = ph.LETTER_LAST[0]
print(f"-> LETTER_LAST = {ph.LETTER_LAST} | время {t_on:.1f} с")

print("\n=== ТЕСТ 2: распознавание выключено (--no-letters) ===")
state["i"] = 0
ph.main(["--no-coords", "--no-letters"])
pred_off = ph.LETTER_LAST[0]
print(f"-> LETTER_LAST = {ph.LETTER_LAST}")

top3 = [lab for lab, _ in ph.LETTER_TOP3]
checks = [
    # буквы путаются (например Ё/Ж) — проверяем, что верная есть в топ-3
    ("включено: буква распознана", pred_on == expect or expect in top3),
    ("выключено: буквы нет", pred_off == "—"),
]
print("\n=== ИТОГ ===")
for name, ok in checks:
    print(("  OK  " if ok else "  FAIL") + f" {name}")
print("\nТЕСТ ПРОЙДЕН" if all(ok for _, ok in checks) else "\nТЕСТ НЕ ПРОЙДЕН")
