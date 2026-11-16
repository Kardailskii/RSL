# -*- coding: utf-8 -*-
"""Тест этапа 1: сборка слов из непрерывного потока + HUD.

Проверяем:
  1. буквы засчитываются в слово (assembling растёт серым);
  2. пауза завершает слово (final) и добавляет его в список токенов;
  3. два слова подряд дают два токена;
  4. центральный HUD рисует кириллицу (PIL) — готовое слово зелёным.

Запуск: python tools/test_word_assembly.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2  # noqa: E402
import pose_hands as ph  # noqa: E402
import train as tr  # noqa: E402

rows, _ = tr.load_datasets([tr.DATA_DIR])
TEST_ROWS = [r for r in rows if r["split"] == "test"]
state = {"frames": [], "i": 0}


def clip_frames(label, hold=0, trim=6):
    """Кадры жеста (без статичных начала/конца), при желании + удержание позы."""
    row = next(r for r in TEST_ROWS if r["label"] == label)
    z = np.load(row["path"])
    hands, mask = z["hands"], z["mask"]
    slot = 0 if (mask[:, 0] > 0.5).sum() >= (mask[:, 1] > 0.5).sum() else 1
    out = []
    for t in range(hands.shape[0]):
        if mask[t, slot] < 0.5:
            continue
        k = hands[t, slot, :, :2] * np.array([row["width"], row["height"]], np.float32)
        out.append(np.concatenate([k, np.ones((21, 1), np.float32)], axis=1))
    if trim and len(out) > 2 * trim:
        out = out[trim:-trim]
    if hold:
        out += [out[-1]] * hold
    return out


def feed(frames):
    """Прокрутить последовательность через приложение и вернуть состояние сборщика."""
    state.update(frames=frames, i=0)
    ph.WORD_ASSEMBLER.update({"tokens": [], "assembling": "", "final": ""})
    ph.main(["--no-coords"])
    return dict(ph.WORD_ASSEMBLER)


def fake_mp(frame):
    i = state["i"]
    state["i"] = i + 1
    if i >= len(state["frames"]):
        return []
    kpts = state["frames"][i]
    if kpts is None:
        return []
    return [{"kpts": kpts, "label": "RIGHT", "score": 1.0,
             "box": ph.points_box(kpts)}]


ph.detect_mp_hands = fake_mp
ph.detect_hand_boxes = lambda frame: []


class FakeCap:
    def isOpened(self):
        return True

    def set(self, *a):
        pass

    def get(self, *a):
        return 30.0

    def read(self):
        if state["i"] >= len(state["frames"]) + 2:
            return False, None
        return True, np.zeros((ph.FRAME_HEIGHT, ph.FRAME_WIDTH, 3), np.uint8)

    def release(self):
        pass


cv2.VideoCapture = lambda *a, **k: FakeCap()
for _n in ("namedWindow", "resizeWindow", "setWindowProperty", "destroyAllWindows"):
    setattr(cv2, _n, lambda *a, **k: None)
cv2.imshow = lambda *a, **k: None
cv2.waitKey = lambda *a, **k: -1

checks = []

# --- 1. одно слово: две буквы подряд без паузы + пауза в конце ---
frames = clip_frames("О", trim=12) + clip_frames("Н", trim=12)
frames += [frames[-1]] * 220         # пауза (рука стоит) -> слово готово
res = feed(frames)
print("1) непрерывное слово:", res)
checks.append(("слово собрано (>=2 букв)", res["tokens"] and len(res["tokens"][0]) >= 2))
checks.append(("буквы не дублируются", len(res["tokens"]) == 1))
checks.append(("готовое слово показано", res["final"] == (res["tokens"][0] if res["tokens"] else "")))

# --- 2. два слова подряд: пауза разделяет (буква, пауза, буква, пауза) ---
frames = clip_frames("О", hold=220) + clip_frames("Н", hold=220)
res = feed(frames)
print("2) два слова:", res)
checks.append(("два токена", len(res["tokens"]) == 2))
checks.append(("первое слово О", res["tokens"][0] == "О"))
checks.append(("второе слово Н", res["tokens"][1] == "Н"))
checks.append(("нет повторов при удержании", len(res["tokens"]) == 2))

# --- 3. HUD: кириллица рисуется (PIL), серый/зелёный ---
frame = np.zeros((540, 960, 3), np.uint8)
ph.draw_word_hud(frame, "ИВАН ТЕСТ", "ИВА", "ИВАН", 0.5)
green = int(((frame[..., 1] > 120) & (frame[..., 0] < 120)).sum())
gray = int(((frame[..., 0] > 100) & (abs(frame[..., 0].astype(int) - frame[..., 1]) < 20)).sum())
print(f"3) HUD: зелёных пикселей {green}, серых {gray}")
checks.append(("зелёное слово нарисовано", green > 300))
frame2 = np.zeros((540, 960, 3), np.uint8)
ph.draw_word_hud(frame2, "", "ИВА", "", 99.0)
gray2 = int(((frame2[..., 0] > 100) & (abs(frame2[..., 0].astype(int) - frame2[..., 1]) < 20)).sum())
checks.append(("серое слово нарисовано", gray2 > 300))

print()
for name, ok in checks:
    print(("  OK  " if ok else "  FAIL") + f" {name}")
print("\nТЕСТ ПРОЙДЕН" if all(ok for _, ok in checks) else "\nТЕСТ НЕ ПРОЙДЕН")
