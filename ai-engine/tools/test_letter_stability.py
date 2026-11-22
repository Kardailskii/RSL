# -*- coding: utf-8 -*-
"""Быстрые тесты шлюза букв и фиксации рабочей руки (без камеры и моделей).

Запуск: python tools/test_letter_stability.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from letter_stabilizer import GateConfig, LetterGate, LetterHandTracker  # noqa: E402


def feed(gate, labels, *, still=10, conf=0.70, margin=0.5, p_current=None,
         cur_letter=None, hard=False, blocked=False):
    out = []
    for lab in labels:
        out.append(gate.update(
            label=lab, conf=conf, margin=margin, p_current=p_current,
            cur_letter=cur_letter, still_frames=still,
            hard_pair=hard, blocked=blocked))
    return out


def hand(x, label, conf=0.9, src="MP"):
    kpts = np.zeros((21, 3), np.float32)
    kpts[:, 0] = x + 50
    kpts[:, 1] = 150
    kpts[0, :2] = (x + 50, 150)
    return {"box": np.array([x, 100, x + 100, 200], np.float32),
            "kpts": kpts, "label": label, "src": src, "score": conf,
            "conf": conf}


checks = []


def check(name, ok):
    checks.append((name, bool(ok)))


# --- 1. Один уверенный выброс не засчитывается ---
g = LetterGate(GateConfig())
r = feed(g, ["А"], still=10)
check("одиночный выброс в покое не засчитан", r == [None])

g = LetterGate(GateConfig())
r = feed(g, ["А"], still=0)
check("одиночный выброс в движении не засчитан", r == [None])

# --- 2. Три подтверждения в покое ---
g = LetterGate(GateConfig())
r = feed(g, ["А", "А", "А"], still=10)
check("три подтверждения засчитывают букву", r == [None, None, "commit"])

# --- 2b. Высокая уверенность — быстрый путь ---
g = LetterGate(GateConfig())
r = feed(g, ["А", "А"], still=10, conf=0.9, margin=0.5)
check("высокая уверенность: 2 подтверждения", r == [None, "commit"])

g = LetterGate(GateConfig())
r = feed(g, ["А", "А"], still=3, conf=0.9, margin=0.5)
check("высокая уверенность: мало неподвижных кадров — ждём", "commit" not in r)

# --- 3. Движение блокирует даже длинную серию ---
g = LetterGate(GateConfig())
r = feed(g, ["А"] * 5, still=0)
check("движение блокирует засчитывание", r == [None] * 5)

# --- 4. Смена буквы требует больше подтверждений ---
g = LetterGate(GateConfig())
feed(g, ["А", "А", "А"], still=10)
r = feed(g, ["Б"] * 7, still=10, cur_letter="А", p_current=0.2)
check("смена буквы: первый — cooldown", r[0] is None)
check("смена буквы: не раньше 4 подтверждений", "commit" not in r[:4])
check("смена буквы засчитывается после подтверждений", r[4] == "commit")

# --- 5. A -> B -> A: возврат A требует reacquire ---
g = LetterGate(GateConfig())
feed(g, ["А", "А", "А"], still=10)          # pred 1-3, A commit
feed(g, ["Б"] * 6, still=10, cur_letter="А", p_current=0.2)  # pred 4-9
r = feed(g, ["А"] * 7, still=10, cur_letter="Б", p_current=0.2)
check("A->B->A: A не засчитывается сразу", "commit" not in r[:4])
check("A->B->A: A засчитывается после reacquire", r[4] == "commit")

# --- 5b. Короткий «выброс» другой буквы при удержании не засчитывается ---
g = LetterGate(GateConfig())
feed(g, ["А", "А", "А"], still=10)          # A commit
r = feed(g, ["Б", "Б", "Б"], still=10, cur_letter="А", p_current=0.2)
check("короткий выброс Б при удержании А не засчитан", "commit" not in r)

# --- 6. Cooldown после засчитывания ---
cfg = GateConfig(commit_n=1, switch_n=1, reacquire_n=1,
                 cooldown_preds=1, still_frames=0, margin=0.0,
                 hard_margin=0.0, switch_margin=-1.0, flip_preds=0,
                 fast_conf=1.1, fast_margin=1.1)
g = LetterGate(cfg)
r = feed(g, ["А"], still=10)
check("cooldown: первая буква засчитана", r == ["commit"])
r = feed(g, ["Б", "Б", "Б"], still=10, cur_letter="А", p_current=0.1)
check("cooldown: первое предсказание пропускается", r[0] is None)
check("cooldown: затем смена разрешена", r[1] == "commit")

# --- 7. Спорная пара / низкий margin требуют больше ---
g = LetterGate(GateConfig())
r = feed(g, ["Д"] * 5, still=10, margin=0.05, hard=True)
check("hard pair + низкий margin: не раньше 5", "commit" not in r[:4])
check("hard pair + низкий margin: засчитано на 5-м", r[4] == "commit")

# --- 8. Блокировка ---
g = LetterGate(GateConfig())
r = feed(g, ["А"] * 6, still=10, blocked=True)
check("blocked не засчитывает", r == [None] * 6)

# --- 9. Смена кандидата сбрасывает счётчик ---
g = LetterGate(GateConfig())
r = feed(g, ["А", "А", "Б", "Б", "Б"], still=10)
check("смена кандидата сбрасывает счётчик", r[-1] == "commit" and r[2] is None)

# --- 10. Последний шанс на паузе ---
g = LetterGate(GateConfig(commit_n=5))
feed(g, ["А", "А"], still=10)
forced = g.boundary_commit(cur_letter=None, label="А", conf=0.9,
                           still_frames=10, hand_gone=False)
check("пауза засчитывает накопленный кандидат", forced == "commit")
check("при пропаже руки кандидат не засчитывается",
      g.boundary_commit(cur_letter=None, label="А", conf=0.9,
                        still_frames=10, hand_gone=True) is None)

# --- 11. Динамические буквы: движение — часть буквы, неподвижность не нужна ---
g = LetterGate(GateConfig())
r = []
for _ in range(3):
    r.append(g.update(label="Д", conf=0.9, margin=0.5, p_current=None,
                      cur_letter=None, still_frames=0, hard_pair=False,
                      blocked=False, dynamic=True))
check("динамическая Д засчитывается во время движения", r[-1] == "commit")

g = LetterGate(GateConfig())
r = []
for _ in range(4):
    r.append(g.update(label="Д", conf=0.5, margin=0.5, p_current=None,
                      cur_letter=None, still_frames=0, hard_pair=False,
                      blocked=False, dynamic=True))
check("динамическая Д с низкой уверенностью не засчитывается", "commit" not in r)

# --- 12. Фиксация рабочей руки ---
tracker = LetterHandTracker(preferred="auto", lost_frames=4)
right = hand(100, "RIGHT", 0.9)
left = hand(600, "LEFT", 0.8)
picked, switched = tracker.update([right, left], (540, 960, 3))
check("первая рука зафиксирована", picked is right and switched)
# вторая рука дёрнулась и стала увереннее — lock не меняется
right2 = hand(105, "RIGHT", 0.7)
left2 = hand(110, "LEFT", 0.99)   # боксы перекрываются, но label другой
picked, switched = tracker.update([right2, left2], (540, 960, 3))
check("движение второй руки не перехватывает lock", picked is right2 and not switched)
# рабочая рука пропала: 3 кадра держим, на 4-м разрешаем переключение
for i in range(3):
    picked, switched = tracker.update([left], (540, 960, 3))
    check(f"пропажа {i + 1}: без переключения", picked is None and not switched)
picked, switched = tracker.update([left], (540, 960, 3))
check("после 4 кадров рука переключается", picked is left and switched)

tracker = LetterHandTracker(preferred="left")
picked, _ = tracker.update([hand(100, "RIGHT", 0.99),
                            hand(600, "LEFT", 0.5)], (540, 960, 3))
check("preferred=left выбирает левую", picked.get("label") == "LEFT")

tracker = LetterHandTracker(preferred="auto", dominant="right")
picked, _ = tracker.update([hand(100, "LEFT", 0.99),
                            hand(600, "RIGHT", 0.5)], (540, 960, 3))
check("auto предпочитает доминирующую руку", picked.get("label") == "RIGHT")

tracker = LetterHandTracker(preferred="auto")
picked, switched = tracker.update([], (540, 960, 3))
check("нет рук — нет выбора", picked is None and not switched)

print()
for name, ok in checks:
    print(("  OK  " if ok else "  FAIL") + f" {name}")
print("\nТЕСТ ПРОЙДЕН" if all(ok for _, ok in checks) else "\nТЕСТ НЕ ПРОЙДЕН")
sys.exit(0 if all(ok for _, ok in checks) else 1)
