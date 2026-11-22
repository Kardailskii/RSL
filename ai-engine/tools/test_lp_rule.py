# -*- coding: utf-8 -*-
"""Тест геометрического правила Л/П.

П — пальцы сомкнуты (малое расстояние между кончиками указательного и среднего),
Л — разведены. Правило должно переключать Л->П и П->Л только при явной геометрии.

Запуск: python tools/test_lp_rule.py
"""
import os
import sys
from collections import deque

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import letter_features as lf  # noqa: E402
import pose_hands as ph  # noqa: E402

labels = ph.letter_labels
assert labels, "модели букв не загрузились"
li, pi = labels.index("Л"), labels.index("П")


def frame_with_tips(tips):
    """Кадровый вектор 56: канонические x,y так, чтобы расстояние 8-12 = tips."""
    f = np.zeros(lf.FRAME_DIM, np.float32)
    # p8 = (0,0), p12 = (tips,0)
    f[8] = 0.0; f[21 + 8] = 0.0
    f[12] = tips; f[21 + 12] = 0.0
    f[lf.BASE_DIM] = 1.0     # presence
    return f


def make_buf(tips):
    return deque([frame_with_tips(tips) for _ in range(10)], maxlen=64)


def probs_for(top, first=0.8, second=0.2):
    p = np.zeros(len(labels), np.float32)
    other = pi if top == li else li
    p[top] = first
    p[other] = second
    return p


checks = []

# П: пальцы сомкнуты, модель говорит Л -> должно стать П
buf = make_buf(0.30)
p = probs_for(li)
out = ph.lp_geometric_override(buf, labels, p)
checks.append(("сомкнуты: Л -> П", int(np.argmax(out)) == pi))

# Л: пальцы разведены, модель говорит П -> должно стать Л
buf = make_buf(0.95)
p = probs_for(pi)
out = ph.lp_geometric_override(buf, labels, p)
checks.append(("разведены: П -> Л", int(np.argmax(out)) == li))

# Неоднозначно (0.6) — не меняем
buf = make_buf(0.60)
p = probs_for(li)
out = ph.lp_geometric_override(buf, labels, p)
checks.append(("неоднозначно: без изменений", int(np.argmax(out)) == li))

# Не Л/П — правило не влияет
buf = make_buf(0.30)
p = np.zeros(len(labels), np.float32)
ai = labels.index("А")
p[ai] = 0.9
out = ph.lp_geometric_override(buf, labels, p)
checks.append(("другая буква не меняется", int(np.argmax(out)) == ai))

# Если модель уверена в П, а пальцы сомкнуты — остаётся П
buf = make_buf(0.30)
p = probs_for(pi)
out = ph.lp_geometric_override(buf, labels, p)
checks.append(("уверенная П остаётся П", int(np.argmax(out)) == pi))

print(f"Л={li} П={pi}, пороги: сомкнуты <{ph.LP_CLOSED_TIPS}, разведены >{ph.LP_SPREAD_TIPS}\n")
for name, ok in checks:
    print(("  OK  " if ok else "  FAIL") + f" {name}")
print("\nТЕСТ ПРОЙДЕН" if all(ok for _, ok in checks) else "\nТЕСТ НЕ ПРОЙДЕН")
