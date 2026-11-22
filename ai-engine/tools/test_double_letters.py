# -*- coding: utf-8 -*-
"""Тест логики осознанного повтора буквы (АННА, АЛЛА).

Повтор разрешается после реального отпускания позы и короткой паузы.
Уверенность модели больше не требуется: важно, что рука ушла от засчитанной
позы и вернулась. Простое дрожание/удержание повтор не включает.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pose_hands as ph  # noqa: E402

checks = []

# нет текущей буквы — повтора нет
ready = ph.update_repeat_ready(None, 0.5, 10.0, 0.0)
checks.append(("без текущей буквы повтора нет", not ready))

# поза не отпущена — повтора нет
ready = ph.update_repeat_ready("Н", 0.05, 10.0, 9.0)
checks.append(("дрожание без отпускания не включает повтор", not ready))

# поза отпущена, но пауза слишком короткая — повтора нет
ready = ph.update_repeat_ready("Н", 0.2, 10.0, 9.9)
checks.append(("без короткой паузы повтора нет", not ready))

# поза отпущена и пауза прошла — повтор разрешён
ready = ph.update_repeat_ready("Н", 0.2, 10.0, 9.0)
checks.append(("отпускание и пауза включают повтор", ready))

# уверенность не важна: даже уверенная буква повторяется после отпускания
ready = ph.update_repeat_ready("Н", 0.25, 10.0, 8.0)
checks.append(("уверенность не мешает повтору", ready))

print(f"REPEAT_PAUSE_SEC={ph.REPEAT_PAUSE_SEC}, "
      f"REPEAT_RELEASE_TOL={ph.REPEAT_RELEASE_TOL}")
for name, ok in checks:
    print(("  OK  " if ok else "  FAIL") + f" {name}")
print("\nТЕСТ ПРОЙДЕН" if all(ok for _, ok in checks) else "\nТЕСТ НЕ ПРОЙДЕН")
sys.exit(0 if all(ok for _, ok in checks) else 1)
