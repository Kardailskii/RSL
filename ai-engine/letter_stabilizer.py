# -*- coding: utf-8 -*-
"""Стабилизация дактиля: рабочая рука + шлюз засчитывания букв.

Две независимые проблемы, из-за которых при дрожании засчитывалось несколько
разных букв:

1. `pick_letter_hand()` каждый кадр выбирал руку заново по confidence. Стоило
   второй руке чуть двинуться — поток признаков переключался на неё, и модель
   выдавала другую букву. `LetterHandTracker` запоминает руку и ищет её по
   боксу/запястью, а не по уверенности.

2. Буква засчитывалась после двух предсказаний (а очень уверенная — после
   одного). `LetterGate` требует, чтобы рука постояла, label был стабилен,
   top-1 заметно опережал top-2, а после засчитывания была пауза.

Модуль намеренно не зависит от OpenCV/MediaPipe/torch: его можно тестировать
без камеры и моделей.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass


# =-=-=-=-=-=-=-=-=-=-=-= ШЛЮЗ ЗАСЧИТЫВАНИЯ =-=-=-=-=-=-=-=-=-=-=--=
@dataclass
class GateConfig:
    """Пороги засчитывания. Все счётчики — в предсказаниях, не в секундах."""

    commit_conf: float = 0.60      # минимальная уверенность
    commit_n: int = 3              # подтверждений для новой буквы
    fast_conf: float = 0.85        # высокоуверенная буква вводится быстрее
    fast_margin: float = 0.20      # отрыв top-1/top-2 для быстрого пути
    fast_n: int = 2                # подтверждений на быстром пути
    fast_still_frames: int = 4     # неподвижных кадров на быстром пути
    fast_switch_n: int = 3         # смена буквы на быстром пути
    dynamic_conf: float = 0.60     # порог для динамических букв (Д/Ё/З/...)
    dynamic_n: int = 3             # подтверждений для динамической буквы
    switch_n: int = 4              # подтверждений для смены уже засчитанной
    reacquire_n: int = 5           # подтверждений, если буква была недавно
    cooldown_preds: int = 1        # пауза после любого засчитывания
    still_frames: int = 6          # сколько кадров рука должна постоять
    margin: float = 0.12           # минимальный отрыв top-1 от top-2
    hard_margin: float = 0.15      # отрыв для спорных пар
    switch_margin: float = 0.10    # преимущество над текущей буквой
    flip_preds: int = 12           # окно «недавно засчитанных» букв
    max_need: int = 6              # страховка от бесконечного ужесточения


class LetterGate:
    """Решает, когда кандидат становится засчитанной буквой.

    Состояние намеренно не хранит `cur_letter`: его ведёт основной цикл.
    `update()` вызывается на каждом предсказании (даже если label совпал с
    текущей буквой), чтобы корректно работали cooldown и счётчики.
    """

    def __init__(self, config: GateConfig | None = None):
        self.cfg = config or GateConfig()
        self.pred_i = 0
        self.pending_label = None
        self.pending_n = 0
        self.last_need = 0
        self.last_action = None
        self.last_commit_i = -10 ** 9
        self.recent = deque(maxlen=16)

    # --- состояние ---
    def reset_pending(self):
        self.pending_label = None
        self.pending_n = 0
        self.last_need = 0

    def reset_word(self):
        """Новое слово: забыть кандидатов и недавние буквы."""
        self.reset_pending()
        self.recent.clear()
        self.last_commit_i = -10 ** 9
        self.last_action = None

    def note_commit(self, label):
        """Зафиксировать фактическое засчитывание (включая повтор АННА)."""
        if label:
            self.last_commit_i = self.pred_i
            self.recent.append((label, self.pred_i))
        self.reset_pending()

    def _was_recent(self, label):
        return any(lab == label and (self.pred_i - i) <= self.cfg.flip_preds
                   for lab, i in self.recent)

    # --- решение ---
    def update(self, *, label, conf, margin, p_current, cur_letter,
               still_frames, hard_pair, blocked, dynamic=False):
        """Вернуть 'commit' или None. Вызывать на каждом предсказании.

        `dynamic=True` — буква с движением (Д/Ё/З/Й/Ц/Щ/Ъ/Ь). Для неё не
        требуем неподвижности: движение и есть часть буквы. Защита от
        «хвоста» динамической буквы (Д→Я на удержании) — в основном цикле
        через `dynamic_guard`.
        """
        self.pred_i += 1
        self.last_action = None

        if blocked or not label:
            self.reset_pending()
            return None
        if label == cur_letter:
            # повтор одинаковой буквы обрабатывается отдельно (update_repeat_ready)
            self.reset_pending()
            return None
        fast = False
        if dynamic:
            if conf < self.cfg.dynamic_conf:
                self.reset_pending()
                return None
        else:
            if conf < self.cfg.commit_conf:
                self.reset_pending()
                return None
            fast = (conf >= self.cfg.fast_conf
                    and margin >= self.cfg.fast_margin
                    and not hard_pair)
            min_still = (self.cfg.fast_still_frames if fast
                         else self.cfg.still_frames)
            if still_frames < min_still:
                self.reset_pending()
                return None
        if (self.pred_i - self.last_commit_i) <= self.cfg.cooldown_preds:
            self.reset_pending()
            return None

        if dynamic:
            need = self.cfg.dynamic_n
        else:
            need = self.cfg.fast_n if fast else self.cfg.commit_n
        if margin < self.cfg.margin:
            need += 1
        if hard_pair and margin < self.cfg.hard_margin:
            need += 1
        if cur_letter is not None:
            if dynamic:
                switch_need = self.cfg.dynamic_n
            else:
                switch_need = (self.cfg.fast_switch_n if fast
                               else self.cfg.switch_n)
            need = max(need, switch_need)
            if p_current is not None and (conf - p_current) < self.cfg.switch_margin:
                need += 1
        if self._was_recent(label):
            need = max(need, self.cfg.reacquire_n)
        need = min(need, self.cfg.max_need)
        self.last_need = need

        if label == self.pending_label:
            self.pending_n += 1
        else:
            self.pending_label = label
            self.pending_n = 1

        if self.pending_n < need:
            return None

        self.note_commit(label)
        self.last_action = "commit"
        return "commit"

    def boundary_commit(self, *, cur_letter, label, conf, still_frames,
                        hand_gone=False):
        """Последний шанс на паузе: засчитать уже накопленный кандидат.

        На паузе рука заведомо постояла, поэтому достаточно 2 предсказаний.
        При пропаже руки кандидат не засчитываем: буква могла быть недоделана.
        """
        if hand_gone or not label or label == cur_letter:
            return None
        if conf < self.cfg.commit_conf:
            return None
        if self.pending_label != label or self.pending_n < 2:
            return None
        if still_frames < self.cfg.still_frames:
            return None
        self.note_commit(label)
        return "commit"


# =-=-=-=-=-=-=-=-=-=-=-= РАБОЧАЯ РУКА =-=-=-=-=-=-=-=-=-=-=--=
class LetterHandTracker:
    """Держит одну «рабочую» руку, не переключаясь на вторую от движения.

    Матчинг: сначала IoU бокса, затем расстояние запястья. Если рука пропала,
    ждём `lost_frames` кадров и только потом разрешаем переключение.
    """

    PRIORITY = {"YOLO+MP": 3, "MP": 2, "YOLO": 1, "-": 0}
    KNOWN_LABELS = ("LEFT", "RIGHT")

    def __init__(self, preferred="auto", lost_frames=4,
                 iou_min=0.05, jump_frac=0.25, dominant="right"):
        self.preferred = preferred if preferred in ("auto", "left", "right") else "auto"
        self.dominant = dominant if dominant in ("left", "right") else "right"
        self.lost_frames = max(1, int(lost_frames))
        self.iou_min = float(iou_min)
        self.jump_frac = float(jump_frac)
        self.locked_box = None
        self.locked_label = None
        self.locked_wrist = None
        self.lost = 0
        self.generation = 0

    def reset(self):
        self.locked_box = None
        self.locked_label = None
        self.locked_wrist = None
        self.lost = 0
        self.generation += 1

    @staticmethod
    def _iou(a, b):
        if a is None or b is None:
            return 0.0
        x1, y1 = max(a[0], b[0]), max(a[1], b[1])
        x2, y2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area = ((a[2] - a[0]) * (a[3] - a[1])
                + (b[2] - b[0]) * (b[3] - b[1]) - inter)
        return inter / area if area > 0 else 0.0

    @staticmethod
    def _wrist(hand):
        kpts = hand.get("kpts")
        if kpts is None:
            return None
        try:
            return (float(kpts[0][0]), float(kpts[0][1]))
        except (IndexError, TypeError, ValueError):
            return None

    def _score(self, hand):
        src = str(hand.get("src", "-"))
        conf = hand.get("score", hand.get("conf", 0.0)) or 0.0
        label = str(hand.get("label", "")).lower()
        # в режиме auto при двух руках предпочитаем доминирующую
        dom = 1 if (self.preferred == "auto" and label == self.dominant) else 0
        return (dom, LetterHandTracker.PRIORITY.get(src, 0), float(conf))

    def _lock(self, hand):
        self.locked_box = hand.get("box")
        self.locked_label = hand.get("label")
        self.locked_wrist = self._wrist(hand)
        self.lost = 0

    def _clear_lock(self):
        self.locked_box = None
        self.locked_label = None
        self.locked_wrist = None
        self.lost = 0

    def _preferred_ok(self, hand):
        if self.preferred == "auto":
            return True
        return str(hand.get("label", "")).lower() == self.preferred

    def update(self, candidates, frame_shape):
        """Вернуть (hand | None, switched). switched=True — поток руки сменился."""
        candidates = [h for h in candidates if h.get("kpts") is not None]
        if not candidates:
            self.lost += 1
            if self.lost >= self.lost_frames:
                self._clear_lock()
            return None, False

        h, w = frame_shape[:2]
        jump = max(1.0, self.jump_frac * max(h, w))

        if self.locked_box is not None:
            best = None
            best_key = None
            for hand in candidates:
                iou = self._iou(hand.get("box"), self.locked_box)
                wrist = self._wrist(hand)
                if wrist is not None and self.locked_wrist is not None:
                    dist = ((wrist[0] - self.locked_wrist[0]) ** 2
                            + (wrist[1] - self.locked_wrist[1]) ** 2) ** 0.5
                else:
                    dist = jump * 10.0
                label_ok = (self.locked_label in self.KNOWN_LABELS
                            and hand.get("label") == self.locked_label)
                key = (1 if label_ok else 0,
                       1 if iou >= self.iou_min else 0,
                       1 if dist <= jump else 0,
                       iou, -dist)
                if best_key is None or key > best_key:
                    best, best_key = hand, key
            # принимаем только правдоподобное совпадение
            if best is not None and (best_key[1] or best_key[2] or best_key[0]):
                self._lock(best)
                return best, False

            self.lost += 1
            if self.lost < self.lost_frames:
                # не переключаемся на вторую руку из-за одного промаха
                return None, False
            self._clear_lock()

        pool = [hand for hand in candidates if self._preferred_ok(hand)]
        if not pool:
            return None, False
        hand = max(pool, key=self._score)
        self._lock(hand)
        self.generation += 1
        return hand, True
