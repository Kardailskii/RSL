"""Захват позы: обе руки + тело.

Тонкая обёртка над детекторами из pose_hands: YOLO-боксы кистей,
MediaPipe HandLandmarker, YOLO-поза. Руки раскладываются по слотам
LEFT / RIGHT, обе сохраняются всегда — второй рукой больше не жертвуем.
"""

from __future__ import annotations

import numpy as np

import pose_hands as ph

HAND_POINTS = 21
BODY_POINTS = 17
LEFT, RIGHT = 0, 1


def _empty():
    return {
        "xyz": np.zeros((2, HAND_POINTS, 3), np.float32),
        "present": np.zeros(2, np.float32),
        "score": np.zeros(2, np.float32),
        "label": ["", ""],
        "box": np.zeros((2, 4), np.float32),
    }


def _put(out, slot, hand, kpts):
    out["xyz"][slot] = kpts[:, :3]
    out["present"][slot] = 1.0
    out["score"][slot] = float(hand.get("score") or hand.get("conf") or 0.0)
    out["label"][slot] = (hand.get("label") or "").upper()
    box = hand.get("box")
    out["box"][slot] = np.asarray(box, np.float32).reshape(4) if box is not None else 0.0


def hands_to_slots(hands):
    """Разложить найденные кисти по слотам LEFT/RIGHT.

    Сначала используем подпись MediaPipe, затем свободные слоты по порядку.
    Слот — это не «лучшая рука», а фиксированная сторона: обе руки живут
    в своих каналах и обе попадают в признаки.
    """
    out = _empty()
    free = [LEFT, RIGHT]
    unknown = []
    for hand in hands:
        kpts = hand.get("kpts")
        if kpts is None:
            continue
        side = (hand.get("label") or "").upper()
        if side == "LEFT" and LEFT in free:
            _put(out, LEFT, hand, kpts)
            free.remove(LEFT)
        elif side == "RIGHT" and RIGHT in free:
            _put(out, RIGHT, hand, kpts)
            free.remove(RIGHT)
        else:
            unknown.append((hand, kpts))
    for hand, kpts in unknown:
        if not free:
            break
        _put(out, free.pop(0), hand, kpts)
    return out


def stack_frames(frames):
    """Список кадров capture.step -> массивы для npz."""
    return {
        "hands": np.stack([f["xyz"] for f in frames]).astype(np.float32),
        "hand_present": np.stack([f["present"] for f in frames]).astype(np.float32),
        "hand_score": np.stack([f["score"] for f in frames]).astype(np.float32),
        "body": np.stack([f["body"] for f in frames]).astype(np.float32),
        "body_present": np.stack([f["body_present"] for f in frames]).astype(np.float32),
    }


class PoseCapture:
    """Один кадр -> обе руки (2,21,3) + тело (17,3)."""

    def __init__(self, warm: bool = True):
        if warm:
            ph.warm_up()
        self.prev_hands = None

    def reset(self):
        self.prev_hands = None

    def step(self, frame, smooth: bool = True):
        boxes = ph.detect_hand_boxes(frame)
        mp_hands = ph.detect_mp_hands(frame)
        hands = ph.combine_hands(boxes, mp_hands, boxes_fresh=True)
        if smooth:
            hands = ph.smooth_hands(self.prev_hands, hands)
        self.prev_hands = hands
        body = ph.detect_body(frame)
        slots = hands_to_slots(hands)
        slots["body"] = (body[:, :3].astype(np.float32) if body is not None
                         else np.zeros((BODY_POINTS, 3), np.float32))
        slots["body_present"] = np.float32(body is not None)
        slots["size"] = (frame.shape[1], frame.shape[0])
        return slots
