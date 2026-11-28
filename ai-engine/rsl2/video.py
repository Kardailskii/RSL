"""Камера и текст без тяжёлых импортов (YOLO/MediaPipe не грузятся)."""

from __future__ import annotations

import os
import sys

import cv2
import numpy as np

FRAME_WIDTH = 960
FRAME_HEIGHT = 540

try:
    from PIL import Image, ImageDraw, ImageFont
    PIL_OK = True
except Exception:  # noqa: BLE001
    PIL_OK = False

FONT_PATHS = [
    os.environ.get("RSL_FONT", ""),
    os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "arialbd.ttf"),
    os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "arial.ttf"),
    os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "segoeuib.ttf"),
    os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "segoeui.ttf"),
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
]
_font_cache = {}
_text_cache = {}


def open_camera(source):
    """Открыть камеру (или видеофайл) и попросить нужный размер кадра."""
    source = str(source)
    if source.isdigit():
        backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else 0
        cap = cv2.VideoCapture(int(source), backend)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    else:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit("Не открылся источник кадров: " + source)
    return cap


def _font(size):
    if size in _font_cache:
        return _font_cache[size]
    font = None
    if PIL_OK:
        for path in FONT_PATHS:
            if path and os.path.exists(path):
                try:
                    font = ImageFont.truetype(path, size)
                    break
                except Exception:  # noqa: BLE001
                    pass
    _font_cache[size] = font
    return font


def render_text_rgba(text, size, color):
    key = (text, size, tuple(color))
    if key in _text_cache:
        return _text_cache[key]
    if not PIL_OK:
        return None
    font = _font(size)
    if font is None:
        return None
    dummy = Image.new("RGBA", (8, 8))
    bbox = ImageDraw.Draw(dummy).textbbox((0, 0), text, font=font)
    pad = 6
    w = max(2, bbox[2] - bbox[0] + 2 * pad)
    h = max(2, bbox[3] - bbox[1] + 2 * pad)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(img).text((pad - bbox[0], pad - bbox[1]), text, font=font,
                             fill=tuple(color) + (255,))
    arr = np.array(img)
    if len(_text_cache) > 96:
        _text_cache.clear()
    _text_cache[key] = arr
    return arr


def blit_text(frame, text, center=None, size=48, color=(255, 255, 255)):
    """Наложить текст на кадр (кириллица через PIL, fallback на cv2)."""
    if not text:
        return
    arr = render_text_rgba(text, size, color)
    h, w = frame.shape[:2]
    if center is None:
        center = (w // 2, h // 2)
    if arr is None:
        cv2.putText(frame, text, (max(2, int(center[0] - len(text) * size * 0.25)),
                                  int(center[1])),
                    cv2.FONT_HERSHEY_SIMPLEX, size / 34.0, color, 2, cv2.LINE_AA)
        return
    ah, aw = arr.shape[:2]
    x = int(center[0] - aw / 2)
    y = int(center[1] - ah / 2)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + aw), min(h, y + ah)
    if x1 <= x0 or y1 <= y0:
        return
    sub = arr[y0 - y:y1 - y, x0 - x:x1 - x]
    alpha = sub[..., 3:4].astype(np.float32) / 255.0
    roi = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = (roi * (1.0 - alpha)
                           + sub[..., :3].astype(np.float32) * alpha).astype(np.uint8)


HAND_CONN = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
             (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
             (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17))

BODY_CONN = ((5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12),
             (11, 12), (11, 13), (13, 15), (12, 14), (14, 16))


def draw_skeleton(frame, st, lm=None):
    """Отладка: бокс человека, тело, кисти capture2 (L/R) и полнокадровая рука (ff)."""
    h, w = frame.shape[:2]
    box = st.get("box")
    if box is not None:
        cv2.rectangle(frame, (int(box[0]), int(box[1])),
                      (int(box[2]), int(box[3])), (200, 200, 200), 1)

    body = st.get("body")
    if body is not None and st.get("body_present", 0.0) > 0.5:
        for i in range(min(17, len(body))):
            x, y = int(body[i][0]), int(body[i][1])
            if 0 <= x < w and 0 <= y < h:
                cv2.circle(frame, (x, y), 3, (210, 210, 210), -1)
        for a, b in BODY_CONN:
            if a < len(body) and b < len(body):
                cv2.line(frame, (int(body[a][0]), int(body[a][1])),
                         (int(body[b][0]), int(body[b][1])), (150, 150, 150), 1)

    hands = st.get("hands")
    present = st.get("present")
    if hands is not None and present is not None:
        for slot in range(min(2, len(hands))):
            if present[slot] <= 0.5:
                continue
            col = (255, 140, 0) if slot == 0 else (0, 200, 255)
            k = hands[slot]
            for a, b in HAND_CONN:
                cv2.line(frame, (int(k[a][0]), int(k[a][1])),
                         (int(k[b][0]), int(k[b][1])), col, 2)
            for i in range(len(k)):
                cv2.circle(frame, (int(k[i][0]), int(k[i][1])), 2, col, -1)
            cv2.putText(frame, "L" if slot == 0 else "R",
                        (int(k[0][0]) + 6, int(k[0][1]) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)

    if lm is not None:
        for a, b in HAND_CONN:
            cv2.line(frame, (int(lm[a][0]), int(lm[a][1])),
                     (int(lm[b][0]), int(lm[b][1])), (0, 255, 0), 1)
        for i in range(len(lm)):
            cv2.circle(frame, (int(lm[i][0]), int(lm[i][1])), 2, (0, 255, 0), -1)
        cv2.putText(frame, "ff", (int(lm[0][0]) + 6, int(lm[0][1]) + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
