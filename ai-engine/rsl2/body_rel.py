"""Признаки положения рук относительно тела.

Задача: отличить жест «у рта» (говорить, пить, слышать) от жеста «на груди»
(я, спасибо, извините) не по абсолютным координатам, а по зонам тела.

Для каждой руки считается 12 чисел (все расстояния — в единицах ширины плеч):

  wrist_dx, wrist_dy            запястье относительно носа
  index_dx, index_dy            кончик указательного относительно носа
  middle_dx, middle_dy          кончик среднего относительно носа
  wrist_below_shoulders         насколько запястье ниже линии плеч
  min_tip_to_nose               минимальное расстояние кончика до носа
  at_mouth                      флаг: кончик в зоне рта
  at_chest                      флаг: запястье на груди
  at_ear                        флаг: запястье у уха
  present                       рука есть

Порядок точек COCO-17: 0 нос, 3/4 уши, 5/6 плечи.
"""

import numpy as np

NOSE = 0
L_EAR = 3
R_EAR = 4
L_SHOULDER = 5
R_SHOULDER = 6

TIPS = (8, 12)  # указательный и средний
FEAT_PER_HAND = 12
FEAT_DIM = 2 * FEAT_PER_HAND

# Пороги зон в единицах ширины плеч.
MOUTH_R = 0.55
EAR_R = 0.55
CHEST_DY = (0.25, 1.70)
CHEST_DX = 0.45


def _span(body):
    if body is None:
        return 0.0
    sho = body[[L_SHOULDER, R_SHOULDER], :2]
    if not np.isfinite(sho).all():
        return 0.0
    d = float(np.linalg.norm(sho[0] - sho[1]))
    return d if d > 1.0 else 0.0


def set_version(name="v1"):
    """Заглушка на будущее: набор признаков пока один."""
    if name != "v1":
        raise ValueError(f"unknown body_rel version: {name}")
    return name


def zone_features(hands, present, body, body_present, width, height):
    """(2, 12) — зоны рук относительно тела.

    hands: (2, 21, 3) в пикселях кадра
    present: (2,) — рука найдена
    body: (17, 3) COCO-17 в пикселях
    body_present: скаляр или (17,) — валидность тела
    width/height: размер кадра (для fallback-масштаба)
    """
    out = np.zeros((2, FEAT_PER_HAND), np.float32)
    if body is None:
        return out
    bp = float(np.max(np.asarray(body_present, np.float32))) if body_present is not None else 0.0
    if bp < 0.5 or not np.isfinite(np.asarray(body)[:, :2]).all():
        return out

    span = _span(body)
    if span <= 0:
        span = 0.25 * float(width or 1)

    nose = body[NOSE, :2]
    ears = body[[L_EAR, R_EAR], :2]
    sho_y = 0.5 * (body[L_SHOULDER, 1] + body[R_SHOULDER, 1])

    for slot in range(2):
        if present is None or float(present[slot]) <= 0.5:
            continue
        k = np.asarray(hands[slot], np.float32)
        if k.shape[0] < 21 or not np.isfinite(k[:21, :2]).all():
            continue
        wrist = k[0, :2]
        tips = [k[t, :2] for t in TIPS]
        d_nose = [float(np.linalg.norm(t - nose)) / span for t in tips]

        out[slot, 0] = (wrist[0] - nose[0]) / span
        out[slot, 1] = (wrist[1] - nose[1]) / span
        out[slot, 2] = (tips[0][0] - nose[0]) / span
        out[slot, 3] = (tips[0][1] - nose[1]) / span
        out[slot, 4] = (tips[1][0] - nose[0]) / span
        out[slot, 5] = (tips[1][1] - nose[1]) / span
        out[slot, 6] = (wrist[1] - sho_y) / span
        out[slot, 7] = min(d_nose)
        out[slot, 8] = 1.0 if out[slot, 7] < MOUTH_R else 0.0
        out[slot, 9] = 1.0 if (CHEST_DY[0] <= out[slot, 1] <= CHEST_DY[1]
                               and abs(out[slot, 0]) <= CHEST_DX
                               and out[slot, 7] >= MOUTH_R) else 0.0
        ear_d = min(float(np.linalg.norm(wrist - ears[0])),
                    float(np.linalg.norm(wrist - ears[1]))) / span
        out[slot, 10] = 1.0 if ear_d < EAR_R else 0.0
        out[slot, 11] = 1.0
    return out


def aggregate(z, presence=None):
    """(T, 2, 12) покадровых зон -> (2, 6) агрегатов по окну.

    mean dx, mean dy, min tip-to-nose, доля кадров у рта, на груди, у уха.
    """
    z = np.asarray(z, np.float32)
    t = z.shape[0]
    out = np.zeros((2, 6), np.float32)
    if t == 0:
        return out
    for s in range(2):
        v = z[:, s]
        live = v[:, 11] > 0.5
        if not live.any():
            continue
        vv = v[live]
        out[s, 0] = float(vv[:, 0].mean())
        out[s, 1] = float(vv[:, 1].mean())
        out[s, 2] = float(vv[:, 7].min())
        out[s, 3] = float(vv[:, 8].mean())
        out[s, 4] = float(vv[:, 9].mean())
        out[s, 5] = float(vv[:, 10].mean())
    return out
