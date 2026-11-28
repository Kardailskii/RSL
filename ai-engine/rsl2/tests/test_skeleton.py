import numpy as np

from rsl2.video import draw_skeleton


def test_skeleton_draws():
    frame = np.zeros((240, 320, 3), np.uint8)
    body = np.zeros((17, 3), np.float32)
    body[:, 0] = 80
    body[:, 1] = 100
    hands = np.zeros((2, 21, 3), np.float32)
    hands[:, :, 0] = 150
    hands[:, :, 1] = 120
    lm = np.zeros((21, 3), np.float32)
    lm[:, 0] = 160
    lm[:, 1] = 130
    st = {"box": (10, 10, 300, 230), "body": body, "body_present": 1.0,
          "hands": hands, "present": np.array([1.0, 0.0])}
    draw_skeleton(frame, st, lm)
    assert frame.sum() > 0
    assert frame[10:11, 10:300].sum() > 0  # рамка бокса


def test_skeleton_empty():
    frame = np.zeros((120, 160, 3), np.uint8)
    draw_skeleton(frame, {"body_present": 0.0, "present": np.array([0.0, 0.0])})
    assert frame.sum() == 0
