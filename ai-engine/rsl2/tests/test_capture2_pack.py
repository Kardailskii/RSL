import numpy as np

from rsl2.capture2 import PersonCapture


class Stub:
    prev_wrist = [None, None]
    prev_t = [-10 ** 9, -10 ** 9]
    prev_area = [None, None]
    prev_pts = [None, None]
    prev_world = [None, None]
    hold = [0, 0]
    frame_i = 0


def hand(x, score=0.9):
    kpts = np.zeros((21, 3), np.float32)
    kpts[0] = (x, 300.0, 0.0)
    return {"kpts": kpts, "world": np.zeros((21, 3), np.float32),
            "side": "RIGHT", "score": score}


def test_single_hand_slot_by_body_side():
    xyz, world, present, score, ver, side = PersonCapture._pack(Stub(), [hand(200.0)], 480.0)
    assert present.tolist() == [1.0, 0.0]
    assert np.allclose(xyz[0][0], (200.0, 300.0, 0.0))
    xyz, _, present, _, _, _ = PersonCapture._pack(Stub(), [hand(700.0)], 480.0)
    assert present.tolist() == [0.0, 1.0]


def test_two_hands_sorted_by_x():
    xyz, _, present, _, _, _ = PersonCapture._pack(Stub(), [hand(700.0), hand(200.0)], 480.0)
    assert present.tolist() == [1.0, 1.0]
    assert xyz[0][0, 0] < xyz[1][0, 0]


def test_empty_frame():
    xyz, world, present, score, ver, side = PersonCapture._pack(Stub(), [], 480.0)
    assert present.tolist() == [0.0, 0.0] and not xyz.any() and side == ["", ""]


def test_filter_hands_keeps_one_of_near_duplicates():
    far = hand(500.0, score=0.5)
    near = hand(505.0, score=0.9)
    kept = PersonCapture._filter_hands(None, [far, near], (0.0, 0.0, 1000.0, 1000.0))
    assert len(kept) == 1 and kept[0]["score"] == 0.9


def test_filter_hands_keeps_two_far_apart():
    a = hand(200.0, score=0.5)
    b = hand(700.0, score=0.9)
    kept = PersonCapture._filter_hands(None, [a, b], (0.0, 0.0, 1000.0, 1000.0))
    assert len(kept) == 2

