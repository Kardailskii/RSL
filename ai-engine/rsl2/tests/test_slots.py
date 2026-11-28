import numpy as np

from rsl2.capture2 import assign_slots


def hand(x, y=100.0):
    k = np.zeros((21, 3), np.float32)
    k[0] = (x, y, 0)
    return {"kpts": k}


def test_two_hands_swap_positions_keep_slots():
    prev = [np.array([100, 100], np.float32), np.array([600, 100], np.float32)]
    a, b = hand(620), hand(120)  # руки перекрестились
    order = assign_slots([a, b], prev, 1280, 360)
    assert order[0][1] is b and order[1][1] is a


def test_single_hand_keeps_previous_slot():
    prev = [np.array([100, 100], np.float32), np.array([600, 100], np.float32)]
    h = hand(640)
    order = assign_slots([h], prev, 1280, 360)
    assert order[0][0] == 1 and order[0][1] is h


def test_no_history_sorts_by_x():
    order = assign_slots([hand(700), hand(200)], [None, None], 1280, 450)
    assert order[0][0] == 0 and float(order[0][1]["kpts"][0, 0]) == 200


def test_single_hand_without_history_uses_body_side():
    assert assign_slots([hand(200)], [None, None], 1280, 450)[0][0] == 0
    assert assign_slots([hand(800)], [None, None], 1280, 450)[0][0] == 1
