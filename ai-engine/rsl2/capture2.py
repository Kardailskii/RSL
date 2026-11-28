"""Person-locked захват: руки и лицо только у главного человека.

Порядок:
  1. YOLO-поза по полному кадру -> до 4 людей, выбираем главного (conf +
     близость к центру + непрерывность с прошлым кадром).
  2. MediaPipe HandLandmarker по ROI главного человека (не по всему кадру) —
     чужие руки в кадр не попадают. Плюс world landmarks для глубины.
  3. Если в ROI ничего нет — fallback на полный кадр (быстрое движение).
  4. FaceLandmarker по голове главного человека -> 478 точек для мимики.

На выходе — словарь кадра с обеими руками, телом, лицом и depth.
"""

from __future__ import annotations

import math
import os

import cv2
import mediapipe as mp
import numpy as np
import torch
from ultralytics import YOLO

from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision as mp_vision

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")
HAND_TASK = os.path.join(MODELS, "hand_landmarker.task")
FACE_TASK = os.path.join(MODELS, "face_landmarker.task")

POSE_MODEL = os.path.join(MODELS, "yolo26s-pose.pt")
POSE_IMGSZ = 480
POSE_CONF = 0.30
DEVICE = 0 if torch.cuda.is_available() else "cpu"

_pose = None


def _pose_model():
    global _pose
    if _pose is None:
        _pose = YOLO(POSE_MODEL)
    return _pose


def _half():
    if DEVICE == "cpu":
        return {}
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT
        if "quantize" in DEFAULT_CFG_DICT:
            return {"quantize": 16}
    except Exception:
        pass
    return {"half": True}

HAND_POINTS = 21
BODY_POINTS = 17
LEFT, RIGHT = 0, 1


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-6)


def _expand(box, frame_w, frame_h, margin=0.22):
    w, h = box[2] - box[0], box[3] - box[1]
    mx, my = w * margin, h * margin
    return (max(0, int(box[0] - mx)), max(0, int(box[1] - my)),
            min(frame_w, int(box[2] + mx)), min(frame_h, int(box[3] + my)))


def _inside(point, box, pad=0.0):
    x, y = point
    w, h = box[2] - box[0], box[3] - box[1]
    return (box[0] - pad * w <= x <= box[2] + pad * w
            and box[1] - pad * h <= y <= box[3] + pad * h)


def assign_slots(hands, prev, frame_w, center_x):
    """Раскладка кистей по слотам с памятью: руки не меняются местами при касании.

    prev — [точка или None, точка или None] с прошлого кадра.
    """
    if not hands:
        return []
    if len(hands) == 1:
        h = hands[0]
        wrist = h["kpts"][0, :2]
        best = None
        for slot in range(2):
            p = prev[slot] if prev else None
            if p is None:
                continue
            d = float(np.linalg.norm(wrist - p))
            if best is None or d < best[0]:
                best = (d, slot)
        if best is not None and best[0] < 0.25 * frame_w:
            return [(best[1], h)]
        return [(0 if float(wrist[0]) < center_x else 1, h)]
    a, b = hands[0], hands[1]
    wa, wb = a["kpts"][0, :2], b["kpts"][0, :2]
    if prev and prev[0] is not None and prev[1] is not None:
        direct = float(np.linalg.norm(wa - prev[0]) + np.linalg.norm(wb - prev[1]))
        swap = float(np.linalg.norm(wb - prev[0]) + np.linalg.norm(wa - prev[1]))
        if swap < direct:
            a, b = b, a
    else:
        a, b = sorted(hands, key=lambda h: float(h["kpts"][0, 0]))
    return [(0, a), (1, b)]


def _box_area(kpts):
    x0, y0 = float(kpts[:, 0].min()), float(kpts[:, 1].min())
    x1, y1 = float(kpts[:, 0].max()), float(kpts[:, 1].max())
    return max(1.0, (x1 - x0) * (y1 - y0))


class PersonCapture:
    """Один кадр -> главный человек + его руки + лицо."""

    def __init__(self, hand_conf=0.20, face_conf=0.30, pose_every=3, face_every=6):
        self.pose = _pose_model()
        self.pose_every = max(1, int(pose_every))
        self.face_stride = max(1, int(face_every) // max(1, int(pose_every)))
        self.frame_i = 0
        self._pose_runs = 0
        self._person = None
        self._face_pts = None
        self.hand_lm = mp_vision.HandLandmarker.create_from_options(mp_vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=HAND_TASK),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=hand_conf,
            min_hand_presence_confidence=hand_conf,
            min_tracking_confidence=0.3))
        self.face_lm = None
        if os.path.exists(FACE_TASK):
            self.face_lm = mp_vision.FaceLandmarker.create_from_options(mp_vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=FACE_TASK),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=face_conf))
        self.prev_box = None
        self.prev_wrist = [None, None]
        self.prev_t = [-10 ** 9, -10 ** 9]
        self.prev_area = [None, None]
        self.prev_pts = [None, None]
        self.prev_world = [None, None]
        self.hold = [0, 0]

    # ---------- люди ----------
    def _people(self, frame):
        res = self.pose(frame, imgsz=POSE_IMGSZ, conf=POSE_CONF, max_det=4,
                        verbose=False, device=DEVICE, **_half())[0]
        people = []
        if res.boxes is None:
            return people
        for i in range(len(res.boxes)):
            box = res.boxes.xyxy[i].cpu().numpy().astype(np.float64)
            kpts = None
            if res.keypoints is not None and i < len(res.keypoints.data):
                kpts = res.keypoints.data[i].cpu().numpy()
            people.append({"box": box, "conf": float(res.boxes.conf[i]), "kpts": kpts})
        return people

    def _pick(self, people, frame_w, frame_h):
        if not people:
            return None
        cx, cy = frame_w / 2.0, frame_h / 2.0
        best, best_score = None, -1e9
        for p in people:
            b = p["box"]
            bcx, bcy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
            central = 1.0 - min(1.0, math.hypot(bcx - cx, bcy - cy) / math.hypot(cx, cy))
            prev = _iou(b, self.prev_box) if self.prev_box is not None else 0.0
            score = p["conf"] + 0.35 * central + 0.8 * prev
            if score > best_score:
                best, best_score = p, score
        if best is not None:
            self.prev_box = best["box"]
        return best

    # ---------- руки ----------
    def _hands_in(self, frame, box, off=None):
        x0, y0, x1, y1 = box
        if off is None:
            off = (x0, y0)
        crop = frame[y0:y1, x0:x1]
        if crop.size == 0:
            return []
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = self.hand_lm.detect(img)
        out = []
        if not res.hand_landmarks:
            return out
        h, w = crop.shape[:2]
        for i, landmarks in enumerate(res.hand_landmarks[:2]):
            side = "?"
            score = 0.0
            if res.handedness and i < len(res.handedness) and res.handedness[i]:
                side = (res.handedness[i][0].display_name or "?").upper()
                score = float(res.handedness[i][0].score)
            pts = np.array([[lm.x * w + off[0], lm.y * h + off[1], lm.z * w]
                            for lm in landmarks], np.float32)
            world = np.zeros((HAND_POINTS, 3), np.float32)
            if res.hand_world_landmarks and i < len(res.hand_world_landmarks):
                world = np.array([[lm.x, lm.y, lm.z] for lm in res.hand_world_landmarks[i]],
                                 np.float32)
            out.append({"kpts": pts, "world": world, "side": side, "score": score})
        if out:
            from rsl2.hand_check import get_verifier
            ver = get_verifier(0.12)
            if ver.net is not None:
                for h in out:
                    h["ver"] = ver.prob(frame, h["kpts"])
        return out

    def _filter_hands(self, hands, box):
        kept = []
        for h in hands:
            if _inside(h["kpts"][0, :2], box, pad=0.08):
                kept.append(h)
        if len(kept) == 2:
            d = np.linalg.norm(kept[0]["kpts"][0, :2] - kept[1]["kpts"][0, :2])
            if d < 0.04 * max(box[2] - box[0], box[3] - box[1]):
                kept = [max(kept, key=lambda x: x["score"])]
        return kept

    def _pack(self, hands, center_x, frame_w=1280):
        xyz = np.zeros((2, HAND_POINTS, 3), np.float32)
        world = np.zeros((2, HAND_POINTS, 3), np.float32)
        present = np.zeros(2, np.float32)
        score = np.zeros(2, np.float32)
        ver = np.zeros(2, np.float32)
        side = ["", ""]
        order = assign_slots(hands, self.prev_wrist, frame_w, center_x)
        for slot, h in order:
            k = h["kpts"]
            area = _box_area(k)
            prev_a = self.prev_area[slot]
            prev_p = self.prev_pts[slot]
            if (prev_p is not None and prev_a and area < 0.55 * prev_a
                    and self.hold[slot] < 4
                    and float(np.linalg.norm(k[0, :2] - prev_p[0, :2])) < 0.12 * frame_w):
                k = prev_p
                wld = self.prev_world[slot] if self.prev_world[slot] is not None else h["world"]
                self.hold[slot] += 1
            else:
                wld = h["world"]
                self.hold[slot] = 0
                self.prev_area[slot] = area
                self.prev_pts[slot] = k.copy()
                self.prev_world[slot] = wld.copy()
            xyz[slot] = k
            world[slot] = wld
            present[slot] = 1.0
            score[slot] = h["score"]
            ver[slot] = float(h.get("ver") or 0.0)
            side[slot] = h["side"]
        for slot in range(2):
            if present[slot] > 0.5:
                self.prev_wrist[slot] = xyz[slot][0, :2].copy()
                self.prev_t[slot] = self.frame_i
            elif self.frame_i - self.prev_t[slot] > 30:
                self.prev_wrist[slot] = None
        return xyz, world, present, score, ver, side

    # ---------- лицо ----------
    def _head_box(self, person, frame_w, frame_h):
        kpts = person.get("kpts") if person else None
        if kpts is not None and kpts[:, 2].max() > 0.3:
            pts = kpts[kpts[:, 2] > 0.3, :2]
            nose = kpts[0, :2]
            top = pts[:, 1].min()
            left = pts[:, 0].min()
            right = pts[:, 0].max()
            size = max(40.0, (right - left) * 0.8)
            box = (nose[0] - size / 2, top - 0.15 * size,
                   nose[0] + size / 2, top + 0.85 * size)
            return _expand(box, frame_w, frame_h, margin=0.15)
        b = person["box"] if person else None
        if b is None:
            return None
        h = b[3] - b[1]
        box = (b[0] + 0.2 * (b[2] - b[0]), b[1], b[2] - 0.2 * (b[2] - b[0]), b[1] + 0.35 * h)
        return _expand(box, frame_w, frame_h, margin=0.10)

    def _face(self, frame, box):
        if self.face_lm is None or box is None:
            return None
        x0, y0, x1, y1 = box
        crop = frame[y0:y1, x0:x1]
        if crop.size == 0:
            return None
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = self.face_lm.detect(img)
        if not res.face_landmarks:
            return None
        h, w = crop.shape[:2]
        return np.array([[lm.x * w + x0, lm.y * h + y0, lm.z * w]
                         for lm in res.face_landmarks[0]], np.float32)

    def reset(self):
        self.frame_i = 0
        self._pose_runs = 0
        self._person = None
        self._face_pts = None
        self.prev_box = None
        self.prev_wrist = [None, None]
        self.prev_t = [-10 ** 9, -10 ** 9]
        self.prev_area = [None, None]
        self.prev_pts = [None, None]
        self.prev_world = [None, None]
        self.hold = [0, 0]

    # ---------- кадр ----------
    def step(self, frame):
        fh, fw = frame.shape[:2]
        run_pose = self._person is None or self.frame_i % self.pose_every == 0
        if run_pose:
            self._person = self._pick(self._people(frame), fw, fh)
            self._pose_runs += 1
            if self._person is None:
                self._face_pts = None
            elif self._face_pts is None or self._pose_runs % self.face_stride == 0:
                self._face_pts = self._face(frame, self._head_box(self._person, fw, fh))
        person = self._person
        body = np.zeros((BODY_POINTS, 3), np.float32)
        box = None
        hands = []
        if person is not None:
            box = person["box"]
            if person.get("kpts") is not None:
                body = person["kpts"][:, :3].astype(np.float32)
            hands = self._hands_in(frame, _expand(box, fw, fh))
            hands = self._filter_hands(hands, box)
        if not hands:
            full = self._hands_in(frame, (0, 0, fw, fh))
            hands = self._filter_hands(full, box) if box is not None else full
            if len(hands) > 2:
                hands = sorted(hands, key=lambda h: h["score"], reverse=True)[:2]
        center_x = float(body[0, 0]) if person is not None else fw / 2.0
        xyz, world, present, score, ver, side = self._pack(hands, center_x, fw)
        face = self._face_pts if person is not None else None
        self.frame_i += 1
        return {
            "box": box if box is not None else np.zeros(4, np.float32),
            "body": body,
            "body_present": np.float32(person is not None),
            "hands": xyz,
            "world": world,
            "present": present,
            "score": score,
            "ver": ver,
            "side": side,
            "face": face,
            "face_present": np.float32(face is not None),
            "size": (fw, fh),
        }
