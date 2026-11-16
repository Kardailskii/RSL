# -=-=-=-=-=-=-=-=-=-= ЗАПИСЬ КООРДИНАТ СКЕЛЕТА РЖЯ -=-=-=-=-=-=-=-=-=-=
# Отдельный модуль записи координат для будущего классификатора.
# Читает уже готовые детекции (тело + кисти) и сохраняет сессию по стандарту
# из README_КООРДИНАТЫ.md:
#
#     dataset/sessions/s_<дата>_<время>_<person>_<метка>/
#         coords.npz     — числа (59 точек, нормализованные + сырые пиксели)
#         session.json   — паспорт сессии
#         quality.json   — отчёт валидатора
#         preview.mp4    — превью скелета (пишет основной код, необязательно)
#
# Использование из основного кода:
#
#     from coords_recorder import CoordRecorder
#     rec = CoordRecorder(dataset_dir="dataset", person="p01")
#     rec.start((540, 960, 3), label="ПРИВЕТ", label_type="word")
#     for ...:
#         rec.add(frame_idx, body=body_raw, hands=hands_raw)
#     rec.stop()
#
# Самостоятельно:
#
#     python coords_recorder.py --selftest          # синтетическая сессия + проверка
#     python coords_recorder.py --validate dataset/sessions/s_...
#     python coords_recorder.py --dataset-info dataset
#
# Зависимости: только numpy (cv2/модели не нужны).

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time

import numpy as np

# =-=-=-=-=-=-=-=-=-=-= КОНСТАНТЫ СХЕМЫ =-=-=-=-=-=-=-=-=-=-=--=
SCHEMA = "rsl-skeleton-coords"
SCHEMA_VERSION = "1.0"
DEFAULT_DATASET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")

BODY_N = 17
HAND_N = 21
POINT_N = BODY_N + 2 * HAND_N          # 59

BODY_POINT_CONF = 0.30                 # ниже — точка невалидна
HAND_POINT_CONF = 0.30
MIN_SESSION_FRAMES = 15
MAX_FRAME_GAP_MS = 200.0               # больше — предупреждение о дропах

# режим записи -> тип сегмента в session.json
MODES = ("word", "sentence", "dactyl", "background")
LABEL_TYPES = ("word", "sentence", "dactyl", "gesture", "phrase",
               "transition", "background", "negative")

LABEL_SET_BY_MODE = {
    "word": "rsl_words_v0",
    "sentence": "rsl_sentences_v0",
    "dactyl": "rsl_dactyl_v0",
    "background": "rsl_background_v0",
}

# =-=-=-=-=-=-=-=-=-=-= ТОПОЛОГИЯ (см. README §4) =-=-=-=-=-=-=-=-=-=-=--=
BODY_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
HAND_NAMES = [
    "wrist",
    "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_finger_mcp", "index_finger_pip", "index_finger_dip", "index_finger_tip",
    "middle_finger_mcp", "middle_finger_pip", "middle_finger_dip", "middle_finger_tip",
    "ring_finger_mcp", "ring_finger_pip", "ring_finger_dip", "ring_finger_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
]
POINT_NAMES = ([f"body_{n}" for n in BODY_NAMES]
               + [f"left_{n}" for n in HAND_NAMES]
               + [f"right_{n}" for n in HAND_NAMES])

# строки источника кисти -> код схемы
HAND_SRC_CODES = {"MP": 0, "YOLO+MP": 1, "YOLO": 2, "-": -1}
HAND_SRC_HOLD = 3

_SHA256_CACHE = {}


# =-=-=-=-=-=-=-=-=-=-= МЕЛКИЕ ХЕЛПЕРЫ =-=-=-=-=-=-=-=-=-=-=--=
def _now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _slug(text, limit=28):
    """Безопасное имя папки из метки: кириллица/цифры/_- остаются."""
    text = str(text or "").strip()
    text = re.sub(r"[^\w\-]+", "_", text, flags=re.UNICODE)
    text = re.sub(r"_+", "_", text).strip("_")
    return text[:limit] or "session"


def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def _atomic_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _sha256_file(path):
    """sha256 файла (кэшируется на процесс; для моделей считается один раз)."""
    if not path:
        return "missing"
    key = os.path.abspath(path)
    if key in _SHA256_CACHE:
        return _SHA256_CACHE[key]
    if not os.path.exists(path):
        _SHA256_CACHE[key] = "missing"
        return "missing"
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        digest = h.hexdigest()
    except OSError:
        digest = "unreadable"
    _SHA256_CACHE[key] = digest
    return digest


def _fill_nan_1d(values, idx, valid):
    """Заполнить пропуски линейной интерполяцией; края — константой."""
    values = np.asarray(values, np.float32)
    if not valid.any():
        return values.copy()
    if valid.all():
        return values.copy()
    out = np.interp(idx, idx[valid], values[valid]).astype(np.float32)
    out[valid] = values[valid]
    return out


def _median_filter_1d(values, window=15):
    """Медианный фильтр без scipy (края продлеваются)."""
    values = np.asarray(values, np.float32)
    window = int(window)
    if window <= 1 or len(values) < 3:
        return values.copy()
    if window % 2 == 0:
        window += 1
    k = window // 2
    pad = np.pad(values, (k, k), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, window)
    return np.median(win, axis=1).astype(np.float32)


def _normalize_points(pts_px, origin, scale, roll_deg):
    """(T, P, 3) пиксели -> (T, P, 3) в системе тела.

    pts_px[..., 0:2] — x, y; [..., 2] — conf (переносится без изменений).
    origin (T,2), scale (T,), roll_deg (T,).
    """
    r = np.radians(np.asarray(roll_deg, np.float32))
    dx = pts_px[..., 0] - origin[:, None, 0]
    dy = pts_px[..., 1] - origin[:, None, 1]
    x = (np.cos(r)[:, None] * dx + np.sin(r)[:, None] * dy) / scale[:, None]
    y = (-np.sin(r)[:, None] * dx + np.cos(r)[:, None] * dy) / scale[:, None]
    return np.stack([x, y, pts_px[..., 2]], axis=-1).astype(np.float32)


def _denormalize_points(xy_norm, origin, scale, roll_deg):
    """(T, P, 2) в системе тела -> (T, P, 2) пиксели (обратное преобразование)."""
    r = np.radians(np.asarray(roll_deg, np.float32))
    dxn = xy_norm[..., 0] * scale[:, None]
    dyn = xy_norm[..., 1] * scale[:, None]
    x = np.cos(r)[:, None] * dxn - np.sin(r)[:, None] * dyn + origin[:, None, 0]
    y = np.sin(r)[:, None] * dxn + np.cos(r)[:, None] * dyn + origin[:, None, 1]
    return np.stack([x, y], axis=-1).astype(np.float32)


def _norm_params(raw_body_xy, body_mask, frame_shape):
    """Корень/масштаб/наклон по плечам (5,6) + флаги источника.

    Возвращает origin (T,2), scale (T,), roll (T,), origin_src (T,).
    """
    T = raw_body_xy.shape[0]
    h, w = int(frame_shape[0]), int(frame_shape[1])
    idx = np.arange(T)
    valid = (body_mask[:, 5].astype(bool) & body_mask[:, 6].astype(bool)
             & np.isfinite(raw_body_xy[:, 5]).all(axis=1)
             & np.isfinite(raw_body_xy[:, 6]).all(axis=1))

    origin = np.zeros((T, 2), np.float32)
    scale = np.zeros(T, np.float32)
    origin_src = np.ones(T, np.uint8)

    if valid.any():
        sh = raw_body_xy[:, [5, 6], :]
        vec = sh[valid, 1, :] - sh[valid, 0, :]
        mid = 0.5 * (sh[valid, 0, :] + sh[valid, 1, :])

        origin[valid] = mid
        scale[valid] = np.linalg.norm(vec, axis=1)
        roll_valid = np.degrees(np.arctan2(vec[:, 1], vec[:, 0]))
        roll_med = float(np.median(roll_valid))

        for c in range(2):
            origin[:, c] = _fill_nan_1d(origin[:, c], idx, valid)
        scale = _fill_nan_1d(scale, idx, valid)
        origin_src[valid] = 0
    else:
        # плеч нет ни в одном кадре: сессия будет забракована валидатором,
        # но координаты всё равно пишем (для отладки) с нейтральными параметрами
        origin[:, 0] = w / 2.0
        origin[:, 1] = h / 2.0
        scale[:] = max(50.0, h / 3.0)
        roll_med = 0.0
        origin_src[:] = 2

    scale = _median_filter_1d(scale, window=15)
    scale = np.maximum(scale, 20.0)
    roll = np.full(T, float(roll_med), np.float32)
    return origin, scale, roll, origin_src, float(roll_med)


def _assign_hand_slots(hands, center_x):
    """Разложить кисти по слотам 0=LEFT, 1=RIGHT.

    Сначала по анатомической метке пайплайна, остаток — по x относительно
    середины тела (в зеркальном кадре +x = сторона правой руки).
    """
    used = {}
    pending = []
    for hand in hands or ():
        kpts = hand.get("kpts")
        if kpts is None:
            continue
        label = str(hand.get("label") or "?").upper()
        if label == "LEFT" and 0 not in used:
            used[0] = hand
        elif label == "RIGHT" and 1 not in used:
            used[1] = hand
        else:
            pending.append(hand)

    for hand in pending:
        free = [s for s in (0, 1) if s not in used]
        if not free:
            break
        kpts = np.asarray(hand["kpts"], np.float32)
        x = float(kpts[0, 0]) if kpts.size else float(center_x)
        slot = 1 if x >= center_x else 0
        if slot in used:
            slot = free[0]
        used[slot] = hand
    return used


# =-=-=-=-=-=-=-=-=-=-= ОСНОВНОЙ КЛАСС =-=-=-=-=-=-=-=-=-=-=--=
class CoordRecorder:
    """Копит сырые кадры детекции и сохраняет сессию по стандарту.

    Жизненный цикл: start() -> add() на каждом кадре -> stop().
    Онлайн-сглаживание сюда попадать не должно (см. README §0, §2).
    """

    def __init__(self, dataset_dir=DEFAULT_DATASET_DIR, person="p00",
                 dominant_hand="right", split="train", dataset_id="rsl_custom_v0",
                 app_info=None, models=None, processing=None, notes="",
                 body_point_conf=BODY_POINT_CONF, hand_point_conf=HAND_POINT_CONF,
                 consent=True, mirror=True, mp_swap=True, handedness_verified=True):
        self.dataset_dir = os.path.abspath(dataset_dir)
        self.sessions_dir = os.path.join(self.dataset_dir, "sessions")
        self.person = str(person or "p00")
        self.dominant_hand = dominant_hand if dominant_hand in ("right", "left") else "right"
        self.split = split if split in ("train", "val", "test") else "train"
        self.dataset_id = dataset_id or "rsl_custom_v0"
        self.app_info = dict(app_info or {"name": "coords_recorder.py",
                                          "version": SCHEMA_VERSION,
                                          "git_commit": "unknown"})
        self.models = dict(models or {})
        self.processing = dict(processing or {})
        self.notes = str(notes or "")
        self.body_point_conf = float(body_point_conf)
        self.hand_point_conf = float(hand_point_conf)
        self.consent = bool(consent)
        self.mirror = bool(mirror)
        self.mp_swap = bool(mp_swap)
        self.handedness_verified = bool(handedness_verified)

        self.active = False
        self.session_dir = None
        self.session_id = None
        self.created_utc = None
        self.t0 = None                  # perf_counter старта
        self.frame_shape = None
        self.source = "camera"
        self.fps_nominal = 30.0
        self.label = ""
        self.label_type = "word"
        self.label_set = "rsl_words_v0"
        self.frames = []
        self._brightness = []

    # ---------- служебное ----------
    def _hands_processing_description(self):
        """Описание того, что именно попало в датасет (raw или сглаженное)."""
        return "raw detector output (без онлайн-сглаживания)"

    # ---------- start / add / stop ----------
    def start(self, frame_shape, label="", label_type="word", source="camera",
              fps_nominal=30.0, label_set=None, notes=None):
        """Начать сессию. Возвращает путь к папке сессии."""
        if self.active:
            return self.session_dir
        frame_shape = tuple(int(v) for v in frame_shape[:2])
        if len(frame_shape) != 2:
            raise ValueError("frame_shape должен быть (h, w[, c])")
        if label_type not in LABEL_TYPES:
            raise ValueError(f"неизвестный тип метки: {label_type}")
        label = str(label or "").strip()
        if not label:
            label = "background" if label_type == "background" else "unlabeled"

        _ensure_dir(self.sessions_dir)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        base = f"s_{stamp}_{_slug(self.person)}_{_slug(label)}"
        path = os.path.join(self.sessions_dir, base)
        n = 2
        while os.path.exists(path):
            path = f"{base}_{n}"
            n += 1
        os.makedirs(path, exist_ok=False)

        self.active = True
        self.session_dir = path
        self.session_id = os.path.basename(path)
        self.created_utc = _now_iso()
        self.t0 = time.perf_counter()
        self.frame_shape = frame_shape
        self.source = str(source)
        self.fps_nominal = float(fps_nominal or 30.0)
        self.label = label
        self.label_type = label_type
        self.label_set = label_set or LABEL_SET_BY_MODE.get(label_type, "rsl_custom_v0")
        if notes is not None:
            self.notes = str(notes)
        self.frames = []
        self._brightness = []
        print(f"[COORDS] старт: {path}  метка={label!r} ({label_type})")
        return path

    def add(self, frame_idx, timestamp=None, timestamp_ms=None,
            body=None, hands=(), brightness=None):
        """Добавить кадр с сырыми детекциями.

        frame_idx     — индекс кадра в источнике (для поиска дропов);
        timestamp     — perf_counter кадра (сек) для камеры;
        timestamp_ms  — готовое время кадра в мс (для видеофайла: по его FPS);
        body          — (17,3) x,y,conf в пикселях зеркального кадра или None;
        hands         — список словарей пайплайна (kpts, label, conf, src, ...);
        brightness    — средняя яркость кадра 0..255 (опционально).
        """
        if not self.active:
            return
        if timestamp_ms is not None:
            ts = int(round(float(timestamp_ms)))
        else:
            if timestamp is None:
                timestamp = time.perf_counter()
            ts = int(round((float(timestamp) - self.t0) * 1000.0))
        if ts < 0:
            ts = 0
        if self.frames and ts <= self.frames[-1]["timestamp_ms"]:
            ts = self.frames[-1]["timestamp_ms"] + 1

        body_copy = None
        if body is not None:
            b = np.array(body, np.float32, copy=True)
            if b.shape == (BODY_N, 3):
                body_copy = b
            elif b.ndim == 2 and b.shape[0] == BODY_N:
                body_copy = np.concatenate(
                    [b[:, :2], np.ones((BODY_N, 1), np.float32)], axis=1)

        hands_copy = []
        for hand in hands or ():
            if not isinstance(hand, dict):
                continue
            kpts = hand.get("kpts")
            kpts_copy = None if kpts is None else np.array(kpts, np.float32, copy=True)
            world = hand.get("world")
            hands_copy.append({
                "kpts": kpts_copy,
                "world": None if world is None else np.array(world, np.float32, copy=True),
                "label": str(hand.get("label") or "?"),
                "conf": float(hand.get("conf") or hand.get("score") or 0.0),
                "score": float(hand.get("score") or hand.get("conf") or 0.0),
                "src": str(hand.get("src") or "-"),
                "visible": bool(hand.get("visible", True)),
                "held_ms": float(hand.get("held_ms") or 0.0),
                "track_id": int(hand.get("track_id", -1) or -1),
            })

        self.frames.append({
            "frame_idx": int(frame_idx),
            "timestamp_ms": ts,
            "body": body_copy,
            "hands": hands_copy,
        })
        if brightness is not None:
            self._brightness.append(float(brightness))

    def cancel(self):
        """Отменить сессию без сохранения (удалить пустую папку)."""
        self.active = False
        if self.session_dir and os.path.isdir(self.session_dir):
            try:
                os.rmdir(self.session_dir)
            except OSError:
                pass
        self.frames = []
        self._brightness = []
        self.session_dir = None
        self.session_id = None

    def stop(self, preview_path=None):
        """Закрыть сессию: посчитать нормализацию, сохранить coords/session/quality."""
        if not self.active:
            return None
        self.active = False
        # человек должен остаться в одном сплите: если он уже размечен, берём его
        self.split = self._effective_split()
        T = len(self.frames)
        if T < 2:
            print(f"[COORDS] слишком мало кадров ({T}) — сессия не сохранена")
            path = self.session_dir
            self.frames = []
            self._brightness = []
            if path and os.path.isdir(path):
                try:
                    os.rmdir(path)
                except OSError:
                    pass
            self.session_dir = None
            self.session_id = None
            return None

        arrays = self._build_arrays()
        meta, norm_summary = self._build_meta(arrays)
        quality = validate_session_arrays(arrays, meta)

        coords_path = os.path.join(self.session_dir, "coords.npz")
        np.savez_compressed(coords_path, **arrays)
        coords_sha = _sha256_file(coords_path)

        preview_name = None
        if preview_path and os.path.exists(preview_path):
            try:
                preview_abs = os.path.abspath(preview_path)
                session_abs = os.path.abspath(self.session_dir)
                if os.path.dirname(preview_abs) == session_abs:
                    preview_name = os.path.basename(preview_abs)
                else:
                    ext = os.path.splitext(preview_abs)[1] or ".mp4"
                    preview_name = "preview" + ext
                    shutil.copy2(preview_abs, os.path.join(self.session_dir, preview_name))
            except OSError as exc:
                print("[COORDS] превью не скопировано:", exc)
                preview_name = None

        quality_path = os.path.join(self.session_dir, "quality.json")
        _atomic_json(quality_path, quality)

        meta["quality"] = {"status": quality["status"], "score": quality["score"],
                           "warnings": quality["warnings"][:10]}
        meta["files"] = {"coords": "coords.npz", "quality": "quality.json"}
        if preview_name:
            meta["files"]["preview"] = preview_name
        meta["app"]["config_hash"] = "sha256:" + hashlib.sha256(
            json.dumps({"processing": self.processing,
                        "normalization": norm_summary,
                        "schema_version": SCHEMA_VERSION,
                        "mirror": self.mirror},
                       sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:16]

        session_path = os.path.join(self.session_dir, "session.json")
        _atomic_json(session_path, meta)

        dataset_path = None
        try:
            dataset_path = self._update_dataset_manifest(meta, quality, coords_sha)
        except Exception as exc:  # noqa: BLE001
            print("[COORDS] dataset.json не обновлён:", exc)

        print(f"[COORDS] стоп: {self.session_dir}")
        print(f"        кадров: {T}, длина: {meta['duration_ms'] / 1000.0:.2f} с, "
              f"статус: {quality['status']} ({quality['score']:.2f})")
        if quality["warnings"]:
            for w in quality["warnings"][:5]:
                print("        [!]", w)

        info = {
            "session_dir": self.session_dir,
            "session_id": self.session_id,
            "coords_path": coords_path,
            "session_path": session_path,
            "quality_path": quality_path,
            "dataset_path": dataset_path,
            "quality": quality,
            "frames": T,
        }
        self.frames = []
        self._brightness = []
        self.session_dir = None
        self.session_id = None
        return info

    # ---------- сборка массивов ----------
    def _build_arrays(self):
        T = len(self.frames)
        h, w = self.frame_shape
        arr = {
            "schema_version": np.array(SCHEMA_VERSION, dtype="<U8"),
            "timestamp_ms": np.zeros(T, np.int64),
            "frame_idx": np.zeros(T, np.int32),
            "body_xy": np.full((T, BODY_N, 2), np.nan, np.float32),
            "body_conf": np.zeros((T, BODY_N), np.float32),
            "body_mask": np.zeros((T, BODY_N), np.uint8),
            "hand_xy": np.full((T, 2, HAND_N, 2), np.nan, np.float32),
            "hand_conf": np.zeros((T, 2, HAND_N), np.float32),
            "hand_mask": np.zeros((T, 2, HAND_N), np.uint8),
            "hand_present": np.zeros((T, 2), np.uint8),
            "raw_body_xy": np.full((T, BODY_N, 2), np.nan, np.float32),
            "raw_hand_xy": np.full((T, 2, HAND_N, 2), np.nan, np.float32),
            "body_fresh": np.zeros(T, np.uint8),
            "origin_src": np.zeros(T, np.uint8),
            "hand_src": np.full((T, 2), -1, np.int8),
            "hand_held": np.zeros((T, 2), np.uint8),
            "hand_track_id": np.full((T, 2), -1, np.int16),
            "hand_score": np.zeros((T, 2), np.float32),
            "hand_label_raw": np.full((T, 2), "", dtype="<U6"),
            "norm_origin_px": np.zeros((T, 2), np.float32),
            "norm_scale_px": np.zeros(T, np.float32),
            "norm_roll_deg": np.zeros(T, np.float32),
            "point_names": np.array(POINT_NAMES, dtype="<U24"),
        }
        has_world = False
        raw_hands_all = arr["raw_hand_xy"]

        for t, frame in enumerate(self.frames):
            arr["timestamp_ms"][t] = frame["timestamp_ms"]
            arr["frame_idx"][t] = frame["frame_idx"]

            body = frame["body"]
            if body is not None:
                conf = body[:, 2]
                valid = np.isfinite(body).all(axis=1) & (conf >= self.body_point_conf)
                arr["raw_body_xy"][t, valid] = body[valid, :2]
                arr["body_conf"][t, valid] = conf[valid]
                arr["body_mask"][t, valid] = 1
                arr["body_fresh"][t] = 1 if valid.any() else 0

            # центр тела для фолбэка слотов (середина плеч, иначе центр кадра)
            center_x = w / 2.0
            if arr["body_mask"][t, 5] and arr["body_mask"][t, 6]:
                center_x = 0.5 * (arr["raw_body_xy"][t, 5, 0]
                                  + arr["raw_body_xy"][t, 6, 0])

            for slot, hand in _assign_hand_slots(frame["hands"], center_x).items():
                kpts = hand["kpts"]
                if kpts is None:
                    continue
                if kpts.ndim != 2 or kpts.shape[0] != HAND_N:
                    continue
                if kpts.shape[1] < 3:
                    kpts = np.concatenate(
                        [kpts[:, :2], np.ones((HAND_N, 1), np.float32)], axis=1)
                conf = kpts[:, 2]
                valid = np.isfinite(kpts).all(axis=1) & (conf >= self.hand_point_conf)
                raw_hands_all[t, slot, valid] = kpts[valid, :2]
                arr["hand_conf"][t, slot, valid] = conf[valid]
                arr["hand_mask"][t, slot, valid] = 1
                arr["hand_present"][t, slot] = 1
                arr["hand_held"][t, slot] = 0 if hand["visible"] else 1
                src = HAND_SRC_HOLD if not hand["visible"] else HAND_SRC_CODES.get(hand["src"], -1)
                arr["hand_src"][t, slot] = src
                arr["hand_track_id"][t, slot] = hand["track_id"]
                arr["hand_score"][t, slot] = hand["conf"]
                arr["hand_label_raw"][t, slot] = hand["label"][:6]
                if hand.get("world") is not None:
                    world = np.asarray(hand["world"], np.float32)
                    if world.shape == (HAND_N, 3):
                        has_world = True
                        if "hand_world" not in arr:
                            arr["hand_world"] = np.full(
                                (T, 2, HAND_N, 3), np.nan, np.float32)
                        arr["hand_world"][t, slot] = world

        # нормализация
        origin, scale, roll, origin_src, roll_med = _norm_params(
            arr["raw_body_xy"], arr["body_mask"], (h, w))
        arr["norm_origin_px"] = origin
        arr["norm_scale_px"] = scale
        arr["norm_roll_deg"] = roll
        arr["origin_src"] = origin_src

        body_px3 = np.concatenate(
            [arr["raw_body_xy"], arr["body_conf"][..., None]], axis=-1)
        body_norm = _normalize_points(body_px3, origin, scale, roll)
        body_valid = arr["body_mask"].astype(bool)
        arr["body_xy"] = np.where(body_valid[..., None],
                                  body_norm[..., :2], np.nan).astype(np.float32)
        arr["body_conf"] = np.where(body_valid, arr["body_conf"], 0.0).astype(np.float32)

        hand_px3 = np.concatenate(
            [arr["raw_hand_xy"].reshape(T, 2 * HAND_N, 2),
             arr["hand_conf"].reshape(T, 2 * HAND_N, 1)], axis=-1)
        hand_norm = _normalize_points(hand_px3, origin, scale, roll)
        hand_norm = hand_norm.reshape(T, 2, HAND_N, 3)
        hand_valid = arr["hand_mask"].astype(bool)
        arr["hand_xy"] = np.where(hand_valid[..., None],
                                  hand_norm[..., :2], np.nan).astype(np.float32)
        arr["hand_conf"] = np.where(hand_valid, arr["hand_conf"], 0.0).astype(np.float32)

        # NaN только там, где маска 0
        arr["raw_body_xy"] = np.where(body_valid[..., None],
                                      arr["raw_body_xy"], np.nan).astype(np.float32)
        arr["raw_hand_xy"] = np.where(hand_valid[..., None],
                                      arr["raw_hand_xy"], np.nan).astype(np.float32)

        # время: первый кадр = 0, строго возрастает
        ts = arr["timestamp_ms"]
        ts = ts - ts[0]
        for i in range(1, T):
            if ts[i] <= ts[i - 1]:
                ts[i] = ts[i - 1] + 1
        arr["timestamp_ms"] = ts.astype(np.int64)

        if not has_world and "hand_world" in arr:
            del arr["hand_world"]

        self._roll_median = roll_med
        self._scale_median = float(np.median(scale)) if T else 0.0
        return arr

    # ---------- паспорт сессии ----------
    def _build_meta(self, arrays):
        T = int(arrays["timestamp_ms"].shape[0])
        duration_ms = int(max(1, arrays["timestamp_ms"][-1]))
        fps_measured = (T - 1) * 1000.0 / duration_ms if duration_ms > 0 else 0.0
        h, w = self.frame_shape

        processing = dict({
            "pose_every": None,
            "yolo_every": None,
            "hand_conf": None,
            "mp_min_hand_conf": None,
            "body_conf_threshold": self.body_point_conf,
            "hand_conf_threshold": self.hand_point_conf,
            "recorded_raw_before_smoothing": True,
            "online_smoothing": "EMA + SmoothDamp (только отображение)",
            "offline_filter": "нет (в файле сырые детекции)",
            "offline_filter_params": {},
        }, **self.processing)

        models = {}
        for key, item in self.models.items():
            if not isinstance(item, dict):
                continue
            path = item.get("path") or item.get("file")
            models[key] = {
                "file": os.path.basename(str(path)) if path else None,
                "sha256": _sha256_file(path) if path else "missing",
            }

        brightness = (round(float(np.mean(self._brightness)), 3)
                      if self._brightness else None)
        capture_kind = "camera" if str(self.source).isdigit() else "file"
        labels = [{
            "start_ms": 0,
            "end_ms": duration_ms,
            "label": self.label,
            "type": self.label_type,
            "hand": self.dominant_hand,
            "annotator": self.person,
        }]

        norm_summary = {
            "version": "1",
            "root": "mid_shoulder",
            "scale": "shoulder_width",
            "rotation": {"mode": "session_median",
                         "roll_deg": round(float(self._roll_median), 3)},
            "scale_px_median": round(float(self._scale_median), 2),
            "origin_fallback": "interpolate_hold_then_session_median",
        }

        meta = {
            "schema": SCHEMA,
            "schema_version": SCHEMA_VERSION,
            "session_id": self.session_id,
            "created_utc": self.created_utc,
            "duration_ms": duration_ms,
            "frames": T,
            "timebase": {"kind": "capture", "unit": "ms",
                         "zero": "first_analyzed_frame",
                         "source": "perf_counter" if capture_kind == "camera"
                         else "source_fps"},
            "capture": {
                "kind": capture_kind,
                "device": self.source,
                "width": int(w),
                "height": int(h),
                "fps_nominal": round(self.fps_nominal, 2),
                "fps_measured": round(fps_measured, 2),
                "mirror": self.mirror,
                "brightness_mean": brightness,
                "distance_m": None,
                "lighting": None,
                "camera_angle_deg": None,
            },
            "person": {"id": self.person, "dominant_hand": self.dominant_hand},
            "app": dict(self.app_info),
            "models": models,
            "processing": processing,
            "normalization": norm_summary,
            "handedness": {
                "convention": "anatomical_left_right",
                "frame_mirrored": self.mirror,
                "mp_labels_swapped_after_detect": self.mp_swap,
                "verified": self.handedness_verified,
            },
            "modalities": ["body", "hands"],
            "labels": labels,
            "label_set": self.label_set,
            "consent": {"obtained": self.consent, "anonymized": True,
                        "face_future": self.consent},
            "quality": {"status": "unknown", "score": 0.0, "warnings": []},
            "split": self.split,
            "notes": self.notes,
            "future": {
                "face": {
                    "status": "not_implemented",
                    "reserved_schema_version": "1.1",
                    "planned_model": "MediaPipe Face Landmarker",
                    "planned_features": ["face_xy", "face_blendshapes",
                                         "head_quat", "head_trans_m"],
                }
            },
            "files": {"coords": "coords.npz", "quality": "quality.json"},
        }
        return meta, norm_summary

    # ---------- dataset.json ----------
    def _effective_split(self):
        """Сплит человека из уже существующего dataset.json (или текущий)."""
        path = os.path.join(self.dataset_dir, "dataset.json")
        if not os.path.exists(path):
            return self.split
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return self.split
        for split, persons in (data.get("splits") or {}).items():
            if self.person in persons:
                return split
        return self.split

    def _update_dataset_manifest(self, meta, quality, coords_sha):
        path = os.path.join(self.dataset_dir, "dataset.json")
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as f:
                    data = json.load(f)
            except (OSError, ValueError):
                data = {}
        else:
            data = {}

        data.setdefault("schema", "rsl-skeleton-dataset")
        data.setdefault("schema_version", SCHEMA_VERSION)
        data.setdefault("dataset_id", self.dataset_id)
        data.setdefault("created_utc", _now_iso())
        data["session_schema_version"] = SCHEMA_VERSION
        data.setdefault("label_sets", {})

        split = self.split
        person = self.person
        splits = data.setdefault("splits", {})
        for sp, persons in splits.items():
            if person in persons and sp != split:
                print(f"[COORDS] {person} уже в сплите {sp!r} — сессия туда и записана")
                split = sp
                break
        splits.setdefault(split, [])
        if person not in splits[split]:
            splits[split].append(person)
        data["label_sets"][self.label_set] = sorted(
            set(data["label_sets"].get(self.label_set, [])) | {self.label})

        entry = {
            "session_id": self.session_id,
            "person_id": person,
            "split": split,
            "duration_ms": meta["duration_ms"],
            "frames": meta["frames"],
            "labels": [self.label],
            "label_set": self.label_set,
            "sha256": coords_sha,
            "quality": quality["status"],
        }
        sessions = data.setdefault("sessions", [])
        sessions = [s for s in sessions if s.get("session_id") != self.session_id]
        sessions.append(entry)
        data["sessions"] = sessions

        classes = sorted({lbl for s in sessions for lbl in s.get("labels") or []})
        per_class = {c: 0 for c in classes}
        for s in sessions:
            for lbl in s.get("labels") or []:
                per_class[lbl] = per_class.get(lbl, 0) + 1
        data["classes"] = classes
        data["stats"] = {
            "sessions": len(sessions),
            "persons": len({s.get("person_id") for s in sessions}),
            "classes": len(classes),
            "frames": int(sum(int(s.get("frames") or 0) for s in sessions)),
            "per_class": per_class,
        }

        _atomic_json(path, data)
        return path


# =-=-=-=-=-=-=-=-=-=-= ВАЛИДАТОР =-=-=-=-=-=-=-=-=-=-=--=
def _required_spec():
    return {
        "schema_version": ((), "<U8"),
        "timestamp_ms": (("T",), np.int64),
        "frame_idx": (("T",), np.int32),
        "body_xy": (("T", BODY_N, 2), np.float32),
        "body_conf": (("T", BODY_N), np.float32),
        "body_mask": (("T", BODY_N), np.uint8),
        "hand_xy": (("T", 2, HAND_N, 2), np.float32),
        "hand_conf": (("T", 2, HAND_N), np.float32),
        "hand_mask": (("T", 2, HAND_N), np.uint8),
        "hand_present": (("T", 2), np.uint8),
        "norm_origin_px": (("T", 2), np.float32),
        "norm_scale_px": (("T",), np.float32),
        "norm_roll_deg": (("T",), np.float32),
        "point_names": ((POINT_N,), "<U24"),
    }


def validate_session_arrays(arrays, meta):
    """Проверить массивы/паспорт и вернуть quality.json (status/score/metrics)."""
    fails, warns = [], []

    def fail(msg):
        fails.append(str(msg))

    def warn(msg):
        warns.append(str(msg))

    try:
        T = int(np.asarray(arrays["timestamp_ms"]).shape[0])
    except Exception:
        return {"status": "fail", "score": 0.0, "checks": {},
                "metrics": {}, "warnings": ["нет timestamp_ms"]}

    # 1) формы / dtype
    for key, (shape_t, dtype) in _required_spec().items():
        if key not in arrays:
            fail(f"нет ключа {key}")
            continue
        arr = np.asarray(arrays[key])
        expect = tuple(T if s == "T" else s for s in shape_t)
        if arr.shape != expect:
            fail(f"{key}: форма {arr.shape} != {expect}")
        if arr.dtype != np.dtype(dtype):
            fail(f"{key}: dtype {arr.dtype} != {np.dtype(dtype)}")

    ts = np.asarray(arrays.get("timestamp_ms", []), np.int64)
    if T < MIN_SESSION_FRAMES:
        fail(f"слишком короткая сессия: {T} < {MIN_SESSION_FRAMES} кадров")
    timestamps_ok = bool(T > 1 and np.all(np.diff(ts) > 0))
    if not timestamps_ok:
        fail("timestamp_ms не возрастает строго")
    dt = np.diff(ts) if T > 1 else np.array([0])
    if T > 1 and (dt.min() < 5 or dt.max() > MAX_FRAME_GAP_MS):
        warn(f"неравномерные таймстемпы: {dt.min()}..{dt.max()} мс")
    if np.any(np.diff(np.asarray(arrays["frame_idx"], np.int64)) < 0):
        fail("frame_idx убывает")

    # 2) NaN + маски + conf
    masks_ok = True
    for prefix in ("body", "hand"):
        xy = np.asarray(arrays[f"{prefix}_xy"])
        mask = np.asarray(arrays[f"{prefix}_mask"]).astype(bool)
        conf = np.asarray(arrays[f"{prefix}_conf"])
        finite = np.isfinite(xy).all(axis=-1)
        if not np.array_equal(finite, mask):
            fail(f"{prefix}: NaN не совпадает с маской")
            masks_ok = False
        if not np.isfinite(conf).all():
            fail(f"{prefix}_conf содержит NaN/inf")
        if np.any(conf[mask] <= 0):
            fail(f"{prefix}_conf <= 0 при mask=1")
        if np.any(conf[~mask] != 0):
            fail(f"{prefix}_conf != 0 при mask=0")

    # 3) восстановление пикселей (если в сессии есть raw_*)
    roundtrip_ok = True
    origin = np.asarray(arrays["norm_origin_px"], np.float32)
    scale = np.asarray(arrays["norm_scale_px"], np.float32)
    roll = np.asarray(arrays["norm_roll_deg"], np.float32)
    if "raw_body_xy" not in arrays or "raw_hand_xy" not in arrays:
        roundtrip_ok = True          # raw_* опциональны: проверить нечего
    else:
        try:
            body_xy = np.asarray(arrays["body_xy"], np.float32)
            raw_body = np.asarray(arrays["raw_body_xy"], np.float32)
            body_mask = np.asarray(arrays["body_mask"], bool)
            back = _denormalize_points(body_xy, origin, scale, roll)
            diff = np.abs(back[body_mask] - raw_body[body_mask])
            if diff.size and float(diff.max()) > 0.01:
                fail(f"body: обратная нормализация расходится на {float(diff.max()):.4f} px")
                roundtrip_ok = False

            hand_xy = np.asarray(arrays["hand_xy"], np.float32).reshape(T, 2 * HAND_N, 2)
            raw_hand = np.asarray(arrays["raw_hand_xy"], np.float32).reshape(T, 2 * HAND_N, 2)
            hand_mask = np.asarray(arrays["hand_mask"], bool).reshape(T, 2 * HAND_N)
            back = _denormalize_points(hand_xy, origin, scale, roll)
            diff = np.abs(back[hand_mask] - raw_hand[hand_mask])
            if diff.size and float(diff.max()) > 0.01:
                fail(f"hand: обратная нормализация расходится на {float(diff.max()):.4f} px")
                roundtrip_ok = False
        except KeyError as exc:
            fail(f"нет данных для проверки нормализации: {exc}")
            roundtrip_ok = False

    # 4) геометрия и метрики
    body_mask = np.asarray(arrays["body_mask"], bool)
    shoulder_ratio = float(np.mean(body_mask[:, 5] & body_mask[:, 6])) if T else 0.0
    wrist_elbow = body_mask[:, [7, 8, 9, 10]]
    wrist_elbow_ratio = float(np.mean(wrist_elbow.all(axis=1))) if T else 0.0
    if shoulder_ratio < 0.9:
        warn(f"плечи видны только в {shoulder_ratio:.0%} кадров")
    if wrist_elbow_ratio < 0.7:
        warn(f"локти/запястья видны только в {wrist_elbow_ratio:.0%} кадров")

    scale_med = float(np.median(scale)) if scale.size else 0.0
    if not (60.0 <= scale_med <= 500.0):
        warn(f"медиана ширины плеч {scale_med:.0f} px вне 60..500")
    roll_med = float(np.median(np.abs(roll))) if roll.size else 0.0
    if roll_med > 90.0:
        fail(f"медианный наклон плеч {roll_med:.0f}° > 90° (разворот/спина)")
    origin_src = arrays.get("origin_src")
    if origin_src is not None and np.all(np.asarray(origin_src) == 2):
        fail("плечи не найдены ни в одном кадре — нормализация недостоверна")

    raw_hand = np.asarray(arrays["raw_hand_xy"], np.float32)
    hand_present = np.asarray(arrays["hand_present"], bool)
    palm_vals = []
    for slot in (0, 1):
        sel = hand_present[:, slot]
        if not sel.any():
            continue
        k = raw_hand[sel, slot]
        ok = np.isfinite(k[:, 0]).all(axis=1) & np.isfinite(k[:, 9]).all(axis=1)
        palm = np.linalg.norm(k[ok, 9, :] - k[ok, 0, :], axis=1)
        palm_vals.extend(palm.tolist())
    palm_med = float(np.median(palm_vals)) if palm_vals else 0.0
    if palm_vals and palm_med < 8.0:
        warn(f"медиана ладони {palm_med:.1f} px < 8 (рука слишком мелкая)")

    held = np.asarray(arrays.get("hand_held", np.zeros((T, 2), np.uint8)), bool)
    present = np.asarray(arrays.get("hand_present", np.zeros((T, 2), np.uint8)), bool)
    hold_ratio = float(held.sum() / max(1, present.sum()))
    if hold_ratio > 0.2:
        warn(f"слишком много HOLD-экстраполяции: {hold_ratio:.0%}")

    # 5) паспорт и разметка
    labels_ok = True
    handedness_ok = bool(meta.get("handedness", {}).get("verified", False))
    if not handedness_ok:
        fail("handedness.verified != true — стороны рук не подтверждены")
    if meta.get("schema_version") != SCHEMA_VERSION:
        fail(f"schema_version в паспорте {meta.get('schema_version')} != {SCHEMA_VERSION}")
    if str(arrays.get("schema_version")) != SCHEMA_VERSION:
        fail(f"schema_version в npz {arrays.get('schema_version')} != {SCHEMA_VERSION}")
    if int(meta.get("frames", -1)) != T:
        fail("frames в паспорте не совпадает с числом кадров")
    duration = int(meta.get("duration_ms", 0))
    if duration <= 0:
        fail("duration_ms <= 0")
    if not meta.get("capture", {}).get("mirror") in (True, False):
        fail("capture.mirror не указан")

    labels = meta.get("labels") or []
    if not labels:
        fail("нет разметки")
        labels_ok = False
    prev_end = 0
    for seg in labels:
        try:
            start, end = int(seg["start_ms"]), int(seg["end_ms"])
        except (KeyError, TypeError, ValueError):
            fail("сегмент разметки без start_ms/end_ms")
            labels_ok = False
            continue
        if not (0 <= start < end <= duration):
            fail(f"сегмент вне длительности: {start}..{end} / {duration}")
            labels_ok = False
        if start < prev_end:
            fail("сегменты разметки перекрываются/не упорядочены")
            labels_ok = False
        prev_end = end
        if not seg.get("label"):
            fail("пустая метка в сегменте")
            labels_ok = False
        if seg.get("type") not in LABEL_TYPES:
            fail(f"неизвестный тип метки: {seg.get('type')}")
            labels_ok = False

    status = "fail" if fails else ("warn" if warns else "pass")
    score = max(0.0, 1.0 - 0.5 * len(fails) - 0.1 * len(warns))
    fps = (T - 1) * 1000.0 / duration if duration > 0 else 0.0

    quality = {
        "session_id": meta.get("session_id"),
        "status": status,
        "score": round(score, 2),
        "checks": {
            "timestamps_monotonic": timestamps_ok,
            "masks_consistent": masks_ok,
            "normalization_roundtrip": roundtrip_ok,
            "handedness_verified": handedness_ok,
            "labels_valid": labels_ok,
            "schema_ok": (meta.get("schema_version") == SCHEMA_VERSION),
        },
        "metrics": {
            "frames": T,
            "duration_ms": duration,
            "fps_measured": round(fps, 2),
            "body_valid_ratio": round(float(body_mask.mean()), 3),
            "hand_present_ratio": round(float(present.mean()), 3),
            "hold_ratio": round(hold_ratio, 3),
            "shoulder_width_px_median": round(scale_med, 2),
            "palm_px_median": round(palm_med, 2),
        },
        "warnings": warns,
        "errors": fails,
    }
    return quality


def load_session(session_dir):
    """Прочитать coords.npz + session.json + quality.json из папки сессии."""
    coords = os.path.join(session_dir, "coords.npz")
    meta_path = os.path.join(session_dir, "session.json")
    if not os.path.exists(coords):
        raise FileNotFoundError(coords)
    arrays = dict(np.load(coords, allow_pickle=False))
    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
    return arrays, meta


def validate_session_dir(session_dir, write=True):
    """Прогнать валидатор по уже записанной сессии; при write обновить quality."""
    arrays, meta = load_session(session_dir)
    quality = validate_session_arrays(arrays, meta)
    if write:
        quality_path = os.path.join(session_dir, "quality.json")
        _atomic_json(quality_path, quality)
        meta_path = os.path.join(session_dir, "session.json")
        if meta:
            meta["quality"] = {"status": quality["status"], "score": quality["score"],
                               "warnings": quality["warnings"][:10]}
            _atomic_json(meta_path, meta)
    return quality


# =-=-=-=-=-=-=-=-=-=-= СИНТЕТИЧЕСКИЙ САМОТЕСТ =-=-=-=-=-=-=-=-=-=-=--=
def _synth_skeleton(shoulder_w, cx, cy):
    """Правдоподобный верх тела: плечи, локти, запястья, голова."""
    pts = np.zeros((BODY_N, 3), np.float32)
    pts[:, 2] = 0.0
    pts[0] = (cx, cy - 0.55 * shoulder_w, 0.95)              # nose
    pts[1] = (cx - 0.18 * shoulder_w, cy - 0.62 * shoulder_w, 0.9)
    pts[2] = (cx + 0.18 * shoulder_w, cy - 0.62 * shoulder_w, 0.9)
    pts[3] = (cx - 0.45 * shoulder_w, cy - 0.6 * shoulder_w, 0.8)
    pts[4] = (cx + 0.45 * shoulder_w, cy - 0.6 * shoulder_w, 0.8)
    pts[5] = (cx - 0.5 * shoulder_w, cy, 0.95)               # shoulders
    pts[6] = (cx + 0.5 * shoulder_w, cy, 0.95)
    pts[7] = (cx - 0.75 * shoulder_w, cy + 0.55 * shoulder_w, 0.9)
    pts[8] = (cx + 0.75 * shoulder_w, cy + 0.55 * shoulder_w, 0.9)
    pts[9] = (cx - 0.95 * shoulder_w, cy + 0.95 * shoulder_w, 0.9)
    pts[10] = (cx + 0.95 * shoulder_w, cy + 0.95 * shoulder_w, 0.9)
    pts[11] = (cx - 0.3 * shoulder_w, cy + 1.2 * shoulder_w, 0.6)
    pts[12] = (cx + 0.3 * shoulder_w, cy + 1.2 * shoulder_w, 0.6)
    return pts


def _synth_hand(wrist, palm, label, phase):
    """21 точка кисти вокруг запястья (пальцы веером, немного двигаются)."""
    wrist = np.asarray(wrist, np.float32)
    pts = np.zeros((HAND_N, 3), np.float32)
    pts[:, 2] = 1.0
    pts[0, :2] = wrist
    # основание ладони (MCP) + фаланги для 5 пальцев
    offsets = [(0.10, -0.95), (0.10, -0.55), (0.0, -0.50), (-0.12, -0.55), (-0.22, -0.62)]
    for finger, (ox, oy) in enumerate(offsets):
        base = finger * 4 + 1
        for j in range(4):
            k = 0.75 + 0.08 * j + 0.05 * math.sin(phase + finger)
            pts[base + j, 0] = wrist[0] + palm * (ox * k + 0.02 * j)
            pts[base + j, 1] = wrist[1] + palm * (oy * k + 0.32 * j)
    return {"kpts": pts, "label": label, "conf": 0.9, "score": 0.9,
            "src": "MP", "visible": True}


def run_selftest(out_dir=None, verbose=True):
    """Сгенерировать синтетическую сессию, сохранить, проверить и вернуть quality."""
    if out_dir is None:
        out_dir = tempfile.mkdtemp(prefix="coords_selftest_")
    dataset_dir = os.path.join(out_dir, "dataset")
    person = "selftest"
    T = 90
    fps = 30.0
    h, w = 540, 960
    shoulder_w = 140.0
    cx, cy = 480.0, 210.0

    rec = CoordRecorder(
        dataset_dir=dataset_dir, person=person, dominant_hand="right",
        split="train", dataset_id="rsl_selftest_v0",
        app_info={"name": "coords_recorder.py", "version": SCHEMA_VERSION,
                  "git_commit": "selftest"},
        models={}, processing={"pose_every": 2, "yolo_every": 3},
        notes="synthetic selftest")
    session_dir = rec.start((h, w, 3), label="ТЕСТ", label_type="word",
                            source="0", fps_nominal=fps)

    for i in range(T):
        # первые 60 кадров тело найдено, потом пропадает (проверяем маски)
        body = _synth_skeleton(shoulder_w, cx, cy) if i < 60 else None
        amp = 35.0
        left_wrist = (cx - 0.95 * shoulder_w, cy + 0.95 * shoulder_w + 0.1 * amp
                      * math.sin(2 * math.pi * i / T))
        right_wrist = (cx + 0.95 * shoulder_w + amp * math.sin(2 * math.pi * i / T),
                       cy + 0.95 * shoulder_w + 0.3 * amp
                       * math.cos(2 * math.pi * i / T))
        hands = []
        if i < 80:
            hands.append(_synth_hand(left_wrist, 40.0, "LEFT", 2 * math.pi * i / T))
        hands.append(_synth_hand(right_wrist, 40.0, "RIGHT", 2 * math.pi * i / T))
        rec.add(i, timestamp=rec.t0 + i / fps, body=body, hands=hands,
                brightness=128.0 + 10.0 * math.sin(i / 10.0))

    info = rec.stop()
    if info is None:
        raise RuntimeError("selftest: сессия не сохранилась")

    quality = info["quality"]
    arrays, meta = load_session(session_dir)

    # базовые проверки стандарта
    checks = {
        "status_not_fail": quality["status"] != "fail",
        "keys": all(k in arrays for k in _required_spec()),
        "points_59": arrays["point_names"].shape == (POINT_N,),
        "frames": arrays["timestamp_ms"].shape[0] == T,
        "dataset_json": os.path.exists(os.path.join(dataset_dir, "dataset.json")),
        "session_json": os.path.exists(os.path.join(session_dir, "session.json")),
    }
    failed = [k for k, v in checks.items() if not v]
    if verbose:
        print("selftest: сессия:", session_dir)
        print("selftest: статус:", quality["status"], "score:", quality["score"],
              "warnings:", len(quality["warnings"]))
        for k, v in checks.items():
            print(f"  {'OK ' if v else 'FAIL'} {k}")
    if failed:
        raise AssertionError(f"selftest не прошёл: {failed}")
    return quality


# =-=-=-=-=-=-=-=-=-=-= CLI =-=-=-=-=-=-=-=-=-=-=--=
def _print_dataset_info(dataset_dir):
    path = os.path.join(dataset_dir, "dataset.json")
    if not os.path.exists(path):
        print("dataset.json не найден:", path)
        return 1
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    print(json.dumps({"dataset_id": data.get("dataset_id"),
                      "classes": data.get("classes"),
                      "stats": data.get("stats"),
                      "splits": data.get("splits")},
                     ensure_ascii=False, indent=2))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Запись координат скелета РЖЯ (стандарт README_КООРДИНАТЫ.md)")
    parser.add_argument("--selftest", action="store_true",
                        help="сгенерировать синтетическую сессию и проверить запись")
    parser.add_argument("--out", default=None,
                        help="папка для selftest (по умолчанию временная)")
    parser.add_argument("--validate", metavar="SESSION_DIR", default=None,
                        help="перепроверить сохранённую сессию")
    parser.add_argument("--dataset-info", metavar="DATASET_DIR", default=None,
                        help="показать статистику dataset.json")
    args = parser.parse_args(argv)

    if args.selftest:
        quality = run_selftest(args.out)
        return 0 if quality["status"] != "fail" else 1
    if args.validate:
        quality = validate_session_dir(args.validate)
        print(json.dumps({"status": quality["status"], "score": quality["score"],
                          "warnings": quality["warnings"],
                          "errors": quality["errors"]},
                         ensure_ascii=False, indent=2))
        return 0 if quality["status"] != "fail" else 1
    if args.dataset_info:
        return _print_dataset_info(args.dataset_info)
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
