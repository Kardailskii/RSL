# -*- coding: utf-8 -*-
"""Параллельная версия bukva_to_dataset.py (6 процессов).

Логика идентична оригиналу: те же признаки, фильтр hand_ratio >= 0.40,
T >= 8, тот же формат metadata.csv и замороженный splits.json.
Разница только в распараллеливании по видео.
"""
from __future__ import annotations

import collections
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUKVA_DIR = os.path.join(ROOT, "data", "bukva")
ANN = os.path.join(BUKVA_DIR, "annotations.tsv")
VIDEOS = os.path.join(BUKVA_DIR, "trimmed")
OUT = os.path.join(ROOT, "data", "bukva_dactyl")
TASK = os.path.join(ROOT, "models", "hand_landmarker.task")
SLOVO_LABELS = os.path.join(ROOT, "data", "slovo_dactyl", "labels.json")
MP_CONF = 0.30
WORKERS = 6

_lm = None
_ann = None
_letter_to_id = None


def _init(task_path, ann_path, letters):
    global _lm, _ann, _letter_to_id
    import cv2  # noqa: F401
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    _ann = {}
    with open(ann_path, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            _ann[r["attachment_id"]] = r
    _letter_to_id = {ch: i for i, ch in enumerate(letters)}
    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=task_path),
        num_hands=1,
        min_hand_detection_confidence=MP_CONF,
    )
    _lm = mp_vision.HandLandmarker.create_from_options(options)


def _process(fname):
    import cv2
    import numpy as np
    import mediapipe as mp

    vid = os.path.splitext(fname)[0]
    row = _ann.get(vid)
    if row is None:
        return ("skip", "нет в аннотациях", None)
    label = row["text"].strip()
    if label not in _letter_to_id:
        return ("skip", "не буква", None)

    out_npz = os.path.join(OUT, vid + ".npz")
    if os.path.exists(out_npz):
        z = np.load(out_npz)
        hand_ratio = float(z["mask"].max(axis=1).mean())
        t = int(z["hands"].shape[0])
    else:
        cap = cv2.VideoCapture(os.path.join(VIDEOS, fname))
        if not cap.isOpened():
            return ("skip", "не открылось", None)
        hands, mask = [], []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB,
                              data=np.ascontiguousarray(rgb))
            res = _lm.detect(mp_img)
            hp = np.zeros((2, 21, 3), np.float32)
            hm = np.zeros(2, np.float32)
            if res.hand_landmarks:
                lm = res.hand_landmarks[0]
                hp[0] = [[p.x * w, p.y * h, p.z * w] for p in lm]
                hm[0] = 1.0
            hands.append(hp)
            mask.append(hm)
        cap.release()
        if not hands:
            return ("skip", "нет кадров", None)
        hands = np.stack(hands)
        mask = np.stack(mask)
        hand_ratio = float(mask.max(axis=1).mean())
        np.savez_compressed(out_npz, hands=hands, mask=mask)
        t = int(hands.shape[0])

    meta = {
        "attachment_id": vid,
        "label": label,
        "label_id": _letter_to_id[label],
        "user_id": row["user_id"],
        "train": row["train"],
        "T": t,
        "width": int(row["width"]),
        "height": int(row["height"]),
        "hand_ratio": f"{hand_ratio:.3f}",
        "path": os.path.relpath(out_npz, ROOT),
    }
    return ("ok", None, meta)


def main():
    os.makedirs(OUT, exist_ok=True)
    with open(SLOVO_LABELS, encoding="utf-8") as f:
        raw = json.load(f)
    letters = [raw[str(i)] for i in range(len(raw))]
    with open(os.path.join(OUT, "labels.json"), "w", encoding="utf-8") as f:
        json.dump({str(i): ch for i, ch in enumerate(letters)}, f,
                  ensure_ascii=False, indent=1)

    files = sorted(f for f in os.listdir(VIDEOS) if f.lower().endswith(".mp4"))
    print(f"видео: {len(files)} | воркеров: {WORKERS}", flush=True)

    meta_rows = []
    skipped = collections.Counter()
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=_init,
                             initargs=(TASK, ANN, letters)) as ex:
        for i, (status, reason, meta) in enumerate(
                ex.map(_process, files, chunksize=4), 1):
            if status == "ok":
                meta_rows.append(meta)
            else:
                skipped[reason] += 1
            if i % 200 == 0 or i == len(files):
                el = time.time() - t0
                rate = i / max(el, 1e-6)
                eta = (len(files) - i) / max(rate, 1e-6) / 60
                print(f"  {i}/{len(files)} | сохранено {len(meta_rows)} | "
                      f"{rate:.1f} видео/с | осталось ~{eta:.0f} мин | "
                      f"пропущено {dict(skipped)}", flush=True)

    before = len(meta_rows)
    meta_rows = [r for r in meta_rows
                 if float(r["hand_ratio"]) >= 0.40 and int(r["T"]) >= 8]
    print(f"\nотбраковано плохих записей: {before - len(meta_rows)}", flush=True)

    if not meta_rows:
        raise SystemExit("ничего не сохранено")

    with open(os.path.join(OUT, "metadata.csv"), "w", newline="",
              encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(meta_rows[0].keys()))
        wr.writeheader()
        wr.writerows(meta_rows)

    split_path = os.path.join(OUT, "splits.json")
    if os.path.exists(split_path):
        with open(split_path, encoding="utf-8") as f:
            test_users = sorted(set(json.load(f)["test_users"]))
        print(f"сплит заморожен: {len(test_users)} тестовых исполнителей")
    else:
        import numpy as np
        users = sorted({r["user_id"] for r in meta_rows})
        rng = np.random.default_rng(42)
        rng.shuffle(users)
        test_users = sorted(users[:max(1, round(len(users) * 0.2))])
    test_users = [u for u in test_users
                  if u in {r["user_id"] for r in meta_rows}]
    with open(split_path, "w", encoding="utf-8") as f:
        json.dump({"test_users": test_users,
                   "note": "signer-disjoint, заморожен после первого построения"},
                  f, ensure_ascii=False, indent=1)

    print(f"\nготово: {len(meta_rows)} клипов | классов "
          f"{len({r['label'] for r in meta_rows})} | исполнителей "
          f"{len({r['user_id'] for r in meta_rows})} | test-людей {len(test_users)}")
    print("датасет:", os.path.relpath(OUT, ROOT))


if __name__ == "__main__":
    sys.exit(main())
