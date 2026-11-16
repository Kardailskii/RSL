# -*- coding: utf-8 -*-
"""Bukva (видео) -> keypoints-датасет для классификатора букв.

Читает data/bukva/trimmed/*.mp4 и data/bukva/annotations.tsv, прогоняет кадры
через MediaPipe HandLandmarker и сохраняет тот же формат, что у Slovo:
    data/bukva_dactyl/<id>.npz   -> hands (T,2,21,3), mask (T,2)
    data/bukva_dactyl/metadata.csv, labels.json, splits.json

Запуск:
    python tools/bukva_to_dataset.py            # все скачанные видео
    python tools/bukva_to_dataset.py --limit 50 # только первые 50
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import letter_features as lf  # noqa: E402

BUKVA_DIR = os.path.join(ROOT, "data", "bukva")
ANN = os.path.join(BUKVA_DIR, "annotations.tsv")
VIDEOS = os.path.join(BUKVA_DIR, "trimmed")
OUT = os.path.join(ROOT, "data", "bukva_dactyl")
TASK = os.path.join(ROOT, "models", "hand_landmarker.task")
SLOVO_LABELS = os.path.join(ROOT, "data", "slovo_dactyl", "labels.json")
MP_CONF = 0.30


def load_annotations():
    rows = {}
    with open(ANN, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            rows[r["attachment_id"]] = r
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description="Bukva видео -> keypoints-датасет")
    ap.add_argument("--limit", type=int, default=0, help="ограничить число видео")
    args = ap.parse_args(argv)

    os.makedirs(OUT, exist_ok=True)
    with open(SLOVO_LABELS, encoding="utf-8") as f:
        raw = json.load(f)
    letters = [raw[str(i)] for i in range(len(raw))]
    letter_to_id = {ch: i for i, ch in enumerate(letters)}
    with open(os.path.join(OUT, "labels.json"), "w", encoding="utf-8") as f:
        json.dump({str(i): ch for i, ch in enumerate(letters)}, f, ensure_ascii=False, indent=1)

    ann = load_annotations()
    if not os.path.isdir(VIDEOS):
        raise SystemExit("нет папки с видео: " + VIDEOS)
    files = sorted(os.listdir(VIDEOS))
    if args.limit:
        files = files[:args.limit]
    print(f"видео: {len(files)} | аннотаций: {len(ann)} | классов: {len(letters)}")

    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=TASK),
        num_hands=1,
        min_hand_detection_confidence=MP_CONF,
    )
    landmarker = mp_vision.HandLandmarker.create_from_options(options)

    meta_rows = []
    skipped = collections.Counter()
    for n, fname in enumerate(files, 1):
        vid = os.path.splitext(fname)[0]
        row = ann.get(vid)
        if row is None:
            skipped["нет в аннотациях"] += 1
            continue
        label = row["text"].strip()
        if label not in letter_to_id:
            skipped["не буква"] += 1
            continue
        out_npz = os.path.join(OUT, vid + ".npz")
        if os.path.exists(out_npz):
            z = np.load(out_npz)
            hand_ratio = float(z["mask"].max(axis=1).mean())
        else:
            cap = cv2.VideoCapture(os.path.join(VIDEOS, fname))
            if not cap.isOpened():
                skipped["не открылось"] += 1
                continue
            hands, mask = [], []
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB,
                                  data=np.ascontiguousarray(rgb))
                res = landmarker.detect(mp_img)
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
                skipped["нет кадров"] += 1
                continue
            hands = np.stack(hands)
            mask = np.stack(mask)
            hand_ratio = float(mask.max(axis=1).mean())
            np.savez_compressed(out_npz, hands=hands, mask=mask)

        meta_rows.append({
            "attachment_id": vid,
            "label": label,
            "label_id": letter_to_id[label],
            "user_id": row["user_id"],
            "train": row["train"],
            "T": int(np.load(out_npz)["hands"].shape[0]),
            "width": int(row["width"]),
            "height": int(row["height"]),
            "hand_ratio": f"{hand_ratio:.3f}",
            "path": os.path.relpath(out_npz, ROOT),
        })
        if n % 10 == 0 or n == len(files):
            print(f"  {n}/{len(files)} | сохранено {len(meta_rows)} | "
                  f"пропущено {dict(skipped)}")

    before = len(meta_rows)
    meta_rows = [r for r in meta_rows if float(r["hand_ratio"]) >= 0.40 and int(r["T"]) >= 8]
    print(f"отбраковано плохих записей: {before - len(meta_rows)}")
    if meta_rows:
        with open(os.path.join(OUT, "metadata.csv"), "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(meta_rows[0].keys()))
            wr.writeheader()
            wr.writerows(meta_rows)
        # signer-disjoint split фиксируем ОДИН РАЗ: тестовые люди не меняются,
        # новые исполнители всегда идут в train — иначе метрики не сравнимы между версиями
        split_path = os.path.join(OUT, "splits.json")
        if os.path.exists(split_path):
            with open(split_path, encoding="utf-8") as f:
                test_users = sorted(set(json.load(f)["test_users"]))
            print(f"сплит заморожен: {len(test_users)} тестовых исполнителей")
        else:
            users = sorted({r["user_id"] for r in meta_rows})
            rng = np.random.default_rng(42)
            rng.shuffle(users)
            n_test = max(1, round(len(users) * 0.2))
            test_users = sorted(users[:n_test])
        test_users = [u for u in test_users if u in {r["user_id"] for r in meta_rows}]
        with open(split_path, "w", encoding="utf-8") as f:
            json.dump({"test_users": test_users,
                       "note": "signer-disjoint, заморожен после первого построения"},
                      f, ensure_ascii=False, indent=1)
        print(f"\nготово: {len(meta_rows)} клипов | классов "
              f"{len({r['label'] for r in meta_rows})} | исполнителей "
              f"{len({r['user_id'] for r in meta_rows})} | test-людей {len(test_users)}")
        print("датасет:", os.path.relpath(OUT, ROOT))
    else:
        print("\nничего не сохранено")
    landmarker.close()


if __name__ == "__main__":
    main()
