# -*- coding: utf-8 -*-
"""Сбор кропов для классификатора «рука / не рука» (защита от лица).

Положительные примеры: кропы кистей из Bukva (бокс по лэндмаркам MediaPipe).
Отрицательные: кропы лиц (MediaPipe FaceDetector) на кадрах, где рука не найдена.

Результат: data/hand_crops/train.npz и val.npz (по видео, без утечки).

Запуск:
    python tools/build_hand_crops.py --videos 300
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pose_hands as ph  # noqa: E402

DATA = os.path.join(ROOT, "data", "bukva_dactyl")
VIDEOS = os.path.join(ROOT, "data", "bukva", "trimmed")
OUT = os.path.join(ROOT, "data", "hand_crops")
SIZE = 64
MAX_PER_VIDEO_POS = 6
MAX_PER_VIDEO_NEG = 12


def crop_square(frame, box, margin=0.25):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    cw, ch = x2 - x1, y2 - y1
    side = max(cw, ch) * (1.0 + 2 * margin)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    x1 = int(max(0, cx - side / 2)); y1 = int(max(0, cy - side / 2))
    x2 = int(min(w, cx + side / 2)); y2 = int(min(h, cy + side / 2))
    if x2 - x1 < 16 or y2 - y1 < 16:
        return None
    return cv2.resize(frame[y1:y2, x1:x2], (SIZE, SIZE))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Кропы рук/лиц для классификатора")
    ap.add_argument("--videos", type=int, default=300)
    args = ap.parse_args(argv)

    os.makedirs(OUT, exist_ok=True)
    meta_path = os.path.join(DATA, "metadata.csv")
    import csv
    rows = list(csv.DictReader(open(meta_path, encoding="utf-8")))
    rows = [r for r in rows if os.path.exists(os.path.join(VIDEOS, r["attachment_id"] + ".mp4"))]
    rows = rows[:args.videos]
    print(f"видео: {len(rows)}")

    # делим по attachment_id: 80% train / 20% val
    ids = [r["attachment_id"] for r in rows]
    rng = np.random.default_rng(42)
    rng.shuffle(ids)
    n_val = max(1, round(len(ids) * 0.2))
    val_ids = set(ids[:n_val])

    pos_tr, neg_tr, pos_va, neg_va = [], [], [], []
    n_done = 0
    for row in rows:
        vid = row["attachment_id"]
        npz_path = os.path.join(ROOT, row["path"])
        if not os.path.exists(npz_path):
            continue
        z = np.load(npz_path)
        hands, mask = z["hands"], z["mask"]
        cap = cv2.VideoCapture(os.path.join(VIDEOS, vid + ".mp4"))
        if not cap.isOpened():
            continue
        is_val = vid in val_ids
        pos_out = pos_va if is_val else pos_tr
        neg_out = neg_va if is_val else neg_tr
        t = 0
        pos_n = neg_n = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if t >= hands.shape[0]:
                break
            if t % 4 == 0:
                # положительные: если рука видна
                for slot in (0, 1):
                    if pos_n >= MAX_PER_VIDEO_POS or mask[t, slot] < 0.5:
                        continue
                    xy = hands[t, slot, :, :2]
                    if not np.isfinite(xy).all():
                        continue
                    box = (float(xy[:, 0].min()), float(xy[:, 1].min()),
                           float(xy[:, 0].max()), float(xy[:, 1].max()))
                    crop = crop_square(frame, box)
                    if crop is not None:
                        pos_out.append(crop)
                        pos_n += 1
                # отрицательные: лица и фон (вне бокса руки) даже если рука в кадре
                if neg_n < MAX_PER_VIDEO_NEG:
                    hand_boxes = []
                    for slot in (0, 1):
                        if mask[t, slot] > 0.5:
                            xy = hands[t, slot, :, :2]
                            if np.isfinite(xy).all():
                                hand_boxes.append((float(xy[:, 0].min()), float(xy[:, 1].min()),
                                                   float(xy[:, 0].max()), float(xy[:, 1].max())))
                    faces = ph.detect_faces(frame)
                    for fbox in faces:
                        # пропускаем лицо, если оно перекрывает руку
                        overlap = False
                        for hb in hand_boxes:
                            if (min(fbox[2], hb[2]) > max(fbox[0], hb[0])
                                    and min(fbox[3], hb[3]) > max(fbox[1], hb[1])):
                                overlap = True
                        if overlap:
                            continue
                        crop = crop_square(frame, fbox, margin=0.15)
                        if crop is not None:
                            neg_out.append(crop)
                            neg_n += 1
                            break
                    # фон: случайный кроп из угла кадра, не пересекающий руку
                    if neg_n < MAX_PER_VIDEO_NEG and frame.shape[0] > 200:
                        h_, w_ = frame.shape[:2]
                        side = int(min(h_, w_) * 0.25)
                        for (bx, by) in ((0, 0), (w_ - side, 0), (0, h_ - side)):
                            hb_hit = any(min(bx + side, hb[2]) > max(bx, hb[0])
                                         and min(by + side, hb[3]) > max(by, hb[1])
                                         for hb in hand_boxes)
                            if hb_hit:
                                continue
                            crop = cv2.resize(frame[by:by + side, bx:bx + side], (SIZE, SIZE))
                            neg_out.append(crop)
                            neg_n += 1
                            break
            t += 1
        cap.release()
        n_done += 1
        if n_done % 25 == 0:
            print(f"  {n_done}/{len(rows)} | pos {len(pos_tr)}+{len(pos_va)} "
                  f"| neg {len(neg_tr)}+{len(neg_va)}")

    def save(name, pos, neg):
        if not pos or not neg:
            print(f"[!] {name}: мало данных pos={len(pos)} neg={len(neg)}")
            return
        p = np.stack(pos).astype(np.uint8)
        n = np.stack(neg).astype(np.uint8)
        np.savez_compressed(os.path.join(OUT, name + ".npz"), pos=p, neg=n)
        print(f"{name}: {len(p)} рук, {len(n)} лиц -> {name}.npz")

    save("train", pos_tr, neg_tr)
    save("val", pos_va, neg_va)
    with open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"videos": len(rows), "val_ids": sorted(val_ids), "size": SIZE},
                  f, ensure_ascii=False, indent=1)
    print("готово:", OUT)


if __name__ == "__main__":
    main()
