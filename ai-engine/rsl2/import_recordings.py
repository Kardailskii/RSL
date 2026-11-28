"""Импорт записей рекордера: видео -> скелеты npz (+ metadata.csv).

Запуск:
  python -m rsl2.import_recordings path/to/session.zip --out data/custom/words
  python -m rsl2.import_recordings path/to/session_dir --out data/custom/letters --dry-run
"""

import argparse
import csv
import os
import re
import shutil
import sys
import tempfile
import zipfile

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME_RE = re.compile(r"^(?P<label>.+)_(?P<rep>\d{2})$")
META_FIELDS = ["id", "label", "user_id", "split", "fold", "T", "width", "height",
               "hand_ratio", "body_ratio", "face_ratio", "path", "source"]


def session_dir(path):
    if os.path.isdir(path):
        return path, None
    tmp = tempfile.mkdtemp(prefix="rsl_session_")
    with zipfile.ZipFile(path) as z:
        z.extractall(tmp)
    for root, dirs, files in os.walk(tmp):
        if "session.json" in files and "videos" in dirs:
            return root, tmp
    return tmp, tmp


def parse_name(fn):
    stem = os.path.splitext(fn)[0]
    m = NAME_RE.match(stem)
    if not m:
        return stem, 0
    return m.group("label"), int(m.group("rep"))


def read_meta(sdir):
    import json
    p = os.path.join(sdir, "session.json")
    if not os.path.exists(p):
        return {}
    try:
        with open(p, encoding="utf-8-sig") as f:
            return json.load(f)
    except Exception:
        return {}


def videos(sdir):
    d = os.path.join(sdir, "videos")
    if not os.path.isdir(d):
        return []
    return [os.path.join(d, f) for f in sorted(os.listdir(d))
            if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))]


def extract(path, capture, pt):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    hands, world, present, body, bp, face, fm = [], [], [], [], [], [], []
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        st = capture.step(frame)
        hands.append(st["hands"])
        world.append(st["world"])
        present.append(st["present"])
        body.append(st["body"])
        bp.append(float(st["body_present"]))
        if st["face"] is not None:
            face.append(pt.face_features(st["face"]))
            fm.append(1.0)
        else:
            face.append(np.zeros(pt.FACE_FEAT_DIM, np.float32))
            fm.append(0.0)
    cap.release()
    if len(hands) < 10:
        return None
    hands = np.asarray(hands, np.float32)
    present = np.asarray(present, np.float32)
    hand_ratio = float(np.mean(present.max(axis=1) > 0.5))
    if hand_ratio < 0.4:
        return None
    return {
        "hands": hands,
        "world": np.asarray(world, np.float32),
        "present": present,
        "body": np.asarray(body, np.float32),
        "body_present": np.asarray(bp, np.float32),
        "face": np.asarray(face, np.float32),
        "face_mask": np.asarray(fm, np.float32),
        "width": w, "height": h,
        "hand_ratio": hand_ratio,
        "body_ratio": float(np.mean(np.asarray(bp) > 0.5)),
        "face_ratio": float(np.mean(np.asarray(fm) > 0.5)),
    }


def write_meta(path, rows):
    old = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            old = [r for r in csv.DictReader(f) if r.get("id") not in {x["id"] for x in rows}]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, META_FIELDS)
        w.writeheader()
        for r in old + rows:
            w.writerow({k: r.get(k, "") for k in META_FIELDS})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="session.zip или папка сессии")
    ap.add_argument("--out", required=True, help="каталог для npz")
    ap.add_argument("--delete-video", action="store_true")
    ap.add_argument("--delete-zip", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--min-hand", type=float, default=0.4)
    args = ap.parse_args(argv)

    sdir, tmp = session_dir(args.path)
    meta = read_meta(sdir)
    name = str(meta.get("name") or "signer")
    signer = "signer_" + re.sub(r"[^0-9A-Za-zА-Яа-я_\\-]", "_", name)
    files = videos(sdir)
    if not files:
        print("нет видео в сессии")
        return 2
    print(f"сессия: {name} ({signer}), видео: {len(files)}")

    plan = [(p, *parse_name(os.path.basename(p))) for p in files]
    if args.dry_run:
        labels = sorted({lab for _p, lab, _r in plan})
        print("жестов:", len(labels), "повторов:", len(plan))
        print("например:", plan[:5])
        return 0

    from rsl2.capture2 import PersonCapture
    import pose_tokens as pt

    os.makedirs(args.out, exist_ok=True)
    cap = PersonCapture()
    rows, skipped = [], []
    for path, label, rep in plan:
        data = extract(path, cap, pt)
        if data is None:
            skipped.append(os.path.basename(path))
            continue
        vid = f"{signer}_{label}_{rep:02d}"
        npz = os.path.join(args.out, vid + ".npz")
        np.savez_compressed(
            npz, hands=data["hands"], world=data["world"], present=data["present"],
            body=data["body"], body_present=data["body_present"],
            face=data["face"], face_mask=data["face_mask"],
            width=data["width"], height=data["height"],
            label=label, split="train")
        rows.append({
            "id": vid, "label": label, "user_id": signer, "split": "train",
            "fold": 0, "T": len(data["hands"]), "width": data["width"],
            "height": data["height"], "hand_ratio": round(data["hand_ratio"], 3),
            "body_ratio": round(data["body_ratio"], 3),
            "face_ratio": round(data["face_ratio"], 3),
            "path": os.path.relpath(npz, ROOT), "source": "recorder",
        })
    write_meta(os.path.join(args.out, "metadata.csv"), rows)
    if args.delete_video:
        shutil.rmtree(os.path.join(sdir, "videos"), ignore_errors=True)
    if args.delete_zip and tmp is None and os.path.isfile(args.path):
        os.remove(args.path)
    if tmp:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"импортировано: {len(rows)}, пропущено: {len(skipped)}")
    if skipped:
        print("пропущены:", ", ".join(skipped[:10]))
    return 0 if rows else 1


if __name__ == "__main__":
    sys.path.insert(0, ROOT)
    raise SystemExit(main())
