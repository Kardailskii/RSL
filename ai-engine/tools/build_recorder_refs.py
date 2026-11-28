"""Коллажи 2x2 для переносимого рекордера (refs/words и refs/letters)."""

import argparse
import csv
import os
import random
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_FFMPEG = r"C:\Users\Kardailskii\.local\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe"
REF_WORDS = os.path.join(ROOT, "data", "reference_words", "clips")
BUKVA_META = os.path.join(ROOT, "data", "bukva_dactyl", "metadata.csv")
BUKVA_VID = os.path.join(ROOT, "data", "bukva", "trimmed")
TILE_W, TILE_H, SECONDS = 360, 640, 3.5


def ffmpeg_path():
    p = shutil.which("ffmpeg")
    if p:
        return p
    return DEFAULT_FFMPEG if os.path.exists(DEFAULT_FFMPEG) else None


def collage(ffmpeg, clips, out_path):
    if len(clips) < 4:
        return False
    filters = []
    for i in range(4):
        filters.append(
            f"[{i}:v]fps=25,scale={TILE_W}:{TILE_H}:force_original_aspect_ratio=decrease,"
            f"pad={TILE_W}:{TILE_H}:(ow-iw)/2:(oh-ih)/2,setsar=1,"
            f"tpad=stop_mode=clone:stop_duration={SECONDS + 1},trim=duration={SECONDS}[v{i}]"
        )
    filters.append("[v0][v1]hstack=inputs=2[top]")
    filters.append("[v2][v3]hstack=inputs=2[bot]")
    filters.append("[top][bot]vstack=inputs=2[out]")
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error"]
    for c in clips[:4]:
        cmd += ["-i", c]
    cmd += ["-filter_complex", ";".join(filters), "-map", "[out]",
            "-c:v", "libx264", "-crf", "26", "-preset", "veryfast",
            "-pix_fmt", "yuv420p", "-t", str(SECONDS), out_path]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        print("  ffmpeg error:", (r.stderr or "")[-300:])
        return False
    return os.path.exists(out_path) and os.path.getsize(out_path) > 1000


def word_tasks():
    tasks = []
    if not os.path.isdir(REF_WORDS):
        return tasks
    for word in sorted(os.listdir(REF_WORDS)):
        d = os.path.join(REF_WORDS, word)
        if not os.path.isdir(d):
            continue
        clips = [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(".mp4")]
        if len(clips) >= 4:
            random.Random(hash(word) & 0xFFFF).shuffle(clips)
            tasks.append((word, clips[:4]))
    return tasks


def letter_tasks(per_letter=4):
    if not (os.path.exists(BUKVA_META) and os.path.isdir(BUKVA_VID)):
        return []
    rows = list(csv.DictReader(open(BUKVA_META, encoding="utf-8")))
    by = {}
    for r in rows:
        if r["train"] != "True":
            continue
        p = os.path.join(BUKVA_VID, r["attachment_id"] + ".mp4")
        if os.path.exists(p):
            by.setdefault(r["label"], []).append(p)
    tasks = []
    for label in sorted(by):
        clips = by[label]
        random.Random(hash(label) & 0xFFFF).shuffle(clips)
        if len(clips) >= per_letter:
            tasks.append((label, clips[:per_letter]))
    return tasks


def run(tasks, ffmpeg, out_dir, workers=4):
    os.makedirs(out_dir, exist_ok=True)
    ok = 0

    def one(t):
        label, clips = t
        path = os.path.join(out_dir, label + ".mp4")
        if os.path.exists(path) and os.path.getsize(path) > 1000:
            return True
        return collage(ffmpeg, clips, path)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(one, tasks):
            ok += bool(res)
    print(f"{out_dir}: {ok}/{len(tasks)}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "dist", "RSLRecorder", "refs"))
    ap.add_argument("--only", default="all", choices=("words", "letters", "all"))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    ff = ffmpeg_path()
    if not ff:
        print("ffmpeg не найден")
        return 2
    total = 0
    if args.only in ("words", "all"):
        total += run(word_tasks(), ff, os.path.join(args.out, "words"), args.workers)
    if args.only in ("letters", "all"):
        total += run(letter_tasks(), ff, os.path.join(args.out, "letters"), args.workers)
    print("всего:", total)
    return 0 if total else 1


if __name__ == "__main__":
    raise SystemExit(main())
