# -*- coding: utf-8 -*-
"""Скачать Slovo Full Landmarks (hands + pose + face) с Hugging Face.

Датасет: karinversan/slovo-full-landmarks, ~8.94 ГБ parquet.
Это не 16 ГБ видео: body и face уже извлечены MediaPipe Holistic.
Запуск:
    python tools/download_slovo_landmarks.py
"""
from __future__ import annotations

import argparse
import os
import shutil

from huggingface_hub import snapshot_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(ROOT, "data", "raw", "slovo_full_landmarks")
REPO = "karinversan/slovo-full-landmarks"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--min-free-gb", type=float, default=12.0)
    args = ap.parse_args(argv)

    out_abs = os.path.abspath(args.out)
    probe = out_abs
    while not os.path.exists(probe):
        probe = os.path.dirname(probe)
    free = shutil.disk_usage(probe).free / 1e9
    print(f"свободно: {free:.1f} ГБ | нужно: {args.min_free_gb:.1f} ГБ")
    if free < args.min_free_gb:
        raise SystemExit("недостаточно места на диске")

    os.makedirs(args.out, exist_ok=True)
    print("скачиваю", args.repo, "->", args.out)
    path = snapshot_download(
        repo_id=args.repo,
        repo_type="dataset",
        local_dir=args.out,
        allow_patterns=["data/*", "manifests/*", "meta/*"],
        max_workers=8,
        resume_download=True,
    )
    print("готово:", path)
    total = 0
    for base, _dirs, files in os.walk(path):
        for name in files:
            total += os.path.getsize(os.path.join(base, name))
    print(f"размер: {total / 1e9:.2f} ГБ")


if __name__ == "__main__":
    main()
