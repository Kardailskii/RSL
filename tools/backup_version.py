# -*- coding: utf-8 -*-
"""Снимок текущей версии проекта в backup/version_<дата>_<время>.

Копирует:
  - все файлы, отслеживаемые git;
  - ai-engine/models (веса, локальные);
  - ai-engine/docs;
  - ai-engine/dataset (сессии рекордера);
  - маленькие метаданные датасетов (metadata.csv, labels.json, splits.json,
    split_signers.json, meta.json) без самих npz/видео.

Запуск из любой папки:
    python tools/backup_version.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKUP_ROOT = os.path.join(ROOT, "backup")
SMALL_NAMES = ("metadata.csv", "labels.json", "splits.json",
               "split_signers.json", "meta.json")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True,
                                   encoding="utf-8", errors="replace").strip()


def copy_tree(src, dst):
    if not os.path.isdir(src):
        return
    os.makedirs(dst, exist_ok=True)
    for name in os.listdir(src):
        s = os.path.join(src, name)
        d = os.path.join(dst, name)
        if os.path.isdir(s):
            copy_tree(s, d)
        else:
            shutil.copy2(s, d)


def main():
    stamp = time.strftime("%Y%m%d_%H%M%S")
    dest = os.path.join(BACKUP_ROOT, f"version_{stamp}")
    os.makedirs(dest, exist_ok=False)

    tracked = git("ls-files", "--cached", "--others", "--exclude-standard").splitlines()
    for rel in tracked:
        src = os.path.join(ROOT, rel)
        if not os.path.exists(src):
            continue
        out = os.path.join(dest, rel)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        shutil.copy2(src, out)

    for rel in ("ai-engine/models", "ai-engine/docs", "ai-engine/dataset"):
        copy_tree(os.path.join(ROOT, rel), os.path.join(dest, rel))

    # маленькие метаданные датасетов: без npz/видео/больших json
    data_root = os.path.join(ROOT, "ai-engine", "data")
    meta_root = os.path.join(dest, "ai-engine", "data_metadata")
    os.makedirs(meta_root, exist_ok=True)
    ann = os.path.join(data_root, "annotations.csv")
    if os.path.exists(ann):
        shutil.copy2(ann, meta_root)
    if os.path.isdir(data_root):
        for name in os.listdir(data_root):
            src_dir = os.path.join(data_root, name)
            if not os.path.isdir(src_dir):
                continue
            out_dir = os.path.join(meta_root, name)
            os.makedirs(out_dir, exist_ok=True)
            for fname in SMALL_NAMES:
                src = os.path.join(src_dir, fname)
                if os.path.exists(src):
                    shutil.copy2(src, os.path.join(out_dir, fname))

    commit = git("rev-parse", "HEAD")
    dirty = bool(git("status", "--short"))
    total = sum(os.path.getsize(os.path.join(r, f))
                for r, _d, files in os.walk(dest) for f in files)
    info = f"""# Бэкап версии RSL

- Дата: {time.strftime('%Y-%m-%d %H:%M:%S')}
- Git commit: {commit}
- Рабочее дерево: {'изменено' if dirty else 'чистое'}
- Размер: {total / 1024 / 1024:.1f} МБ

## Внутри

- все файлы, отслеживаемые git;
- `ai-engine/models/` — веса;
- `ai-engine/docs/` — матрицы ошибок и журнал;
- `ai-engine/dataset/` — сессии рекордера;
- `ai-engine/data_metadata/` — metadata.csv, labels.json, splits.json,
  split_signers.json, meta.json по датасетам.

## Не внутри

- сырые датасеты `ai-engine/data/` (npz, видео, hand_crops,
  slovo_mediapipe.json) — копировать отдельно;
- старые архивы `backup/*.zip`.

## Восстановление

Скопировать содержимое этой папки поверх корня репозитория. Если нужно
восстановить модели — они уже внутри `ai-engine/models`.
"""
    with open(os.path.join(dest, "BACKUP_INFO.md"), "w", encoding="utf-8") as f:
        f.write(info)
    print("бэкап:", dest)
    print(f"файлов git: {len(tracked)}, размер: {total / 1024 / 1024:.1f} МБ")


if __name__ == "__main__":
    main()
