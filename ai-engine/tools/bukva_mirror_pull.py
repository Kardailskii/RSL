# -*- coding: utf-8 -*-
"""Скачать зеркало Bukva (slpkl/bukva-trimmed) и разложить под bukva_to_dataset."""
import os
import shutil
import time

PROXY = "http://127.0.0.1:2080"
os.environ.setdefault("HTTPS_PROXY", PROXY)
os.environ.setdefault("HTTP_PROXY", PROXY)
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

from huggingface_hub import HfApi, hf_hub_download  # noqa: E402

REPO = "slpkl/bukva-trimmed"
ROOT = r"C:\SFU\.projects\RSL\ai-engine"
STAGING = os.path.join(ROOT, "data", "raw", "bukva_mirror")
VIDEOS = os.path.join(ROOT, "data", "bukva", "trimmed")
ANN = os.path.join(ROOT, "data", "bukva", "annotations.tsv")


def log(m):
    print(m, flush=True)


os.makedirs(VIDEOS, exist_ok=True)
os.makedirs(STAGING, exist_ok=True)

api = HfApi()
files = None
for a in range(1, 31):
    try:
        files = api.list_repo_files(REPO, repo_type="dataset")
        break
    except Exception as e:  # noqa: BLE001
        log(f"[list] {a}: {type(e).__name__} {str(e)[:70]}")
        time.sleep(min(20, a))

if not files:
    raise SystemExit("не удалось получить список файлов")

log(f"файлов: {len(files)}")
ok = fail = 0
for f in files:
    if f == ".gitattributes" or f == "README.md":
        continue
    got = False
    for a in range(1, 31):
        try:
            local = hf_hub_download(repo_id=REPO, repo_type="dataset", filename=f, local_dir=STAGING)
            got = True
            break
        except Exception as e:  # noqa: BLE001
            if a % 5 == 0:
                log(f"[{f}] {a}: {type(e).__name__} {str(e)[:70]}")
            time.sleep(min(20, a))
    if not got:
        fail += 1
        log("FAIL", f)
        continue
    ok += 1
    if f.startswith("videos/"):
        shutil.copy2(local, os.path.join(VIDEOS, os.path.basename(f)))
    elif f.endswith("annotations.tsv"):
        shutil.copy2(local, ANN)
    log(f"OK {ok} {f}")

log(f"\nготово: {ok}, ошибок: {fail}")
log("видео в:", VIDEOS, len(os.listdir(VIDEOS)))
