# -*- coding: utf-8 -*-
"""Параллельная докачка датасета HF через нестабильный прокси (4 потока)."""
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

PROXY = "http://127.0.0.1:2080"
os.environ.setdefault("HTTPS_PROXY", PROXY)
os.environ.setdefault("HTTP_PROXY", PROXY)
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

from huggingface_hub import HfApi, hf_hub_download  # noqa: E402

REPO = "karinversan/slovo-full-landmarks"
OUT = r"C:\SFU\.projects\RSL\ai-engine\data\raw\slovo_full_landmarks"
PREFIXES = ("data/", "manifests/", "meta/")
WORKERS = 4

lock = threading.Lock()
done = 0
failed = []


def log(m):
    with lock:
        print(m, flush=True)


def list_files():
    api = HfApi()
    for a in range(1, 41):
        try:
            files = api.list_repo_files(REPO, repo_type="dataset")
            return [f for f in files if f.startswith(PREFIXES)]
        except Exception as e:  # noqa: BLE001
            log(f"[list] {a}: {type(e).__name__} {str(e)[:70]}")
            time.sleep(min(20, a))
    raise SystemExit("нет списка файлов")


def fetch(f):
    global done
    target = os.path.join(OUT, f.replace("/", os.sep))
    if os.path.exists(target):
        done += 1
        return True
    for attempt in range(1, 61):
        try:
            hf_hub_download(repo_id=REPO, repo_type="dataset", filename=f, local_dir=OUT)
            done += 1
            sz = os.path.getsize(target) / 1e6 if os.path.exists(target) else 0
            log(f"OK  {done}/137 {f} ({sz:.0f} МБ)")
            return True
        except Exception as e:  # noqa: BLE001
            if attempt % 8 == 0:
                log(f"[{f}] {attempt}: {type(e).__name__} {str(e)[:60]}")
            time.sleep(min(20, 1.2 * attempt))
    log(f"FAIL {f}")
    failed.append(f)
    return False


def main():
    files = list_files()
    todo = [f for f in files if not os.path.exists(os.path.join(OUT, f.replace("/", os.sep)))]
    log(f"всего {len(files)}, к докачке {len(todo)}")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(fetch, f) for f in todo]
        for _ in as_completed(futs):
            pass
    log(f"\nготово за {(time.time()-t0)/60:.1f} мин; не скачано: {len(failed)}")
    for f in failed:
        log("  -", f)


if __name__ == "__main__":
    main()
