# -*- coding: utf-8 -*-
"""Точечная выгрузка эталонных клипов слов из официального архива Slovo.

Качает только нужные записи из slovo.zip через HTTP Range (без 15 ГБ целиком).
Результат: data/reference_words/clips/<слово>/<attachment_id>.mp4 + index.json.

Запуск: python tools/slovo_fetch_reference.py [--workers 8]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import struct
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
META = os.path.join(ROOT, "data", "slovo_words_full", "metadata.csv")
OUT = os.path.join(ROOT, "data", "reference_words")
CLIPS = os.path.join(OUT, "clips")
URL = "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/slovo/slovo.zip"


def fetch(session, a, b, tries=4):
    last = None
    for _ in range(tries):
        try:
            r = session.get(URL, headers={"Range": f"bytes={a}-{b}"}, timeout=180)
            if r.status_code in (200, 206):
                return r.content
            last = f"HTTP {r.status_code}"
        except Exception as e:  # noqa: BLE001
            last = str(e)
        time.sleep(1.5)
    raise RuntimeError(f"range {a}-{b}: {last}")


def load_entries(session):
    size = int(session.head(URL, timeout=60, allow_redirects=True).headers["Content-Length"])
    tail = fetch(session, size - 100000, size - 1)
    j = tail.rfind(b"PK\x06\x07")
    if j < 0:
        raise SystemExit("нет zip64-локатора")
    z64 = struct.unpack("<Q", tail[j + 8:j + 16])[0]
    z = fetch(session, z64, z64 + 55)
    cd_size, cd_off = struct.unpack("<QQ", z[40:56])
    cd = fetch(session, cd_off, cd_off + cd_size - 1)

    entries, p = {}, 0
    while p < len(cd) - 4 and cd[p:p + 4] == b"PK\x01\x02":
        method = struct.unpack("<H", cd[p + 10:p + 12])[0]
        (csize,) = struct.unpack("<I", cd[p + 20:p + 24])
        (usize,) = struct.unpack("<I", cd[p + 24:p + 28])
        nlen, elen, clen = struct.unpack("<HHH", cd[p + 28:p + 34])
        (off,) = struct.unpack("<I", cd[p + 42:p + 46])
        name = cd[p + 46:p + 46 + nlen].decode("utf-8", "replace")
        # zip64: поля со значением 0xFFFFFFFF лежат в extra (id 0x0001),
        # порядок: usize, csize, offset, disk.
        if 0xFFFFFFFF in (csize, usize, off):
            extra = cd[p + 46 + nlen:p + 46 + nlen + elen]
            q = 0
            while q + 4 <= len(extra):
                hid, hsz = struct.unpack("<HH", extra[q:q + 4])
                if hid == 0x0001:
                    z, k = extra[q + 4:q + 4 + hsz], 0
                    if usize == 0xFFFFFFFF:
                        (usize,) = struct.unpack("<Q", z[k:k + 8])
                        k += 8
                    if csize == 0xFFFFFFFF:
                        (csize,) = struct.unpack("<Q", z[k:k + 8])
                        k += 8
                    if off == 0xFFFFFFFF:
                        (off,) = struct.unpack("<Q", z[k:k + 8])
                        k += 8
                    break
                q += 4 + hsz
        base = name.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        entries[base] = {"name": name, "method": method, "csize": csize,
                         "usize": usize, "offset": off, "split": name.split("/")[0]}
        p += 46 + nlen + elen + clen
    return size, entries


def extract_one(args):
    session, entry, dst = args
    if os.path.exists(dst) and os.path.getsize(dst) == entry["usize"]:
        return "skip"
    lh = fetch(session, entry["offset"], entry["offset"] + 29)
    nlen, elen = struct.unpack("<HH", lh[26:30])
    start = entry["offset"] + 30 + nlen + elen
    raw = fetch(session, start, start + entry["csize"] - 1)
    if len(raw) != entry["csize"]:
        raise RuntimeError(f"получено {len(raw)} из {entry['csize']} байт")
    if entry["method"] == 8:
        d = zlib.decompressobj(-15)
        data = d.decompress(raw) + d.flush()
    elif entry["method"] == 0:
        data = raw
    else:
        raise RuntimeError(f"метод сжатия {entry['method']}")
    if len(data) != entry["usize"]:
        raise RuntimeError(f"размер {len(data)} != {entry['usize']}")
    if b"ftyp" not in data[:32]:
        raise RuntimeError("это не mp4")
    tmp = dst + ".part"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, dst)
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(META, encoding="utf-8")))
    print(f"клипов в метаданных: {len(rows)}")

    session = requests.Session()
    size, entries = load_entries(session)
    print(f"архив: {size / 2**30:.2f} ГиБ | записей в zip: {len(entries)}")

    tasks, missing, total = [], 0, 0
    for r in rows:
        e = entries.get(r["id"])
        if e is None:
            missing += 1
            continue
        folder = os.path.join(CLIPS, r["label"])
        os.makedirs(folder, exist_ok=True)
        tasks.append((session, e, os.path.join(folder, r["id"] + ".mp4")))
        total += e["csize"]
    print(f"к выгрузке: {len(tasks)} | нет в архиве: {missing} | "
          f"{total / 2**20:.1f} МиБ сжатых")

    ok = skip = 0
    errs = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(extract_one, tasks), 1):
            if res == "ok":
                ok += 1
            else:
                skip += 1
            if i % 50 == 0 or i == len(tasks):
                el = time.time() - t0
                print(f"  {i}/{len(tasks)} | скачано {ok} | уже было {skip} | "
                      f"{i / max(el, 1e-6):.1f} клип/с", flush=True)

    index = {}
    bad = []
    for r in rows:
        p = os.path.join(CLIPS, r["label"], r["id"] + ".mp4")
        if not os.path.exists(p):
            errs.append(r["id"])
            continue
        with open(p, "rb") as f:
            if b"ftyp" not in f.read(32):
                bad.append(p)
                errs.append(r["id"])
                continue
        index.setdefault(r["label"], []).append({
            "id": r["id"],
            "user_id": r["user_id"],
            "split": r["split"],
            "T": int(float(r["T"])),
            "path": os.path.relpath(p, OUT).replace("\\", "/"),
        })
    for v in index.values():
        v.sort(key=lambda x: (x["split"] != "train", x["user_id"], x["id"]))
    for p in bad:
        os.remove(p)

    with open(os.path.join(OUT, "index.json"), "w", encoding="utf-8") as f:
        json.dump({"source": URL, "words": index}, f, ensure_ascii=False, indent=1)

    print(f"\nготово: {sum(len(v) for v in index.values())} клипов, "
          f"{len(index)} слов | ошибок: {len(errs)}")
    if errs:
        print("не выгружены:", ", ".join(errs[:10]))


if __name__ == "__main__":
    sys.exit(main())
