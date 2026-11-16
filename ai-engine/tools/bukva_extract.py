# -*- coding: utf-8 -*-
"""Извлечение Bukva (RSL дактиль) из большого zip по HTTP Range.

Не качаем 27 ГБ целиком: читаем центральный каталог, затем вытягиваем только
нужные файлы (annotations.tsv и видео из trimmed/).

Запуск:
    python tools/bukva_extract.py --list
    python tools/bukva_extract.py --annotations
    python tools/bukva_extract.py --per-class 10      # по 10 видео на букву
    python tools/bukva_extract.py --all               # все trimmed (3+ ГБ)
"""
from __future__ import annotations

import argparse
import collections
import csv
import io
import json
import os
import struct
import sys
import time
import zlib

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/bukva/bukva.zip"
OUT_DIR = os.path.join(ROOT, "data", "bukva")
UA = {"User-Agent": "curl/8"}

SESSION = requests.Session()
SESSION.headers.update(UA)


def http_size(url=URL):
    r = SESSION.head(url, allow_redirects=True)
    r.raise_for_status()
    return int(r.headers["Content-Length"])


def http_range(start, end, url=URL):
    """Байты [start, end) с повторами при обрыве соединения."""
    last = None
    for attempt in range(4):
        try:
            r = SESSION.get(url, headers={"Range": f"bytes={start}-{end - 1}"}, stream=True)
            r.raise_for_status()
            return r.content
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(0.8 * (attempt + 1))
    raise last


# ---------------- zip-индекс ----------------
def read_zip_index(url=URL):
    size = http_size(url)
    tail_len = min(size, 128 * 1024)
    tail = http_range(size - tail_len, size, url)
    pos = tail.rfind(b"PK\x05\x06")
    if pos < 0:
        raise RuntimeError("EOCD не найден")
    (_, _, _, _, entries_total, cd_size, cd_offset, _) = struct.unpack_from("<IHHHHIIH", tail, pos)
    if entries_total == 0xFFFF or cd_size == 0xFFFFFFFF or cd_offset == 0xFFFFFFFF:
        loc = tail.rfind(b"PK\x06\x07")
        (_, _, loff, _) = struct.unpack_from("<IIQI", tail, loc)
        rec = http_range(loff, loff + 56, url)
        (_, _, _, _, _, _, _, rentries, rcd_size, rcd_offset) = struct.unpack_from(
            "<IQHHIIQQQQ", rec, 0)
        entries_total, cd_size, cd_offset = rentries, rcd_size, rcd_offset

    cd = http_range(cd_offset, cd_offset + cd_size, url)
    entries = []
    p = 0
    while p + 46 <= len(cd):
        if cd[p:p + 4] != b"PK\x01\x02":
            break
        (_, _, _, flags, method, _, _, crc, csize, usize, nlen, elen, clen,
         _, _, _, lho) = struct.unpack_from("<IHHHHHHIIIHHHHHII", cd, p)
        name = cd[p + 46:p + 46 + nlen].decode("utf-8", "replace")
        extra = cd[p + 46 + nlen:p + 46 + nlen + elen]
        if csize == 0xFFFFFFFF or lho == 0xFFFFFFFF:
            j, zsize, zlho = 0, None, None
            while j + 4 <= len(extra):
                hid, hlen = struct.unpack_from("<HH", extra, j)
                body = extra[j + 4:j + 4 + hlen]
                if hid == 0x0001:
                    k = 0
                    if csize == 0xFFFFFFFF and k + 8 <= len(body):
                        zsize = struct.unpack_from("<Q", body, k)[0]
                        k += 8
                    if lho == 0xFFFFFFFF and k + 8 <= len(body):
                        zlho = struct.unpack_from("<Q", body, k)[0]
                j += 4 + hlen
            if zsize is not None:
                csize = zsize
            if zlho is not None:
                lho = zlho
        entries.append({"name": name, "method": method, "csize": csize,
                        "usize": usize, "lho": lho, "crc": crc})
        p += 46 + nlen + elen + clen
    return entries, size


def extract_entry(entry, out_path, url=URL):
    """Достать один файл и сохранить (использует уже известное смещение)."""
    head = http_range(entry["lho"], entry["lho"] + 30, url)
    (_, _, _, method, _, _, _, _, _, nlen, elen) = struct.unpack_from("<IHHHHHIIIHH", head, 0)
    data_start = entry["lho"] + 30 + nlen + elen
    raw = http_range(data_start, data_start + entry["csize"], url)
    blob = raw if entry["method"] == 0 else zlib.decompress(raw, -15)
    if len(blob) != entry["usize"]:
        raise RuntimeError(f"{entry['name']}: размер {len(blob)} != {entry['usize']}")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(blob)
    return len(blob)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Извлечение Bukva из zip по HTTP Range")
    ap.add_argument("--list", action="store_true", help="только показать содержимое архива")
    ap.add_argument("--annotations", action="store_true", help="скачать annotations.tsv")
    ap.add_argument("--per-class", type=int, default=0, help="сколько видео на букву скачать")
    ap.add_argument("--classes", default="", help="буквы через запятую, напр. Д,З,П,Э,Я")
    ap.add_argument("--users", type=int, default=0,
                    help="до N РАЗНЫХ исполнителей на каждую букву из --classes")
    ap.add_argument("--remaining-per-class", type=int, default=0,
                    help="докачать ещё N НЕ скачанных видео на каждый класс из --classes")
    ap.add_argument("--exclude-test", action="store_true",
                    help="не брать видео тестовых исполнителей (split заморожен)")
    ap.add_argument("--all", action="store_true", help="скачать все trimmed-видео")
    args = ap.parse_args(argv)

    print("читаю индекс архива...")
    t0 = time.perf_counter()
    entries, size = read_zip_index()
    print(f"архив {size/1e9:.1f} ГБ | файлов {len(entries)} | индекс за {time.perf_counter()-t0:.1f} с")

    trimmed = [e for e in entries if e["name"].startswith("trimmed/")]
    originals = [e for e in entries if e["name"].startswith("original/")]
    other = [e for e in entries if not e["name"].startswith(("trimmed/", "original/"))]
    print(f"trimmed: {len(trimmed)} ({sum(e['usize'] for e in trimmed)/1e9:.2f} ГБ) | "
          f"original: {len(originals)} | прочее: {[e['name'] for e in other][:5]}")
    if args.list:
        return

    os.makedirs(OUT_DIR, exist_ok=True)
    ann_entry = next((e for e in other if e["name"].endswith("annotations.tsv")), None)
    ann_path = os.path.join(OUT_DIR, "annotations.tsv")
    if ann_entry is not None and (args.annotations or args.per_class or args.all):
        if not os.path.exists(ann_path):
            extract_entry(ann_entry, ann_path)
            print("annotations.tsv:", os.path.getsize(ann_path), "байт")
        else:
            print("annotations.tsv уже есть")

    rows = []
    if os.path.exists(ann_path):
        with open(ann_path, encoding="utf-8") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        print("строк в аннотациях:", len(rows), "| колонки:", list(rows[0].keys()))

    test_users = set()
    if args.exclude_test:
        split_path = os.path.join(OUT_DIR, "splits.json")
        if os.path.exists(split_path):
            with open(split_path, encoding="utf-8") as f:
                test_users = set(json.load(f)["test_users"])
            print("исключаю тестовых исполнителей:", len(test_users))

    selected = None
    if args.classes and args.remaining_per_class:
        classes = [c.strip() for c in args.classes.split(",") if c.strip()]
        by_cls = collections.defaultdict(list)
        for r in rows:
            if r["user_id"] in test_users:
                continue
            by_cls[r["text"].strip()].append(r)
        selected = []
        for cls in classes:
            added = 0
            for r in by_cls.get(cls, []):
                vid = r["attachment_id"]
                if os.path.exists(os.path.join(OUT_DIR, "trimmed", f"{vid}.mp4")):
                    continue          # уже скачано
                selected.append(vid)
                added += 1
                if added >= args.remaining_per_class:
                    break
            print(f"  {cls}: +{added} новых видео")
        print(f"выбрано {len(selected)} видео (классы: {', '.join(classes)})")
    elif args.classes and args.users:
        classes = [c.strip() for c in args.classes.split(",") if c.strip()]
        by_cls = collections.defaultdict(list)
        for r in rows:
            by_cls[r["text"].strip()].append(r)
        selected = []
        for cls in classes:
            seen, got = set(), 0
            for r in by_cls.get(cls, []):
                u = r["user_id"]
                if u in seen:
                    continue
                seen.add(u)
                selected.append(r["attachment_id"])
                got += 1
                if got >= args.users:
                    break
            print(f"  {cls}: {got} разных исполнителей")
        print(f"выбрано {len(selected)} видео (классы: {', '.join(classes)}, "
              f"до {args.users} человек на класс)")
    elif args.per_class:
        by_cls = collections.defaultdict(list)
        for r in rows:
            by_cls[r["text"].strip()].append(r)
        selected = []
        for cls, items in sorted(by_cls.items()):
            selected += [r["attachment_id"] for r in items[:args.per_class]]
        print(f"выбрано {len(selected)} видео ({len(by_cls)} классов по {args.per_class})")
    elif args.all:
        selected = [r["attachment_id"] for r in rows]
        print("выбраны все видео:", len(selected))

    if selected:
        by_name = {os.path.splitext(os.path.basename(e["name"]))[0]: e for e in trimmed}
        manifest_path = os.path.join(OUT_DIR, "extracted.jsonl")
        done = set()
        if os.path.exists(manifest_path):
            with open(manifest_path, encoding="utf-8") as f:
                done = {json.loads(line)["id"] for line in f if line.strip()}
        todo = [vid for vid in selected if vid not in done and vid in by_name]
        print(f"к скачиванию: {len(todo)} (уже было: {len(done)})")
        t0 = time.perf_counter()
        bytes_total = 0
        with open(manifest_path, "a", encoding="utf-8") as man:
            for i, vid in enumerate(todo, 1):
                e = by_name[vid]
                out = os.path.join(OUT_DIR, "trimmed", f"{vid}.mp4")
                if os.path.exists(out) and os.path.getsize(out) == e["usize"]:
                    continue
                n = None
                for attempt in range(3):
                    try:
                        n = extract_entry(e, out)
                        break
                    except Exception as exc:  # noqa: BLE001
                        if attempt == 2:
                            print(f"  [!] не скачалось {vid[:8]} ({exc}); пропускаю")
                        else:
                            time.sleep(1.0)
                if n is None:
                    continue
                bytes_total += n
                man.write(json.dumps({"id": vid, "size": n}) + "\n")
                man.flush()
                if i % 10 == 0 or i == len(todo):
                    el = time.perf_counter() - t0
                    print(f"  {i}/{len(todo)} | {bytes_total/1e6:.0f} МБ | "
                          f"{bytes_total/1e6/max(el, 1e-6):.1f} МБ/с | {el:.0f} с")
        print("готово. видео в:", os.path.join(OUT_DIR, "trimmed"))


if __name__ == "__main__":
    main()
