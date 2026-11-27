# -*- coding: utf-8 -*-
"""Подвыборка конфузных букв для специалиста (Щ/Ш/Ж).

Собирает строки из bukva_dactyl и slovo_dactyl, оставляет только выбранные
буквы, перенумеровывает классы 0..N-1 и пишет metadata.csv + labels.json.
Пути к npz остаются абсолютными/относительными от ai-engine, как в исходниках.

Запуск: python tools/make_confusable_subset.py [--letters Щ,Ш,Ж] [--out data/confusable]
"""
from __future__ import annotations

import argparse
import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIRS = [os.path.join(ROOT, "data", "bukva_dactyl"),
            os.path.join(ROOT, "data", "slovo_dactyl")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--letters", default="Щ,Ш,Ж")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "confusable"))
    args = ap.parse_args()

    letters = [c.strip() for c in args.letters.split(",") if c.strip()]
    idx = {ch: i for i, ch in enumerate(letters)}
    os.makedirs(args.out, exist_ok=True)

    rows, seen = [], set()
    for d in SRC_DIRS:
        meta = os.path.join(d, "metadata.csv")
        if not os.path.exists(meta):
            print(f"нет {meta}")
            continue
        with open(meta, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["label"] not in idx:
                    continue
                key = r.get("id") or r.get("attachment_id")
                if key in seen:
                    continue
                seen.add(key)
                r = dict(r)
                r["label_id"] = idx[r["label"]]
                r["source_dir"] = os.path.basename(d)
                rows.append(r)

    if not rows:
        raise SystemExit("ничего не найдено")

    fields = list(rows[0].keys())
    with open(os.path.join(args.out, "metadata.csv"), "w", newline="",
              encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)

    with open(os.path.join(args.out, "labels.json"), "w", encoding="utf-8") as f:
        json.dump({str(i): ch for i, ch in enumerate(letters)}, f,
                  ensure_ascii=False, indent=1)

    users = {r["user_id"] for r in rows}
    test_users = set()
    for d in SRC_DIRS:
        sp = os.path.join(d, "splits.json")
        if os.path.exists(sp):
            with open(sp, encoding="utf-8") as f:
                test_users |= set(json.load(f).get("test_users", []))
    test_users &= users
    with open(os.path.join(args.out, "splits.json"), "w", encoding="utf-8") as f:
        json.dump({"test_users": sorted(test_users),
                   "note": "объединение тестовых исполнителей bukva+slovo"},
                  f, ensure_ascii=False, indent=1)

    train = [r for r in rows if r["user_id"] not in test_users]
    test = [r for r in rows if r["user_id"] in test_users]
    print(f"буквы: {', '.join(letters)}")
    print(f"всего {len(rows)} | train {len(train)} | test {len(test)}")
    for ch in letters:
        n = sum(1 for r in rows if r["label"] == ch)
        nt = sum(1 for r in test if r["label"] == ch)
        print(f"  {ch}: {n} (test {nt})")
    print("датасет:", os.path.relpath(args.out, ROOT))


if __name__ == "__main__":
    main()
