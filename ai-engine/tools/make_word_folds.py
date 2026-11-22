# -*- coding: utf-8 -*-
"""Пересобрать folds.json по metadata.csv: 5 фолдов, сбалансированных по клипам.

Не трогает npz и split_signers.json. Запуск:
    python tools/make_word_folds.py
"""
import csv
import json
import os
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "slovo_words")


def main():
    meta_path = os.path.join(DATA, "metadata.csv")
    rows = list(csv.DictReader(open(meta_path, encoding="utf-8")))
    by_user = Counter(r["user_id"] for r in rows)
    users = sorted(by_user, key=lambda u: (-by_user[u], u))
    n_splits = 5
    folds = [{"fold": i, "test_users": []} for i in range(n_splits)]
    load = [0] * n_splits
    for user in users:
        # самый лёгкий фолд; при равенстве — меньший номер
        i = min(range(n_splits), key=lambda k: (load[k], k))
        folds[i]["test_users"].append(user)
        load[i] += by_user[user]
    for f in folds:
        f["test_users"].sort()

    with open(os.path.join(DATA, "folds.json"), "w", encoding="utf-8") as f:
        json.dump({"n_splits": n_splits, "folds": folds}, f,
                  ensure_ascii=False, indent=1)

    # обновить колонку fold в metadata для единообразия
    user_fold = {u: f["fold"] for f in folds for u in f["test_users"]}
    fields = list(rows[0].keys())
    for r in rows:
        r["fold"] = str(user_fold[r["user_id"]])
    with open(meta_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print("fold | клипов | слов")
    for f in folds:
        test = [r for r in rows if r["user_id"] in set(f["test_users"])]
        print(f"  {f['fold']}  |   {len(test):3d}  | {len(set(r['label'] for r in test))}")


if __name__ == "__main__":
    main()
