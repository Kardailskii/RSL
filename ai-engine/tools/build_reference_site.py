# -*- coding: utf-8 -*-
"""Собирает манифест для сайта-справочника (site/manifest.js).

Берёт слова из data/reference_words (коллажи) и буквы из data/bukva_dactyl
(видео в data/bukva/trimmed). Сайт статический: JS читает window.RSL_MANIFEST.

Запуск: python tools/build_reference_site.py
"""
from __future__ import annotations

import collections
import csv
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITE = os.path.join(ROOT, "site")
REF = os.path.join(ROOT, "data", "reference_words")
REF_INDEX = os.path.join(REF, "index.json")
BUKVA_META = os.path.join(ROOT, "data", "bukva_dactyl", "metadata.csv")
BUKVA_LABELS = os.path.join(ROOT, "data", "bukva_dactyl", "labels.json")
BUKVA_VIDEO = "../data/bukva/trimmed"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_word_collages import WORD_ORDER  # noqa: E402

GREETINGS = ["добрый", "утро", "день", "вечер"]
PER_LETTER = 9

LETTER_NAMES = {
    "А": "а", "Б": "бэ", "В": "вэ", "Г": "гэ", "Д": "дэ", "Е": "е", "Ё": "ё",
    "Ж": "жэ", "З": "зэ", "И": "и", "Й": "и краткое", "К": "ка", "Л": "эль",
    "М": "эм", "Н": "эн", "О": "о", "П": "пэ", "Р": "эр", "С": "эс", "Т": "тэ",
    "У": "у", "Ф": "эф", "Х": "ха", "Ц": "цэ", "Ч": "че", "Ш": "ша", "Щ": "ща",
    "Ъ": "твёрдый знак", "Ы": "ы", "Ь": "мягкий знак", "Э": "э", "Ю": "ю", "Я": "я",
}


def pick_clips(rows, signers):
    by_label = collections.defaultdict(dict)
    for r in rows:
        d = by_label[r["label"]]
        if r["user_id"] not in d:
            d[r["user_id"]] = r
    out = {}
    for label, d in by_label.items():
        picks = [d[u] for u in signers if u in d]
        if len(picks) < PER_LETTER:
            rest = sorted((r for u, r in d.items() if u not in signers),
                          key=lambda r: r["attachment_id"])
            picks += rest[:PER_LETTER - len(picks)]
        out[label] = picks[:PER_LETTER]
    return out


def build_words():
    with open(REF_INDEX, encoding="utf-8") as f:
        index = json.load(f)["words"]

    words = [w for w in WORD_ORDER if w in index] + [w for w in index if w not in WORD_ORDER]
    out, missing = [], []
    for word in words:
        files = sorted(glob.glob(os.path.join(REF, "collages", f"{word}-*.mp4")))
        if not files:
            missing.append(word)
            continue
        out.append({
            "label": word,
            "category": "greeting" if word in GREETINGS else "core",
            "videos": [os.path.relpath(p, SITE).replace("\\", "/") for p in files],
            "clips": [{
                "src": os.path.relpath(os.path.join(REF, c["path"]), SITE).replace("\\", "/"),
                "id": c["id"],
                "user": c["user_id"],
                "split": c["split"],
            } for c in index[word]],
        })
    return out, missing


def build_letters():
    rows = list(csv.DictReader(open(BUKVA_META, encoding="utf-8")))
    labels = json.load(open(BUKVA_LABELS, encoding="utf-8"))
    letters = [labels[str(i)] for i in range(len(labels))]
    freq = collections.Counter(r["user_id"] for r in rows)
    signers = [u for u, _ in sorted(freq.items(), key=lambda x: (-x[1], x[0]))][:PER_LETTER]
    picks = pick_clips(rows, signers)

    out, missing = [], []
    for ch in letters:
        clips = picks.get(ch, [])
        if not clips:
            missing.append(ch)
            continue
        out.append({
            "label": ch,
            "name": LETTER_NAMES.get(ch, ch.lower()),
            "clips": [{
                "src": f"{BUKVA_VIDEO}/{c['attachment_id']}.mp4",
                "id": c["attachment_id"],
                "user": c["user_id"],
                "frames": int(float(c["T"])),
            } for c in clips],
        })
    return out, missing


def main():
    os.makedirs(SITE, exist_ok=True)
    words, wmiss = build_words()
    letters, lmiss = build_letters()

    gone = [w for w in words for v in w["videos"] if not os.path.exists(os.path.join(SITE, v))]
    gone += [c["src"] for l in letters for c in l["clips"]
             if not os.path.exists(os.path.join(SITE, c["src"]))]
    if gone:
        raise SystemExit(f"нет файлов ({len(gone)}), например: {gone[:3]}")

    manifest = {
        "generated": __import__("datetime").date.today().isoformat(),
        "source": "Slovo (слова) и Bukva (буквы)",
        "counts": {
            "words": len(words),
            "core": sum(1 for w in words if w["category"] == "core"),
            "greeting": sum(1 for w in words if w["category"] == "greeting"),
            "letters": len(letters),
        },
        "words": words,
        "letters": letters,
    }
    js = "window.RSL_MANIFEST = " + json.dumps(manifest, ensure_ascii=False, indent=1) + ";\n"
    with open(os.path.join(SITE, "manifest.js"), "w", encoding="utf-8") as f:
        f.write(js)
    with open(os.path.join(SITE, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)

    print(f"слова: {len(words)} (основных {manifest['counts']['core']}, "
          f"приветствий {manifest['counts']['greeting']})")
    print(f"буквы: {len(letters)} | клипов букв: {sum(len(l['clips']) for l in letters)}")
    if wmiss:
        print("слова без коллажей:", wmiss)
    if lmiss:
        print("буквы без клипов:", lmiss)
    print("манифест:", os.path.relpath(os.path.join(SITE, "manifest.js"), ROOT))


if __name__ == "__main__":
    main()
