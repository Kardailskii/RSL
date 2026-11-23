# -*- coding: utf-8 -*-
"""Страница алфавита: 33 буквы, по 9 исполнителей, с раскрывающимися группами.

Видео не копируются — страница ссылается на data/bukva/trimmed/<id>.mp4.
Выход: data/reference_letters/index.html

Запуск: python tools/make_alphabet_gallery.py
"""
from __future__ import annotations

import collections
import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "reference_letters")
META = os.path.join(ROOT, "data", "bukva_dactyl", "metadata.csv")
LABELS = os.path.join(ROOT, "data", "bukva_dactyl", "labels.json")
VIDEO_REL = "../bukva/trimmed"

PER_LETTER = 9
GROUPS = [
    ("А–Ё", "АБВГДЕЁ"),
    ("Ж–П", "ЖЗИЙКЛМНОП"),
    ("Р–Щ", "РСТУФХЦЧШЩ"),
    ("Ъ–Я", "ЪЫЬЭЮЯ"),
]


def pick_clips(rows, signers):
    """Для каждой буквы — по одному клипу от каждого из отобранных исполнителей."""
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


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = list(csv.DictReader(open(META, encoding="utf-8")))
    labels = json.load(open(LABELS, encoding="utf-8"))
    letters = [labels[str(i)] for i in range(len(labels))]

    freq = collections.Counter(r["user_id"] for r in rows)
    signers = [u for u, _ in sorted(freq.items(), key=lambda x: (-x[1], x[0]))][:PER_LETTER]
    picks = pick_clips(rows, signers)

    parts = []
    total = 0
    for title, chars in GROUPS:
        cards = []
        for ch in chars:
            if ch not in picks:
                continue
            clips = picks[ch]
            total += len(clips)
            vids = "\n".join(
                f'<figure><video src="{VIDEO_REL}/{c["attachment_id"]}.mp4" '
                f'controls preload="none"></video>'
                f'<figcaption>{c["user_id"][:8]}… · {c["T"]} кадров</figcaption></figure>'
                for c in clips
            )
            cards.append(f"""
    <details class="letter">
      <summary><span class="glyph">{ch}</span>
        <span class="name">{ch}</span>
        <span class="n">{len(clips)} исполнителей</span></summary>
      <div class="grid">{vids}</div>
    </details>""")
        parts.append(f'<h2 class="group">{title} <span>{len(chars)}</span></h2>{"".join(cards)}')

    html = f"""<!doctype html>
<html lang="ru">
<meta charset="utf-8">
<title>Алфавит РЖЯ — 33 буквы</title>
<style>
  body {{ background:#0f1014; color:#e8e9ee; font:15px/1.5 system-ui,Segoe UI,sans-serif;
         margin:0 auto; max-width:1100px; padding:24px 16px 64px; }}
  h1 {{ font-size:24px; margin:0 0 4px; }}
  .lead {{ color:#9aa0aa; margin:0 0 18px; }}
  nav a {{ color:#7db4ff; text-decoration:none; font-size:14px; }}
  .toolbar {{ margin:16px 0 8px; display:flex; gap:8px; }}
  .toolbar button {{ background:#1b1d24; color:#cfd3dc; border:1px solid #2c2f39;
                     border-radius:6px; padding:6px 12px; font:inherit; cursor:pointer; }}
  .toolbar button:hover {{ background:#232733; }}
  h2.group {{ font-size:14px; text-transform:uppercase; letter-spacing:.08em;
              color:#8b93a1; margin:28px 0 4px; border-bottom:1px solid #24262e;
              padding-bottom:6px; }}
  h2.group span {{ color:#5f6672; font-weight:400; }}
  details.letter {{ border-bottom:1px solid #1c1e25; }}
  details.letter > summary {{ cursor:pointer; list-style:none; padding:12px 4px;
                              display:flex; align-items:baseline; gap:12px; }}
  details.letter > summary::-webkit-details-marker {{ display:none; }}
  details.letter[open] > summary {{ color:#fff; }}
  .glyph {{ font-size:26px; font-weight:700; min-width:34px; }}
  .name {{ color:#8b93a1; font-size:14px; }}
  .n {{ margin-left:auto; color:#5f6672; font-size:13px; }}
  .grid {{ display:grid; grid-template-columns:repeat(3,1fr); gap:10px; padding:4px 4px 16px; }}
  figure {{ margin:0; }}
  figure video {{ width:100%; border-radius:6px; background:#000; display:block; }}
  figcaption {{ color:#5f6672; font-size:11px; margin-top:3px; }}
  @media (max-width:700px) {{ .grid {{ grid-template-columns:repeat(2,1fr); }} }}
</style>
<h1>Алфавит РЖЯ</h1>
<p class="lead">33 буквы дактиля. По 9 исполнителей на букву — одни и те же люди
во всех буквах, чтобы сравнивать было проще.</p>
<nav><a href="../../site/index.html">Справочник с поиском →</a> · <a href="../reference_words/index.html">← Жесты (24 слова)</a></nav>
<div class="toolbar">
  <button onclick="setAll(true)">Раскрыть все</button>
  <button onclick="setAll(false)">Скрыть все</button>
</div>
{''.join(parts)}
<script>
function setAll(open) {{
  document.querySelectorAll('details.letter').forEach(d => d.open = open);
}}
</script>
</html>"""
    with open(os.path.join(OUT, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)

    readme = f"""# Алфавит РЖЯ — эталонные записи

33 буквы дактиля из датасета **Bukva** (русский жестовый язык), по
{PER_LETTER} исполнителей на букву, всего **{total} клипов**.

- `index.html` — страница с раскрывающимися группами букв.
- Видео лежат в `../bukva/trimmed/<id>.mp4` (3862 исходных клипа Bukva),
  страница ссылается на них напрямую — ничего не копируется.

Исполнители выбраны одни и те же для всех букв — так проще замечать разницу
в постановке руки, а не в человеке.

Пересобрать: `python tools/make_alphabet_gallery.py`.
"""
    with open(os.path.join(OUT, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme)

    print(f"букв: {len(picks)} | клипов: {total} | исполнителей: {len(signers)}")
    print("страница:", os.path.relpath(os.path.join(OUT, "index.html"), ROOT))


if __name__ == "__main__":
    main()
