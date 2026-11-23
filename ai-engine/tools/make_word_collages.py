# -*- coding: utf-8 -*-
"""Коллажи 4x5 по 20 клипам на каждое слово + HTML-галерея.

Вход: data/reference_words/index.json и clips/<слово>/*.mp4
Выход: data/reference_words/collages/<слово>.mp4, index.html, README.md

Запуск: python tools/make_word_collages.py
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "reference_words")
CLIPS = os.path.join(OUT, "clips")
COLLAGES = os.path.join(OUT, "collages")

WORD_ORDER = [
    "идти", "делать", "говорить", "есть", "пить", "спать", "видеть", "слышать",
    "любить", "хотеть", "да", "хорошо", "я", "ты", "вы", "магазин", "еда",
    "друг", "семья", "время", "добрый", "утро", "день", "вечер",
]

GREETINGS = {"добрый", "утро", "день", "вечер"}
TILE_W, TILE_H = 320, 240
COLS, ROWS = 4, 5
FPS = 25
DUR = 3.5
TITLE_H = 76
W, H = TILE_W * COLS, TILE_H * ROWS + TITLE_H
FONT_BOLD = "'C\\:/Windows/Fonts/arialbd.ttf'"
FONT = "'C\\:/Windows/Fonts/arial.ttf'"


def build_filter(word, n, word_file, sub_file):
    parts = []
    for i in range(n):
        parts.append(
            f"[{i}:v]scale={TILE_W}:{TILE_H}:force_original_aspect_ratio=decrease,"
            f"pad={TILE_W}:{TILE_H}:(ow-iw)/2:(oh-ih)/2:color=0x0b0b0f,setsar=1,fps={FPS},"
            f"tpad=stop_mode=clone:stop_duration=10,trim=duration={DUR},setpts=PTS-STARTPTS,"
            f"drawtext=fontfile={FONT_BOLD}:text='{i + 1}':x=8:y=6:fontsize=20:"
            f"fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=5[v{i}]"
        )
    rows = []
    for r in range(ROWS):
        ins = "".join(f"[v{r * COLS + c}]" for c in range(COLS))
        parts.append(f"{ins}hstack={COLS}[r{r}]")
        rows.append(f"[r{r}]")
    parts.append(
        f"color=c=0x101014:s={W}x{TITLE_H}:d={DUR}:r={FPS},"
        f"drawtext=fontfile={FONT_BOLD}:textfile='{word_file}':x=(w-text_w)/2:y=10:"
        f"fontsize=40:fontcolor=0xf2f2f5,"
        f"drawtext=fontfile={FONT}:textfile='{sub_file}':x=(w-text_w)/2:y=50:"
        f"fontsize=17:fontcolor=0x9aa0aa[title]"
    )
    parts.append(f"{''.join(rows)}vstack={ROWS}[grid]")
    parts.append("[title][grid]vstack=2[out]")
    return ";\n".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--html-only", action="store_true",
                    help="только пересобрать index.html (без ffmpeg)")
    args = ap.parse_args()

    os.makedirs(COLLAGES, exist_ok=True)
    with open(os.path.join(OUT, "index.json"), encoding="utf-8") as f:
        index = json.load(f)["words"]

    words = [w for w in WORD_ORDER if w in index]
    extra = [w for w in index if w not in WORD_ORDER]
    words += extra
    print(f"слов: {len(words)}")

    if args.html_only:
        write_html(words, index)
        write_readme(words, index)
        print("index.html обновлён")
        return 0

    tmpdir = os.path.join(OUT, "_tmp")
    os.makedirs(tmpdir, exist_ok=True)
    made = []
    for wi, word in enumerate(words, 1):
        clips = index[word][:COLS * ROWS]
        n = len(clips)
        if n != COLS * ROWS:
            print(f"  {word}: клипов {n}, пропускаю (нужно {COLS * ROWS})")
            continue
        word_file = os.path.join(tmpdir, "word.txt")
        sub_file = os.path.join(tmpdir, "sub.txt")
        with open(word_file, "w", encoding="utf-8") as f:
            f.write(word)
        with open(sub_file, "w", encoding="utf-8") as f:
            f.write(f"датасет Slovo · {n} исполнителей · эталон для модели")
        filt = os.path.join(tmpdir, "f.txt")
        wf = word_file.replace("\\", "/").replace(":", "\\:")
        sf = sub_file.replace("\\", "/").replace(":", "\\:")
        with open(filt, "w", encoding="utf-8") as f:
            f.write(build_filter(word, n, wf, sf))

        dst = os.path.join(COLLAGES, word + ".mp4")
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
        for c in clips:
            cmd += ["-i", os.path.join(OUT, c["path"])]
        cmd += ["-/filter_complex", filt, "-map", "[out]",
                "-t", str(DUR), "-r", str(FPS),
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", dst]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print(f"  {word}: ffmpeg error\n{r.stderr[-800:]}")
            continue
        size = os.path.getsize(dst) / 2**20
        made.append((word, size, n))
        print(f"  [{wi}/{len(words)}] {word}: {size:.1f} МиБ")

    write_html(words, index)
    write_readme(words, index)
    print(f"\nколлажей: {len(made)} | всего {sum(m[1] for m in made):.1f} МиБ")


def write_html(words, index):
    def word_block(word):
        clips = index[word]
        items = "\n".join(
            f'<li><a href="{c["path"]}">{c["id"][:8]}…</a> '
            f'<span class="meta">{c["split"]} · {c["user_id"][:8]}…</span></li>'
            for c in clips
        )
        return f"""
    <details class="word">
      <summary><span class="w">{word}</span>
        <span class="n">{len(clips)} клипов</span></summary>
      <video src="collages/{word}.mp4" controls preload="none"></video>
      <details class="clips"><summary>отдельные клипы</summary>
        <ul>{items}</ul></details>
    </details>"""

    core = [w for w in words if w not in GREETINGS]
    greet = [w for w in words if w in GREETINGS]
    body = ""
    for title, ws in (("Основные жесты", core), ("Приветствия", greet)):
        if not ws:
            continue
        body += (f'<h2 class="group">{title} <span>{len(ws)}</span></h2>'
                 + "".join(word_block(w) for w in ws))

    html = f"""<!doctype html>
<html lang="ru">
<meta charset="utf-8">
<title>Эталоны жестов — 24 слова</title>
<style>
  body {{ background:#0f1014; color:#e8e9ee; font:15px/1.5 system-ui,Segoe UI,sans-serif;
         margin:0 auto; max-width:860px; padding:24px 16px 64px; }}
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
  details.word {{ border-bottom:1px solid #1c1e25; }}
  details.word > summary {{ cursor:pointer; list-style:none; padding:12px 4px;
                            display:flex; align-items:baseline; gap:12px; }}
  details.word > summary::-webkit-details-marker {{ display:none; }}
  details.word[open] > summary .w {{ color:#fff; }}
  .w {{ font-size:19px; }}
  .n {{ margin-left:auto; color:#5f6672; font-size:13px; }}
  details.word > video {{ width:100%; max-width:720px; border-radius:8px; background:#000;
                          display:block; margin:0 4px 10px; }}
  details.clips {{ color:#9aa0aa; font-size:13px; padding:0 4px 16px; }}
  details.clips summary {{ cursor:pointer; }}
  .clips ul {{ columns:2; padding-left:18px; }}
  .clips a {{ color:#7db4ff; text-decoration:none; }}
  .meta {{ color:#5f6672; }}
  @media (max-width:600px) {{ .clips ul {{ columns:1; }} }}
</style>
<h1>Эталоны жестов</h1>
<p class="lead">24 слова модели, по 20 исполнителей из датасета Slovo.
Каждый коллаж — все клипы слова: так жест показывают разные люди.</p>
<nav><a href="../reference_letters/index.html">Алфавит (33 буквы) →</a></nav>
<div class="toolbar">
  <button onclick="setAll(true)">Раскрыть все</button>
  <button onclick="setAll(false)">Скрыть все</button>
</div>
{body}
<script>
function setAll(open) {{
  document.querySelectorAll('details.word').forEach(d => d.open = open);
}}
</script>
</html>"""
    with open(os.path.join(OUT, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)


def write_readme(words, index):
    total = sum(len(v) for v in index.values())
    text = f"""# Эталонные видео для {len(words)} слов

Источник: официальный архив датасета **Slovo** (Russian Sign Language),
<https://github.com/hukenovs/slovo>, статья arXiv:2305.14527.

Это ровно те клипы, на которых обучалась модель: 24 класса × 20 исполнителей =
**{total} видео**. Данные предназначены для исследования и разработки
распознавания РЖЯ; при публикации ссылайтесь на датасет Slovo.

## Что внутри

- `collages/<слово>.mp4` — сетка 4×5 из всех 20 клипов слова, 3.5 секунды,
  подписи «слово» и номер клипа.
- `clips/<слово>/<id>.mp4` — отдельные клипы как есть.
- `index.json` — слово → клипы (`id`, `user_id`, `split`, `T`, путь).
- `index.html` — галерея для просмотра в браузере.

## Как пересобрать

```powershell
cd ai-engine
.\\.venv\\Scripts\\python.exe tools\\slovo_fetch_reference.py
.\\.venv\\Scripts\\python.exe tools\\make_word_collages.py
```

Первый скрипт качает только нужные записи из `slovo.zip` через HTTP Range
(~298 МиБ вместо 14.8 ГиБ всего архива), второй собирает коллажи через ffmpeg.
"""
    with open(os.path.join(OUT, "README.md"), "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    sys.exit(main())
