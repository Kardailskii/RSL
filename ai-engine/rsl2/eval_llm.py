"""Замер LLM-слоя: exact, похожесть, приемлемость, ошибки и матрица по категориям.

Примеры:
  python -m rsl2.eval_llm
  python -m rsl2.eval_llm --cases rsl2/tests/llm_holdout.json \
      --matrix-png docs/llm_error_matrix_holdout.png --json docs/llm_holdout.json
"""

import argparse
import json
import re
import statistics
import time

from difflib import SequenceMatcher

from rsl2 import llm

PUNCT = re.compile(r"[.,!?;:—–\"«»'()]")

# Категории нужны только для матрицы; если в наборе есть поле category — берём его.
CATEGORIES = ("statement", "question", "negation", "greeting", "ambig", "est_eda", "spelled")

OUTCOMES = ("exact", "paraphrase", "partial", "bad", "missing", "forbidden", "unresolved", "empty")


def norm(text):
    t = text.lower().replace("ё", "е")
    t = PUNCT.sub(" ", t)
    return " ".join(t.split())


def category_of(case):
    if case.get("category"):
        return str(case["category"])
    tokens = [str(t) for t in case.get("glosses", [])]
    text = norm(" ".join(tokens))
    if "добрый" in text:
        return "greeting"
    if any("ш(щ)" in t for t in tokens):
        return "ambig"
    if "что" in text or "кто" in text or "где" in text:
        return "question"
    if "не" in text:
        return "negation"
    if "есть" in text or "еда" in text:
        return "est_eda"
    return "statement"


def contains(text, needle):
    return norm(needle) in norm(text)


def outcome_of(case, got, expected, ratio):
    if not norm(got):
        return "empty"
    if "ш(щ)" in got.lower():
        return "unresolved"
    if any(contains(got, w) for w in case.get("forbid", [])):
        return "forbidden"
    if norm(got) == norm(expected):
        return "exact"
    if any(not contains(got, w) for w in case.get("must", [])):
        return "missing"
    if ratio >= 0.8:
        return "paraphrase"
    if ratio >= 0.5:
        return "partial"
    return "bad"


def render_matrix(matrix, categories):
    cols = OUTCOMES
    head = "| категория | " + " | ".join(cols) + " | всего |"
    sep = "|---|" + "---:|" * (len(cols) + 1)
    lines = [head, sep]
    for cat in categories:
        row = matrix.get(cat, {})
        vals = [int(row.get(c, 0)) for c in cols]
        lines.append("| " + cat + " | " + " | ".join(str(v) for v in vals)
                     + f" | {sum(vals)} |")
    totals = [sum(matrix.get(cat, {}).get(col, 0) for cat in categories) for col in cols]
    lines.append("| **итого** | " + " | ".join(f"**{v}**" for v in totals)
                 + f" | **{sum(totals)}** |")
    return "\n".join(lines)


def save_png(matrix, categories, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - зависит от окружения
        print("матрица PNG не сохранена:", exc)
        return
    data = [[matrix.get(cat, {}).get(col, 0) for col in OUTCOMES] for cat in categories]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    im = ax.imshow(data, cmap="Blues")
    ax.set_xticks(range(len(OUTCOMES)), OUTCOMES, rotation=35, ha="right")
    ax.set_yticks(range(len(categories)), categories)
    for i, row in enumerate(data):
        for j, value in enumerate(row):
            ax.text(j, i, str(value), ha="center", va="center", fontsize=9,
                    color="white" if value > max(1, max(map(max, data))) / 2 else "black")
    ax.set_title("Матрица ошибок LLM по категориям фраз")
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print("матрица PNG:", path)


def main(argv=None):
    ap = argparse.ArgumentParser(description="замер LLM-перевода глоссов")
    ap.add_argument("--cases", default="rsl2/tests/llm_cases.json")
    ap.add_argument("--model", default=llm.DEFAULT_MODEL)
    ap.add_argument("--url", default=llm.DEFAULT_URL)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--show-errors", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--json", default="", help="куда сохранить подробный JSON")
    ap.add_argument("--matrix-png", default="", help="куда сохранить матрицу ошибок PNG")
    args = ap.parse_args(argv)

    if not llm.available(args.url, timeout=2.0):
        print("Ollama не отвечает:", args.url)
        return 1
    print("прогрев модели…", flush=True)
    llm.warmup(model=args.model, url=args.url, timeout=120.0)

    with open(args.cases, encoding="utf-8") as f:
        cases = json.load(f)
    if args.limit:
        cases = cases[:args.limit]

    exact = 0
    ratios = []
    times = []
    ambig_total = ambig_ok = 0
    errors = []
    matrix = {}
    details = []

    for case in cases:
        t0 = time.perf_counter()
        if "items" in case:
            items = [(str(k), str(t)) for k, t in case["items"]]
            got = llm.translate_items(items, model=args.model, url=args.url,
                                      timeout=args.timeout)
            tokens = [t for _k, t in items]
        else:
            tokens = case["glosses"]
            got = llm.translate(tokens, model=args.model, url=args.url,
                                timeout=args.timeout)
        elapsed = time.perf_counter() - t0
        times.append(elapsed)
        expected = case["expected"]
        if got is None:
            got = ""
        a, b = norm(got), norm(expected)
        equal = a == b
        ratio = SequenceMatcher(None, a, b).ratio()
        exact += equal
        ratios.append(ratio)
        if any("ш(щ)" in t for t in tokens):
            ambig_total += 1
            if "ш(щ)" not in got:
                ambig_ok += 1
        cat = category_of(case)
        outcome = outcome_of(case, got, expected, ratio)
        matrix.setdefault(cat, {})
        matrix[cat][outcome] = matrix[cat].get(outcome, 0) + 1
        details.append({
            "category": cat,
            "tokens": tokens,
            "expected": expected,
            "got": got,
            "ratio": round(ratio, 4),
            "outcome": outcome,
        })
        if not equal and len(errors) < args.show_errors:
            errors.append((tokens, expected, got, round(ratio, 2), outcome))

    n = len(cases)
    print(f"фраз: {n}")
    print(f"exact: {exact}/{n} = {exact / n:.3f}")
    print(f"похожесть: mean {statistics.mean(ratios):.3f} | median {statistics.median(ratios):.3f}")
    ok = sum(r >= 0.8 for r in ratios)
    print(f"приемлемо (>=0.8): {ok}/{n} = {ok / n:.3f}")
    if times:
        times_sorted = sorted(times)
        p95 = times_sorted[int(len(times_sorted) * 0.95) - 1]
        print(f"время: p50 {statistics.median(times):.2f} с | p95 {p95:.2f} с")
    if ambig_total:
        print(f"ш(щ) разрешён: {ambig_ok}/{ambig_total}")

    categories = [c for c in CATEGORIES if c in matrix]
    categories += [c for c in matrix if c not in categories]
    print("\nматрица ошибок:")
    print(render_matrix(matrix, categories))

    if args.matrix_png:
        save_png(matrix, categories, args.matrix_png)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"cases": details, "matrix": matrix,
                       "exact": exact, "n": n,
                       "mean_ratio": statistics.mean(ratios)}, f,
                      ensure_ascii=False, indent=1)
        print("JSON:", args.json)

    for tokens, expected, got, ratio, outcome in errors:
        print(f"  [{outcome}] {' '.join(tokens):28s} -> {got!r} "
              f"(ждали {expected!r}, {ratio})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
