"""Замер LLM-слоя на наборе фраз: exact match, похожесть, разрешение ш(щ)."""

import argparse
import json
import re
import statistics
import time

from difflib import SequenceMatcher

from rsl2 import llm

PUNCT = re.compile(r"[.,!?;:—–\"«»'()]")


def norm(text):
    t = text.lower().replace("ё", "е")
    t = PUNCT.sub(" ", t)
    return " ".join(t.split())


def main(argv=None):
    ap = argparse.ArgumentParser(description="замер LLM-перевода глоссов")
    ap.add_argument("--cases", default="rsl2/tests/llm_cases.json")
    ap.add_argument("--model", default=llm.DEFAULT_MODEL)
    ap.add_argument("--url", default=llm.DEFAULT_URL)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--show-errors", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=30.0)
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

    for case in cases:
        tokens = case["glosses"]
        expected = case["expected"]
        t0 = time.perf_counter()
        got = llm.translate(tokens, model=args.model, url=args.url, timeout=args.timeout)
        times.append(time.perf_counter() - t0)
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
        if not equal and len(errors) < args.show_errors:
            errors.append((tokens, expected, got, round(ratio, 2)))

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
    for tokens, expected, got, ratio in errors:
        print(f"  {' '.join(tokens):28s} -> {got!r} (ждали {expected!r}, {ratio})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
