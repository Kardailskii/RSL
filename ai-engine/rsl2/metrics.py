"""Метрики live-протокола RSL-2.

Оцениваем не только точность, но и то, что важно в приложении:
перепутывание буквы со словом, ложные срабатывания и задержку.
"""

from __future__ import annotations

import argparse
import json
import statistics


def norm(text):
    return (text or "").strip().lower().replace("ё", "е")


def letter_accuracy(records):
    items = [r for r in records if r.get("ref_kind") == "letter"]
    if not items:
        return None
    good = sum(1 for r in items if r.get("pred_kind") == "letter"
               and norm(r.get("pred")) == norm(r.get("ref")))
    return good / len(items)


def word_hit(records):
    items = [r for r in records if r.get("ref_kind") == "word"]
    if not items:
        return None
    good = sum(1 for r in items if r.get("pred_kind") == "word"
               and norm(r.get("pred")) == norm(r.get("ref")))
    return good / len(items)


def letter_to_word_rate(records):
    """Доля букв, которые приложение выдало за слово. Цель — 0."""
    items = [r for r in records if r.get("ref_kind") == "letter"]
    if not items:
        return None
    bad = sum(1 for r in items if r.get("pred_kind") == "word" and r.get("pred"))
    return bad / len(items)


def false_per_minute(records):
    """Срабатывания там, где жеста не было (ref пустой)."""
    if not records:
        return None
    duration = max(r.get("t", 0.0) for r in records)
    false = sum(1 for r in records if not r.get("ref") and r.get("pred"))
    minutes = duration / 60.0 if duration > 0 else 0.0
    return false / minutes if minutes > 0 else float(false)


def latency_stats(records):
    values = [r["latency_ms"] for r in records if r.get("latency_ms") is not None]
    if not values:
        return {}
    values.sort()
    p = lambda q: values[min(len(values) - 1, int(round(q * (len(values) - 1))))]
    return {"n": len(values), "mean": round(statistics.fmean(values), 1),
            "p50": round(p(0.50), 1), "p95": round(p(0.95), 1), "max": round(values[-1], 1)}


def summarize(records):
    out = {
        "records": len(records),
        "letter_acc": letter_accuracy(records),
        "word_hit": word_hit(records),
        "letter_to_word": letter_to_word_rate(records),
        "false_per_min": false_per_minute(records),
        "latency_ms": latency_stats(records),
    }
    return out


def load_jsonl(path):
    records = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main(argv=None):
    ap = argparse.ArgumentParser(description="Метрики live-протокола RSL-2")
    ap.add_argument("path", help="JSONL с записями ref/ref_kind/pred/pred_kind/latency_ms/t")
    args = ap.parse_args(argv)
    result = summarize(load_jsonl(args.path))
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
