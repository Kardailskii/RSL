# -*- coding: utf-8 -*-
"""Шаг 3: beam search + символьная LM на реальных русских словах.

Сравниваем три декодера на синтетических словах из реальных клипов букв:
  1. greedy (argmax + collapse),
  2. CTC prefix beam search без LM,
  3. beam search с символьной n-gram LM, обученной на глоссах Slovo.

Запуск: python tools/ctc_beam_words.py [--n 120] [--beam 12] [--alpha 0.7]
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import math
import os
import sys

import numpy as np
import pyarrow.parquet as pq
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import letter_features as lf  # noqa: E402
import train as tr  # noqa: E402
import train_ctc as C  # noqa: E402

CKPT = os.path.join(ROOT, "models", "ctc_continuous.pt")
CACHE = os.path.join(os.environ.get("TEMP", "."), "rsl_glosses.json")
ALPHABET = set("абвгдеёжзийклмнопрстуфхцчшщъыьэюя")


# ---------------- корпус и LM ----------------
def load_corpus():
    if os.path.exists(CACHE):
        with open(CACHE, encoding="utf-8") as f:
            return json.load(f)
    glosses = set()
    for path in glob.glob(os.path.join(ROOT, "data", "raw", "slovo_full_landmarks",
                                       "**", "*.parquet"), recursive=True):
        t = pq.read_table(path, columns=["gloss"])
        glosses.update(str(g).strip().lower() for g in t.column("gloss").to_pylist())
    words = sorted(w for w in glosses
                   if 3 <= len(w) <= 9 and set(w) <= ALPHABET and " " not in w)
    with open(CACHE, "w", encoding="utf-8") as f:
        json.dump(words, f, ensure_ascii=False)
    return words


class CharLM:
    """Простейшая n-gram LM с аддитивным сглаживанием (n=4)."""

    def __init__(self, words, n=4, k=0.1):
        self.n = n
        self.k = k
        self.vocab = sorted(ALPHABET)
        self.counts = collections.defaultdict(collections.Counter)
        self.ctx = collections.Counter()
        for w in words:
            s = "^" * (n - 1) + w + "$"
            for i in range(n - 1, len(s)):
                c = s[i]
                h = s[i - n + 1:i]
                self.counts[h][c] += 1
                self.ctx[h] += 1

    def logp(self, ch, hist):
        h = ("^" * (self.n - 1) + hist)[-(self.n - 1):]
        c = self.counts.get(h)
        v = len(self.vocab) + 1
        if not c:
            return math.log(self.k / (self.k * v + self.ctx.get(h, 0) + 1))
        return math.log((c.get(ch, 0) + self.k) / (self.ctx[h] + self.k * v))


# ---------------- beam search ----------------
def _logsumexp(vals):
    m = max(vals)
    return m + math.log(sum(math.exp(v - m) for v in vals))


def prefix_beam(logprobs, labels, blank, beam=12, lm=None, alpha=0.0, beta=0.0):
    """CTC prefix beam search. logprobs: (T,C) numpy."""
    beams = {(): (0.0, -math.inf)}   # prefix -> (log p_b, log p_nb)
    for t in range(logprobs.shape[0]):
        lp = logprobs[t]
        nxt = {}
        for pref, (p_b, p_nb) in beams.items():
            p_tot = np.logaddexp(p_b, p_nb)
            # blank
            b = nxt.get(pref, (-math.inf, -math.inf))
            nxt[pref] = (np.logaddexp(b[0], p_tot + lp[blank]), b[1])
            p_nb_new = b[1]
            last = pref[-1] if pref else None
            for k in range(labels_count):
                if k == blank:
                    continue
                score = lp[k]
                if lm is not None:
                    hist = "".join(chr_of[c] for c in pref[-3:])
                    score += alpha * lm.logp(chr_of[k], hist) + beta
                # продлить: после blank можно любой символ (p_tot),
                # после того же символа — только непустой путь (p_nb)
                e = nxt.get(pref + (k,), (-math.inf, -math.inf))
                base = p_nb if k == last else p_tot
                val = np.logaddexp(e[1], base + score)
                nxt[pref + (k,)] = (e[0], val)
                # повтор того же символа без продления
                if k == last:
                    e2 = nxt.get(pref, (-math.inf, -math.inf))
                    nxt[pref] = (e2[0], np.logaddexp(e2[1], p_nb + score))
        items = sorted(nxt.items(),
                       key=lambda kv: -float(np.logaddexp(kv[1][0], kv[1][1])))[:beam]
        beams = dict(items)
    best = max(beams.items(), key=lambda kv: float(np.logaddexp(kv[1][0], kv[1][1])))
    return list(best[0])


def greedy(logprobs, blank):
    pred = logprobs.argmax(-1)
    ids, run = [], -1
    for k in pred:
        if k != run:
            if k != blank:
                ids.append(int(k))
            run = int(k)
    return ids


# ---------------- данные ----------------
def build_pool():
    rows, lab_ids = tr.load_datasets([tr.DATA_DIR, tr.DATA_DIR_BUKVA])
    samples, _ = tr.build_samples([r for r in rows if r["split"] == "test"])
    pool = {}
    for raw, lab, *_ in samples:
        pool.setdefault(lab_ids[lab], []).append(raw)
    return pool, lab_ids


def make_stream(word, pool, rng, gap=3):
    frames = []
    for ch in word:
        k = ch.upper() if ch.upper() in pool else None
        if k is None or not pool.get(k):
            return None
        raw = pool[k][int(rng.integers(0, len(pool[k])))]
        if not frames:
            frames.extend([raw[0]] * 8)      # подводка: рука уже поднята
        frames.extend(list(raw))
        frames.extend([raw[-1]] * gap)
    frames.extend([frames[-1]] * 8)          # хвост, чтобы последняя буква успела
    return np.stack(frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--beam", type=int, default=12)
    ap.add_argument("--alpha", type=float, default=0.7)
    ap.add_argument("--beta", type=float, default=0.6)
    args = ap.parse_args()

    global labels_count, chr_of
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    labels = ckpt["labels"]
    blank = cfg["blank"]
    labels_count = len(labels) + 1
    chr_of = labels + [" "]

    model = C.CTCNet(in_dim=cfg["in_dim"], hidden=cfg["hidden"],
                     layers=cfg["layers"], n_classes=cfg["n_classes"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    corpus = load_corpus()
    lm = CharLM(corpus)
    print(f"корпус LM: {len(corpus)} слов | beam {args.beam} "
          f"| alpha {args.alpha} beta {args.beta}")

    pool, lab_ids = build_pool()
    print(f"букв в тест-пуле: {len(pool)}")
    cand = [w for w in corpus if all(ch.upper() in pool for ch in w)]
    rng = np.random.default_rng(11)
    words = list(rng.choice(cand, min(args.n, len(cand)), replace=False))

    res = {"greedy": [0, 0.0], "beam": [0, 0.0], "beam+lm": [0, 0.0]}
    shown = 0
    for w in words:
        stream = make_stream(w, pool, rng)
        if stream is None:
            continue
        x = lf.with_velocity(stream).astype(np.float32)
        with torch.inference_mode():
            logits = model(torch.from_numpy(x)[None])[0]
        lp = torch.log_softmax(logits, -1).cpu().numpy()

        variants = {
            "greedy": "".join(chr_of[i] for i in greedy(lp, blank)).lower(),
            "beam": "".join(chr_of[i] for i in prefix_beam(lp, labels, blank,
                                                           args.beam)).lower(),
            "beam+lm": "".join(chr_of[i] for i in prefix_beam(
                lp, labels, blank, args.beam, lm, args.alpha, args.beta)).lower(),
        }
        for k, txt in variants.items():
            res[k][0] += int(txt == w)
            res[k][1] += C.cer(txt, w)
        if shown < 8:
            print(f"  {w:<10} greedy {variants['greedy']:<10} "
                  f"beam {variants['beam']:<10} +lm {variants['beam+lm']}")
            shown += 1

    print(f"\nслов: {len(words)}")
    for k, (exact, cer_sum) in res.items():
        print(f"  {k:<8} word acc {exact / len(words):.3f} | CER {cer_sum / len(words):.3f}")


if __name__ == "__main__":
    main()
