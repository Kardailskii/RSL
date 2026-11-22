# -*- coding: utf-8 -*-
"""Offline-оценка word-spotting: слова vs дактиль, настройка шлюза.

Считает вероятности word-head по окнам для test-клипов слов и букв, затем
симулирует live-шлюз (min_frames / stride / stable_windows / conf / cooldown /
motion gate). Нужен, чтобы не ловить ложные слова на дактиле.

Буквы загружаются с body (body_path), как в live. Live-гард по буквам
(WORD_LETTER_GUARD_SEC / WORD_LETTER_CONF_GUARD) здесь не симулируется,
поэтому оценка ложных слов консервативная.

Запуск:
    python tools/eval_unified_stream.py
    python tools/eval_unified_stream.py --refresh
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, deque

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pose_clip_dataset as pcd  # noqa: E402
import pose_tokens as pt  # noqa: E402
from train_unified import split_letters, split_words  # noqa: E402
from word_infer import DEFAULT_WORD_GATE, UnifiedWordRecognizer  # noqa: E402

MODEL = os.path.join(ROOT, "models", "unified_pose.pt")
CACHE = os.path.join(ROOT, "cache", "unified_stream_cache.json")


class EvalRecognizer(UnifiedWordRecognizer):
    """Запоминает вероятность и движение для каждого предсказания."""

    def _predict(self, width, height):
        p = super()._predict(width, height)
        lp = self.last_letter_probs
        lconf = float(lp.max()) if lp is not None else 0.0
        lmargin = (float(np.sort(lp)[-1] - np.sort(lp)[-2])
                   if lp is not None else 0.0)
        lidx = int(np.argmax(lp)) if lp is not None else -1
        gprob = self.last_gate_prob if self.last_gate_prob is not None else -1.0
        frames = list(self.buffer)
        self.last_pred = (self.frame_i, p,
                          self._motion(frames[:-20], width, height),
                          self._motion(frames[-20:], width, height),
                          lconf, lmargin, float(gprob), lidx)
        return p

    @staticmethod
    def _motion(frames, width, height):
        if len(frames) < 2:
            return 0.0
        diag = float(np.hypot(width, height)) or 1.0
        vals = []
        for a, b in zip(frames, frames[1:]):
            arr_a = pt.to_pixels(a[0], width, height)
            arr_b = pt.to_pixels(b[0], width, height)
            mask_a, mask_b = a[1], b[1]
            for slot in range(2):
                if mask_a[slot] > 0.5 and mask_b[slot] > 0.5:
                    d = np.linalg.norm(
                        arr_b[slot, :, :2] - arr_a[slot, :, :2], axis=1)
                    vals.append(float(d.mean()))
        return float(np.mean(vals) / diag) if vals else 0.0


def extract(rows, stride=1, fps=30.0, gate_path=None):
    rec = EvalRecognizer(MODEL, window=96, stride=stride,
                         stable_windows=10 ** 6, conf_threshold=2.0,
                         cooldown_sec=10 ** 6, min_frames=8,
                         gate_path=gate_path)
    out = []
    t0 = time.perf_counter()
    for n, row in enumerate(rows):
        z = np.load(row["path"])
        hands = np.asarray(z["hands"], np.float32)
        mask = np.asarray(z["mask"], np.float32)
        if "body" in z:
            body = np.asarray(z["body"], np.float32)
            bmask = np.asarray(z["body_mask"], np.float32)
        elif row.get("body_path") and os.path.exists(row["body_path"]):
            body = np.load(row["body_path"])["pose"]
            bmask = np.ones(body.shape[0], np.float32)
        else:
            body, bmask = None, None
        rec.reset()
        rec.frame_i = 0
        rec.no_hand_since = None
        rec.last_pred = None
        rec._last_recorded = None
        preds = []
        for i in range(len(hands)):
            hh = [{"kpts": hands[i, slot]} for slot in range(2)
                  if mask[i, slot] > 0.5]
            b = (body[i] if body is not None and i < len(body)
                 and i < len(bmask) and bmask[i] > 0.5 else None)
            rec.update(hh, body=b, width=int(row["width"]),
                       height=int(row["height"]), now=i / fps)
            if rec.last_pred is not None and rec.last_pred is not rec._last_recorded:
                rec._last_recorded = rec.last_pred
                fi, p, ma, mr, lc, lm, gp, li = rec.last_pred
                preds.append([int(fi), p.tolist(), float(ma), float(mr),
                              float(lc), float(lm), float(gp), int(li)])
        out.append({"label": int(row["label"]), "preds": preds})
        if (n + 1) % 50 == 0:
            print(f"  {n + 1}/{len(rows)} | {time.perf_counter() - t0:.0f}s")
    return out


def simulate(item, labels, threshold, stable_n, cooldown_sec, stride=3,
             fps=30.0, min_frames=24, motion_key=None, motion_min=0.0,
             letter_gate=None, letter_margin_gate=None, word_gate=None,
             gate_agg="mean", letter_stable_n=0, letter_stable_k=2,
             letter_top=0.5):
    smooth = []
    lconfs, lmargins, gprobs = [], [], []
    lidx_hist = deque(maxlen=max(1, int(letter_stable_n)))
    stable_label, stable_count = None, 0
    last_emit, last_t = None, -1e9
    events = []
    for fi, p, mot_all, mot_recent, lconf, lmargin, gprob, lidx in item["preds"]:
        if fi < min_frames or fi % stride:
            continue
        t = fi / fps
        smooth.append(np.asarray(p, np.float32))
        if len(smooth) > 5:
            smooth.pop(0)
        lconfs.append(float(lconf))
        lmargins.append(float(lmargin))
        gprobs.append(float(gprob))
        lidx_hist.append(int(lidx))
        if len(lconfs) > 5:
            lconfs.pop(0)
            lmargins.pop(0)
            gprobs.pop(0)
        w = 0.7 ** np.arange(len(smooth) - 1, -1, -1)
        avg = np.average(np.stack(smooth), axis=0, weights=w)
        avg_l = float(np.average(np.asarray(lconfs), weights=w))
        avg_lm = float(np.average(np.asarray(lmargins), weights=w))
        if gate_agg == "max":
            avg_g = float(np.max(gprobs))
        elif gate_agg == "min":
            avg_g = float(np.min(gprobs))
        elif gate_agg == "min3":
            avg_g = float(np.min(gprobs[-3:]))
        elif gate_agg == "median":
            avg_g = float(np.median(gprobs))
        elif gate_agg == "top2":
            avg_g = float(np.mean(sorted(gprobs)[-2:]))
        else:
            avg_g = float(np.average(np.asarray(gprobs), weights=w))
        idx = int(avg.argmax())
        label, conf = labels[idx], float(avg[idx])
        if label == stable_label:
            stable_count += 1
        else:
            stable_label, stable_count = label, 1
        mot = mot_all if motion_key == "motion_all" else mot_recent
        if motion_key and mot < motion_min:
            stable_label, stable_count = None, 0
            continue
        if letter_gate is not None and avg_l >= letter_gate:
            continue
        if letter_margin_gate is not None and avg_lm >= letter_margin_gate:
            continue
        if letter_stable_n:
            counts = Counter(lidx_hist)
            _, cnt = counts.most_common(1)[0]
            if cnt >= letter_stable_k and avg_l >= letter_top:
                continue
        if word_gate is not None and avg_g < word_gate:
            continue
        if (stable_count >= stable_n and conf >= threshold
                and (label != last_emit or t - last_t >= cooldown_sec)):
            events.append((round(t, 2), label, round(conf, 3), round(mot, 4)))
            last_emit, last_t = label, t
            stable_count = 0
    return events


def summarize(words, letters, labels, **kw):
    w_hit = w_wrong = w_none = 0
    for it in words:
        ev = simulate(it, labels, **kw)
        if not ev:
            w_none += 1
        elif any(e[1] == labels[it["label"]] for e in ev):
            w_hit += 1
        else:
            w_wrong += 1
    l_false = sum(1 for it in letters if simulate(it, labels, **kw))
    n_w, n_l = len(words), len(letters)
    hit, wrong = w_hit / max(n_w, 1), w_wrong / max(n_w, 1)
    false = l_false / max(n_l, 1)
    return {"word_hit": hit, "word_wrong": wrong,
            "word_none": w_none / max(n_w, 1), "letter_false": false,
            "score": hit - 0.5 * wrong - 0.5 * false}


def motion_stats(items, key):
    vals = [p[2 if key == "motion_all" else 3] for it in items for p in it["preds"]]
    if not vals:
        return "n/a"
    a = np.asarray(vals)
    return " ".join(f"p{q}={np.percentile(a, q):.4f}"
                    for q in (10, 50, 75, 90, 95))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--gate", default="",
                    help="путь к word-vs-letter gate (.pt)")
    args = ap.parse_args()
    gate_path = args.gate or None

    ckpt = torch.load(MODEL, map_location="cpu", weights_only=False)
    labels = list(ckpt["word_labels"])
    wr, _ = pcd.load_word_rows()
    lr, _ = pcd.load_letter_rows()
    test_users = json.load(open(os.path.join(
        pcd.WORD_DEFAULT, "split_signers.json"), encoding="utf-8"))["test_users"]
    _, _, wte = split_words(wr, test_users, 0.15, 42)
    _, _, lte = split_letters(lr, 0.1, 42)
    print(f"word test {len(wte)} | letter test {len(lte)}")

    gate_file = gate_path or DEFAULT_WORD_GATE
    print("gate:", gate_file if os.path.exists(gate_file) else "нет")
    stamp = {"model_mtime": os.path.getmtime(MODEL),
             "gate": os.path.basename(gate_file),
             "gate_mtime": (os.path.getmtime(gate_file)
                            if os.path.exists(gate_file) else 0),
             "n_word": len(wte), "n_letter": len(lte), "stride": 1,
             "min_frames": 8, "format": 5}
    data = None
    if os.path.exists(CACHE) and not args.refresh:
        try:
            cached = json.load(open(CACHE, encoding="utf-8"))
            if cached.get("stamp") == stamp:
                data = cached
                print("кэш:", CACHE)
        except Exception:  # noqa: BLE001
            data = None
    if data is None:
        print("считаю word test...")
        words = extract(wte, gate_path=gate_path)
        print("считаю letter test...")
        letters = extract(lte, gate_path=gate_path)
        data = {"stamp": stamp, "words": words, "letters": letters}
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        json.dump(data, open(CACHE, "w", encoding="utf-8"))
        print("сохранено:", CACHE)
    else:
        words, letters = data["words"], data["letters"]

    print("\n=== движение (нормализовано по диагонали кадра) ===")
    print("word  all   ", motion_stats(words, "motion_all"))
    print("word  last20", motion_stats(words, "motion_recent"))
    print("letter all  ", motion_stats(letters, "motion_all"))
    print("letter last20", motion_stats(letters, "motion_recent"))

    print("\n=== базовый шлюз (min_frames=24, stride=3) ===")
    base = summarize(words, letters, labels, threshold=0.6, stable_n=3,
                     cooldown_sec=1.2, stride=3, min_frames=24)
    print({k: round(v, 3) for k, v in base.items()})

    print("\n=== min_frames / stride / stable_n / threshold / word_gate ===")
    best = []
    for min_frames in (8, 12, 16, 24, 32):
        for stride in (2, 3, 4):
            for stable_n in (2, 3, 4):
                for th in (0.60, 0.70, 0.80, 0.85, 0.90):
                    for wg in (None, 0.001, 0.002, 0.005, 0.01, 0.02,
                               0.03, 0.05, 0.10, 0.20, 0.30):
                        r = summarize(words, letters, labels, threshold=th,
                                      stable_n=stable_n, cooldown_sec=1.2,
                                      stride=stride, min_frames=min_frames,
                                      word_gate=wg)
                        best.append((r["score"], min_frames, stride,
                                     stable_n, th, wg, r))
    best.sort(reverse=True, key=lambda x: x[0])
    for score, mf, st, sn, th, wg, r in best[:20]:
        print(f"  mf={mf:2d} st={st} n={sn} th={th:.2f} wg={wg} | "
              f"word hit {r['word_hit']:.3f} wrong {r['word_wrong']:.3f} "
              f"none {r['word_none']:.3f} | letter false {r['letter_false']:.3f} "
              f"| score {score:.3f}")

    print("\n=== live config: pose_hands --words --unified ===")
    live = summarize(words, letters, labels, threshold=0.50, stable_n=2,
                     cooldown_sec=1.2, stride=2, min_frames=16,
                     word_gate=0.002, gate_agg="mean")
    print({k: round(v, 3) for k, v in live.items()})


if __name__ == "__main__":
    main()
