# -*- coding: utf-8 -*-
"""Оценка рабочего ансамбля букв БЕЗ обучения (тот же инференс, что в приложении).

Загружает 5 чекпоинтов, берёт те же группы/веса/число сетей, что pose_hands.py,
прогоняет замороженный test и пишет матрицу ошибок + строку в docs/experiments.md.

Запуск:
    python tools/eval_ensemble.py
    python tools/eval_ensemble.py --tag "app ensemble no TTA"
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import letter_features as lf  # noqa: E402
import letter_model as lm  # noqa: E402
import pose_hands as ph  # noqa: E402
import train as tr  # noqa: E402

MODEL_FILES = (
    ("hand", "letter_classifier_hand.pt", ph.LETTER_NETS_HAND, ph.LETTER_WEIGHT_HAND),
    ("body", "letter_classifier_body.pt", ph.LETTER_NETS_BODY, ph.LETTER_WEIGHT_BODY),
    ("body_hard", "letter_classifier_body_hard.pt", ph.LETTER_NETS_BODY_HARD,
     ph.LETTER_WEIGHT_BODY_HARD),
    ("transformer", "letter_classifier_transformer.pt", ph.LETTER_NETS_TRANSFORMER,
     ph.LETTER_WEIGHT_TRANSFORMER),
    ("transformer2", "letter_classifier_transformer_patch2.pt",
     ph.LETTER_NETS_TRANSFORMER2, ph.LETTER_WEIGHT_TRANSFORMER2),
)


def _load_group_at(path, n_nets):
    if not os.path.exists(path):
        print("[!] нет модели:", os.path.basename(path))
        return [], None, None
    models, labels, cfg = lm.load_letter_model(path, ph.LETTER_DEVICE)
    return models[:n_nets], labels, cfg


def load_group(filename, n_nets):
    return _load_group_at(os.path.join(ph.MODELS_DIR, filename), n_nets)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Оценка рабочего ансамбля букв")
    ap.add_argument("--tag", default="app ensemble (no TTA)")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "docs"))
    ap.add_argument("--data-dir", action="append", default=None,
                    help="каталог датасета (можно несколько); по умолчанию Slovo + Bukva")
    ap.add_argument("--override", action="append", default=None,
                    metavar="ГРУППА=ПУТЬ",
                    help="подменить файл группы, напр. transformer2=models/_candidate.pt")
    ap.add_argument("--tta", type=int, default=1,
                    help="усреднить вероятности по N случайным временным окнам")
    ap.add_argument("--only", default=None, metavar="ГРУППА",
                    help="считать только одну группу (для per-family замера)")
    args = ap.parse_args(argv)

    data_dirs = args.data_dir or ([tr.DATA_DIR] +
                                  ([tr.DATA_DIR_BUKVA] if os.path.isdir(tr.DATA_DIR_BUKVA) else []))
    data_dirs = [d if os.path.isabs(d) else os.path.join(ROOT, d) for d in data_dirs]
    rows, labels = tr.load_datasets(data_dirs)
    test_rows = [r for r in rows if r["split"] == "test"]
    overrides = {}
    for item in args.override or []:
        name, _, path = item.partition("=")
        overrides[name.strip()] = path.strip()
    groups = []
    cfg = None
    for name, filename, n_nets, weight in MODEL_FILES:
        if args.only and name != args.only:
            continue
        filename = overrides.get(name, filename)
        if os.sep in filename or "/" in filename:
            models, glabels, gcfg = _load_group_at(
                os.path.join(ROOT, filename), n_nets)
        else:
            models, glabels, gcfg = load_group(filename, n_nets)
        if not models:
            continue
        if labels != glabels:
            print(f"[!] {filename}: другой порядок классов — пропускаю")
            continue
        groups.append((name, models, weight))
        cfg = cfg or gcfg
    if not groups:
        print("нет моделей для оценки")
        return 1
    n_frames = cfg["frames"]
    feat_ver = cfg.get("features", "v1")
    if feat_ver != lf.version():
        lf.set_version(feat_ver)
    samples, _ = tr.build_samples(test_rows)
    print(f"групп: {len(groups)}, сетей: {sum(len(m) for _, m, _ in groups)}, "
          f"окно: {n_frames}, признаки: {feat_ver}, тест: {len(samples)}")

    all_true, all_pred = [], []
    t0 = time.perf_counter()
    with torch.inference_mode():
        for i, (raw, y, _u, _vid, _ds) in enumerate(samples):
            n_tta = max(1, int(args.tta))
            acc_p = None
            for k in range(n_tta):
                rng = np.random.default_rng(1000 + k) if n_tta > 1 else None
                x = lf.with_velocity(lf.resample(raw, n_frames, rng=rng))
                probs = None
                wsum = 0.0
                for name, models, weight in groups:
                    xs = lf.to_hand_window(x) if name == "hand" else x
                    xb = torch.from_numpy(np.ascontiguousarray(xs))[None]
                    p = np.mean([torch.softmax(m(xb), 1)[0].cpu().numpy() for m in models],
                                axis=0)
                    probs = p * weight if probs is None else probs + p * weight
                    wsum += weight
                pk = probs / wsum
                acc_p = pk if acc_p is None else acc_p + pk
            probs = acc_p / n_tta
            all_pred.append(int(probs.argmax()))
            all_true.append(y)
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(samples)}")
    y = np.array(all_true)
    pred = np.array(all_pred)
    acc = float((y == pred).mean())
    from sklearn.metrics import confusion_matrix, f1_score
    macro_f1 = f1_score(y, pred, average="macro", zero_division=0)
    print(f"\naccuracy: {acc:.3f} | macro F1: {macro_f1:.3f} | "
          f"время: {time.perf_counter() - t0:.1f} с")

    print("\nпо буквам (recall):")
    recalls = []
    for i, ch in enumerate(labels):
        mask = y == i
        if mask.sum():
            r = float((pred[mask] == i).mean())
            recalls.append((r, ch, int(mask.sum())))
    for r, ch, n in sorted(recalls):
        print(f"   {ch}: {r:.2f} ({n})")

    pairs = []
    for i in range(len(labels)):
        for j in range(len(labels)):
            if i != j and ((y == i) & (pred == j)).sum():
                pairs.append((int(((y == i) & (pred == j)).sum()), labels[i], labels[j]))
    pairs.sort(reverse=True)
    print("\nтоп путаниц:")
    for n, a, b in pairs[:10]:
        print(f"   {a} -> {b}: {n}")

    os.makedirs(args.out_dir, exist_ok=True)
    cm = confusion_matrix(y, pred, labels=list(range(len(labels))))
    tr.plot_confusion(cm, labels, os.path.join(args.out_dir, "confusion_matrix.png"),
                      title="Матрица ошибок: рабочий ансамбль (без TTA)")
    log = os.path.join(args.out_dir, "experiments.md")
    new = not os.path.exists(log)
    with open(log, "a", encoding="utf-8") as f:
        if new:
            f.write("# Эксперименты\n\n| дата | эксперимент | окно | val | test | macro F1 | время |\n"
                    "|---|---|---|---|---|---|---|\n")
        import time as _t
        f.write(f"| {_t.strftime('%Y-%m-%d %H:%M')} | {args.tag} | {n_frames} | - | "
                f"{acc:.3f} | {macro_f1:.3f} | {time.perf_counter() - t0:.0f} с |\n")
    print("\nматрица:", os.path.join(args.out_dir, "confusion_matrix.png"))
    print("журнал: ", log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
