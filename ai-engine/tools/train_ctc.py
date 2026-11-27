# -*- coding: utf-8 -*-
"""CTC для непрерывной речи: буквы/пробелы идут потоком, blank — пустой токен.

Данных непрерывной речи нет, поэтому собираем синтетические последовательности:
берём клипы отдельных букв и склеиваем их подряд (с короткими паузами внутри
слова и длинными — между словами). CTC сам выравнивает кадры и учится вставлять
blank в паузах/переходах.

Словарь: 33 буквы + пробел (индекс 33) + blank (индекс 34, только для CTC).

Запуск:
    python tools/train_ctc.py --epochs 30
Сохраняет models/ctc_continuous.pt
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import letter_features as lf  # noqa: E402
import train as tr  # noqa: E402

OUT = os.path.join(ROOT, "models", "ctc_continuous.pt")


# ---------------- данные ----------------
def build_pool(rows):
    """Клипы по буквам: {буква: [raw (T,56), ...]} для train-сплита."""
    samples, _ = tr.build_samples([r for r in rows if r["split"] == "train"])
    pool = {}
    for raw, lab, *_ in samples:
        pool.setdefault(lab, []).append(raw)
    return pool


def stretch(raw, n, rng):
    """Растянуть/сжать клип до n кадров (+ небольшой джиттер)."""
    n = max(6, int(n * rng.uniform(0.85, 1.15)))
    return lf.resample(raw, n, rng=rng)


def letter_duration(rng):
    """Длительность буквы как в реальных клипах (T median 44, p10 30, p90 64)."""
    if rng.random() < 0.15:
        return int(rng.integers(18, 30))
    return int(np.clip(rng.normal(44, 10), 24, 72))


def make_sequence(pool, rng, vocab, letters_idx, augment=True):
    """Собрать непрерывную последовательность кадров и метки (буквы/пробел)."""
    n_words = int(rng.integers(1, 3))
    frames, targets = [], []
    letter_ids = list(letters_idx)
    for w in range(n_words):
        n_letters = int(rng.integers(1, 5))
        for k in range(n_letters):
            lid = int(rng.choice(letter_ids))
            clips = pool.get(lid)
            if not clips:
                continue
            raw = clips[int(rng.integers(0, len(clips)))]
            seg = stretch(raw, letter_duration(rng), rng)
            if augment:
                seg = lf.augment(seg, rng, noise=0.008, max_rot_deg=8,
                                 max_scale=0.05, drop=0.02)
            frames.append(seg)
            targets.append(lid)
            # пауза между буквами внутри слова (blank-кадры)
            if k < n_letters - 1:
                gap = int(rng.integers(2, 7))
                frames.append(np.repeat(seg[-1:], gap, axis=0))
        # пауза между словами и метка «пробел»
        if w < n_words - 1:
            gap = int(rng.integers(5, 13))
            frames.append(np.repeat(frames[-1][-1:], gap, axis=0))
            targets.append(vocab["space"])
    if not frames:
        return None
    x = np.concatenate(frames, axis=0)
    x = lf.with_velocity(x)          # (T,111), скорости причинные
    return x, np.array(targets, np.int64)


def make_silence(pool, rng):
    """Пустая последовательность: рука стоит/висит (blank-кадры, меток нет)."""
    key = int(rng.choice(list(pool.keys())))
    raw = pool[key][int(rng.integers(0, len(pool[key])))]
    n = int(rng.integers(50, 140))
    frame = raw[-1].copy()
    if rng.random() < 0.5:
        frame = lf.augment(frame[None].astype(np.float32), rng,
                           noise=0.01, max_rot_deg=6, max_scale=0.03)[0]
    x = np.repeat(frame[None], n, axis=0)
    x = lf.with_velocity(x)
    return x, np.zeros(0, np.int64)


def collate(batch):
    xs, ys = zip(*batch)
    lengths = torch.tensor([len(x) for x in xs], dtype=torch.int32)
    ylens = torch.tensor([len(y) for y in ys], dtype=torch.int32)
    xpad = torch.zeros(len(xs), int(lengths.max()), xs[0].shape[1])
    ypad = torch.zeros(len(ys), int(ylens.max()), dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        xpad[i, :len(x)] = torch.from_numpy(x)
        ypad[i, :len(y)] = torch.from_numpy(y)
    return xpad, lengths, ypad, ylens


# ---------------- модель ----------------
class CTCNet(nn.Module):
    """Причинная 1D-свёртка + BiLSTM -> логиты по кадрам (буквы/пробел/blank)."""

    def __init__(self, in_dim=lf.FEATURE_DIM, hidden=192, layers=3,
                 n_classes=35, dropout=0.2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_dim, hidden, 5, stride=2, padding=2),
            nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.Conv1d(hidden, hidden, 5, padding=2), nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.rnn = nn.LSTM(hidden, hidden, num_layers=layers, batch_first=True,
                           bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden * 2, n_classes)

    def forward(self, x):
        # x: (B,T,111) -> (B,T,C)
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        h, _ = self.rnn(h)
        return self.head(h)


def peak_times(logits, lengths, blank, th=0.5, refractory=3):
    """Позиции пиков (индексы шагов модели) для спайковой CTC."""
    probs = logits.softmax(-1)
    pred = probs.argmax(-1)
    out = []
    for i in range(pred.shape[0]):
        L = int(lengths[i])
        pn = (1.0 - probs[i, :L, blank]).cpu().numpy()
        pr = pred[i, :L].cpu().numpy()
        peaks = []
        for t in range(L):
            if pn[t] < th or pr[t] == blank:
                continue
            lo, hi = max(0, t - refractory), min(L, t + refractory + 1)
            if pn[t] < pn[lo:hi].max():
                continue
            if peaks and t - peaks[-1] <= refractory and pr[t] == pr[peaks[-1]]:
                if pn[t] > pn[peaks[-1]]:
                    peaks[-1] = t
                continue
            peaks.append(t)
        out.append(peaks)
    return out


def peak_decode(logits, lengths, blank, th=0.5, refractory=3):
    """Декодер для «спайковой» CTC: буква = локальный пик не-blank.

    Модель обучена выдавать один кадр на букву (blank 94-98%), поэтому
    run-length декодер теряет буквы. Здесь: берём p(не blank), оставляем
    локальные максимумы выше th с подавлением в окне +-refractory кадров.
    """
    probs = logits.softmax(-1)
    pred = probs.argmax(-1)
    peaks = peak_times(logits, lengths, blank, th, refractory)
    return [[int(pred[i, t]) for t in pk] for i, pk in enumerate(peaks)]


def greedy_decode(logits, lengths, blank, min_run=1, min_prob=0.90):
    """logits (B,T,C) -> строки (буквы/пробел).

    Склеиваем повторы и выбрасываем blank; буква засчитывается, только если
    держится min_run кадров подряд и средняя уверенность по run не ниже
    min_prob — так одиночные ложные всплески на «тишине» не превращаются
    в буквы, а настоящая одиночная буква проходит.
    """
    probs = logits.softmax(-1)
    pred = logits.argmax(-1)
    out = []
    for i in range(pred.shape[0]):
        ids = []
        run_k, run_n, run_p = -1, 0, 0.0
        for t in range(int(lengths[i])):
            k = int(pred[i, t])
            if k == run_k:
                run_n += 1
                run_p += float(probs[i, t, k])
            else:
                if (run_k != blank and run_k != -1 and run_n >= min_run
                        and run_p / run_n >= min_prob):
                    ids.append(run_k)
                run_k, run_n, run_p = k, 1, float(probs[i, t, k])
        if (run_k != blank and run_k != -1 and run_n >= min_run
                and run_p / run_n >= min_prob):
            ids.append(run_k)
        out.append(ids)
    return out


def make_vocab(labels):
    vocab = {lab: i for i, lab in enumerate(labels)}
    vocab["space"] = len(labels)
    vocab["blank"] = len(labels) + 1
    return vocab


def ids_to_text(ids, labels, space_id):
    return "".join(" " if i == space_id else labels[i] for i in ids)


def cer(pred_text, true_text):
    """Character error rate (Левенштейн / длина эталона)."""
    a, b = pred_text, true_text
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / max(1, len(b))


def main(argv=None):
    ap = argparse.ArgumentParser(description="CTC-модель непрерывной речи")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--hidden", type=int, default=192)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--n-train", type=int, default=4000)
    ap.add_argument("--n-test", type=int, default=600)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    rows, labels = tr.load_datasets([tr.DATA_DIR, tr.DATA_DIR_BUKVA])
    pool = build_pool(rows)
    print(f"букв в пуле: {len(pool)}")
    vocab = make_vocab(labels)
    n_classes = len(labels) + 2
    space_id = vocab["space"]
    blank = vocab["blank"]

    # train-последовательности
    rng = np.random.default_rng(args.seed)
    train_set = []
    while len(train_set) < args.n_train:
        if rng.random() < 0.12:
            train_set.append(make_silence(pool, rng))
            continue
        s = make_sequence(pool, rng, vocab, list(pool.keys()))
        if s is not None and len(s[1]) >= 1:
            train_set.append(s)
    print(f"train последовательностей: {len(train_set)}")

    # тест: буквы из test-сплита (другие люди)
    test_samples, _ = tr.build_samples([r for r in rows if r["split"] == "test"])
    test_pool = {}
    for raw, lab, *_ in test_samples:
        test_pool.setdefault(lab, []).append(raw)
    rng_t = np.random.default_rng(args.seed + 1)
    test_set, test_texts = [], []
    while len(test_set) < args.n_test:
        s = make_sequence(test_pool, rng_t, vocab, list(test_pool.keys()))
        if s is None:
            continue
        x, y = s
        test_set.append((x, y))
        test_texts.append(ids_to_text([int(v) for v in y], labels, space_id))
    print(f"test последовательностей: {len(test_set)}")

    rng_v = np.random.default_rng(args.seed + 2)
    idx = rng_v.permutation(len(train_set))
    n_val = max(50, len(train_set) // 10)
    val_set = [train_set[i] for i in idx[:n_val]]
    train_set = [train_set[i] for i in idx[n_val:]]
    print(f"train {len(train_set)} | val {len(val_set)}")

    dl = torch.utils.data.DataLoader(train_set, batch_size=args.batch, shuffle=True,
                                     collate_fn=collate)
    model = CTCNet(hidden=args.hidden, layers=args.layers,
                   n_classes=n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.CTCLoss(blank=blank, zero_infinity=True)

    def evaluate(dataset=None):
        dataset = test_set if dataset is None else dataset
        refs = ([ids_to_text([int(v) for v in y], labels, space_id) for _x, y in dataset]
                if dataset is not test_set else test_texts)
        model.eval()
        losses, cers, exact = 0.0, [], 0
        with torch.inference_mode():
            for i in range(0, len(dataset), args.batch):
                chunk = dataset[i:i + args.batch]
                x, xl, y, yl = collate(chunk)
                logits = model(x.to(device))
                xl2 = (xl + 1) // 2
                loss = crit(logits.transpose(0, 1), y.to(device), xl2, yl)
                losses += float(loss)
                preds = greedy_decode(logits.cpu(), xl2, blank)
                for j, ids in enumerate(preds):
                    txt = ids_to_text(ids, labels, space_id)
                    ref = refs[i + j]
                    cers.append(cer(txt, ref))
                    exact += txt == ref
        return (losses / max(1, len(dataset) // args.batch), float(np.mean(cers)),
                float(np.mean(np.array(cers) < 0.2)), exact / len(dataset))

    best_val_cer, best_state = 1e9, None
    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for batch in dl:
            x, xl, y, yl = batch
            x = x.to(device)
            logits = model(x)
            xl2 = (xl + 1) // 2
            loss = crit(logits.transpose(0, 1), y.to(device), xl2, yl)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss) * len(x)
        sched.step()
        if epoch == 1 or epoch % 5 == 0:
            _vloss, vcer, _a, _e = evaluate(val_set)
            if vcer < best_val_cer:
                best_val_cer = vcer
                best_state = {k: t.detach().cpu().clone()
                              for k, t in model.state_dict().items()}
            _tloss, tcer, tacc, texact = evaluate()
            print(f"  эпоха {epoch:2d}: loss {total / len(train_set):.3f} | "
                  f"val CER {vcer:.3f} | test CER {tcer:.3f} | CER<20% {tacc:.2f} | "
                  f"точных {texact:.2f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    vloss, vcer, vacc20, vexact = evaluate()
    print(f"\nИТОГ: test loss {vloss:.3f} | CER {vcer:.3f} | CER<20% {vacc20:.3f} | "
          f"точных последовательностей {vexact:.3f} | время {(time.perf_counter()-t0):.0f} с")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "labels": labels,
        "vocab": vocab,
        "config": {"in_dim": lf.FEATURE_DIM, "hidden": args.hidden,
                   "layers": args.layers, "n_classes": n_classes,
                   "blank": blank, "space": space_id,
                   "epochs": args.epochs, "n_train": args.n_train},
        "metrics": {"cer": vcer, "exact": vexact},
    }, OUT)
    print("сохранено:", OUT)


if __name__ == "__main__":
    main()
