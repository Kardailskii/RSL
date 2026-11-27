# -*- coding: utf-8 -*-
"""Обучение классификатора дактильных букв РЖЯ (33 класса).

Данные: Slovo + Bukva (оба — дактиль РЖЯ), split по исполнителям.
Модель: двунаправленный LSTM по окну кадров; в признаках есть скорость (dx, dy),
поэтому динамические буквы (Ё, Й, Ц, Щ, Ъ, Ь, Д, З) различаются лучше.

Запуск:
    python train.py                       # Slovo + Bukva (если скачана)
    python train.py --data-dir data/slovo_dactyl
    python train.py --frames 64 --epochs 150 --seeds 42,43,44 --tta 8

Артефакты: models/letter_classifier.pt, docs/confusion_matrix.png, docs/experiments.md
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn

import letter_features as lf
from letter_model import build_letter_net

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data", "slovo_dactyl")
DATA_DIR_BUKVA = os.path.join(ROOT, "data", "bukva_dactyl")
MODELS_DIR = os.path.join(ROOT, "models")
DOCS_DIR = os.path.join(ROOT, "docs")


# -=-=-=-=-=-=-=-=-=-=-= данные -=-=-=-=-=-=-=-=-=-=-=--=
def _load_split(data_dir, rows):
    """test-исполнители для каталога. Если splits.json нет — смотрим
    split_signers.json (явно замороженный сплит), иначе строим по флагу train."""
    path = os.path.join(data_dir, "splits.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        signers_path = os.path.join(data_dir, "split_signers.json")
        if os.path.exists(signers_path):
            with open(signers_path, encoding="utf-8") as f:
                frozen = set(json.load(f).get("test_users", []))
            if frozen and frozen != set(data.get("test_users", [])):
                print(f"[!] {os.path.basename(data_dir)}: splits.json и "
                      f"split_signers.json расходятся; используется splits.json")
        return set(data["test_users"])
    signers_path = os.path.join(data_dir, "split_signers.json")
    if os.path.exists(signers_path):
        with open(signers_path, encoding="utf-8") as f:
            return set(json.load(f).get("test_users", []))
    by_user = {}
    for r in rows:
        by_user.setdefault(r["user_id"], set()).add(str(r["train"]).lower() == "true")
    test_users = {u for u, flags in by_user.items()
                  if len(flags) == 1 and not next(iter(flags))}
    mixed = sum(1 for flags in by_user.values() if len(flags) > 1)
    if mixed:
        print(f"[!] {os.path.basename(data_dir)}: у {mixed} исполнителей смешанные "
              f"train/test — беру только чистых test-пользователей")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"test_users": sorted(test_users), "note": "построено из train-флага"},
                  f, ensure_ascii=False, indent=1)
    return test_users


def load_datasets(data_dirs):
    """Собрать строки всех датасетов в единый формат с общими индексами классов.

    Классы объединяются по имени: сначала идут классы первого датасета, затем
    новые классы из остальных (например, «ФОН» из датасета фоновых жестов).
    """
    all_rows = []
    parts = []
    for data_dir in data_dirs:
        meta_path = os.path.join(data_dir, "metadata.csv")
        if not os.path.exists(meta_path):
            print("[!] пропускаю датасет (нет metadata.csv):", data_dir)
            continue
        rows = list(csv.DictReader(open(meta_path, encoding="utf-8")))
        labels = lf.load_labels(data_dir)
        parts.append((data_dir, rows, labels))

    base_labels = []
    for _d, _r, labels in parts:
        for ch in labels:
            if ch not in base_labels:
                base_labels.append(ch)
    if not base_labels:
        raise SystemExit("не найдено ни одного датасета")

    for data_dir, rows, labels in parts:
        letter_to_id = {ch: i for i, ch in enumerate(base_labels)}
        test_users = _load_split(data_dir, rows)
        name = os.path.basename(data_dir)
        n_test = n_train = 0
        for r in rows:
            label = r["label"].strip()
            if label not in letter_to_id:
                continue
            split = "test" if r["user_id"] in test_users else "train"
            n_test += split == "test"
            n_train += split == "train"
            all_rows.append({
                "id": r["attachment_id"],
                "path": os.path.join(ROOT, r["path"]),
                "label": label,
                "label_id": letter_to_id[label],
                "user_id": f"{name}:{r['user_id']}",
                "dataset": name,
                "split": split,
                "T": int(float(r["T"])),
                "width": int(float(r["width"])) if r.get("width") else 0,
                "height": int(float(r["height"])) if r.get("height") else 0,
            })
        print(f"{name}: {len(rows)} клипов | train {n_train} / test {n_test} | "
              f"исполнителей {len({r['user_id'] for r in rows})}")
    return all_rows, base_labels


def expand_class_rows(state, old_n, new_n):
    """Расширить выходной слой с old_n до new_n классов (новые классы — средним)."""
    out = {}
    extra = new_n - old_n
    for k, v in state.items():
        if v.dim() >= 1 and v.shape[0] == old_n and (v.dim() == 1 or v.shape[-1] != old_n):
            if v.dim() == 1:
                fill = v.mean().expand(extra).clone()
            else:
                fill = v.mean(dim=0, keepdim=True).expand(extra, *v.shape[1:]).clone()
            out[k] = torch.cat([v, fill], dim=0)
        else:
            out[k] = v
    return out


def build_samples(rows, cache=None):
    """строки -> (features (T,56), label_id, user_id, id, dataset)."""
    samples = []
    skipped = 0
    for row in rows:
        key = row["id"]
        if cache is not None and key in cache:
            feats = cache[key]
        else:
            try:
                z = np.load(row["path"])
                hands = np.asarray(z["hands"], np.float32)
                # ВАЖНО: Slovo хранит нормализованные координаты (0..1), а Bukva и
                # камера — пиксели. Приводим всё к пикселям: иначе канонизация
                # «сплющивает» кисть по разным осям (1920x1080) и модель учится
                # на искажённых пропорциях, которых не бывает на камере.
                if hands.size and np.nanmax(hands[..., :2]) <= 2.0:
                    w = float(row.get("width") or 0)
                    h = float(row.get("height") or 0)
                    if w > 2 and h > 2:
                        hands = hands.copy()
                        hands[..., 0] *= w
                        hands[..., 1] *= h
                body = None
                body_path = os.path.join(os.path.dirname(row["path"]), "body",
                                         row["id"] + ".npz")
                if os.path.exists(body_path):
                    body = np.load(body_path)["pose"][:hands.shape[0]]
                feats = lf.clip_features(hands, z["mask"], body=body)
            except Exception:
                feats = None
            if cache is not None:
                cache[key] = feats
        if feats is None:
            skipped += 1
            continue
        samples.append((feats, row["label_id"], row["user_id"], key, row["dataset"]))
    return samples, skipped


class LetterDataset(torch.utils.data.Dataset):
    def __init__(self, samples, n_frames, rng=None, augment=False, hand_only=False):
        self.samples = samples
        self.n_frames = n_frames
        self.rng = rng
        self.augment = augment
        self.hand_only = hand_only

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        raw, label = self.samples[i][0], self.samples[i][1]
        rng = self.rng if self.rng is not None else np.random.default_rng()
        x = lf.resample(raw, self.n_frames, rng=rng if self.augment else None)
        if self.augment:
            x = lf.augment(x, rng)
        x = lf.with_velocity(x)
        if self.hand_only:
            x = lf.to_hand_window(x)
        return torch.from_numpy(np.ascontiguousarray(x)), torch.tensor(label, dtype=torch.long)


# -=-=-=-=-=-=-=-=-=-=-= оценка -=-=-=-=-=-=-=-=-=-=-=--=
def accuracy(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(dim=1)
            correct += int((pred == y).sum())
            total += len(y)
    return correct / max(total, 1)


def _predict_samples(model, samples, device, n_frames, batch, rng=None, hand_only=False):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(samples), batch):
            chunk = samples[i:i + batch]
            xs = np.stack([lf.with_velocity(lf.resample(raw, n_frames, rng=rng))
                           for raw, *_ in chunk])
            if hand_only:
                xs = np.stack([lf.to_hand_window(w) for w in xs])
            logits = model(torch.from_numpy(xs.astype(np.float32)).to(device))
            out.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 1), np.float32)


def evaluate(models, samples, device, n_classes, n_frames, batch=32, tta=1, hand_only=False):
    """Точность ансамбля: усредняем вероятности моделей и временных окон (TTA)."""
    if not isinstance(models, (list, tuple)):
        models = [models]
    probs = None
    for model in models:
        p = _predict_samples(model, samples, device, n_frames, batch, hand_only=hand_only)
        for k in range(1, tta):
            p = p + _predict_samples(model, samples, device, n_frames, batch,
                                     rng=np.random.default_rng(1000 + k), hand_only=hand_only)
        p = p / tta
        probs = p if probs is None else probs + p
    probs = probs / len(models)
    preds = probs.argmax(axis=1)
    labels = np.array([s[1] for s in samples], dtype=int)
    acc = float((preds == labels).mean()) if len(labels) else 0.0
    from sklearn.metrics import confusion_matrix, f1_score
    cm = confusion_matrix(labels, preds, labels=list(range(n_classes)))
    return acc, cm, probs, preds, labels, f1_score(labels, preds, average="macro", zero_division=0)


def plot_confusion(cm, labels, path, title="Матрица ошибок"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(13, 11))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.set_xlabel("предсказано")
    ax.set_ylabel("истинно")
    ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=5,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# -=-=-=-=-=-=-=-=-=-=-= обучение -=-=-=-=-=-=-=-=-=-=-=--=
def main(argv=None):
    ap = argparse.ArgumentParser(description="Обучение классификатора дактильных букв РЖЯ")
    ap.add_argument("--data-dir", action="append", default=None,
                    help="датасет (можно несколько; по умолчанию Slovo + Bukva)")
    ap.add_argument("--frames", type=int, default=64)
    ap.add_argument("--features", choices=("v1", "v2"), default="v1",
                    help="v1: x,y (111); v2: +z, углы, расстояния (215)")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=192)
    ap.add_argument("--arch", choices=("lstm", "transformer"), default="lstm",
                    help="архитектура классификатора")
    ap.add_argument("--heads", type=int, default=4, help="голов внимания (transformer)")
    ap.add_argument("--patch", type=int, default=1,
                    help="склеивать по N кадров в токен (transformer, ускоряет)")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seeds", default="", help="ансамбль сидов, напр. 42,43,44")
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--hand-only", action="store_true",
                    help="учить модель только по кисти (93 признака, без тела)")
    ap.add_argument("--no-balance", action="store_true",
                    help="не балансировать классы (по умолчанию тянем редкие классы)")
    ap.add_argument("--tta", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tag", default="")
    ap.add_argument("--hard-classes", default="",
                    help="сложные классы через запятую (напр. Л,П,Д) — сэмплить чаще")
    ap.add_argument("--hard-weight", type=float, default=3.0,
                    help="во сколько раз чаще брать сложные классы")
    ap.add_argument("--init-checkpoint", default="",
                    help="дообучение: начать с этого чекпоинта")
    ap.add_argument("--out", default="", help="куда сохранить модель")
    ap.add_argument("--extend-from", default="",
                    help="дообучение с добавлением новых классов: расширить голову старой модели")
    args = ap.parse_args(argv)
    lf.set_version(args.features)

    data_dirs = args.data_dir or ([DATA_DIR] +
                                  ([DATA_DIR_BUKVA] if os.path.isdir(DATA_DIR_BUKVA) else []))
    data_dirs = [d if os.path.isabs(d) else os.path.join(ROOT, d) for d in data_dirs]

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    rows, labels = load_datasets(data_dirs)
    n_classes = len(labels)
    name_to_idx = {name: i for i, name in enumerate(labels)}
    hard_idx = {name_to_idx[c.strip()] for c in args.hard_classes.split(",")
                if c.strip() in name_to_idx}
    if hard_idx:
        print("сложные классы (чаще сэмплим):",
              [labels[i] for i in sorted(hard_idx)])
    train_rows = [r for r in rows if r["split"] == "train"]
    test_rows = [r for r in rows if r["split"] == "test"]
    print(f"итого: train {len(train_rows)} / test {len(test_rows)} | классов {n_classes}")

    cache = {}
    t0 = time.perf_counter()
    train_samples, _ = build_samples(train_rows, cache)
    test_samples, _ = build_samples(test_rows, cache)
    print(f"признаки готовы за {time.perf_counter()-t0:.1f} с")

    # валидация: стратифицированно по классам из train
    rng = np.random.default_rng(args.seed)
    by_class = {}
    for s in train_samples:
        by_class.setdefault(s[1], []).append(s)
    val_samples, fit_samples = [], []
    for items in by_class.values():
        rng.shuffle(items)
        k = max(1, int(round(len(items) * args.val_frac))) if len(items) > 1 else 0
        val_samples += items[:k]
        fit_samples += items[k:]
    print(f"fit {len(fit_samples)}, val {len(val_samples)}, test {len(test_samples)}")

    hand_only = args.hand_only
    feature_dim = lf.HAND_FEATURE_DIM if hand_only else lf.FEATURE_DIM
    model_path = (os.path.join(MODELS_DIR, "letter_classifier_hand.pt") if hand_only
                  else os.path.join(MODELS_DIR, "letter_classifier.pt"))
    if args.out:
        model_path = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    elif not hand_only:
        print("[!] по умолчанию результат пишется в models/letter_classifier.pt; "
              "приложение его НЕ загружает. Чтобы заменить рабочую сеть, укажи "
              "--out models/letter_classifier_body.pt (или _body_hard/_transformer/"
              "_transformer_patch2).")
    ckpt_init = None
    if args.init_checkpoint:
        ckpt_init = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        print(f"дообучение из: {args.init_checkpoint} "
              f"({len(ckpt_init.get('models', []))} сетей)")
    dl_val = torch.utils.data.DataLoader(
        LetterDataset(val_samples, args.frames, hand_only=hand_only),
        batch_size=args.batch, shuffle=False)

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()] if args.seeds else [args.seed]
    models, states, val_accs, per_seed = [], [], [], []
    t_start = time.perf_counter()
    for i_seed, seed in enumerate(seeds):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        ds_fit = LetterDataset(fit_samples, args.frames,
                               rng=np.random.default_rng(seed), augment=not args.no_augment,
                               hand_only=hand_only)
        if args.no_balance:
            dl_fit = torch.utils.data.DataLoader(ds_fit, batch_size=args.batch, shuffle=True)
        else:
            # балансировка: редкие классы (у которых меньше данных) сэмплим чаще
            cnt = {}
            for s in fit_samples:
                cnt[s[1]] = cnt.get(s[1], 0) + 1
            w = np.array([1.0 / cnt[s[1]] for s in fit_samples], dtype=np.float64)
            if hard_idx:
                mult = np.array([args.hard_weight if s[1] in hard_idx else 1.0
                                 for s in fit_samples])
                w = w * mult
            sampler = torch.utils.data.WeightedRandomSampler(
                torch.from_numpy(w), num_samples=len(w), replacement=True)
            dl_fit = torch.utils.data.DataLoader(ds_fit, batch_size=args.batch, sampler=sampler)
        model = build_letter_net(n_classes, in_dim=feature_dim, arch=args.arch,
                                 hidden=args.hidden, layers=args.layers,
                                 dropout=args.dropout, heads=args.heads,
                                 patch=args.patch).to(device)
        if ckpt_init is not None and i_seed < len(ckpt_init.get("models", [])):
            state = ckpt_init["models"][i_seed]["state_dict"]
            old_n = len(ckpt_init.get("labels", []))
            if args.extend_from and old_n and old_n < n_classes:
                state = expand_class_rows(state, old_n, n_classes)
                print(f"  сид {seed}: голову расширили {old_n} -> {n_classes} классов")
            try:
                model.load_state_dict(state)
                print(f"  сид {seed}: инициализация из готовой сети #{i_seed}")
            except Exception as exc:  # noqa: BLE001
                print(f"  сид {seed}: не удалось загрузить сеть ({exc})")
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        crit = nn.CrossEntropyLoss(label_smoothing=0.05)
        best_val, best_state, bad = -1.0, None, 0
        for epoch in range(1, args.epochs + 1):
            model.train()
            for x, y in dl_fit:
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                loss = crit(model(x), y)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            v = accuracy(model, dl_val, device)
            if v > best_val:
                best_val, bad = v, 0
                best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
            else:
                bad += 1
            if (epoch % 10 == 0 or epoch == 1) and len(seeds) == 1:
                print(f"  эпоха {epoch:3d}: val acc {v:.3f}")
            if bad >= args.patience:
                break
        model.load_state_dict(best_state)
        models.append(model)
        states.append(best_state)
        val_accs.append(best_val)
        acc, *_ = evaluate(model, test_samples, device, n_classes, args.frames, args.batch,
                           args.tta, hand_only=hand_only)
        per_seed.append(acc)
        print(f"  сид {seed}: val {best_val:.3f} | test {acc:.3f}")
    train_time = time.perf_counter() - t_start

    test_acc, cm, _probs, preds, true, macro_f1 = evaluate(
        models, test_samples, device, n_classes, args.frames, args.batch, args.tta,
        hand_only=hand_only)

    print("\n=== РЕЗУЛЬТАТ ===")
    print(f"val acc  : {np.mean(val_accs):.3f}")
    if len(models) > 1:
        print(f"по одному: test {np.mean(per_seed):.3f} ± {np.std(per_seed):.3f} | "
              f"ансамбль: {test_acc:.3f}")
    print(f"test acc : {test_acc:.3f} (signer-disjoint, {len(test_samples)} клипов, "
          f"tta={args.tta}, окно {args.frames})")
    print(f"macro F1 : {macro_f1:.3f}")

    for ds in sorted({s[4] for s in test_samples}):
        idx = [i for i, s in enumerate(test_samples) if s[4] == ds]
        if idx:
            acc_ds = float((preds[idx] == true[idx]).mean())
            print(f"  {ds}: {acc_ds:.3f} ({len(idx)} клипов)")

    pairs = []
    for i in range(n_classes):
        for j in range(n_classes):
            if i != j and cm[i, j] > 0:
                pairs.append((cm[i, j], labels[i], labels[j]))
    pairs.sort(reverse=True)
    print("топ путаниц (истинно -> предсказано):")
    for cnt, a, b in pairs[:10]:
        print(f"   {a} -> {b}: {cnt}")

    os.makedirs(MODELS_DIR, exist_ok=True)
    torch.save({
        "models": [{"state_dict": s} for s in states],
        "labels": labels,
        "config": {"frames": args.frames, "hidden": args.hidden, "layers": args.layers,
                   "dropout": args.dropout, "feature_dim": feature_dim,
                   "features": lf.version(),
                   "arch": args.arch, "heads": args.heads, "patch": args.patch,
                   "normalization": "wrist+palm+rotation+velocity+body", "seeds": seeds},
        "metrics": {"val_acc": float(np.mean(val_accs)), "test_acc": test_acc,
                    "test_macro_f1": macro_f1, "single_test": per_seed,
                    "datasets": [os.path.basename(d) for d in data_dirs]},
    }, model_path)
    print("модель сохранена:", os.path.relpath(model_path, ROOT))

    os.makedirs(DOCS_DIR, exist_ok=True)
    plot_confusion(cm, labels, os.path.join(DOCS_DIR, "confusion_matrix.png"),
                   title="Матрица ошибок (Slovo + Bukva, signer-disjoint)")
    log_path = os.path.join(DOCS_DIR, "experiments.md")
    new_file = not os.path.exists(log_path)
    with open(log_path, "a", encoding="utf-8") as f:
        if new_file:
            f.write("# Эксперименты\n\n| дата | эксперимент | окно | val | test | macro F1 | время |\n"
                    "|---|---|---|---|---|---|---|\n")
        f.write(f"| {time.strftime('%Y-%m-%d %H:%M')} | {args.tag or 'baseline'} | {args.frames} | "
                f"{np.mean(val_accs):.3f} | {test_acc:.3f} | {macro_f1:.3f} | {train_time:.0f} с |\n")
    print("матрица ошибок:", os.path.join("docs", "confusion_matrix.png"))


if __name__ == "__main__":
    main()
