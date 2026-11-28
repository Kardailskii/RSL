"""A/B признаков v4 на 24 словах: z (image/world) и мимика.

Варианты:
  a0 — база v3 (48 на кисть), без z, без мимики
  a1 — + image-z (21 на кисть)
  a2 — + world-z (21 на кисть, метры)
  a3 — world-z + мимика 57

Признаки считаются один раз на клип (precompute), эпоха только режет окна —
это в разы быстрее старого варианта с пересчётом на каждом шаге.

Запуск: python -m rsl2.train_words_ab --variants a0,a1,a2,a3 --epochs 40
"""

import argparse
import csv
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pose_tokens as pt
from rsl2 import body_rel  # noqa: E402
from multi_task_model import UnifiedPoseModel  # noqa: E402

DATA = os.path.join(ROOT, "data", "slovo_words_v4")
META = os.path.join(ROOT, "data", "slovo_words_full", "metadata.csv")
MODELS = os.path.join(ROOT, "models")
FRAMES = 96
BASE_HAND = 48
Z_DIM = 21

VARIANTS = {
    "a0": {"z": "none", "face": False},
    "a1": {"z": "image", "face": False},
    "a2": {"z": "world", "face": False},
    "a44z": {"z": "zone", "face": False},
    "a44w": {"z": "win", "face": False},
    "a3": {"z": "world", "face": True},
    "a44": {"z": "none", "face": False},
    "a44s": {"z": "none", "face": False},
    "a45": {"z": "none", "face": False},
    "a45b": {"z": "none", "face": False},
    "a0a": {"z": "none", "face": False},
    "a0x": {"z": "none", "face": False},
    "a0r": {"z": "none", "face": False},
    "a0w": {"z": "none", "face": False},
    "a0f": {"z": "none", "face": False},
    "a44d": {"z": "none", "face": False},
    "a44e": {"z": "none", "face": False},
}

# Веса для слабых классов (из per-class a0r): друг/любить 0.20, остальные ниже 0.80.
CLASS_WEIGHTS = {
    "друг": 3.0, "любить": 3.0,
    "хорошо": 1.6, "идти": 1.6, "да": 1.6, "пить": 1.6,
    "есть": 1.3, "говорить": 1.3, "ты": 1.3, "семья": 1.3,
    "хотеть": 1.3, "вы": 1.3,
}


def load_meta():
    with open(META, encoding="utf-8") as f:
        return {r["id"]: (float(r["width"]), float(r["height"])) for r in csv.DictReader(f)}


def z_image(kpts):
    palm = float(np.hypot(*(kpts[9, :2] - kpts[0, :2])))
    if palm < 1e-3:
        return None
    return (kpts[:, 2] / palm).astype(np.float32)


def z_world(kpts, world):
    palm = float(np.linalg.norm(world[9] - world[0]))
    if palm < 1e-6:
        return None
    return (world[:, 2] / palm).astype(np.float32)


def precompute(clip):
    """Все признаки клипа считаются один раз."""
    t = len(clip["hands"])
    w, h = clip["w"], clip["h"]
    hf = np.zeros((t, 2, BASE_HAND), np.float32)
    hm = np.zeros((t, 2), np.float32)
    zi = np.zeros((t, 2, Z_DIM), np.float32)
    zw = np.zeros((t, 2, Z_DIM), np.float32)
    for i in range(t):
        for s in range(2):
            if clip["present"][i, s] > 0.5:
                f = pt.hand_features(clip["hands"][i, s], w, h)
                if f[47] > 0.5:
                    hf[i, s] = f
                    hm[i, s] = 1.0
                    a = z_image(clip["hands"][i, s])
                    b = z_world(clip["hands"][i, s], clip["world"][i, s])
                    if a is not None:
                        zi[i, s] = a
                    if b is not None:
                        zw[i, s] = b
    zf = np.zeros((t, 2, body_rel.FEAT_PER_HAND), np.float32)
    for i in range(t):
        zf[i] = body_rel.zone_features(clip["hands"][i], clip["present"][i],
                                       clip["body"][i], clip["body_present"][i], w, h)
    bf = np.zeros((t, pt.BODY_FEAT_DIM), np.float32)
    bm = np.zeros(t, np.float32)
    for i in range(t):
        if clip["body_present"][i] > 0.5:
            f = pt.body_features(clip["body"][i], w, h)
            if f[34] > 0.5:
                bf[i] = f
                bm[i] = 1.0
    return {"hf": hf, "hm": hm, "zi": zi, "zw": zw,
            "zf": zf, "bf": bf, "bm": bm, "face": clip["face"], "face_mask": clip["face_mask"],
            "label": clip["label"], "split": clip["split"], "T": t}


class ClipDataset(torch.utils.data.Dataset):
    def __init__(self, items, labels, z_mode, use_face, train, aug=False):
        self.items = items
        self.labels = labels
        self.z_mode = z_mode
        self.use_face = use_face
        self.train = train
        self.aug = aug

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        t = it["T"]
        rng = np.random.default_rng() if self.train else None
        if rng is not None and t > 8:
            span = max(4, int(t * rng.uniform(0.8, 1.0)))
            start = int(rng.integers(0, t - span + 1))
            idx = np.linspace(start, start + span - 1, FRAMES).round().astype(int)
        else:
            idx = np.linspace(0, t - 1, FRAMES).round().astype(int)
        hf = it["hf"][idx].copy()
        if self.aug:
            rng2 = np.random.default_rng()
            hf[..., :42] += rng2.normal(0.0, 0.012, hf[..., :42].shape).astype(np.float32)
            hf[..., :42] *= rng2.uniform(0.94, 1.06)
        if self.z_mode == "win":
            agg = body_rel.aggregate(it["zf"][idx])
            hf = np.concatenate([hf, np.tile(agg[None], (FRAMES, 1, 1))], axis=-1)
        if self.z_mode == "image":
            hf = np.concatenate([hf, it["zi"][idx]], axis=-1)
        elif self.z_mode == "world":
            hf = np.concatenate([hf, it["zw"][idx]], axis=-1)
        hm = it["hm"][idx].copy()
        if self.aug:
            hm[np.random.default_rng().random(FRAMES) < 0.08] = 0.0
        bf = it["bf"][idx].copy()
        if self.aug:
            bf[..., :34] += np.random.default_rng().normal(
                0.0, 0.004, bf[..., :34].shape).astype(np.float32)
        bm = it["bm"][idx]
        if self.use_face:
            ff = it["face"][idx]
            fm = it["face_mask"][idx]
        else:
            ff = np.zeros((FRAMES, pt.FACE_FEAT_DIM), np.float32)
            fm = np.zeros(FRAMES, np.float32)
        y = self.labels.index(it["label"])
        return (torch.from_numpy(hf), torch.from_numpy(hm), torch.from_numpy(bf),
                torch.from_numpy(bm), torch.from_numpy(ff), torch.from_numpy(fm),
                torch.tensor(y))


def evaluate(model, items, labels, z_mode, use_face, device, batch=32):
    model.eval()
    correct = top5 = total = 0
    ds = ClipDataset(items, labels, z_mode, use_face, False)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0)
    with torch.inference_mode():
        for hf, hm, bf, bm, ff, fm, y in dl:
            hf, hm, bf, bm = hf.to(device), hm.to(device), bf.to(device), bm.to(device)
            ff, fm = ff.to(device), fm.to(device)
            task = torch.zeros(hf.shape[0], dtype=torch.long, device=hf.device)
            logits = model(hf, hm, bf, bm, ff, fm, task)["word"]
            y = y.to(device)
            correct += int((logits.argmax(1) == y).sum())
            k = min(5, logits.shape[1])
            top5 += int((logits.topk(k, dim=1).indices == y[:, None]).any(1).sum())
            total += len(y)
    return correct / max(1, total), top5 / max(1, total)


def run_variant(name, items, labels, args, device):
    cfg = VARIANTS[name]
    if cfg["z"] == "win":
        pt.HAND_FEAT_DIM = BASE_HAND + 6
    elif cfg["z"] == "zone":
        items = [dict(it, hf=np.concatenate([it["hf"], it["zf"]], axis=2)) for it in items]
        pt.HAND_FEAT_DIM = BASE_HAND + body_rel.FEAT_PER_HAND
    else:
        pt.HAND_FEAT_DIM = BASE_HAND if cfg["z"] == "none" else BASE_HAND + Z_DIM
    model = UnifiedPoseModel(len(labels), 33, d_model=192, layers=4, heads=4,
                             dropout=0.3, max_frames=FRAMES, body_coef_word=0.5,
                             body_coef_letter=1.0, face_coef=1.0).to(device)
    if args.init:
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        src = ck.get("state_dict", ck)
        tgt = model.state_dict()
        merged = dict(tgt)
        copied = 0
        src_labels = [str(x) for x in (ck.get("labels") or [])]
        label_index = {lab: i for i, lab in enumerate(labels)}
        for k, v in tgt.items():
            s = src.get(k)
            if s is None:
                continue
            if k in ("word_head.3.weight", "word_head.3.bias") and src_labels \
                    and s.shape != v.shape and s.shape[1:] == v.shape[1:]:
                w = v.clone()
                n = 0
                for j, lab in enumerate(src_labels):
                    if lab in label_index:
                        w[label_index[lab]] = s[j]
                        n += 1
                merged[k] = w
                copied += 1
                print(f"[{name}] word_head: {n} классов по именам", flush=True)
                continue
            if s.shape == v.shape:
                merged[k] = s
                copied += 1
            elif k.endswith("hand_proj.weight") and s.shape[0] == v.shape[0] \
                    and s.shape[1] <= v.shape[1]:
                w = v.clone()
                w[:, :s.shape[1]] = s
                merged[k] = w
                copied += 1
                print(f"[{name}] hand_proj: {s.shape[1]} -> {v.shape[1]}", flush=True)
            elif k.endswith("encoder.pos") and s.shape[0] == v.shape[0] \
                    and s.shape[2] == v.shape[2]:
                s2 = torch.nn.functional.interpolate(
                    s.transpose(1, 2), size=v.shape[1],
                    mode="linear", align_corners=True).transpose(1, 2)
                merged[k] = s2
                copied += 1
                print(f"[{name}] pos: {s.shape[1]} -> {v.shape[1]} (интерполяция)",
                      flush=True)
        model.load_state_dict(merged)
        print(f"[{name}] init {os.path.basename(args.init)}: "
              f"перенесено {copied}/{len(tgt)}", flush=True)
    if getattr(args, "freeze", False):
        frozen = 0
        for n, p in model.named_parameters():
            if n.startswith("encoder."):
                p.requires_grad = False
                frozen += 1
        print(f"[{name}] encoder заморожен: {frozen}", flush=True)
    train = [it for it in items if it["split"] == "train"]
    test = [it for it in items if it["split"] == "test"]
    ds = ClipDataset(train, labels, cfg["z"], cfg["face"], True,
                     aug=getattr(args, "aug", False))
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True,
                                     num_workers=0, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    if getattr(args, "cw", False):
        w = torch.tensor([CLASS_WEIGHTS.get(l, 1.0) for l in labels], device=device)
        loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05, weight=w)
        print(f"[{name}] class weights: {[round(float(x), 2) for x in w]}", flush=True)
    best = 0.0
    path = os.path.join(MODELS, f"rsl2_words_{name}.pt")
    for ep in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        it_dl = iter(dl)
        for step in range(args.steps):
            try:
                hf, hm, bf, bm, ff, fm, y = next(it_dl)
            except StopIteration:
                it_dl = iter(dl)
                hf, hm, bf, bm, ff, fm, y = next(it_dl)
            hf, hm, bf, bm = hf.to(device), hm.to(device), bf.to(device), bm.to(device)
            ff, fm, y = ff.to(device), fm.to(device), y.to(device)
            task = torch.zeros(hf.shape[0], dtype=torch.long, device=hf.device)
            logits = model(hf, hm, bf, bm, ff, fm, task)["word"]
            loss = loss_fn(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total_loss += float(loss.detach())
        sched.step()
        acc, t5 = evaluate(model, test, labels, cfg["z"], cfg["face"], device)
        if acc >= best:
            best = acc
            torch.save({"state_dict": model.state_dict(), "labels": labels,
                        "config": {"variant": name, "frames": FRAMES,
                                   "hand_dim": pt.HAND_FEAT_DIM, **cfg}}, path)
        if ep % 5 == 0 or ep == 1:
            print(f"[{name}] ep {ep:02d} loss {total_loss / args.steps:.3f} "
                  f"test top1 {acc:.3f} top5 {t5:.3f}", flush=True)
    print(f"[{name}] ИТОГ top1 {best:.3f} (train {len(train)} / test {len(test)})",
          flush=True)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="a0,a1,a2,a3")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--frames", type=int, default=96)
    ap.add_argument("--init", default="", help="чекпоинт для инициализации (только a0)")
    ap.add_argument("--cw", action="store_true", help="веса для слабых классов")
    ap.add_argument("--freeze", action="store_true", help="заморозить энкодер")
    ap.add_argument("--aug", action="store_true", help="аугментации в train")
    ap.add_argument("--extra-data", default="", help="папка с live npz (схема v4)")
    args = ap.parse_args()
    global FRAMES
    FRAMES = args.frames
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = load_meta()
    pt.HAND_FEAT_DIM = BASE_HAND
    clips = []
    for fn in sorted(os.listdir(DATA)):
        if not fn.endswith(".npz"):
            continue
        vid = fn[:-4]
        if vid not in meta:
            continue
        z = np.load(os.path.join(DATA, fn))
        clips.append({
            "id": vid, "w": meta[vid][0], "h": meta[vid][1],
            "hands": np.asarray(z["hands"], np.float32),
            "world": np.asarray(z["world"], np.float32),
            "present": np.asarray(z["present"], np.float32),
            "body": np.asarray(z["body"], np.float32),
            "body_present": np.asarray(z["body_present"], np.float32),
            "face": np.asarray(z["face"], np.float32),
            "face_mask": np.asarray(z["face_mask"], np.float32),
            "label": str(z["label"]), "split": str(z["split"]),
        })
    if args.extra_data and os.path.isdir(args.extra_data):
        extra = 0
        for fn in sorted(os.listdir(args.extra_data)):
            if not fn.endswith(".npz"):
                continue
            z = np.load(os.path.join(args.extra_data, fn))
            clips.append({
                "id": fn[:-4], "w": float(z["width"]), "h": float(z["height"]),
                "hands": np.asarray(z["hands"], np.float32),
                "world": np.asarray(z["world"], np.float32),
                "present": np.asarray(z["present"], np.float32),
                "body": np.asarray(z["body"], np.float32),
                "body_present": np.asarray(z["body_present"], np.float32),
                "face": np.asarray(z["face"], np.float32),
                "face_mask": np.asarray(z["face_mask"], np.float32),
                "label": str(z["label"]), "split": "train",
            })
            extra += 1
        print(f"extra clips: {extra}", flush=True)
    t0 = time.perf_counter()
    items = [precompute(c) for c in clips]
    labels = sorted({it["label"] for it in items})
    print(f"клипов: {len(items)}, классов: {len(labels)}, device: {device}, "
          f"precompute {time.perf_counter() - t0:.1f} с", flush=True)
    results = {}
    for name in args.variants.split(","):
        name = name.strip()
        if name not in VARIANTS:
            continue
        t0 = time.perf_counter()
        results[name] = run_variant(name, items, labels, args, device)
        print(f"[{name}] {time.perf_counter() - t0:.0f} с", flush=True)
    print("ИТОГИ:", results, flush=True)


if __name__ == "__main__":
    main()
