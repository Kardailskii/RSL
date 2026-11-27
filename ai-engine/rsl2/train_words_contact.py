"""Обучение на v5: база + контакт (15 целей) + опционально world-z.

c1 — база 48 + контакт (46) = 94
c2 — база 48 + world-z 21 + контакт (46) = 115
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

import pose_tokens as pt  # noqa: E402
from multi_task_model import UnifiedPoseModel  # noqa: E402
from rsl2.train_words_ab import FRAMES  # noqa: E402

DATA = os.path.join(ROOT, "data", "slovo_words_v4")
META = os.path.join(ROOT, "data", "slovo_words_full", "metadata.csv")
FACE_DIR = os.path.join(ROOT, "data", "slovo_words_face")
MODELS = os.path.join(ROOT, "models")
N_TARGETS = 15
N_REGIONS = N_TARGETS + 1


def load_meta():
    with open(META, encoding="utf-8") as f:
        return {r["id"]: (float(r["width"]), float(r["height"])) for r in csv.DictReader(f)}


def load_clips(meta):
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
    return clips


def face_points(vid):
    p = os.path.join(FACE_DIR, vid + ".npz")
    if not os.path.exists(p):
        return None
    z = np.load(p)
    return np.asarray(z["pts"], np.float32), np.asarray(z["mask"], np.float32)


def contact_block(kpts, body, bp, fp, fm, other_wrist):
    palm = float(np.linalg.norm(kpts[9] - kpts[0]))
    if palm < 1e-3:
        return None
    tips = kpts[[4, 8, 12, 16, 20], :2]
    pts = np.vstack([kpts[0, :2][None], tips])
    tg = np.zeros((N_TARGETS, 2), np.float32)
    ok = np.zeros(N_TARGETS, np.float32)
    if fm > 0.5:
        nose, eye_r, eye_l = fp[0], fp[1], fp[2]
        mouth = (fp[3] + fp[4]) / 2.0
        chin, cheek_r, cheek_l, forehead = fp[7], fp[8], fp[9], fp[10]
        for i, p in enumerate([nose, eye_r, eye_l, mouth, chin, cheek_r,
                               cheek_l, forehead]):
            tg[i], ok[i] = p, 1.0
    if bp > 0.5:
        sw = float(np.linalg.norm(body[5, :2] - body[6, :2]))
        mid = (body[5, :2] + body[6, :2]) / 2.0
        extra = [(body[3, :2], 8), (body[4, :2], 9), (body[5, :2], 10),
                 (body[6, :2], 11), (mid + np.array([0, 0.35 * sw]), 12),
                 (mid + np.array([0, 0.90 * sw]), 13)]
        for p, i in extra:
            tg[i], ok[i] = p, 1.0
    if other_wrist is not None:
        tg[14], ok[14] = other_wrist, 1.0
    d = np.full(N_TARGETS, 10.0, np.float32)
    for i in range(N_TARGETS):
        if ok[i] > 0.5:
            d[i] = float(np.min(np.linalg.norm(pts - tg[i][None], axis=1))) / palm
    flag = (d < 0.8).astype(np.float32) * ok
    d = d * ok + (1.0 - ok) * 10.0
    reg = np.zeros(N_REGIONS, np.float32)
    j = int(np.argmin(d))
    reg[j if d[j] < 1.0 else N_TARGETS] = 1.0
    return d, flag, reg


def precompute(clip, z_mode):
    t = len(clip["hands"])
    dim = pt.HAND_FEAT_DIM
    w, h = clip["w"], clip["h"]
    hf = np.zeros((t, 2, dim), np.float32)
    hm = np.zeros((t, 2), np.float32)
    fpts = clip.get("fpts")
    fmask = clip.get("fmask")
    for fi in range(t):
        wrists = [clip["hands"][fi, s, 0, :2] if clip["present"][fi, s] > 0.5 else None
                  for s in range(2)]
        for s in range(2):
            if clip["present"][fi, s] <= 0.5:
                continue
            base = pt.hand_features(clip["hands"][fi, s], w, h)
            if base[47] <= 0.5:
                continue
            fp = fpts[fi] if fpts is not None and fi < len(fpts) else np.zeros((11, 2), np.float32)
            fm = fmask[fi] if fmask is not None and fi < len(fmask) else 0.0
            cb = contact_block(clip["hands"][fi, s], clip["body"][fi],
                               clip["body_present"][fi], fp, fm, wrists[1 - s])
            if cb is None:
                continue
            parts = [base[:48]]
            if z_mode == "world":
                world = clip["world"][fi, s]
                palm3 = float(np.linalg.norm(world[9] - world[0]))
                if palm3 < 1e-6:
                    continue
                parts.append((world[:, 2] / palm3).astype(np.float32))
            parts.extend(cb)
            vec = np.concatenate(parts)
            if len(vec) != dim:
                continue
            hf[fi, s] = vec
            hm[fi, s] = 1.0
    bf = np.zeros((t, pt.BODY_FEAT_DIM), np.float32)
    bm = np.zeros(t, np.float32)
    for fi in range(t):
        if clip["body_present"][fi] > 0.5:
            f = pt.body_features(clip["body"][fi], w, h)
            if f[-1] > 0.5:
                bf[fi] = f
                bm[fi] = 1.0
    return {"hf": hf, "hm": hm, "bf": bf, "bm": bm,
            "ff": clip["face"], "fm": clip["face_mask"]}


def sample(clip, rng):
    p = clip["pre"]
    t = len(p["hf"])
    if rng is not None and t > 8:
        span = max(4, int(t * rng.uniform(0.8, 1.0)))
        start = int(rng.integers(0, t - span + 1))
        idx = np.linspace(start, start + span - 1, FRAMES).round().astype(int)
    else:
        idx = np.linspace(0, t - 1, FRAMES).round().astype(int)
    return (p["hf"][idx], p["hm"][idx], p["bf"][idx], p["bm"][idx],
            p["ff"][idx], p["fm"][idx])


def evaluate(model, clips, labels, z_mode, device, batch=32):
    model.eval()
    correct = top5 = total = 0
    with torch.inference_mode():
        for i in range(0, len(clips), batch):
            chunk = clips[i:i + batch]
            arrs = [sample(c, None) for c in chunk]
            t = [torch.from_numpy(np.stack([a[k] for a in arrs])).to(device)
                 for k in range(6)]
            logits = model(t[0], t[1], t[2], t[3], t[4], t[5],
                           torch.zeros(len(chunk), dtype=torch.long, device=device))["word"]
            y = torch.tensor([labels.index(c["label"]) for c in chunk]).to(device)
            correct += int((logits.argmax(1) == y).sum())
            k = min(5, logits.shape[1])
            top5 += int((logits.topk(k, dim=1).indices == y[:, None]).any(1).sum())
            total += len(chunk)
    return correct / max(1, total), top5 / max(1, total)


def run(name, clips, labels, args, device, z_mode, dim):
    pt.HAND_FEAT_DIM = dim
    model = UnifiedPoseModel(len(labels), 33, d_model=192, layers=4, heads=4,
                             dropout=0.3, max_frames=FRAMES, body_coef_word=0.5,
                             body_coef_letter=1.0, face_coef=1.0).to(device)
    if args.init:
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        src = ck.get("state_dict", ck)
        tgt = model.state_dict()
        merged = dict(tgt)
        copied = 0
        for k, v in tgt.items():
            s = src.get(k)
            if s is None:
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
                print(f"[{name}] hand_proj: {s.shape[1]} -> {v.shape[1]} "
                      f"(старые колонки перенесены)", flush=True)
        model.load_state_dict(merged)
        print(f"[{name}] init: перенесено {copied}/{len(tgt)} тензоров", flush=True)
    train = [c for c in clips if c["split"] == "train"]
    test = [c for c in clips if c["split"] == "test"]
    for c in train + test:
        c["pre"] = precompute(c, z_mode)
    items = train
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    best = 0.0
    path = os.path.join(MODELS, f"rsl2_words_{name}.pt")
    for ep in range(1, args.epochs + 1):
        model.train()
        rng = np.random.default_rng(1000 + ep)
        order = rng.permutation(len(items))
        total_loss = 0.0
        for step in range(args.steps):
            chunk = [items[j] for j in order[(step * args.batch) % len(items):
                                             (step * args.batch) % len(items) + args.batch]]
            if len(chunk) < 2:
                continue
            arrs = [sample(c, rng) for c in chunk]
            t = [torch.from_numpy(np.stack([a[k] for a in arrs])).to(device)
                 for k in range(6)]
            y = torch.tensor([labels.index(c["label"]) for c in chunk]).to(device)
            logits = model(t[0], t[1], t[2], t[3], t[4], t[5],
                           torch.zeros(len(chunk), dtype=torch.long, device=device))["word"]
            loss = loss_fn(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total_loss += float(loss.detach())
        sched.step()
        acc, t5v = evaluate(model, test, labels, z_mode, device)
        if acc >= best:
            best = acc
            torch.save({"state_dict": model.state_dict(), "labels": labels,
                        "config": {"variant": name, "frames": FRAMES, "z": z_mode,
                                   "hand_dim": dim}}, path)
        if ep % 5 == 0 or ep == 1:
            print(f"[{name}] ep {ep:02d} loss {total_loss / args.steps:.3f} "
                  f"top1 {acc:.3f} top5 {t5v:.3f}", flush=True)
    print(f"[{name}] ИТОГ top1 {best:.3f} train {len(train)} test {len(test)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="c1,c2")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--frames", type=int, default=96)
    ap.add_argument("--init", default="", help="чекпоинт для инициализации энкодера")
    args = ap.parse_args()
    global FRAMES
    FRAMES = args.frames
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clips = load_clips(load_meta())
    for c in clips:
        fp = face_points(c["id"])
        if fp is not None:
            c["fpts"], c["fmask"] = fp
        n = min(len(c["hands"]), len(c["face"]))
        for k in ("hands", "world", "present", "body", "body_present", "face", "face_mask"):
            c[k] = c[k][:n]
        if c.get("fpts") is not None:
            c["fpts"], c["fmask"] = c["fpts"][:n], c["fmask"][:n]
    labels = sorted({c["label"] for c in clips})
    print(f"клипов {len(clips)}, классов {len(labels)}, device {device}", flush=True)
    specs = {"c1": ("none", 48 + 46), "c2": ("world", 48 + 21 + 46)}
    for name in args.variants.split(","):
        name = name.strip()
        if name not in specs:
            continue
        z_mode, dim = specs[name]
        t0 = time.perf_counter()
        run(name, clips, labels, args, device, z_mode, dim)
        print(f"[{name}] {time.perf_counter() - t0:.0f} с", flush=True)


if __name__ == "__main__":
    main()
