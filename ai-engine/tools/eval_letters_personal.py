"""Оценка буквенной модели на папке npz (личный holdout)."""
import argparse
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pose_tokens as pt  # noqa: E402
from multi_task_model import UnifiedPoseModel  # noqa: E402
from rsl2 import train_letters as tl  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    ck = torch.load(os.path.join(ROOT, args.ckpt), map_location="cpu", weights_only=False)
    labels = [str(x) for x in ck["labels"]]
    cfg = ck.get("config", {})
    frames = int(cfg.get("frames", 24))
    z_mode = cfg.get("z", "none")
    pt.HAND_FEAT_DIM = 48 + (21 if z_mode == "image" else 0)
    label_index = {lab: i for i, lab in enumerate(labels)}

    model = UnifiedPoseModel(len(labels), len(labels), d_model=192, layers=4, heads=4,
                             dropout=0.3, max_frames=frames, body_coef_word=0.5,
                             body_coef_letter=1.0).to(args.device).eval()
    model.load_state_dict(ck["state_dict"], strict=False)

    items = []
    missing = set()
    for fn in sorted(os.listdir(args.data)):
        if not fn.endswith(".npz"):
            continue
        zz = np.load(os.path.join(args.data, fn))
        label = str(zz["label"])
        if label not in label_index:
            missing.add(label)
            continue
        mask = zz["mask"] if "mask" in zz.files else zz["present"]
        clip = {"id": fn[:-4], "w": float(zz["width"]), "h": float(zz["height"]),
                "hands": np.asarray(zz["hands"], np.float32),
                "mask": np.asarray(mask, np.float32),
                "label": label, "split": "test"}
        it = tl.precompute(clip, z_mode)
        it["cid"] = clip["id"]
        items.append(it)
    if missing:
        print("нет в модели:", ", ".join(sorted(missing)))

    ok = top3 = 0
    per = {}
    printed = 0
    with torch.inference_mode():
        for it in items:
            hf, hm, bf, bm, ff, fm = tl.sample(it, frames, None)
            out = model(torch.from_numpy(hf)[None].to(args.device),
                        torch.from_numpy(hm)[None].to(args.device),
                        torch.from_numpy(bf)[None].to(args.device),
                        torch.from_numpy(bm)[None].to(args.device),
                        torch.from_numpy(ff)[None].to(args.device),
                        torch.from_numpy(fm)[None].to(args.device),
                        torch.ones(1, dtype=torch.long, device=args.device))
            p = torch.softmax(out["letter"], 1)[0]
            k = min(3, p.numel())
            vals, idx = p.topk(k)
            pred = labels[int(idx[0])]
            per.setdefault(it["label"], [0, 0])
            per[it["label"]][1] += 1
            if pred == it["label"]:
                ok += 1
                per[it["label"]][0] += 1
            if any(int(j) == label_index[it["label"]] for j in idx):
                top3 += 1
            if pred != it["label"] and printed < 12:
                top = " | ".join(f"{labels[int(j)]} {v:.2f}" for v, j in zip(vals, idx))
                print(f"ERR {it['label']} → {top}   [{it['cid']}]")
                printed += 1
    n = len(items)
    print(f"\n{args.ckpt}: клипов {n} | top-1 {ok / max(1, n):.3f} | top-3 {top3 / max(1, n):.3f}")
    bad = [(k, v) for k, v in sorted(per.items()) if v[0] < v[1]]
    if bad:
        print("слабые буквы:")
        for k, v in bad:
            print(f"  {k}: {v[0]}/{v[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
