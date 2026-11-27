"""Восстановление порядка классов в unified_pose.pt по голосованию на 480 клипах.

Старый чекпоинт не хранит labels, поэтому соответствие «индекс головы → слово»
определяется эмпирически, а затем строки финального слоя переставляются под
наш sorted-порядок. Результат: models/unified_pose_sorted.pt.
"""

import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pose_tokens as pt  # noqa: E402
from multi_task_model import UnifiedPoseModel  # noqa: E402
from rsl2 import train_words_ab as twa  # noqa: E402

FRAMES = 48


def main():
    twa.FRAMES = FRAMES
    meta = twa.load_meta()
    clips = []
    for fn in sorted(os.listdir(twa.DATA)):
        if not fn.endswith(".npz"):
            continue
        vid = fn[:-4]
        if vid not in meta:
            continue
        z = np.load(os.path.join(twa.DATA, fn))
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
    items = [twa.precompute(c) for c in clips]
    labels = sorted({it["label"] for it in items})
    print(f"клипов {len(items)}, классов {len(labels)}", flush=True)

    ck = torch.load(os.path.join(ROOT, "models", "unified_pose.pt"),
                    map_location="cpu", weights_only=False)
    src = ck.get("state_dict", ck)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UnifiedPoseModel(len(labels), 33, d_model=192, layers=4, heads=4,
                             dropout=0.3, max_frames=FRAMES, body_coef_word=0.5,
                             body_coef_letter=1.0, face_coef=1.0).to(device)
    tgt = model.state_dict()
    merged = dict(tgt)
    for k, v in tgt.items():
        s = src.get(k)
        if s is None:
            continue
        if s.shape == v.shape:
            merged[k] = s
        elif k.endswith("encoder.pos"):
            merged[k] = torch.nn.functional.interpolate(
                s.transpose(1, 2), size=v.shape[1], mode="linear",
                align_corners=True).transpose(1, 2)
    model.load_state_dict(merged)
    model.eval()

    votes = np.zeros((len(labels), len(labels)), np.float64)
    with torch.inference_mode():
        for it in items:
            idx = np.linspace(0, it["T"] - 1, FRAMES).round().astype(int)
            ts = [torch.from_numpy(np.asarray(it[k])[idx][None]).to(device)
                  for k in ("hf", "hm", "bf", "bm", "face", "face_mask")]
            logits = model(ts[0], ts[1], ts[2], ts[3], ts[4], ts[5],
                           torch.zeros(1, dtype=torch.long, device=device))["word"]
            votes[int(logits.argmax(1)), labels.index(it["label"])] += 1

    old_to_new = votes.argmax(1)
    conf = votes.max(1) / np.maximum(votes.sum(1), 1)
    print("уверенность соответствия (мин/сред):",
          f"{conf.min():.2f} / {conf.mean():.2f}", flush=True)
    if len(set(old_to_new.tolist())) < len(labels):
        print("ВНИМАНИЕ: соответствие не биективно", flush=True)
    perm = np.empty(len(labels), np.int64)
    for i, j in enumerate(old_to_new):
        perm[j] = i
    w = src["word_head.3.weight"].clone()
    b = src["word_head.3.bias"].clone()
    new_sd = dict(src)
    new_sd["encoder.pos"] = merged["encoder.pos"]
    new_sd["word_head.3.weight"] = w[torch.as_tensor(perm)]
    new_sd["word_head.3.bias"] = b[torch.as_tensor(perm)]
    out = os.path.join(ROOT, "models", "unified_pose_sorted.pt")
    torch.save({"state_dict": new_sd, "labels": labels,
                "config": {"frames": FRAMES, "z": "none", "face": False,
                           "hand_dim": 48}}, out)
    print("сохранено:", out, flush=True)

    # контроль: точность старой головы на новых данных
    acc = 0
    with torch.inference_mode():
        for it in items:
            idx = np.linspace(0, it["T"] - 1, FRAMES).round().astype(int)
            ts = [torch.from_numpy(np.asarray(it[k])[idx][None]).to(device)
                  for k in ("hf", "hm", "bf", "bm", "face", "face_mask")]
            logits = model(ts[0], ts[1], ts[2], ts[3], ts[4], ts[5],
                           torch.zeros(1, dtype=torch.long, device=device))["word"]
            acc += int(labels[int(logits.argmax(1))] == it["label"])
    print(f"старая голова на новых данных: {acc}/{len(items)} = {acc / len(items):.3f}",
          flush=True)


if __name__ == "__main__":
    main()
