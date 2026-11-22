# -*- coding: utf-8 -*-
"""Единый датасет для unified word+letter: hands + body + face + task."""
from __future__ import annotations

import csv
import json
import os

import numpy as np

import pose_tokens as pt
import train as tr

ROOT = os.path.dirname(os.path.abspath(__file__))
WORD_DEFAULT = os.path.join(ROOT, "data", "slovo_words_combo")


def load_word_rows(data_dir=WORD_DEFAULT):
    labels = json.load(open(os.path.join(data_dir, "labels_core.json"), encoding="utf-8"))
    labels = [labels[str(i)] for i in range(len(labels))]
    rows = []
    for r in csv.DictReader(open(os.path.join(data_dir, "metadata.csv"), encoding="utf-8")):
        y = int(r["label_id_core"])
        if y < 0:
            continue
        r = dict(r)
        r["path"] = os.path.join(ROOT, r["path"])
        r["label"] = y
        r["task"] = 0
        r["width"] = int(float(r["width"]))
        r["height"] = int(float(r["height"]))
        rows.append(r)
    return rows, labels


def load_letter_rows():
    rows, labels = tr.load_datasets([tr.DATA_DIR, tr.DATA_DIR_BUKVA])
    out = []
    for r in rows:
        r = dict(r)
        r["task"] = 1
        r["label"] = int(r["label_id"])
        r["body_path"] = os.path.join(os.path.dirname(r["path"]), "body",
                                      r["id"] + ".npz")
        out.append(r)
    return out, labels


class PoseClipDataset:
    def __init__(self, rows, n_frames=96, train=False, seed=42,
                 body_dropout=0.25, face_dropout=0.25):
        self.rows = list(rows)
        self.n_frames = int(n_frames)
        self.train = bool(train)
        self.rng = np.random.default_rng(seed)
        self.body_dropout = float(body_dropout)
        self.face_dropout = float(face_dropout)

    def __len__(self):
        return len(self.rows)

    def get(self, i):
        r = self.rows[i]
        z = np.load(r["path"])
        hands = np.asarray(z["hands"], np.float32)
        mask = np.asarray(z["mask"], np.float32)
        w, h = int(r.get("width") or 1), int(r.get("height") or 1)
        hf, hm, _, _ = pt.clip_to_parts(hands, mask, body=None, width=w, height=h)
        t = hf.shape[0]
        if "body" in z:
            body = np.asarray(z["body"], np.float32)
            bm = np.asarray(z["body_mask"], np.float32)
        elif r.get("body_path") and os.path.exists(r["body_path"]):
            body = np.load(r["body_path"])["pose"]
            bm = np.ones(body.shape[0], np.float32)
        else:
            body = np.zeros((t, 17, 3), np.float32)
            bm = np.zeros(t, np.float32)
        body = pt.to_pixels(body, w, h)
        bf = np.zeros((t, pt.BODY_FEAT_DIM), np.float32)
        for j in range(min(t, body.shape[0], bm.shape[0])):
            if bm[j] > 0.5:
                feat = pt.body_features(body[j], w, h)
                if feat[-1] > 0.5:
                    bf[j] = feat
                else:
                    bm[j] = 0.0
        if "face" in z:
            ff = np.asarray(z["face"], np.float32)
            fm = np.asarray(z["face_mask"], np.float32)
        else:
            ff = np.zeros((t, pt.FACE_FEAT_DIM), np.float32)
            fm = np.zeros(t, np.float32)
        t2 = min(t, bf.shape[0], bm.shape[0], ff.shape[0], fm.shape[0])
        hf, hm, bf, bm, ff, fm = (a[:t2] for a in (hf, hm, bf, bm, ff, fm))
        if self.train and t2 > 4:
            speed = self.rng.uniform(0.85, 1.15)
            new_t = max(4, int(round(t2 * speed)))
            idx = np.linspace(0, t2 - 1, new_t).round().astype(np.int64)
            hf, hm, bf, bm, ff, fm = (a[idx] for a in (hf, hm, bf, bm, ff, fm))
            hf, hm, bf, bm = pt.augment_parts(hf, hm, bf, bm, self.rng,
                                              mirror_prob=0.0)
            ff = ff + self.rng.normal(0, 0.01, size=ff.shape).astype(np.float32)
            if self.rng.random() < self.face_dropout:
                ff[:] = 0.0
                fm[:] = 0.0
            if self.rng.random() < self.body_dropout:
                bf[:] = 0.0
                bm[:] = 0.0
        hf, hm, bf, bm = pt.resample_parts(hf, hm, bf, bm, self.n_frames)
        ff2, fm2 = pt.resample_parts(
            ff.reshape(ff.shape[0], 1, -1), fm.reshape(fm.shape[0], 1),
            np.zeros((ff.shape[0], 1, 1)), np.zeros(ff.shape[0]),
            self.n_frames)[:2]
        return (hf, hm, bf, bm, ff2[:, 0, :], fm2[:, 0],
                int(r["label"]), int(r["task"]))
