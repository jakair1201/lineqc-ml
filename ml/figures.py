#!/usr/bin/env python3
"""Figures for the README/report: model comparison and stuck-together examples."""
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

res = sys.argv[1] if len(sys.argv) > 1 else "results"
run = sys.argv[2] if len(sys.argv) > 2 else "data/IMG_0011_2"

comp = pd.read_csv(os.path.join(res, "model_comparison.csv"))
short = {"Rule-based (OpenCV flags)": "Rules (baseline)", "Dummy (most frequent)": "Dummy",
         "LogReg | geometry": "LogReg\ngeometry", "RandomForest | geometry": "RandForest\ngeometry",
         "HistGradBoost | geometry": "HistGB\ngeometry", "SVM-RBF | geometry+colour+HOG": "SVM\n+colour/HOG",
         "RandomForest | geometry+colour+HOG": "RandForest\n+colour/HOG",
         "LogReg | CNN (EfficientNet-B0)": "LogReg\nCNN", "LogReg | CNN + geometry": "LogReg\nCNN+geom"}
x = np.arange(len(comp))
fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(x - 0.2, comp["macro_f1_main"], 0.4, label="macro-F1 (single / sep2 / stuck)", color="#0b3fa8")
ax.bar(x + 0.2, comp["stuck_recall"], 0.4, label="stuck-together recall", color="#e8902a")
ax.set_xticks(x, [short.get(m, m) for m in comp["model"]], fontsize=8)
ax.set_ylim(0, 1)
ax.legend(frameon=False, fontsize=9)
ax.set_title("Out-of-fold results, 5-fold CV over time blocks (354 objects)", fontsize=10)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(res, "model_comparison.png"), dpi=130)

pred = pd.read_csv(os.path.join(res, "predictions.csv"))
sel = pred[(pred["label"] == "stuck") | (pred["best"] == "stuck")]
tiles = []
for _, r in sel.iterrows():
    im = cv2.imread(os.path.join(run, r["crop"]))
    h, w = im.shape[:2]
    s = 220 / max(h, w)
    im = cv2.resize(im, (int(w * s), int(h * s)))
    tile = np.full((260, 220, 3), 255, np.uint8)
    tile[40:40 + im.shape[0], :im.shape[1]] = im[:220]
    ok = r["label"] == r["best"]
    col = (40, 150, 40) if ok else (30, 30, 210)
    cv2.putText(tile, f"truth: {r['label']}", (4, 16), 0, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(tile, f"model: {r['best']}", (4, 34), 0, 0.5, col, 1, cv2.LINE_AA)
    tiles.append(tile)
while len(tiles) % 7:
    tiles.append(np.full((260, 220, 3), 255, np.uint8))
sheet = np.vstack([np.hstack(tiles[i:i + 7]) for i in range(0, len(tiles), 7)])
cv2.imwrite(os.path.join(res, "stuck_examples.jpg"), sheet)
print("wrote figures to", res)
