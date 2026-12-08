#!/usr/bin/env python3
"""Train and compare object classifiers against the rule-based baseline.

    python3 -m ml.train_eval --run data/IMG_0011_2 --labels data/IMG_0011_2/labels.csv \
        --weights weights/efficientnet-b0-355c32eb.pth --out results

Evaluation is grouped 5-fold cross-validation over contiguous blocks of video time,
so a bar's near-duplicate neighbours never sit on both sides of a split. Every
labeled object gets one out-of-fold prediction from each model, and all metrics
are computed from those.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import features as F
from .dataset import BARS_IN, CLASSES, load_run, rule_prediction, time_blocks

SEED = 0
MAIN = ["single", "sep2", "stuck"]


def models():
    lr = lambda C=1.0: make_pipeline(StandardScaler(), LogisticRegression(
        C=C, max_iter=5000, class_weight="balanced"))
    rf = lambda: RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample",
                                        min_samples_leaf=2, random_state=SEED, n_jobs=-1)
    return {
        # name: (feature set, estimator)
        "Dummy (most frequent)": ("geom", DummyClassifier(strategy="most_frequent")),
        "LogReg | geometry": ("geom", lr()),
        "RandomForest | geometry": ("geom", rf()),
        "HistGradBoost | geometry": ("geom", HistGradientBoostingClassifier(
            class_weight="balanced", max_depth=3, learning_rate=0.05, max_iter=200, random_state=SEED)),
        "SVM-RBF | geometry+colour+HOG": ("geom+hand", make_pipeline(StandardScaler(), SVC(
            C=3, gamma="scale", class_weight="balanced"))),
        "RandomForest | geometry+colour+HOG": ("geom+hand", rf()),
        "LogReg | CNN (EfficientNet-B0)": ("cnn", lr(0.1)),
        "LogReg | CNN + geometry": ("cnn+geom", lr(0.1)),
    }


def count_bars(labels):
    return int(sum(BARS_IN[l] for l in labels))


def score(y, p, est_bars=None):
    true_bars = count_bars(y)
    pred_bars = int(np.sum(est_bars)) if est_bars is not None else count_bars(p)
    return {
        "accuracy": accuracy_score(y, p),
        "macro_f1": f1_score(y, p, average="macro", zero_division=0),
        "weighted_f1": f1_score(y, p, average="weighted", zero_division=0),
        # classes with enough examples to learn (>= 10); damaged/sep3/notbar have 1-4 each
        "macro_f1_main": f1_score(y, p, labels=MAIN, average="macro", zero_division=0),
        "stuck_recall": float(np.mean(np.asarray(p)[np.asarray(y) == "stuck"] == "stuck")),
        "stuck_precision": float(np.mean(np.asarray(y)[np.asarray(p) == "stuck"] == "stuck"))
        if np.any(np.asarray(p) == "stuck") else 0.0,
        "true_bars": true_bars,
        "pred_bars": pred_bars,
        "count_error_pct": 100 * (pred_bars - true_bars) / max(true_bars, 1),
        "objects_with_right_bar_count": float(np.mean(
            [BARS_IN[a] == (b if isinstance(b, (int, np.integer)) else BARS_IN[b])
             for a, b in zip(y, est_bars if est_bars is not None else p)])),
    }


def plot_cm(y, p, labels, title, path):
    cm = confusion_matrix(y, p, labels=labels)
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=10)
    ax.set_xlabel("predicted")
    ax.set_ylabel("labeled (truth)")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df = load_run(a.run, a.labels)
    df = df[df["label"].isin(CLASSES)].reset_index(drop=True)
    y = df["label"].to_numpy()
    present = [c for c in CLASSES if c in set(y)]
    print(f"{len(df)} labeled objects:", df["label"].value_counts().to_dict())

    G = F.geometry(df)
    H = F.handcrafted(df)
    C = F.cnn(df, a.weights, cache_path=os.path.join(a.run, "cnn_features.npy"))
    sets = {"geom": G, "geom+hand": np.hstack([G, H]), "cnn": C, "cnn+geom": np.hstack([C, G])}

    groups = time_blocks(df, a.folds)
    cv = GroupKFold(n_splits=a.folds)
    oof = {}
    rows = []

    base = df.apply(rule_prediction, axis=1).to_numpy()
    oof["Rule-based (OpenCV flags)"] = base
    rows.append({"model": "Rule-based (OpenCV flags)", **score(y, base, df["est_bars"].to_numpy())})

    for name, (fs, est) in models().items():
        X = sets[fs]
        pred = np.empty(len(y), dtype=object)
        for tr, te in cv.split(X, y, groups):
            m = clone(est)
            m.fit(X[tr], y[tr])
            pred[te] = m.predict(X[te])
        oof[name] = pred
        rows.append({"model": name, **score(y, pred)})
        print(f"  {name:38s} main-F1 {rows[-1]['macro_f1_main']:.3f}  acc {rows[-1]['accuracy']:.3f}")

    comp = pd.DataFrame(rows)
    comp.to_csv(os.path.join(a.out, "model_comparison.csv"), index=False, float_format="%.4f")

    best = comp.iloc[2:].sort_values(["macro_f1_main", "macro_f1"], ascending=False).iloc[0]["model"]  # skip rule + dummy
    for name in ["Rule-based (OpenCV flags)", best]:
        tag = "rule" if name.startswith("Rule") else "best"
        plot_cm(y, oof[name], present, name, os.path.join(a.out, f"confusion_{tag}.png"))
        rep = classification_report(y, oof[name], labels=present, output_dict=True, zero_division=0)
        pd.DataFrame(rep).T.to_csv(os.path.join(a.out, f"per_class_{tag}.csv"), float_format="%.3f")

    # The question the rules can't answer: among two-bar-long objects, which are stuck together?
    long_mask = np.isin(y, ["sep2", "stuck"])
    stuck = {}
    for name in ["Rule-based (OpenCV flags)", best]:
        t, p = (y[long_mask] == "stuck"), (oof[name][long_mask] == "stuck")
        stuck[name] = {"n_long": int(long_mask.sum()), "n_stuck": int(t.sum()),
                       "stuck_recall": float(p[t].mean()) if t.any() else None,
                       "stuck_precision": float(t[p].mean()) if p.any() else None}

    pd.DataFrame({"n": df["n"], "video_s": df["video_s"], "label": y, "rule": base,
                  "best": oof[best], "crop": df["crop"]}).to_csv(
        os.path.join(a.out, "predictions.csv"), index=False)
    summary = {"n_labeled": len(df), "class_counts": df["label"].value_counts().to_dict(),
               "cv": f"GroupKFold({a.folds}) over contiguous time blocks", "best_model": best,
               "comparison": rows, "stuck_vs_separate": stuck}
    json.dump(summary, open(os.path.join(a.out, "metrics.json"), "w"), indent=1, default=float)
    print("\nbest:", best)
    print(comp[["model", "accuracy", "macro_f1_main", "stuck_recall", "stuck_precision", "pred_bars", "count_error_pct"]]
          .to_string(index=False, float_format="%.3f"))
    print(json.dumps(stuck, indent=1))


if __name__ == "__main__":
    main()
