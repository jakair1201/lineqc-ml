"""Load one analyzer run plus hand labels into a table the models can use.

Each row is one object the OpenCV pipeline counted at the line: its measurements from
events.csv, its crop image, and (if labeled) the class a human gave it in the labeler.
"""
import os

import cv2
import numpy as np
import pandas as pd

# Classes from the labeler, in a fixed order.
CLASSES = ["single", "sep2", "sep3", "stuck", "damaged", "notbar"]

# How many bars each labeled class really holds. Used to score counting accuracy.
# A stuck pair is two bars of product in one wrap, so it counts as 2 (that matches
# what the plant would want counted, and what the rule-based counter already does).
BARS_IN = {"single": 1, "sep2": 2, "sep3": 3, "stuck": 2, "damaged": 1, "notbar": 0}

GEOM_COLS = ["length_ratio", "area_ratio", "solidity", "turn_deg", "aspect", "width_ratio", "est_bars"]


def load_run(run_dir, labels_csv=None):
    """events.csv (+ labels) -> DataFrame. Rows without a crop are dropped."""
    ev = pd.read_csv(os.path.join(run_dir, "events.csv"))
    ev = ev[ev["crop"].notna() & (ev["crop"] != "")].copy()
    ev["crop_path"] = ev["crop"].map(lambda c: os.path.join(run_dir, c))
    ev["aspect"] = ev["length_px"] / ev["width_px"].clip(lower=1)
    ev["width_ratio"] = ev["width_px"] / ev["width_px"][ev["flags"] == "ok"].median()
    ev["rule_flag"] = ev["flags"].str.split(";").str[0]
    if labels_csv:
        lab = pd.read_csv(labels_csv)
        ev = ev.merge(lab[["n", "label"]], on="n", how="left")
    return ev.reset_index(drop=True)


def rule_prediction(row):
    """What the existing hand-tuned OpenCV rules say, mapped onto the label classes.

    This is the non-ML baseline. The rules only see the outline, so a 'pair_review'
    (about two bars long) can't be split into stuck vs. two separate bars; the rules'
    best guess is 'sep2', since most long objects are two loose bars.
    """
    f, est = row["rule_flag"], int(row["est_bars"])
    if f in ("foreign_or_blockage",):
        return "notbar"
    if f in ("short_or_broken", "odd_shape"):
        return "damaged"
    if f == "touching_bars":
        return "sep3" if est >= 3 else "sep2"
    if f == "pair_review":
        return "sep2"
    return "single"


def time_blocks(df, n_blocks=5):
    """Contiguous blocks of video time, used as groups so neighbouring frames never
    land on both sides of a train/test split."""
    t = df["video_s"].to_numpy()
    edges = np.quantile(t, np.linspace(0, 1, n_blocks + 1))
    return np.clip(np.searchsorted(edges, t, side="right") - 1, 0, n_blocks - 1)


def read_crop(path, size=None):
    im = cv2.imread(path)
    if im is None:
        raise FileNotFoundError(path)
    if size:
        im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
    return im
