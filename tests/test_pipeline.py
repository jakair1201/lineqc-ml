"""Unit tests for the parts of the pipeline that are easy to get silently wrong."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lineqc"))

from ml.dataset import BARS_IN, CLASSES, load_run, rule_prediction, time_blocks  # noqa: E402

RUN = os.path.join(ROOT, "data", "IMG_0011_2")


def test_every_class_has_a_bar_count():
    assert set(BARS_IN) == set(CLASSES)
    assert BARS_IN["notbar"] == 0 and BARS_IN["stuck"] == 2


@pytest.mark.parametrize("flag,est,expected", [
    ("ok", 1, "single"),
    ("pair_review", 2, "sep2"),
    ("touching_bars", 2, "sep2"),
    ("touching_bars", 3, "sep3"),
    ("short_or_broken", 1, "damaged"),
    ("odd_shape", 1, "damaged"),
    ("foreign_or_blockage", 0, "notbar"),
])
def test_rule_baseline_mapping(flag, est, expected):
    assert rule_prediction({"rule_flag": flag, "est_bars": est}) == expected


def test_rule_baseline_never_predicts_stuck():
    # the whole point of the ML model: outline rules can't see an uncut wrap
    flags = ["ok", "pair_review", "touching_bars", "short_or_broken", "odd_shape", "foreign_or_blockage"]
    assert all(rule_prediction({"rule_flag": f, "est_bars": e}) != "stuck" for f in flags for e in (0, 1, 2, 3))


def test_time_blocks_are_contiguous_and_dont_overlap():
    df = pd.DataFrame({"video_s": np.sort(np.random.default_rng(0).uniform(0, 300, 200))})
    g = time_blocks(df, 5)
    assert set(g) == {0, 1, 2, 3, 4}
    assert np.all(np.diff(g) >= 0), "blocks must follow video time, so neighbours share a block"
    for b in range(4):
        assert df["video_s"][g == b].max() <= df["video_s"][g == b + 1].min()


@pytest.mark.skipif(not os.path.exists(os.path.join(RUN, "events.csv")), reason="sample run not present")
def test_load_run_matches_counter_totals():
    df = load_run(RUN)
    assert len(df) == 354                      # one crop per counted object
    assert df["est_bars"].sum() == 462         # the counter's total for this clip
    assert df["crop_path"].map(os.path.exists).all()


def test_estimate_bars_from_area():
    from analyze import Normal, estimate_bars
    n = Normal(n_learn=40)
    n.ref = {"area": 100.0, "length": 10.0}      # pretend it has learned a normal bar
    assert estimate_bars({"area": 100, "length": 10}, n) == 1
    assert estimate_bars({"area": 205, "length": 19}, n) == 2
    assert estimate_bars({"area": 900, "length": 20}, n) == 0   # far too big: not bars
