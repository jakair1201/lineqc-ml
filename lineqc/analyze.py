#!/usr/bin/env python3
"""Count bars on a production line video and flag the odd ones.

    python3 analyze.py VIDEO [VIDEO ...] --config configs/wrapper_exit.json [--debug-video]

For each video:
  1. Keeps only the belt area (a polygon you mark once per camera).
  2. Finds bars by colour (cookie tan, wrapper film, ...), cleans up the mask.
  3. Tracks each bar from frame to frame along the belt.
  4. Counts it when its centre crosses the count line, and measures it right
     there, so every bar is measured at the same spot and the same scale.
  5. Learns what a normal bar looks like from the first bars it sees, then flags
     bars that are too long (stuck together), too small (broken), the wrong
     shape (chomped, crushed), turned, or the wrong colour (missing top).

Output in out/<video name>/:
  events.csv          one row per counted bar, with measurements and flags
  summary_minute.csv  counts and flags per minute
  crops/              an image of every flagged bar, plus a sample of normal ones
  run.json            settings, totals, the learned normal bar
  debug.mp4           (with --debug-video) the video with detections drawn on
"""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np


# ---------------------------------------------------------------- config
DEFAULT_FLAGS = {
    "learn_first_n": 40,        # bars used to learn "normal"
    "long_ratio": 1.45,         # length vs normal: above = stuck together / doubled
    "short_ratio": 0.70,        # length vs normal: below = broken / partial
    "area_low": 0.70,           # area vs normal
    "area_high": 1.55,
    "solidity_drop": 0.07,      # area / convex hull area this far below normal = notched, crushed, chomped
    "angle_tol_deg": 18,        # rotated on the belt
    "class_min_fraction": {},   # e.g. {"cookie": 0.5}: below = missing top
    "save_normal_every": 25,    # keep a crop of every Nth normal bar for review
    "max_bars_per_object": 4,   # bigger than this many bars = foreign object / blockage, not counted
    "camera_shift_px": 60,      # scenery shifted more than this (full-res px) for 3 s = camera bumped
    "min_travel_ratio": 0.3,
    "occluded_fraction": 0.05,  # glove pixels next to the bar, as a share of its area
    "shape_from_hull": False,   # judge size from the outer outline (when flights/pushers cover part of the bar)    # an object must travel this many bar-lengths to be counted (ignores crumbs, rails)
}


def load_config(path):
    with open(path) as f:
        cfg = json.load(f)
    cfg.setdefault("process_scale", 0.5)
    cfg.setdefault("frame_step", 1)
    cfg.setdefault("min_area_px", 2000)
    cfg.setdefault("max_area_px", 10 ** 9)
    seg = cfg.setdefault("segment", {})
    seg.setdefault("close_px", 15)
    seg.setdefault("open_px", 5)
    seg.setdefault("blur_px", 5)
    seg.setdefault("fill_holes", True)
    flags = dict(DEFAULT_FLAGS)
    flags.update(cfg.get("flags", {}))
    cfg["flags"] = flags
    return cfg


# ---------------------------------------------------------------- geometry
class Geometry:
    """ROI mask and count-line maths, in processing-scale pixels."""

    def __init__(self, cfg, frame_shape):
        s = cfg["process_scale"]
        h, w = frame_shape[:2]
        self.roi = (np.array(cfg["roi"], np.float32) * s).astype(np.int32)
        self.mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(self.mask, [self.roi], 255)
        x, y, bw, bh = cv2.boundingRect(self.roi)
        self.box = (x, y, bw, bh)
        (x1, y1), (x2, y2) = np.array(cfg["count_line"], np.float32) * s
        self.p1 = np.array([x1, y1])
        self.p2 = np.array([x2, y2])
        d = self.p2 - self.p1
        self.line_len = float(np.linalg.norm(d))
        self.u = d / self.line_len                    # along the count line
        self.n = np.array([-self.u[1], self.u[0]])    # normal; sign fixed once travel is known

    def signed(self, pt):
        return float(np.dot(np.asarray(pt) - self.p1, self.n))

    def along(self, pt):
        return float(np.dot(np.asarray(pt) - self.p1, self.u))


# ---------------------------------------------------------------- segmentation
def _range_mask(frame_hsv, rng):
    lo = np.array([rng["h"][0], rng["s"][0], rng["v"][0]], np.uint8)
    hi = np.array([rng["h"][1], rng["s"][1], rng["v"][1]], np.uint8)
    return cv2.inRange(frame_hsv, lo, hi)


def colour_masks(frame_hsv, seg):
    """One mask per named colour class, plus the combined object mask.

    "include": colours that ARE the product (cookie tan, film orange, ...)
    "background": colours that are the belt; everything else counts as product
    "exclude": colours never counted (e.g. blue gloves)
    """
    classes = {}
    for rng in seg.get("include", []):
        name = rng.get("name", "object")
        m = _range_mask(frame_hsv, rng)
        classes[name] = m if name not in classes else cv2.bitwise_or(classes[name], m)
    union = None
    for m in classes.values():
        union = m if union is None else cv2.bitwise_or(union, m)
    if seg.get("background"):
        bg = None
        for rng in seg["background"]:
            m = _range_mask(frame_hsv, rng)
            bg = m if bg is None else cv2.bitwise_or(bg, m)
        not_bg = cv2.bitwise_not(bg)
        union = not_bg if union is None else cv2.bitwise_or(union, not_bg)
    for rng in seg.get("exclude", []):
        union = cv2.bitwise_and(union, cv2.bitwise_not(_range_mask(frame_hsv, rng)))
    return classes, union


def kernel(px):
    px = max(1, int(px))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (px, px))


def clean_mask(mask, seg, scale):
    if seg["open_px"]:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel(seg["open_px"] * scale))
    if seg["close_px"]:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel(seg["close_px"] * scale))
    if seg["fill_holes"]:
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        mask = np.zeros_like(mask)
        cv2.drawContours(mask, cnts, -1, 255, cv2.FILLED)
    return mask


# ---------------------------------------------------------------- measurement
def measure(cnt, geo, travel_dir, class_masks, frame_bgr, occluder=None, use_hull=False):
    hull = cv2.convexHull(cnt)
    hull_area = max(cv2.contourArea(hull), 1.0)
    area = hull_area if use_hull else cv2.contourArea(cnt)
    if use_hull:
        cnt = hull
    pts = cnt.reshape(-1, 2).astype(np.float32)
    rel = pts - geo.p1
    along_travel = rel @ (geo.n * travel_dir)
    across = rel @ geo.u
    extent_travel = float(along_travel.max() - along_travel.min())
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(cnt)
    length, width = max(rw, rh), min(rw, rh)        # true size, whatever the rotation
    # angle of the rectangle's long-ish side relative to the count line, folded to 0..45
    line_ang = math.degrees(math.atan2(geo.u[1], geo.u[0]))
    rel_ang = (ang - line_ang) % 90
    turn = min(rel_ang, 90 - rel_ang)
    # colour-class fractions inside the bar
    m = np.zeros(frame_bgr.shape[:2], np.uint8)
    cv2.drawContours(m, [cnt], -1, 255, cv2.FILLED)
    n_px = max(int(cv2.countNonZero(m)), 1)
    fractions = {k: cv2.countNonZero(cv2.bitwise_and(v, m)) / n_px for k, v in class_masks.items()}
    mean_bgr = cv2.mean(frame_bgr, mask=m)[:3]
    occluded = 0.0
    if occluder is not None:
        ring = cv2.dilate(m, kernel(max(5, int(0.15 * math.sqrt(area))))) 
        occluded = cv2.countNonZero(cv2.bitwise_and(occluder, ring)) / n_px
    return {"occluded": occluded, "area": area, "length": length, "width": width, "extent_travel": extent_travel,
            "solidity": area / hull_area,
            "turn_deg": turn, "fractions": fractions, "mean_bgr": mean_bgr}


class Normal:
    """Running idea of a normal bar, from the median of good-looking bars."""

    def __init__(self, n_learn):
        self.n_learn = n_learn
        self.samples = []
        self.ref = None

    def add(self, meas):
        if len(self.samples) < 400:
            self.samples.append(meas)
        if len(self.samples) >= self.n_learn:
            arr = lambda k: np.array([s[k] for s in self.samples])
            # reject obvious outliers before taking medians
            area = arr("area")
            keep = np.abs(area - np.median(area)) < 0.25 * np.median(area)
            if keep.sum() >= max(5, self.n_learn // 3):
                pick = lambda k: float(np.median(arr(k)[keep]))
                self.ref = {k: pick(k) for k in ("area", "length", "width", "solidity", "turn_deg")}

    @property
    def ready(self):
        return self.ref is not None


def estimate_bars(meas, normal, max_bars=4):
    """How many bars a blob probably holds, from its area vs a normal bar (0 = not bars)."""
    if not normal.ready:
        return 1
    ar = meas["area"] / normal.ref["area"]
    lr = meas["length"] / normal.ref["length"]
    if ar > max_bars + 0.5 or lr > max_bars + 0.5:
        return 0
    return max(1, int(round(ar))) if ar >= 1.6 else 1


def classify(meas, normal, fl):
    if not normal.ready:
        return ["learning"]
    r = normal.ref
    flags = []
    lr = meas["length"] / r["length"]
    ar = meas["area"] / r["area"]
    odd = meas["solidity"] < r["solidity"] - fl["solidity_drop"]
    est = estimate_bars(meas, normal, fl["max_bars_per_object"])
    if est == 0:
        return ["foreign_or_blockage"]
    if meas.get("occluded", 0) > fl["occluded_fraction"]:
        return ["occluded"]                 # a hand or glove over the bar: shape can't be judged
    if est >= 2 and odd:
        flags.append("touching_bars")       # irregular clump of loose bars
    elif lr > fl["long_ratio"] or ar > fl["area_high"]:
        flags.append("pair_review")         # two bars end to end: touching, or stuck together / uncut
    if lr < fl["short_ratio"] or ar < fl["area_low"]:
        flags.append("short_or_broken")
    if odd and "touching_bars" not in flags and not fl.get("shape_from_hull"):
        flags.append("odd_shape")
    if meas["turn_deg"] - r["turn_deg"] > fl["angle_tol_deg"]:
        flags.append("turned")
    for cls, minfrac in fl["class_min_fraction"].items():
        if meas["fractions"].get(cls, 0) < minfrac:
            flags.append(f"low_{cls}")
    return flags or ["ok"]


# ---------------------------------------------------------------- camera bump check
class CameraCheck:
    """Matches fixed features outside the belt against the first frame.

    Returns True once the scenery has shifted more than the limit for 3 checks
    in a row, False once it's back, None when there's too little to match.
    """

    def __init__(self, belt_mask, limit_px):
        self.static = cv2.bitwise_not(cv2.dilate(belt_mask, kernel(25)))
        self.orb = cv2.ORB_create(800)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.ref = None
        self.limit = limit_px
        self.streak = 0
        self.state = False
        self.last_shift = 0.0

    def update(self, frame):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kp, des = self.orb.detectAndCompute(g, self.static)
        if self.ref is None:
            if des is not None and len(kp) >= 50:
                self.ref = (kp, des)
            return None
        if des is None:
            return None
        ms = self.bf.match(self.ref[1], des)
        if len(ms) < 15:
            return None
        a = np.float32([self.ref[0][m.queryIdx].pt for m in ms])
        b = np.float32([kp[m.trainIdx].pt for m in ms])
        M, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=3)
        if M is None or inl is None or int(inl.sum()) < 12:
            return None
        self.last_shift = math.hypot(M[0, 2], M[1, 2])
        over = self.last_shift > self.limit
        self.streak = self.streak + 1 if over != self.state else 0
        if self.streak >= 3:
            self.state, self.streak = over, 0
        return self.state


# ---------------------------------------------------------------- tracking
class Track:
    _next = 1

    def __init__(self, cnt, c, frame_i):
        self.id = Track._next
        Track._next += 1
        self.c = c
        self.cnt = cnt
        self.last = frame_i
        self.hits = 1
        self.counted = False
        self.prev_side = None
        self.first_c = c


def match(tracks, dets, geo, v_belt, max_jump, max_side):
    """Greedy nearest match using the belt's speed to predict positions."""
    pairs = []
    for ti, t in enumerate(tracks):
        pred = np.array(t.c) + v_belt
        for di, (cnt, c) in enumerate(dets):
            d = np.array(c) - pred
            along = abs(float(np.dot(d, geo.n)))
            side = abs(float(np.dot(d, geo.u)))
            if along <= max_jump and side <= max_side:
                pairs.append((along + side, ti, di))
    pairs.sort()
    used_t, used_d, out = set(), set(), []
    for _, ti, di in pairs:
        if ti in used_t or di in used_d:
            continue
        used_t.add(ti)
        used_d.add(di)
        out.append((ti, di))
    return out, [i for i in range(len(dets)) if i not in used_d]


# ---------------------------------------------------------------- video helpers
def video_start_time(path):
    """Wall-clock start: the recorder's .json sidecar, else the file's metadata."""
    side = path + ".json"
    if os.path.exists(side):
        try:
            with open(side) as f:
                return datetime.fromisoformat(json.load(f)["started"].replace("Z", "+00:00"))
        except (OSError, ValueError, KeyError):
            pass
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags", "-of", "json", path],
                             capture_output=True, text=True, timeout=30).stdout
        tags = json.loads(out or "{}").get("format", {}).get("tags", {})
        # phones: recording start, with the local time zone
        for key in ("com.apple.quicktime.creationdate", "creation_time"):
            if tags.get(key):
                v = tags[key].replace("Z", "+00:00")
                if len(v) > 5 and v[-5] in "+-" and v[-3] != ":":
                    v = v[:-2] + ":" + v[-2:]          # -0700 -> -07:00
                return datetime.fromisoformat(v)
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return None


def crop_around(frame, cnt, pad=0.25):
    x, y, w, h = cv2.boundingRect(cnt)
    px, py = int(w * pad), int(h * pad)
    H, W = frame.shape[:2]
    x0, y0 = max(0, x - px), max(0, y - py)
    x1, y1 = min(W, x + w + px), min(H, y + h + py)
    c = frame[y0:y1, x0:x1].copy()
    cv2.drawContours(c, [cnt - [x0, y0]], -1, (0, 255, 255), 1)
    return c


# ---------------------------------------------------------------- main loop
def analyze(path, cfg, out_root, debug_video=False, debug_seconds=None, quiet=False):
    name = os.path.splitext(os.path.basename(path))[0]
    out = os.path.join(out_root, name)
    os.makedirs(os.path.join(out, "crops"), exist_ok=True)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"Can't open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    start = video_start_time(path)
    scale = cfg["process_scale"]
    step = max(1, int(cfg["frame_step"]))
    seg = cfg["segment"]
    fl = cfg["flags"]

    geo = None
    tracks = []
    normal = Normal(fl["learn_first_n"])
    v_belt = np.zeros(2)
    v_known = False
    travel_dir = 1 if cfg.get("travel", "auto") != "reverse" else -1
    travel_known = cfg.get("travel", "auto") != "auto"
    pending = []             # events waiting until the normal bar is learned
    events = []
    writer = None
    n_normal_saved = 0
    t0 = time.time()
    frame_i = -1
    camera_moved, moved_seconds, moved_events = False, 0.0, []

    ev_file = open(os.path.join(out, "events.csv"), "w", newline="")
    ev_writer = csv.writer(ev_file)
    cols = ["n", "track", "frame", "video_s", "wall_time", "est_bars", "flags", "length_px", "width_px",
            "area_px", "length_ratio", "area_ratio", "solidity", "turn_deg", "fractions", "bbox", "crop"]
    ev_writer.writerow(cols)

    def emit(ev):
        meas = ev["meas"]
        flags = classify(meas, normal, fl)
        ev["flags"] = flags
        ev["est_bars"] = estimate_bars(meas, normal, fl["max_bars_per_object"])
        if ev.get("camera_moved"):
            flags = ev["flags"] = flags + ["camera_moved"]
        crop_name = ""
        is_flag = flags != ["ok"]
        nonlocal n_normal_saved
        if is_flag or len(events) % max(1, fl["save_normal_every"]) == 0:
            tag = "-".join(flags)
            crop_name = f"crops/{ev['n']:05d}_{ev['video_s']:07.1f}s_{tag}.jpg"
            cv2.imwrite(os.path.join(out, crop_name), ev["crop"])
        r = normal.ref or {}
        wall = (start + timedelta(seconds=ev["video_s"])).isoformat() if start else ""
        ev_writer.writerow([
            ev["n"], ev["track"], ev["frame"], f"{ev['video_s']:.2f}", wall, ev["est_bars"], ";".join(flags),
            f"{meas['length'] / scale:.1f}", f"{meas['width'] / scale:.1f}", f"{meas['area'] / scale ** 2:.0f}",
            f"{meas['length'] / r['length']:.3f}" if r else "", f"{meas['area'] / r['area']:.3f}" if r else "",
            f"{meas['solidity']:.3f}", f"{meas['turn_deg']:.1f}",
            json.dumps({k: round(v, 3) for k, v in meas["fractions"].items()}),
            " ".join(str(int(round(v / scale))) for v in ev["bbox"]), crop_name])
        ev.pop("crop", None)
        events.append(ev)

    while True:
        ok = cap.grab()
        if not ok:
            break
        frame_i += 1
        if frame_i % step:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        if debug_seconds and frame_i / fps > debug_seconds and not debug_video:
            break
        small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if geo is None:
            geo = Geometry(cfg, small.shape)
            max_side = 0.25 * geo.line_len
            cam_check = CameraCheck(geo.mask, fl["camera_shift_px"] * scale)
        if frame_i % max(step, int(round(fps))) < step:
            moved_now = cam_check.update(small)
            if moved_now is not None:
                was = camera_moved
                camera_moved = moved_now
                if camera_moved and not was:
                    moved_events.append(round(frame_i / fps, 1))
            if camera_moved:
                moved_seconds += max(step, round(fps)) / fps
        x, y, w, h = geo.box
        if seg["blur_px"]:
            blurred = cv2.GaussianBlur(small, (0, 0), seg["blur_px"] * scale / 2)
        else:
            blurred = small
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        classes, union = colour_masks(hsv, seg)
        occluder = None
        if seg.get("occluder"):
            for rng in seg["occluder"]:
                om = _range_mask(hsv, rng)
                occluder = om if occluder is None else cv2.bitwise_or(occluder, om)
        union = cv2.bitwise_and(union, geo.mask)
        mask = clean_mask(union, seg, scale)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_a = cfg["min_area_px"] * scale ** 2
        max_a = cfg["max_area_px"] * scale ** 2
        dets = []
        for c in cnts:
            a = cv2.contourArea(c)
            if min_a <= a <= max_a:
                M = cv2.moments(c)
                dets.append((c, (M["m10"] / M["m00"], M["m01"] / M["m00"])))

        # gate: a bar can move at most ~half a normal length between processed frames
        nominal_len = normal.ref["length"] if normal.ready else 0.25 * geo.line_len
        max_jump = max(0.6 * nominal_len, 15) + float(np.linalg.norm(v_belt))
        pairs, new = match(tracks, dets, geo, v_belt if v_known else np.zeros(2), max_jump, max_side)
        vels = []
        for ti, di in pairs:
            t = tracks[ti]
            cnt, c = dets[di]
            dt = (frame_i - t.last) / step
            vels.append((np.array(c) - np.array(t.c)) / max(dt, 1))
            t.c, t.cnt, t.last = c, cnt, frame_i
            t.hits += 1
        for di in new:
            tracks.append(Track(*dets[di], frame_i))
        if vels:
            v = np.median(np.array(vels), axis=0)
            v_belt = v if not v_known else 0.7 * v_belt + 0.3 * v
            v_known = True
            if not travel_known and float(np.linalg.norm(v_belt)) > 0.5:
                travel_dir = 1 if np.dot(v_belt, geo.n) > 0 else -1
                travel_known = True

        # count line crossings
        for t in tracks:
            if t.last != frame_i:
                continue
            side = geo.signed(t.c) * travel_dir
            travelled = abs(float(np.dot(np.array(t.c) - np.array(t.first_c), geo.n)))
            need = fl["min_travel_ratio"] * (normal.ref["length"] if normal.ready else 0.15 * geo.line_len)
            if t.prev_side is not None and not t.counted and t.prev_side < 0 <= side and t.hits >= 2 \
                    and travelled >= need:
                if 0 <= geo.along(t.c) <= geo.line_len:
                    t.counted = True
                    meas = measure(t.cnt, geo, travel_dir, {k: cv2.bitwise_and(v, mask) for k, v in classes.items()},
                                   small, occluder, fl["shape_from_hull"])
                    ev = {"n": len(events) + len(pending) + 1, "track": t.id, "frame": frame_i,
                          "video_s": frame_i / fps, "meas": meas, "crop": crop_around(small, t.cnt),
                          "camera_moved": camera_moved, "bbox": cv2.boundingRect(t.cnt)}
                    if normal.ready:
                        normal.add(meas)
                        emit(ev)
                    else:
                        normal.add(meas)
                        pending.append(ev)
                        if normal.ready:
                            for p in pending:
                                emit(p)
                            pending.clear()
            t.prev_side = side
        tracks = [t for t in tracks if frame_i - t.last <= 4 * step]

        if debug_video:
            if writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(os.path.join(out, "debug.mp4"), fourcc, fps / step,
                                         (small.shape[1], small.shape[0]))
            dbg = small.copy()
            overlay = dbg.copy()
            overlay[mask > 0] = (0, 200, 255)
            dbg = cv2.addWeighted(overlay, 0.35, dbg, 0.65, 0)
            cv2.polylines(dbg, [geo.roi], True, (255, 255, 0), 1)
            cv2.line(dbg, tuple(geo.p1.astype(int)), tuple(geo.p2.astype(int)), (0, 0, 255), 2)
            for t in tracks:
                if t.last == frame_i:
                    col = (0, 255, 0) if t.counted else (255, 255, 255)
                    cv2.drawContours(dbg, [t.cnt], -1, col, 2)
                    cv2.putText(dbg, str(t.id), (int(t.c[0]), int(t.c[1])), 0, 0.5, col, 1)
            cv2.putText(dbg, f"count {len(events) + len(pending)}  t={frame_i / fps:6.1f}s", (10, 25),
                        0, 0.7, (0, 0, 255), 2)
            writer.write(dbg)
            if debug_seconds and frame_i / fps > debug_seconds:
                break

        if not quiet and frame_i % (step * 900) == 0 and frame_i:
            pct = 100 * frame_i / n_frames if n_frames else 0
            rate = frame_i / max(time.time() - t0, 1e-6)
            print(f"  {name}: {frame_i}/{n_frames} frames ({pct:.0f}%), {len(events) + len(pending)} bars, "
                  f"{rate:.0f} fps", flush=True)

    # flush anything still waiting (short videos)
    if pending:
        if not normal.ready and len(normal.samples) >= 5:
            normal.n_learn = len(normal.samples)
            normal.add(normal.samples[-1])
        for p in pending:
            emit(p)
    ev_file.close()
    if writer:
        writer.release()
    elapsed = time.time() - t0

    # per-minute summary
    by_min = defaultdict(Counter)
    for e in events:
        m = int(e["video_s"] // 60)
        by_min[m]["objects"] += 1
        by_min[m]["bars"] += e["est_bars"]
        for f in e["flags"]:
            by_min[m][f] += 1
    all_flags = sorted({f for c in by_min.values() for f in c if f not in ("bars", "objects")})
    with open(os.path.join(out, "summary_minute.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["minute", "wall_time", "bars", "objects"] + all_flags)
        for m in sorted(by_min):
            wall = (start + timedelta(minutes=m)).isoformat() if start else ""
            w.writerow([m, wall, by_min[m]["bars"], by_min[m]["objects"]] + [by_min[m][k] for k in all_flags])

    totals = Counter()
    for e in events:
        for fl_name in e["flags"]:
            totals[fl_name] += 1
    duration = frame_i / fps if frame_i > 0 else 0
    summary = {
        "video": path, "config": cfg.get("name", ""), "start_time": start.isoformat() if start else None,
        "duration_s": round(duration, 1), "objects": len(events),
        "bars": sum(e["est_bars"] for e in events),
        "bars_per_minute": round(sum(e["est_bars"] for e in events) / (duration / 60), 1) if duration else 0,
        "flags": dict(totals), "normal_bar_px": {k: round(v / (scale if k in ("length", "width") else
                                                              scale ** 2 if k == "area" else 1), 3)
                                                 for k, v in (normal.ref or {}).items()},
        "camera_moved_at_s": moved_events, "camera_moved_total_s": round(moved_seconds, 1),
        "travel_direction": int(travel_dir), "processing_s": round(elapsed, 1),
        "processing_fps": round(frame_i / max(elapsed, 1e-6), 1),
    }
    with open(os.path.join(out, "run.json"), "w") as f:
        json.dump(summary, f, indent=1)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="out")
    ap.add_argument("--debug-video", action="store_true", help="write debug.mp4 with detections drawn")
    ap.add_argument("--seconds", type=float, help="only analyze the first N seconds")
    args = ap.parse_args()
    cfg = load_config(args.config)
    for v in args.videos:
        print(f"Analyzing {v} with {args.config}")
        s = analyze(v, cfg, args.out, args.debug_video, args.seconds)
        print(f"  {s['bars']} bars in {s['duration_s']:.0f} s ({s['bars_per_minute']}/min), flags: {s['flags']}")
        if s["camera_moved_at_s"]:
            print(f"  WARNING camera moved at {s['camera_moved_at_s']} s ({s['camera_moved_total_s']} s total): "
                  "bars then are tagged camera_moved; re-check the belt area and count line")
        print(f"  processed at {s['processing_fps']} fps -> {os.path.join(args.out, os.path.splitext(os.path.basename(v))[0])}")


if __name__ == "__main__":
    main()
