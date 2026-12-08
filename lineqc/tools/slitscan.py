#!/usr/bin/env python3
"""Check counts by eye: a slit-scan image of the count line, with counted bars marked.

Each video frame contributes one row: the pixels along the count line. Stacked
over time, every bar that crosses the line becomes one blob. The analyzer's
counts are drawn as red ticks on the right, so each blob should have exactly
one tick.

    python3 tools/slitscan.py VIDEO --config configs/x.json --events out/VIDEO/events.csv \
        --start 0 --seconds 60 --out slit.jpg
"""
import argparse
import csv
import json

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--config", required=True)
    ap.add_argument("--events")
    ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--rows-per-second", type=float, default=10, help="vertical squash")
    ap.add_argument("--panels", type=int, default=3, help="split the time axis into side-by-side panels")
    ap.add_argument("--out", default="slitscan.jpg")
    a = ap.parse_args()

    cfg = json.load(open(a.config))
    (x1, y1), (x2, y2) = cfg["count_line"]
    n = int(np.hypot(x2 - x1, y2 - y1))
    xs = np.linspace(x1, x2, n).astype(np.float32)
    ys = np.linspace(y1, y2, n).astype(np.float32)

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.set(cv2.CAP_PROP_POS_MSEC, a.start * 1000)
    rows, times = [], []
    while True:
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        ok, fr = cap.read()
        if not ok or t > a.start + a.seconds:
            break
        line = cv2.remap(fr, xs.reshape(1, -1), ys.reshape(1, -1), cv2.INTER_LINEAR)
        rows.append(line[0])
        times.append(t)
    img = np.array(rows)
    width = 300
    img = cv2.resize(img, (width, int(a.seconds * a.rows_per_second)), interpolation=cv2.INTER_AREA)
    h = img.shape[0]
    canvas = np.full((h, width + 40, 3), 255, np.uint8)
    canvas[:, :width] = img
    n_ev = 0
    if a.events:
        for r in csv.DictReader(open(a.events)):
            s = float(r["video_s"])
            if a.start <= s <= a.start + a.seconds:
                y = int((s - a.start) * a.rows_per_second)
                col = (0, 0, 255) if r["flags"] in ("ok", "learning") else (255, 0, 255)
                cv2.line(canvas, (width + 4, y), (width + 30, y), col, 2)
                n_ev += 1
    for s in range(0, int(a.seconds) + 1, 5):
        y = int(s * a.rows_per_second)
        cv2.putText(canvas, f"{a.start + s:.0f}", (width + 2, min(h - 2, y + 4)), 0, 0.3, (0, 0, 0), 1)
    # side-by-side panels
    ph = int(np.ceil(h / a.panels))
    panels = []
    for i in range(a.panels):
        p = canvas[i * ph:(i + 1) * ph]
        if p.shape[0] < ph:
            p = np.vstack([p, np.full((ph - p.shape[0], p.shape[1], 3), 255, np.uint8)])
        panels.append(p)
        panels.append(np.full((ph, 12, 3), 255, np.uint8))
    out = np.hstack(panels[:-1])
    cv2.imwrite(a.out, out)
    print(f"{a.out}: {len(rows)} frames, {n_ev} counted bars marked")


if __name__ == "__main__":
    main()
