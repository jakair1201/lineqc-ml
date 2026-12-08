#!/usr/bin/env python3
"""Grid of crop images for a flag, to eyeball what the analyzer is catching.

    python3 tools/contact_sheet.py out/VIDEO --flag long_or_doubled --out sheet.jpg
"""
import argparse
import glob
import os

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--flag", default="", help="part of the file name to match, e.g. touching")
    ap.add_argument("--max", type=int, default=24)
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--size", type=int, default=160)
    ap.add_argument("--out", default="sheet.jpg")
    a = ap.parse_args()
    files = sorted(f for f in glob.glob(os.path.join(a.run_dir, "crops", "*.jpg")) if a.flag in os.path.basename(f))
    if len(files) > a.max:
        idx = np.linspace(0, len(files) - 1, a.max).astype(int)
        files = [files[i] for i in idx]
    tiles = []
    for f in files:
        im = cv2.imread(f)
        h, w = im.shape[:2]
        s = a.size / max(h, w)
        im = cv2.resize(im, (int(w * s), int(h * s)))
        tile = np.full((a.size + 18, a.size, 3), 255, np.uint8)
        tile[:im.shape[0], :im.shape[1]] = im
        label = os.path.basename(f).split("_")[1]
        cv2.putText(tile, label, (2, a.size + 13), 0, 0.4, (0, 0, 0), 1)
        tiles.append(tile)
    if not tiles:
        print("no crops match")
        return
    while len(tiles) % a.cols:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[i:i + a.cols]) for i in range(0, len(tiles), a.cols)]
    cv2.imwrite(a.out, np.vstack(rows))
    print(f"{a.out}: {len(files)} crops")


if __name__ == "__main__":
    main()
