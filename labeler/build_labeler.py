#!/usr/bin/env python3
"""Build a single-file labeling page from an analyzer run.

    python3 labeler/build_labeler.py data/IMG_0011_2 --out labeler/index.html

Open index.html in a browser, press 1-6 per crop, then "Copy labels as CSV" and save
it as data/<run>/labels.csv.
"""
import argparse
import base64
import csv
import json
import os
import random

import cv2

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--out", default="labeler/index.html")
a = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__))
items = []
for r in csv.DictReader(open(os.path.join(a.run, "events.csv"))):
    if not r["crop"]:
        continue
    im = cv2.imread(os.path.join(a.run, r["crop"]))
    h, w = im.shape[:2]
    s = 300 / max(h, w)
    im = cv2.resize(im, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, b = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 72])
    items.append({"n": int(r["n"]), "t": r["video_s"], "img": base64.b64encode(b).decode()})
random.Random(7).shuffle(items)  # shuffled so labels aren't biased by neighbouring bars
with open(a.out, "w") as f:
    f.write(open(os.path.join(here, "head.html")).read())
    f.write("<script>const ITEMS=" + json.dumps(items) + ";</script>\n")
    f.write(open(os.path.join(here, "tail.html")).read())
print(f"{len(items)} crops -> {a.out}")
