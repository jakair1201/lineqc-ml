#!/usr/bin/env python3
"""Review flagged bars one at a time and label them with a keypress.

    python3 review.py out/IMG_0011_2 --video IMG_0011_2.MOV --random 30

Shows each flagged bar (plus a random sample of bars marked ok, to catch
defects the rules missed) next to the full video frame. Press a key to label
it. Labels are saved to labels.csv in the run folder after every keypress, so
you can stop and pick up later. These labels are the training data for the
ML model.

Keys
  1 ok (false alarm)       2 stuck together / uncut    3 touching, separate bars
  4 broken                 5 flipped / upside down     6 missing top
  7 chomped / crushed      8 other problem             9 not a bar (hand, crumbs...)
  s skip    b back    q quit
"""
import argparse
import csv
import os
import random
import sys
from datetime import datetime

LABELS = {
    "1": "ok", "2": "stuck_together", "3": "touching_separate", "4": "broken",
    "5": "flipped", "6": "missing_top", "7": "chomped_crushed", "8": "other", "9": "not_a_bar",
}
LABEL_FIELDS = ["n", "video_s", "auto_flags", "label", "source", "crop", "labeled_at"]


def load_events(run_dir):
    with open(os.path.join(run_dir, "events.csv")) as f:
        return list(csv.DictReader(f))


def load_labels(run_dir):
    path = os.path.join(run_dir, "labels.csv")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {r["n"]: r for r in csv.DictReader(f)}


def save_labels(run_dir, labels):
    path = os.path.join(run_dir, "labels.csv")
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LABEL_FIELDS)
        w.writeheader()
        for n in sorted(labels, key=lambda k: int(k)):
            w.writerow(labels[n])
    os.replace(tmp, path)


def build_queue(events, labels, n_random, seed=1):
    """Flagged bars first, then a random sample of 'ok' bars, skipping labeled ones."""
    flagged = [e for e in events if e["flags"] not in ("ok", "learning")]
    ok = [e for e in events if e["flags"] in ("ok", "learning")]
    rnd = random.Random(seed)
    sample = rnd.sample(ok, min(n_random, len(ok)))
    for e in sample:
        e["_source"] = "random_ok"
    for e in flagged:
        e["_source"] = "flagged"
    queue = sorted(flagged, key=lambda e: float(e["video_s"])) + sorted(sample, key=lambda e: float(e["video_s"]))
    return [e for e in queue if e["n"] not in labels]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="an analyzer output folder, e.g. out/IMG_0011_2")
    ap.add_argument("--video", help="the original video, to show the full frame and save crops for random samples")
    ap.add_argument("--random", type=int, default=30, help="how many 'ok' bars to spot-check")
    ap.add_argument("--list", action="store_true", help="just print the queue, no window")
    a = ap.parse_args()

    events = load_events(a.run_dir)
    labels = load_labels(a.run_dir)
    queue = build_queue(events, labels, a.random)
    print(f"{len(queue)} to review ({len(labels)} already labeled)")
    if a.list:
        for e in queue:
            print(f"  #{e['n']:>5} {float(e['video_s']):7.1f}s  {e['_source']:9s}  {e['flags']}")
        return

    import cv2
    import numpy as np

    cap = cv2.VideoCapture(a.video) if a.video else None
    history = []
    i = 0
    win = "review: 1 ok 2 stuck 3 touching 4 broken 5 flipped 6 no-top 7 chomped 8 other 9 not-bar  s skip b back q quit"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    print("The review window may open behind Terminal: click the Python icon in the Dock.")
    print("Label with the keys in that window. Quit with q in the window, or Ctrl+C here.")
    first = True
    while 0 <= i < len(queue):
        e = queue[i]
        t = float(e["video_s"])
        bbox = [int(v) for v in e.get("bbox", "").split()] if e.get("bbox") else None
        full = None
        if cap is not None:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, full = cap.read()
            if not ok:
                full = None
        crop = None
        if e.get("crop") and os.path.exists(os.path.join(a.run_dir, e["crop"])):
            crop = cv2.imread(os.path.join(a.run_dir, e["crop"]))
        elif full is not None and bbox:
            x, y, w, h = bbox
            p = int(0.25 * max(w, h))
            crop = full[max(0, y - p):y + h + p, max(0, x - p):x + w + p].copy()
        if crop is None:
            crop = np.full((200, 200, 3), 80, np.uint8)
        s = 420 / max(crop.shape[:2])
        crop_big = cv2.resize(crop, None, fx=s, fy=s)
        left = np.full((540, 440, 3), 30, np.uint8)
        left[:crop_big.shape[0], :crop_big.shape[1]] = crop_big[:540, :440]
        if full is not None:
            if bbox:
                x, y, w, h = bbox
                cv2.rectangle(full, (x, y), (x + w, y + h), (0, 255, 255), 4)
            right = cv2.resize(full, (960, 540))
        else:
            right = np.full((540, 960, 3), 30, np.uint8)
        view = np.hstack([left, right])
        bar = np.full((70, view.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, f"{i + 1}/{len(queue)}   #{e['n']}  {t:.1f}s   auto: {e['flags']}   ({e['_source']})",
                    (10, 25), 0, 0.65, (0, 0, 0), 2)
        cv2.putText(bar, "1 ok  2 stuck  3 touching  4 broken  5 flipped  6 missing top  7 chomped  8 other  "
                    "9 not a bar  |  s skip  b back  q quit", (10, 55), 0, 0.5, (60, 60, 60), 1)
        cv2.imshow(win, np.vstack([bar, view]))
        if first:
            try:
                cv2.setWindowProperty(win, cv2.WND_PROP_TOPMOST, 1)   # bring to front where supported
            except (cv2.error, AttributeError):
                pass
            first = False
        # poll instead of waiting forever, so Ctrl+C in Terminal works
        # (closing the window can't be detected on a Mac, so use q)
        code = -1
        try:
            while code == -1:
                code = cv2.waitKey(100)
        except KeyboardInterrupt:
            code = ord("q")
        key = chr(code & 0xFF).lower()
        if key == "q":
            break
        if key == "b":
            if history:
                i = history.pop()
                labels.pop(queue[i]["n"], None)
                save_labels(a.run_dir, labels)
            continue
        if key == "s":
            history.append(i)
            i += 1
            continue
        if key in LABELS:
            crop_rel = e.get("crop", "")
            if not crop_rel or not os.path.exists(os.path.join(a.run_dir, crop_rel)):
                os.makedirs(os.path.join(a.run_dir, "crops"), exist_ok=True)
                crop_rel = f"crops/{int(e['n']):05d}_{t:07.1f}s_review.jpg"
                cv2.imwrite(os.path.join(a.run_dir, crop_rel), crop)
            labels[e["n"]] = {"n": e["n"], "video_s": e["video_s"], "auto_flags": e["flags"],
                              "label": LABELS[key], "source": e["_source"], "crop": crop_rel,
                              "labeled_at": datetime.now().isoformat(timespec="seconds")}
            save_labels(a.run_dir, labels)
            history.append(i)
            i += 1
    cv2.destroyAllWindows()
    done = load_labels(a.run_dir)
    print(f"Saved {len(done)} labels to {os.path.join(a.run_dir, 'labels.csv')}")
    flagged = [r for r in done.values() if r["source"] == "flagged"]
    sampled = [r for r in done.values() if r["source"] == "random_ok"]
    if flagged:
        real = sum(r["label"] not in ("ok", "touching_separate") for r in flagged)
        print(f"  flags that were real problems: {real}/{len(flagged)}")
    if sampled:
        missed = sum(r["label"] not in ("ok", "touching_separate") for r in sampled)
        print(f"  problems found among 'ok' bars: {missed}/{len(sampled)}")


if __name__ == "__main__":
    sys.exit(main())
