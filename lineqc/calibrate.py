#!/usr/bin/env python3
"""Mark the belt area and count line for a camera, once.

    python3 calibrate.py VIDEO --template configs/wrapper_exit.json --out configs/my_camera.json

1. Click around the belt area (4-6 points), press Enter.
2. Click the two ends of the count line across the belt, press Enter.
3. Press s to save. The colour settings are copied from --template.

Other keys: r start over, q quit without saving.
Right-click anywhere to print that spot's colour (HSV) in the terminal,
handy for tuning the colour ranges.
"""
import argparse
import json
import sys

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--template", required=True, help="config to copy colour and flag settings from")
    ap.add_argument("--out", required=True)
    ap.add_argument("--at", type=float, default=5.0, help="seconds into the video to grab the frame")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    cap.set(cv2.CAP_PROP_POS_MSEC, a.at * 1000)
    ok, frame = cap.read()
    if not ok:
        sys.exit("Couldn't read a frame from the video")
    H, W = frame.shape[:2]
    shown_w = 1440
    s = shown_w / W
    base = cv2.resize(frame, None, fx=s, fy=s)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    state = {"stage": "roi", "roi": [], "line": []}

    def on_mouse(ev, x, y, flags, param):
        fx, fy = int(x / s), int(y / s)
        if ev == cv2.EVENT_LBUTTONDOWN:
            if state["stage"] == "roi":
                state["roi"].append([fx, fy])
            elif state["stage"] == "line" and len(state["line"]) < 2:
                state["line"].append([fx, fy])
        elif ev == cv2.EVENT_RBUTTONDOWN:
            patch = hsv[max(0, fy - 5):fy + 6, max(0, fx - 5):fx + 6].reshape(-1, 3)
            print(f"HSV at ({fx},{fy}): median {np.median(patch, 0).astype(int).tolist()} "
                  f"range {patch.min(0).tolist()}..{patch.max(0).tolist()}")

    win = "calibrate"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        img = base.copy()
        pts = (np.array(state["roi"]) * s).astype(int)
        if len(pts):
            cv2.polylines(img, [pts], state["stage"] != "roi", (255, 255, 0), 2)
            for p in pts:
                cv2.circle(img, tuple(p), 5, (255, 255, 0), -1)
        lp = (np.array(state["line"]) * s).astype(int)
        for p in lp:
            cv2.circle(img, tuple(p), 6, (0, 0, 255), -1)
        if len(lp) == 2:
            cv2.line(img, tuple(lp[0]), tuple(lp[1]), (0, 0, 255), 3)
        msg = {"roi": "Click around the belt area, then Enter",
               "line": "Click both ends of the count line, then Enter",
               "done": "Press s to save, r to start over"}[state["stage"]]
        cv2.rectangle(img, (0, 0), (img.shape[1], 36), (255, 255, 255), -1)
        cv2.putText(img, msg + "   (right-click: show colour)", (10, 25), 0, 0.7, (0, 0, 0), 2)
        cv2.imshow(win, img)
        k = cv2.waitKey(30) & 0xFF
        if k in (13, 10):
            if state["stage"] == "roi" and len(state["roi"]) >= 3:
                state["stage"] = "line"
            elif state["stage"] == "line" and len(state["line"]) == 2:
                state["stage"] = "done"
        elif k == ord("r"):
            state.update(stage="roi", roi=[], line=[])
        elif k == ord("q"):
            sys.exit("Not saved")
        elif k == ord("s") and state["stage"] == "done":
            break
    cv2.destroyAllWindows()

    cfg = json.load(open(a.template))
    scale_note = f"Marked on {a.video} at {a.at}s ({W}x{H})."
    cfg.update(roi=state["roi"], count_line=state["line"])
    cfg["note"] = (cfg.get("note", "") + " " + scale_note).strip()
    if W != 1920:
        print(f"Note: this video is {W}x{H}; min_area_px in the template assumes 1920x1080, adjust if needed.")
    with open(a.out, "w") as f:
        json.dump(cfg, f, indent=1)
    print(f"Saved {a.out}")


if __name__ == "__main__":
    main()
