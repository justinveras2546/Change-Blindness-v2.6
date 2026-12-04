# Copyright (2026) Christophe Pallier <christophe@pallier.org>
# Licensed under the Apache License, Version 2.0 (see LICENSE.txt).

"""COCO-FreeView fixations on our photographs, for analyse.ipynb.

COCO-FreeView (Chen et al., 2022): 10 observers freely view each photograph
for 5 s. The photographs were shown on a 1680x1050 screen, scaled with their
aspect ratio kept and centred. Each fixation is mapped back to the original
COCO photograph, then into our 4:3 crop at 1024x768 (same mapping as
compare_eyetracking.py). The first fixation of each scanpath (on the central
fixation point) is dropped, and fixations outside the crop are discarded.

Writes:
  saliency/freeview_fixations.csv  one row per fixation:
                                   scene, observer, index (2 = first kept), x, y, duration_ms
  saliency/fixation_share.csv      one row per changeable object (stimuli/manifest.csv):
                                   share of the photograph's fixations (all observers
                                   pooled) that land on the object's mask dilated by
                                   15 px, and the number of observers

Needs, in the build folder (default build/, see --build):
  eyetracking/COCOFreeView_fixations_trainval.json  (about 50 MB)
      http://vision.cs.stonybrook.edu/~cvlab_download/COCOFreeView_fixations_trainval.json
  scenes.json                                       (written by select_scenes.py: crop of each photograph)
  coco/annotations/instances_{train,val}2017.json   (from COCO annotations_trainval2017.zip: image sizes)

Usage (from the repository root):
  build/venv/Scripts/python tools/freeview_fixations.py [--build DIR]
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent.parent
W, H = 1024, 768
SCREEN_W, SCREEN_H = 1680, 1050
DILATE = 15


def image_sizes(build, splits):
    """(width, height) of every COCO image of the given splits, from the annotation files."""
    sizes = {}
    for split in splits:
        ann = json.load(open(build / f"coco/annotations/instances_{split}.json"))
        sizes.update({im["id"]: (im["width"], im["height"]) for im in ann["images"]})
    return sizes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", type=Path, default=HERE / "build",
                    help="folder holding eyetracking/, scenes.json and coco/annotations/")
    args = ap.parse_args()
    fix_file = args.build / "eyetracking/COCOFreeView_fixations_trainval.json"
    if not fix_file.exists():
        raise SystemExit(f"missing {fix_file}: download it first (see the docstring)")

    manifest = list(csv.DictReader(open(HERE / "stimuli/manifest.csv")))
    ours = sorted({r["scene"] for r in manifest})
    scenes = {f"s{s['coco_id']}": s for s in json.load(open(args.build / "scenes.json"))}
    sizes = image_sizes(args.build, {scenes[s]["split"] for s in ours})
    by_image = defaultdict(list)
    for rec in json.load(open(fix_file)):
        by_image[int(rec["name"].split(".")[0])].append(rec)

    rows, pts, observers = [], defaultdict(list), {}
    for sid in ours:
        sc = scenes[sid]
        w, h = sizes[sc["coco_id"]]
        s = min(SCREEN_W / w, SCREEN_H / h)
        ox, oy = (SCREEN_W - w * s) / 2, (SCREEN_H - h * s) / 2
        x0, y0, cw, ch = sc["crop"]
        recs = by_image[sc["coco_id"]]
        observers[sid] = len({r["subject"] for r in recs})
        for rec in recs:
            for k, (x, y, t) in enumerate(list(zip(rec["X"], rec["Y"], rec["T"]))[1:], start=2):
                px, py = ((x - ox) / s - x0) * W / cw, ((y - oy) / s - y0) * H / ch
                if 0 <= px < W and 0 <= py < H:
                    pts[sid].append((px, py))
                    rows.append({"scene": sid, "observer": rec["subject"], "index": k,
                                 "x": round(px, 1), "y": round(py, 1), "duration_ms": t})

    with open(HERE / "saliency/freeview_fixations.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    kernel = np.ones((2 * DILATE + 1,) * 2, np.uint8)
    with open(HERE / "saliency/fixation_share.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["scene", "variant", "fixation_share", "n_observers"])
        for v in manifest:
            sid = v["scene"]
            mask = cv2.imread(str(HERE / "stimuli" / sid / f"{v['variant']}_mask.png"), 0) < 128
            mask = cv2.dilate(mask.astype(np.uint8), kernel) > 0
            share = np.mean([mask[int(y), int(x)] for x, y in pts[sid]]) if pts[sid] else float("nan")
            wr.writerow([sid, v["variant"], round(float(share), 5), observers[sid]])
    print(f"{len(rows)} fixations on {len(ours)} photographs; {len(manifest)} objects")


if __name__ == "__main__":
    main()
