"""CVAT (video 1.1 XML) per-track attributes -> frame labels on our tracker's sequences.

Annotation protocol (docs/annotation_guide.md): in CVAT draw one box per person,
make it a track, and give it three mutable attributes `helmet`, `vest`, `gloves`
with values worn / not_worn / unseen. Boxes need not be tight; they are only used
to match the annotated person to our tracker's track.

Usage:
  python scripts/annotate_export.py --xml clip1.xml --seq clip1_seq.npz --out clip1_labeled.npz --stride 1
"""
import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ppe.io import load_sequences, save_sequences  # noqa: E402
from ppe.schema import ITEMS, NOT_WORN, UNSEEN, WORN  # noqa: E402
from ppe.track import iou_matrix  # noqa: E402

CODE = {"worn": WORN, "not_worn": NOT_WORN, "unseen": UNSEEN}
IGNORE = -1  # frame not annotated for this person


def parse_cvat_video(xml_path):
    """Returns a list of {'id', 'frames': {frame: (box, {item: code})}}."""
    root = ET.parse(xml_path).getroot()
    tracks = []
    for tr in root.iter("track"):
        cur = {it: UNSEEN for it in ITEMS}
        frames = {}
        for b in tr.iter("box"):
            f = int(b.get("frame"))
            for a in b.iter("attribute"):
                if a.get("name") in cur and (a.text or "").strip() in CODE:
                    cur[a.get("name")] = CODE[a.text.strip()]
            if b.get("outside") == "1":
                continue
            box = np.array([float(b.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")])
            frames[f] = (box, dict(cur))  # attributes carry forward until changed
        tracks.append({"id": int(tr.get("id")), "frames": frames})
    return tracks


def match(seqs, gt_tracks, stride=1, min_iou=0.3):
    """Hungarian matching of predicted tracks to annotated ones by overlapping frames."""
    score = np.zeros((len(seqs), len(gt_tracks)))
    for i, s in enumerate(seqs):
        for j, g in enumerate(gt_tracks):
            tot = 0.0
            for t, f in enumerate(s.frames):
                gf = g["frames"].get(int(f) * stride)
                b = s.meta["boxes"][t]
                if gf is not None and not np.isnan(b).any():
                    v = iou_matrix(b[None], gf[0][None])[0, 0]
                    tot += v if v >= min_iou else 0.0
            score[i, j] = tot
    rows, cols = linear_sum_assignment(-score)
    return {int(r): int(c) for r, c in zip(rows, cols) if score[r, c] > 0}


def label_sequences(seqs, gt_tracks, stride=1):
    pairs = match(seqs, gt_tracks, stride)
    out = []
    for i, s in enumerate(seqs):
        if i not in pairs:
            continue
        g = gt_tracks[pairs[i]]
        lab = np.full((len(s), len(ITEMS)), IGNORE, int)
        for t, f in enumerate(s.frames):
            gf = g["frames"].get(int(f) * stride)
            if gf is not None:
                lab[t] = [gf[1][it] for it in ITEMS]
        s.label = lab
        s.meta["gt_track"] = g["id"]
        out.append(s)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", required=True)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=1)
    a = ap.parse_args()
    seqs = load_sequences(a.seq)
    labeled = label_sequences(seqs, parse_cvat_video(a.xml), a.stride)
    save_sequences(labeled, a.out, video=seqs[0].meta.get("video", "") if seqs else "")
    print(f"{len(labeled)}/{len(seqs)} tracks matched to annotation -> {a.out}")


if __name__ == "__main__":
    main()
