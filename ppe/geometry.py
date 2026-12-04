"""Body-part regions from COCO keypoints, observability and "worn" geometry.

COCO-17 indices: 0 nose, 1/2 eyes, 3/4 ears, 5/6 shoulders, 9/10 wrists, 11/12 hips.
All boxes are xyxy in pixels. Constants are heuristics; they live here so that
they can be tuned (or replaced by head/hand boxes of the detector) in one place.
"""
from __future__ import annotations

import numpy as np

HEAD_IDX = (0, 1, 2, 3, 4)
SHOULDERS = (5, 6)
WRISTS = (9, 10)
HIPS = (11, 12)
KP_THR = 0.3


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inter(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, w) * max(0.0, h)


def containment(det, region):
    """Share of the detection box that lies inside the region."""
    a = area(det)
    return inter(det, region) / a if a > 0 else 0.0


def in_frame_fraction(box, img_w, img_h):
    a = area(box)
    if a <= 0:
        return 0.0
    clipped = [max(0, box[0]), max(0, box[1]), min(img_w, box[2]), min(img_h, box[3])]
    return area(clipped) / a


def _conf(kpts, idx):
    return np.clip(np.asarray([kpts[i, 2] for i in idx], float), 0.0, 1.0)


def shoulder_width(kpts, bbox):
    l, r = kpts[5], kpts[6]
    if l[2] > KP_THR and r[2] > KP_THR:
        return float(np.hypot(l[0] - r[0], l[1] - r[1]))
    return 0.28 * (bbox[3] - bbox[1])  # rough anthropometric fallback


def head_region(kpts, bbox, img_w, img_h):
    """Returns (region box, visibility, centre y of eye line, head width s)."""
    pts = [kpts[i] for i in HEAD_IDX if kpts[i, 2] > KP_THR]
    sw = shoulder_width(kpts, bbox)
    s = max(0.55 * sw, 8.0)
    if pts:
        cx = float(np.mean([p[0] for p in pts]))
        cy = float(np.mean([p[1] for p in pts]))
    else:
        cx = 0.5 * (bbox[0] + bbox[2])
        cy = bbox[1] + 0.08 * (bbox[3] - bbox[1])
    box = np.array([cx - 0.8 * s, cy - 1.3 * s, cx + 0.8 * s, cy + 0.7 * s])
    c = np.sort(_conf(kpts, HEAD_IDX))[::-1]
    vis = float(c[:3].mean()) * in_frame_fraction(box, img_w, img_h) * min(1.0, s / 16.0)
    return box, float(np.clip(vis, 0, 1)), cy, s


def torso_region(kpts, bbox, img_w, img_h):
    sw = shoulder_width(kpts, bbox)
    sh = kpts[list(SHOULDERS)]
    hp = kpts[list(HIPS)]
    ys = sh[:, 1].mean()
    hip_ok = (hp[:, 2] > KP_THR).any()
    ye = hp[hp[:, 2] > KP_THR, 1].mean() if hip_ok else ys + 1.5 * sw
    xs = np.concatenate([sh[:, 0], hp[hp[:, 2] > KP_THR, 0]])
    box = np.array([xs.min() - 0.1 * sw, ys - 0.15 * sw, xs.max() + 0.1 * sw, ye])
    vis = 0.65 * _conf(kpts, SHOULDERS).mean() + 0.35 * _conf(kpts, HIPS).mean()
    vis *= in_frame_fraction(box, img_w, img_h) * min(1.0, sw / 20.0)
    return box, float(np.clip(vis, 0, 1))


def wrist_regions(kpts, bbox, img_w, img_h):
    """List of (box, visibility) for the two wrists."""
    half = max(0.35 * shoulder_width(kpts, bbox), 8.0)
    out = []
    for i in WRISTS:
        x, y, c = kpts[i]
        box = np.array([x - half, y - half, x + half, y + half])
        vis = float(np.clip(c, 0, 1)) * in_frame_fraction(box, img_w, img_h) * min(1.0, half / 8.0)
        out.append((box, vis))
    return out


def helmet_on_head(det_box, eye_y, head_cx, s):
    """1.0 if the helmet box sits on the head, 0.15 if it is e.g. held in the hand."""
    cx = 0.5 * (det_box[0] + det_box[2])
    cy = 0.5 * (det_box[1] + det_box[3])
    ok = abs(cx - head_cx) < 1.0 * s and cy <= eye_y + 0.15 * s
    return 1.0 if ok else 0.15
