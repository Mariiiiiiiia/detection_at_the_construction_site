"""Weak per-person item states from SH17-style ground-truth boxes.

SH17 has no "no helmet / no gloves / no vest" classes, so a state is derived
from which boxes lie inside a person box:

  helmet: a `helmet` box and no uncovered `head` box -> WORN; an uncovered head -> NOT_WORN
  gloves: same with `gloves` / `hand` boxes (any bare hand -> NOT_WORN)
  vest:   a `vest` box inside the person -> WORN, none -> NOT_WORN (UNSEEN if the person
          is tiny or touches the image border at the torso level)

These labels are noisy by construction; they serve (a) calibration data for
single frames and (b) a *prior* for the cross-item coupling when no annotated
video is available. State this limitation wherever the numbers are reported.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import geometry as G
from .schema import NOT_WORN, UNSEEN, WORN

MIN_PERSON_H = 80


SH17_NAMES = ["person", "ear", "ear-mufs", "face", "face-guard", "face-mask-medical", "foot",
              "tools", "glasses", "gloves", "helmet", "hands", "head", "medical-suit", "shoes",
              "safety-suit", "safety-vest"]
CANON = {"person": "person", "head": "head", "hands": "hand", "hand": "hand", "gloves": "gloves",
         "helmet": "helmet", "safety-vest": "vest", "vest": "vest"}


# Two class orders circulate for SH17: the repository's sh17.yaml and the numbering in the README. The Kaggle
# copy ships no yaml, so the order is *detected from the labels* instead of trusted (see detect_class_order).
README_NAMES = ["person", "head", "face", "glasses", "face-mask-medical", "face-guard", "ear", "ear-mufs", "hands",
                "gloves", "foot", "shoes", "safety-vest", "tools", "helmet", "medical-suit", "safety-suit"]
CANDIDATE_ORDERS = {"yaml": SH17_NAMES, "readme": README_NAMES}
# expected (min, max) of the median vertical position of the box centre inside the person box (0 top, 1 bottom)
EXPECT_REL_Y = {"head": (0.0, 0.2), "helmet": (0.0, 0.2), "face": (0.0, 0.22), "glasses": (0.0, 0.22),
                "ear": (0.0, 0.25), "foot": (0.8, 1.05), "shoes": (0.8, 1.05), "hands": (0.3, 0.85),
                "gloves": (0.3, 0.85), "safety-vest": (0.2, 0.6)}


def class_stats(label_files, person_idx=0, n_classes=17):
    """Per class index: count and median relative vertical position inside the smallest person box
    that contains the box centre. Only label files are read (cheap)."""
    ys = {c: [] for c in range(n_classes)}
    counts = {c: 0 for c in range(n_classes)}
    for f in label_files:
        rows = []
        for line in Path(f).read_text().splitlines():
            q = line.split()
            if len(q) >= 5:
                rows.append((int(q[0]), *map(float, q[1:5])))
        persons = [(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2) for c, cx, cy, w, h in rows if c == person_idx]
        for c, cx, cy, w, h in rows:
            if c == person_idx or c >= n_classes:
                continue
            counts[c] += 1
            inside = [b for b in persons if b[0] <= cx <= b[2] and b[1] <= cy <= b[3]]
            if inside:
                b = min(inside, key=lambda t: (t[2] - t[0]) * (t[3] - t[1]))
                ys[c].append((cy - b[1]) / max(b[3] - b[1], 1e-9))
    return {c: {"n": counts[c], "rel_y": float(np.median(ys[c])) if len(ys[c]) >= 10 else None} for c in ys}


def score_order(stats, names):
    """(number of satisfied expectations, list of violations) for one candidate class order."""
    ok, bad = 0, []
    for c, nm in enumerate(names):
        if nm not in EXPECT_REL_Y:
            continue
        lo, hi = EXPECT_REL_Y[nm]
        v = stats[c]["rel_y"]
        if v is not None and lo <= v <= hi:
            ok += 1
        else:
            bad.append(f"{nm}(idx {c}): median rel_y={v if v is None else round(v, 2)} not in [{lo}, {hi}]")
    return ok, bad


def detect_class_order(label_files, candidates=None):
    """Pick the candidate class order that agrees with the label geometry. Returns (name, names, report)."""
    candidates = candidates or CANDIDATE_ORDERS
    stats = class_stats(label_files)
    scored = {k: score_order(stats, v) for k, v in candidates.items()}
    best = max(scored, key=lambda k: scored[k][0])
    return best, [s.lower() for s in candidates[best]], {"stats": stats, "scores": scored}


def discover(input_dir="/kaggle/input"):
    """Find an SH17-style dataset (images/ + labels/). Returns (root, class names, splits)
    where splits maps 'train' / 'val' to lists of image paths."""
    import random

    import yaml

    root = next((p.parent for p in Path(input_dir).rglob("labels")
                 if p.is_dir() and (p.parent / "images").is_dir()), None)
    if root is None:
        raise FileNotFoundError(f"no images/ + labels/ dataset under {input_dir}")
    names = None
    for y in root.rglob("*.y*ml"):
        try:
            d = yaml.safe_load(y.read_text())
        except Exception:
            continue
        if isinstance(d, dict) and "names" in d:
            n = d["names"]
            names = [n[k] for k in sorted(n)] if isinstance(n, dict) else list(n)
            break
    imgs = sorted(p for p in (root / "images").rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))

    def lst(name):
        f = next(iter(root.rglob(name)), None)
        return None if f is None else {Path(x.strip()).stem for x in f.read_text().splitlines() if x.strip()}

    if names is None:  # no yaml shipped: detect the order from label geometry
        sample = [label_path(p) for p in imgs[:: max(1, len(imgs) // 600)]]
        _, names, _ = detect_class_order([f for f in sample if f.exists()])
    names = [s.lower() for s in names]
    tr, va = lst("train_files.txt"), lst("val_files.txt")
    rng = random.Random(0)
    if tr and va:
        splits = {"train": [p for p in imgs if p.stem in tr], "val": [p for p in imgs if p.stem in va]}
    else:
        flag = {p: rng.random() < 0.8 for p in imgs}
        splits = {"train": [p for p in imgs if flag[p]], "val": [p for p in imgs if not flag[p]]}
    return root, names, splits


def label_path(img):
    return Path(str(img).replace("/images/", "/labels/").replace("\\images\\", "\\labels\\")).with_suffix(".txt")


def gt_boxes(img, names, img_w, img_h):
    """Ground-truth boxes of one image grouped by canonical class name."""
    out = {}
    for c, b in read_yolo_labels(label_path(img), img_w, img_h):
        k = CANON.get(names[c])
        if k:
            out.setdefault(k, []).append(b)
    return out


def read_yolo_labels(path, img_w, img_h):
    """Returns list of (class_index, xyxy)."""
    out = []
    p = Path(path)
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        c, cx, cy, w, h = int(parts[0]), *map(float, parts[1:5])
        out.append((c, np.array([(cx - w / 2) * img_w, (cy - h / 2) * img_h,
                                 (cx + w / 2) * img_w, (cy + h / 2) * img_h])))
    return out


def _inside(box, person, thr=0.6):
    return G.containment(box, person) >= thr


def _covered(bare, covers, thr=0.3):
    return any(G.containment(bare, c) >= thr or G.containment(c, bare) >= thr for c in covers)


def _two_state(person, worn_boxes, bare_boxes):
    worn = [b for b in worn_boxes if _inside(b, person)]
    bare = [b for b in bare_boxes if _inside(b, person) and not _covered(b, worn)]
    if bare:
        return NOT_WORN
    if worn:
        return WORN
    return UNSEEN


def image_states(boxes: dict, img_h: int):
    """boxes: {'person': [...], 'helmet': [...], 'head': [...], 'vest': [...],
    'gloves': [...], 'hand': [...]} of xyxy arrays -> (P, 3) codes."""
    get = lambda k: boxes.get(k, [])  # noqa: E731
    out = []
    for person in get("person"):
        h = person[3] - person[1]
        helmet = _two_state(person, get("helmet"), get("head"))
        gloves = _two_state(person, get("gloves"), get("hand"))
        if h < MIN_PERSON_H:
            vest = UNSEEN
        else:
            vest = WORN if any(_inside(b, person) for b in get("vest")) else NOT_WORN
        out.append([helmet, vest, gloves])
    return np.asarray(out, int).reshape(-1, 3)
