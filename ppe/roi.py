"""Pose-guided region crops (head / torso / wrists) and person-level evaluation of crop classifiers.

Idea (Mask R-CNN-style "second stage on a region of interest", but the region comes from the pose model, not from a proposal
network): instead of asking the detector to localise a bare head / bare hand / bare torso with a tight box, cut the region
that the keypoints define and classify it with a small separate network ("worn" / "not_worn"). No tight localisation is
needed, and the crop classifier can be fused with the detector evidence at person level.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from . import geometry as G
from .calibration import ece
from .cppe_tools import auc, bootstrap_delta_logloss, logloss


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def center_in(box, region) -> bool:
    cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
    return region[0] <= cx <= region[2] and region[1] <= cy <= region[3]


def expand_box(box, margin, w, h, min_side=12):
    """Grow a box by `margin` (fraction of its size) on every side, clamp to the image, return ints or None if too small."""
    bw, bh = box[2] - box[0], box[3] - box[1]
    x1, y1 = max(0, int(round(box[0] - margin * bw))), max(0, int(round(box[1] - margin * bh)))
    x2, y2 = min(w, int(round(box[2] + margin * bw))), min(h, int(round(box[3] + margin * bh)))
    if x2 - x1 < min_side or y2 - y1 < min_side:
        return None
    return x1, y1, x2, y2


def region_label(region, pos_boxes, neg_boxes):
    """'worn' / 'not_worn' from ground-truth boxes whose centre lies in the region; None if absent or contradictory."""
    pos = any(center_in(b, region) for b in pos_boxes)
    neg = any(center_in(b, region) for b in neg_boxes)
    if pos and not neg:
        return "worn"
    if neg and not pos:
        return "not_worn"
    return None


def person_regions(kpts, bbox, w, h):
    """{'head': (box, vis), 'torso': (box, vis), 'wrist0': (box, vis), 'wrist1': (box, vis)} from COCO keypoints."""
    hb, hv, _, _ = G.head_region(kpts, bbox, w, h)
    tb, tv = G.torso_region(kpts, bbox, w, h)
    out = {"head": (hb, hv), "torso": (tb, tv)}
    for k, (wb, wv) in enumerate(G.wrist_regions(kpts, bbox, w, h)):
        out[f"wrist{k}"] = (wb, wv)
    return out


# ------------------------------------------------------------------ small logistic regression (no sklearn needed)
def det_features(conf, neg):
    """[logit(conf) if detected, detected, logit(neg) if detected, detected] for item box and bare-part box."""
    conf, neg = np.asarray(conf, float), np.asarray(neg, float)
    f1 = np.where(conf > 0, logit(np.where(conf > 0, conf, 0.5)), 0.0)
    f2 = np.where(neg > 0, logit(np.where(neg > 0, neg, 0.5)), 0.0)
    return np.stack([f1, (conf > 0).astype(float), f2, (neg > 0).astype(float)], axis=1)


def fit_logreg(X, y, l2=1e-2, bounds=None):
    """bounds: optional list of (lo, hi) for [intercept, *coefficients] (None = free), e.g. to force the sign of an evidence term."""
    X1 = np.hstack([np.ones((len(X), 1)), np.asarray(X, float)])
    y = np.asarray(y, float)

    def nll(w):
        z = X1 @ w
        return (np.logaddexp(0, z) - y * z).mean() + l2 * np.sum(w[1:] ** 2)

    return minimize(nll, np.zeros(X1.shape[1]), method="L-BFGS-B", bounds=bounds).x


def predict_logreg(w, X):
    z = np.hstack([np.ones((len(X), 1)), np.asarray(X, float)]) @ w
    return 1.0 / (1.0 + np.exp(-z))


def grouped_folds(groups, k=5, seed=0):
    """Fold index per row such that all rows of a group (an image) share a fold."""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(uniq, rng.permutation(len(uniq)) % k))
    return np.array([fold_of[g] for g in groups])


METHODS = {  # name -> columns of the design matrix
    "D1_detector_item": lambda det, c: det[:, :2],
    "D2_detector_item+bare": lambda det, c: det,
    "C_crop": lambda det, c: c[:, None],
    "F_fusion": lambda det, c: np.hstack([det, c[:, None]]),
}


def evaluate_item(conf, neg, p_cls, worn, groups, k=5, seed=0, boot=500):
    """Out-of-fold (grouped by image) evaluation of D1 / D2 / C / F for one item.

    worn: 1 if the item is worn; p_cls: crop classifier P(worn) (NaN rows are dropped). Returns dict method -> metrics and
    bootstrap deltas of the log-loss against D2 (negative = better than the detector with bare-part evidence)."""
    conf, neg, p_cls, worn, groups = (np.asarray(v) for v in (conf, neg, p_cls, worn, groups))
    keep = ~np.isnan(p_cls)
    conf, neg, p_cls, worn, groups = conf[keep], neg[keep], p_cls[keep], worn[keep].astype(float), groups[keep]
    det, c = det_features(conf, neg), logit(p_cls)
    folds = grouped_folds(groups, k, seed)
    oof = {m: np.zeros(len(worn)) for m in METHODS}
    for f in range(k):
        tr, te = folds != f, folds == f
        if te.sum() == 0 or len(np.unique(worn[tr])) < 2:
            continue
        for m, make in METHODS.items():
            X = make(det, c)
            oof[m][te] = predict_logreg(fit_logreg(X[tr], worn[tr]), X[te])
    out = {"n": int(len(worn)), "pos": int(worn.sum())}
    for m, p in oof.items():
        out[m] = dict(logloss=logloss(worn, p), auc_notworn=auc(1 - worn, 1 - p), ece=ece(p, worn, bins=5))
    for m in ("D1_detector_item", "C_crop", "F_fusion"):
        d, lo, hi = bootstrap_delta_logloss(worn, oof["D2_detector_item+bare"], oof[m], n=boot, seed=seed)
        out[m].update(delta_vs_D2=d, delta_lo=lo, delta_hi=hi)
    return out
