"""Fit calibrators / couplings on training tracks, run methods on test tracks."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from ..calibration import Calibrator, Calibrator2
from ..fusion.baselines import METHOD_NAMES, run_method, uses_neg
from ..fusion.coupling import fit_lift
from ..schema import N_ITEMS, NOT_WORN, WORN
from .metrics import evaluate


def fit_calibrators(seqs, vis_thr=0.5):
    cals = []
    for i in range(N_ITEMS):
        c, y = [], []
        for s in seqs:
            m = (s.vis[:, i] > vis_thr) & np.isin(s.label[:, i], (WORN, NOT_WORN))
            c.append(s.det_conf[m, i] * 1.0)
            y.append((s.label[m, i] == WORN).astype(float))
        cals.append(Calibrator.fit(np.concatenate(c), np.concatenate(y)))
    return cals


def fit_calibrators_neg(seqs, vis_thr=0.5):
    """Two-feature calibrators (item confidence + bare head / hand confidence)."""
    cals = []
    for i in range(N_ITEMS):
        c, n, y = [], [], []
        for s in seqs:
            m = (s.vis[:, i] > vis_thr) & np.isin(s.label[:, i], (WORN, NOT_WORN))
            c.append(s.det_conf[m, i])
            n.append((s.neg_conf if s.neg_conf is not None else np.zeros_like(s.det_conf))[m, i])
            y.append((s.label[m, i] == WORN).astype(float))
        cals.append(Calibrator2.fit(np.concatenate(c), np.concatenate(n), np.concatenate(y)))
    return cals


def has_neg(seqs):
    return all(s.neg_conf is not None for s in seqs) and any(np.any(s.neg_conf > 0) for s in seqs)


def fit_all(train_seqs, kappa=1.0):
    return fit_calibrators(train_seqs), fit_lift([s.label for s in train_seqs], kappa=kappa)


def fit_all_neg(train_seqs, kappa=1.0):
    """Calibrators for methods that use bare head / hand evidence, plus the (same) couplings."""
    return fit_calibrators_neg(train_seqs), fit_lift([s.label for s in train_seqs], kappa=kappa)


def run_ablation(train_seqs, test_seqs, methods=None, kappa=1.0, tau_decide=0.9, extra=None,
                 causal_alarms=False):
    """Returns a list of dict rows (one per method)."""
    cals, lifts = fit_all(train_seqs, kappa)
    cals_neg = fit_all_neg(train_seqs, kappa)[0] if has_neg(train_seqs) else None
    rows = []
    for name in methods or METHOD_NAMES:
        if uses_neg(name) and cals_neg is None:
            continue  # data without bare head / hand evidence: the method is not applicable
        ps = [run_method(name, s, cals_neg if uses_neg(name) else cals, lifts) for s in test_seqs]
        r = evaluate(ps, [s.label for s in test_seqs], [s.truth for s in test_seqs],
                     tau_decide=tau_decide, causal_alarms=causal_alarms)
        r = {"method": name, **(extra or {}), **r}
        rows.append(r)
    return rows


def clip_of(seq):
    return seq.meta.get("clip") or seq.meta.get("video", "")


def cv_predictions(seqs, method, cfg=None, kappa=1.0, crop_model=None):
    """Leave-one-clip-out: parameters are fitted on the other clips only (the CropModel is fixed, trained on photos).
    Returns (ps, labels, truths) in the order of `seqs`."""
    clips = sorted({clip_of(s) for s in seqs})
    ps = [None] * len(seqs)
    for c in clips:
        train = [s for s in seqs if clip_of(s) != c]
        fit = fit_all_neg if (uses_neg(method) or (cfg is not None and cfg.use_neg)) else fit_all
        cals, lifts = fit(train, kappa) if train else (None, None)
        for k, s in enumerate(seqs):
            if clip_of(s) == c:
                ps[k] = run_method(method, s, cals, lifts, cfg, crop_model)
    return ps, [s.label for s in seqs], [s.truth for s in seqs]


def save_rows(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})


def save_params(cals, lifts, path, cals_neg=None):
    d = {"calibrators": [c.to_dict() for c in cals],
         "lifts": {f"{i}-{j}": m.tolist() for (i, j), m in lifts.items()}}
    if cals_neg is not None:
        d["calibrators_neg"] = [c.to_dict() for c in cals_neg]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(d, indent=2), encoding="utf-8")


def load_params(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    cals = [Calibrator.from_dict(c) for c in d["calibrators"]]
    lifts = {tuple(int(x) for x in k.split("-")): np.array(v) for k, v in d["lifts"].items()}
    return cals, lifts


def load_params_neg(path):
    """Two-feature calibrators or None when the file has none."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Calibrator2.from_dict(c) for c in d["calibrators_neg"]] if "calibrators_neg" in d else None
