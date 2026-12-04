"""Calibration of detector confidence into P(worn | body part visible)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class Calibrator:
    """p = sigmoid(a * logit(conf) + b); `p_none` is used when nothing was detected.

    The default (a=1, b=0) is the identity map, i.e. "uncalibrated".
    """

    a: float = 1.0
    b: float = 0.0
    p_none: float = 0.05

    def __call__(self, conf, neg=None):
        """`neg` (bare head / hand evidence) is ignored: this calibrator has one input."""
        conf = np.asarray(conf, dtype=float)
        p = _sigmoid(self.a * _logit(conf) + self.b)
        return np.where(conf <= 0.0, self.p_none, p)

    @classmethod
    def fit(cls, conf, worn, l2: float = 1e-3) -> "Calibrator":
        """conf: raw confidences on visible frames, worn: 0/1 ground truth."""
        conf = np.asarray(conf, dtype=float)
        y = np.asarray(worn, dtype=float)
        det = conf > 0
        p_none = float(np.clip(y[~det].mean(), 0.02, 0.5)) if (~det).sum() >= 5 else 0.05
        if det.sum() < 10:
            return cls(1.0, 0.0, p_none)
        x, t = _logit(conf[det]), y[det]
        degenerate = t.min() == t.max()  # e.g. every detection is a positive: keep b bounded instead of falling back to identity

        def nll(w):
            z = w[0] * x + w[1]
            # stable logistic loss
            loss = np.logaddexp(0, z) - t * z
            return loss.mean() + l2 * (w[0] - 1.0) ** 2 + (1e-2 * w[1] ** 2 if degenerate else 0.0)

        res = minimize(nll, x0=np.array([1.0, 0.0]), method="L-BFGS-B")
        return cls(float(res.x[0]), float(res.x[1]), p_none)

    def to_dict(self) -> dict:
        return {"a": self.a, "b": self.b, "p_none": self.p_none}

    @classmethod
    def from_dict(cls, d: dict) -> "Calibrator":
        return cls(**d)


def _feat(x):
    """(logit, present) with logit = 0 where nothing was detected."""
    x = np.asarray(x, dtype=float)
    present = x > 0
    return np.where(present, _logit(np.where(present, x, 0.5)), 0.0), present.astype(float)


@dataclass
class Calibrator2:
    """P(worn) from two detections of the same region: the item and the *bare* body part.

        z = b0 + a1*logit(conf)*[conf>0] + d1*[conf>0] + a2*logit(neg)*[neg>0] + d2*[neg>0]

    A confident bare head / bare hand is explicit evidence of "not worn" (a2 < 0 once fitted);
    a missing detection is only weak evidence (the intercepts). With neg=None it degrades to the
    one-feature case without the bare-part terms, so keep separate fits for the two settings.
    """

    b0: float = -2.944  # sigmoid = 0.05 when nothing is detected
    a1: float = 1.0
    d1: float = 2.944  # a1=1, b0+d1=0: identity on the item confidence
    a2: float = 0.0
    d2: float = 0.0

    def __call__(self, conf, neg=None):
        f1, i1 = _feat(conf)
        if neg is None:
            f2 = i2 = np.zeros_like(f1)
        else:
            f2, i2 = _feat(neg)
        z = self.b0 + self.a1 * f1 + self.d1 * i1 + self.a2 * f2 + self.d2 * i2
        return _sigmoid(z)

    @classmethod
    def fit(cls, conf, neg, worn, l2: float = 1e-2) -> "Calibrator2":
        conf, neg, y = (np.asarray(v, dtype=float) for v in (conf, neg, worn))
        if len(y) < 30 or y.min() == y.max():
            return cls()
        f1, i1 = _feat(conf)
        f2, i2 = _feat(neg)
        X = np.stack([np.ones_like(f1), f1, i1, f2, i2], axis=1)
        prior = np.array([-2.944, 1.0, 2.944, 0.0, 0.0])

        def nll(w):
            z = X @ w
            return (np.logaddexp(0, z) - y * z).mean() + l2 * np.sum((w - prior)[1:] ** 2)

        res = minimize(nll, x0=prior, method="L-BFGS-B")
        return cls(*[float(v) for v in res.x])

    def to_dict(self) -> dict:
        return {"kind": "two_feature", "b0": self.b0, "a1": self.a1, "d1": self.d1, "a2": self.a2, "d2": self.d2}

    @classmethod
    def from_dict(cls, d: dict) -> "Calibrator2":
        return cls(**{k: v for k, v in d.items() if k != "kind"})


def ece(prob, y, bins: int = 10) -> float:
    """Expected calibration error for a binary probability."""
    prob, y = np.asarray(prob, float), np.asarray(y, float)
    if len(prob) == 0:
        return float("nan")
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(prob, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(prob[m].mean() - y[m].mean())
    return float(total)
