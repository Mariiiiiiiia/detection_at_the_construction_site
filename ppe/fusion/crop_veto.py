"""Video-domain logit-space Platt recalibration and hysteretic crop veto.

DINOv2 pose-crop classifiers trained on Construction-PPE photos retain high
discriminative ranking power on construction videos (ROC-AUC 0.88-0.94 for
helmet and vest), but suffer from severe domain-shift prior compression toward
p -> 1.0. Recalibrating crop probabilities in log-odds space on DEV video
tracks, smoothing causally along each track, and applying a hysteretic
bare-part-guarded veto removes detector-miss false alarms without fragmenting
active alerts or sacrificing event recall.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil

import numpy as np
from scipy.optimize import minimize

from ..schema import N_ITEMS, NOT_WORN, WORN
from .ensemble import track_ensemble
from .smoothing import _chunks

# Balanced Platt parameters (a, b, mu, sd) fitted strictly on the six DEV clips
# of 05_видео_и_разметка.zip (l2=10.0) for (helmet, vest, gloves).
DEFAULT_DEV_PLATT = (
    (2.158, 0.451, 6.573, 3.416),
    (3.270, 0.106, 4.471, 4.653),
    (1.013, -0.316, 2.785, 2.882),
)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _safe_logit(p, eps=1e-5):
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def _fit_platt_1d(x, y, l2=10.0):
    mu = float(np.mean(x))
    sd = float(np.std(x)) if np.std(x) > 1e-6 else 1.0
    xs = (x - mu) / sd
    n_pos = max(int((y == 1).sum()), 1)
    n_neg = max(int((y == 0).sum()), 1)
    ws = np.where(y == 1, 0.5 / n_pos, 0.5 / n_neg) * len(y)

    def objective(theta):
        a, b = theta
        p = _sigmoid(a * xs + b)
        eps = 1e-12
        ll = -np.sum(ws * (y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps))) / len(y)
        reg = 0.5 * l2 * (a * a) / len(y)
        diff = ws * (p - y) / len(y)
        grad = np.array([np.sum(diff * xs) + (l2 / len(y)) * a, np.sum(diff)])
        return ll + reg, grad

    res = minimize(objective, np.array([1.0, 0.0]), jac=True, method="L-BFGS-B",
                   bounds=[(0.0, None), (None, None)])
    return float(res.x[0]), float(res.x[1]), mu, sd


@dataclass(frozen=True)
class CropLogitCalibrator:
    """Per-item 1D Platt recalibrator operating on logit(crop_p)."""

    params: tuple[tuple[float, float, float, float], ...] = DEFAULT_DEV_PLATT

    @classmethod
    def fit(cls, seqs, l2: float = 10.0) -> "CropLogitCalibrator":
        fitted = []
        for item in range(N_ITEMS):
            xs, ys = [], []
            for s in seqs:
                if s.crop_p is None or s.label is None:
                    continue
                mask = np.isin(s.label[:, item], (WORN, NOT_WORN)) & np.isfinite(s.crop_p[:, item])
                if mask.any():
                    xs.append(_safe_logit(s.crop_p[mask, item]))
                    ys.append((s.label[mask, item] == WORN).astype(float))
            if xs:
                fitted.append(_fit_platt_1d(np.concatenate(xs), np.concatenate(ys), l2=l2))
            else:
                fitted.append(DEFAULT_DEV_PLATT[item])
        return cls(tuple(fitted))

    def logit_score(self, raw_p: float, item: int) -> float:
        a, b, mu, sd = self.params[item]
        return a * ((float(_safe_logit(raw_p)) - mu) / sd) + b

    def to_dict(self) -> dict:
        return {"params": [list(p) for p in self.params]}

    @classmethod
    def from_dict(cls, data: dict) -> "CropLogitCalibrator":
        return cls(tuple(tuple(float(v) for v in row) for row in data["params"]))


def causal_crop_prob_ema(seq, calibrator: CropLogitCalibrator | None = None,
                         alpha: float = 0.05, min_obs: int = 5, hold_frames: int = 25) -> np.ndarray:
    """Causal EMA of Platt-recalibrated crop log-odds along each track chunk.

    Freezes belief across brief missing-crop gaps and resets after `hold_frames`.
    Returns calibrated P(worn) in [0, 1] or NaN where fewer than `min_obs` crops
    have been observed in the active window.
    """
    cal = calibrator or CropLogitCalibrator()
    out = np.full((len(seq), N_ITEMS), np.nan, dtype=float)
    if seq.crop_p is None:
        return out
    for item in range(N_ITEMS):
        for chunk in _chunks(seq):
            belief = None
            obs_count = 0
            hidden = 0
            for t in range(chunk.start, chunk.stop):
                c = seq.crop_p[t, item]
                if np.isfinite(c):
                    z = cal.logit_score(c, item)
                    belief = z if belief is None else alpha * z + (1.0 - alpha) * belief
                    obs_count += 1
                    hidden = 0
                else:
                    hidden += 1
                    if hidden > hold_frames:
                        belief = None
                        obs_count = 0
                if belief is not None and obs_count >= min_obs:
                    out[t, item] = float(_sigmoid(belief))
    return out


def mask_unseen_prefix(scores: np.ndarray, seq, min_visibility: float = 0.2) -> np.ndarray:
    """Abstain (0.5) before a body part has ever been observable or detected in the track."""
    out = np.asarray(scores, dtype=float).copy()
    for item in range(N_ITEMS):
        seen = (seq.vis[:, item] > min_visibility) | (seq.det_conf[:, item] > 0.5)
        if seen.any():
            first = int(np.argmax(seen))
            out[:first, item] = 0.5
        else:
            out[:, item] = 0.5
    return out


def apply_crop_logit_veto(base_scores: np.ndarray, seq, calibrator: CropLogitCalibrator | None = None,
                          sample_stride: int = 1,
                          veto_hi: tuple[float, float, float] = (0.95, 0.80, 1.1),
                          veto_lo: tuple[float, float, float] = (0.75, 0.60, 1.1),
                          neg_guard: float | None = 0.35,
                          gate_unseen_prefix: bool = True) -> np.ndarray:
    """Suppress detector-miss false alarms using a hysteretic recalibrated crop veto.

    Enters veto state when the smoothed recalibrated crop probability reaches
    `veto_hi[item]` and remains in veto until it drops below `veto_lo[item]`,
    preventing mid-alarm fragmentation. Explicit bare-part detections
    (`neg_conf >= neg_guard`) immediately cancel the veto.
    """
    out = np.asarray(base_scores, dtype=float).copy()
    if gate_unseen_prefix:
        out = mask_unseen_prefix(out, seq)
    if seq.crop_p is None:
        return out
    alpha = 1.0 - 0.95 ** sample_stride
    min_obs = max(1, ceil(5 / sample_stride))
    hold_frames = max(1, ceil(25 / sample_stride))
    crop_prob = causal_crop_prob_ema(seq, calibrator, alpha=alpha, min_obs=min_obs, hold_frames=hold_frames)
    neg = seq.neg_conf if seq.neg_conf is not None else np.zeros_like(seq.det_conf)

    for item in range(N_ITEMS):
        hi, lo = veto_hi[item], veto_lo[item]
        if hi > 1.0:
            continue
        vetoed = False
        for t in range(len(seq)):
            if neg_guard is not None and neg[t, item] >= neg_guard:
                vetoed = False
                continue
            prob = crop_prob[t, item]
            if np.isfinite(prob):
                if vetoed:
                    if prob < lo:
                        vetoed = False
                elif prob >= hi:
                    vetoed = True
                if vetoed and out[t, item] == 0.0:
                    out[t, item] = 1.0
            else:
                vetoed = False
    return out


def track_crop_logit_veto(seq, calibrator: CropLogitCalibrator | None = None,
                          sample_stride: int = 1,
                          veto_hi: tuple[float, float, float] = (0.95, 0.80, 1.1),
                          veto_lo: tuple[float, float, float] = (0.75, 0.60, 1.1),
                          neg_guard: float | None = 0.35) -> np.ndarray:
    """E21: causal track ensemble (E20) + hysteretic logit-recalibrated crop veto."""
    base = track_ensemble(seq, sample_stride=sample_stride)
    return apply_crop_logit_veto(
        base, seq, calibrator=calibrator, sample_stride=sample_stride,
        veto_hi=veto_hi, veto_lo=veto_lo, neg_guard=neg_guard,
    )
