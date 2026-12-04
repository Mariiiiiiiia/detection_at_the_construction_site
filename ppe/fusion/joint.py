"""Joint spatio-temporal inference over the items of one track.

Each item has its own HMM along time. Items exchange messages at every frame
(see coupling.py); the messages are built from the neighbours' posteriors, which
already include their temporal smoothing. A few damped sweeps approximate loopy
belief propagation on the (item x time) graph.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np

from ..calibration import Calibrator
from ..schema import N_ITEMS, TrackSequence
from .coupling import PAIRS, default_lift, message
from .evidence import evidence_strength, log_emission
from .temporal import iid_transition, smooth, transition_matrix


@dataclass
class FusionConfig:
    use_vis: bool = True  # observability-aware evidence
    use_neg: bool = False  # bare head / bare hand detections as explicit "not worn" evidence (needs Calibrator2)
    use_crop: bool = False  # crop-classifier evidence fused with the detector (needs a CropModel, see ppe/crop_head.py)
    use_temporal: bool = True  # HMM along the track
    use_coupling: bool = True  # messages between items
    calibrate: bool = True  # use fitted calibrators instead of identity
    p_stay: float = 0.98  # HMM self-transition
    prior_worn: float = 0.5
    lag: int | None = None  # None offline, 0 filtering, L fixed-lag
    gamma: float = 1.0  # evidence temperature
    # coupling strength (0 = off). Messages are re-applied at every frame of the
    # HMM, so evidence accumulates along the track: large values over-count and hurt
    # visible-frame accuracy (see results/synthetic_sweep_lam.csv). Tune on validation.
    lam: float = 0.1
    cap: float = 1.0  # max |log message| in nats
    tau: float = 2.0  # coupling gate scale
    iters: int = 3
    damping: float = 0.5
    tau_decide: float = 0.9  # decision threshold (abstain in between)

    def with_(self, **kw) -> "FusionConfig":
        return replace(self, **kw)

    def to_dict(self) -> dict:
        return asdict(self)


def calibrated_probs(seq: TrackSequence, cfg: FusionConfig, calibrators=None, crop_model=None):
    if cfg.use_crop:  # the CropModel contains its own calibration (logistic fusion of detector and crop evidence)
        if crop_model is None:
            raise ValueError("use_crop=True needs a CropModel (crop_model=...)")
        neg = seq.neg_conf if seq.neg_conf is not None else np.zeros_like(seq.det_conf)
        crop = seq.crop_p if seq.crop_p is not None else np.full_like(seq.det_conf, np.nan)
        p = np.stack([crop_model.fused(i, seq.det_conf[:, i], neg[:, i], crop[:, i]) for i in range(N_ITEMS)], axis=1)
        return p * seq.geom
    cal = calibrators if (calibrators is not None and cfg.calibrate) else [Calibrator()] * N_ITEMS
    neg = seq.neg_conf if (cfg.use_neg and seq.neg_conf is not None) else None
    p = np.stack([cal[i](seq.det_conf[:, i], None if neg is None else neg[:, i]) for i in range(N_ITEMS)], axis=1)
    return p * seq.geom


def infer(seq: TrackSequence, cfg: FusionConfig, calibrators=None, lifts=None, crop_model=None) -> np.ndarray:
    """Returns P(worn) with shape (T, 3)."""
    T = len(seq)
    p = calibrated_probs(seq, cfg, calibrators, crop_model)
    vis = seq.vis if cfg.use_vis else np.ones_like(seq.vis)
    loge = log_emission(p, vis, cfg.gamma)  # (T, 3, 2)

    pi = np.array([cfg.prior_worn, 1 - cfg.prior_worn])
    A = transition_matrix(cfg.p_stay) if cfg.use_temporal else iid_transition(pi)
    lag = cfg.lag if cfg.use_temporal else None

    def run(i, extra=None):
        le = loge[:, i] if extra is None else loge[:, i] + extra
        return smooth(le, A, pi, lag)

    if not cfg.use_coupling or cfg.lam == 0.0:
        return np.stack([run(i)[:, 0] for i in range(N_ITEMS)], axis=1)

    lifts = lifts if lifts is not None else default_lift()
    strength = evidence_strength(loge)  # (T, 3)
    msgs = {pair: np.zeros((T, 2)) for pair in PAIRS}  # msgs[(j, i)]: j -> i

    def incoming(i):
        return sum(msgs[(j, i)] for j in range(N_ITEMS) if j != i)

    beliefs = [run(i) for i in range(N_ITEMS)]
    for _ in range(cfg.iters):
        new = {}
        for (j, i) in PAIRS:
            # leave-one-out: remove what i itself told j
            b = beliefs[j] * np.exp(-msgs[(i, j)])
            b = b / b.sum(axis=1, keepdims=True)
            new[(j, i)] = message(lifts[(i, j)], b, strength[:, i], cfg.lam, cfg.cap, cfg.tau)
        for pair in PAIRS:
            msgs[pair] = (1 - cfg.damping) * msgs[pair] + cfg.damping * new[pair]
        beliefs = [run(i, incoming(i)) for i in range(N_ITEMS)]
    return np.stack([b[:, 0] for b in beliefs], axis=1)
