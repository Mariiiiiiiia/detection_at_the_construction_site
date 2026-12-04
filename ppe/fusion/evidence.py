"""Per-frame evidence of one item: a log-likelihood over (worn, not_worn).

p      calibrated P(worn | body part visible), already multiplied by the geometry
       score (a helmet lying in the hand is not evidence of "worn").
vis    0..1 observability of the body part (from keypoint confidences).

e_worn = vis * p       + (1 - vis) * 0.5
e_not  = vis * (1 - p) + (1 - vis) * 0.5

When vis -> 0 both likelihoods are equal: a missing detection on a hidden head
is *not* evidence of a missing helmet. This is the observability-aware part.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-6


def log_emission(p, vis, gamma: float = 1.0):
    p = np.clip(np.asarray(p, float), 0.0, 1.0)
    v = np.clip(np.asarray(vis, float), 0.0, 1.0)
    e_w = v * p + (1 - v) * 0.5
    e_n = v * (1 - p) + (1 - v) * 0.5
    e = np.stack([e_w, e_n], axis=-1)
    return gamma * np.log(np.clip(e, EPS, None))


def evidence_strength(log_e):
    """|log e_worn - log e_not|, how decisive this frame's own evidence is."""
    return np.abs(log_e[..., 0] - log_e[..., 1])
