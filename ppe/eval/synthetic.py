"""Synthetic worker tracks for unit tests and a sanity-check ablation.

Workers have a latent "compliance culture" z that correlates their items; `corr`
scales that correlation (corr=0 -> items independent, the coupling has nothing
to exploit). Occlusion hides the body part: the detector then sees nothing
useful and the *annotation* says UNSEEN, while the hidden truth stays available
in `seq.truth` so we can measure how well the latent state is recovered.

This is a sanity check of the mechanics, not evidence about real footage: the
outcome depends on the generator's assumptions.
"""
from __future__ import annotations

import numpy as np

from ..schema import N_ITEMS, NOT_WORN, UNSEEN, WORN, TrackSequence

# P(worn) per culture (compliant / mixed / careless) and item (helmet, vest, gloves)
CULTURE_PRIOR = np.array([[0.95, 0.95, 0.90], [0.60, 0.80, 0.50], [0.10, 0.30, 0.10]])
CULTURE_P = np.array([0.5, 0.3, 0.2])


def _segments_mask(rng, T, rate, mean_len):
    m = np.zeros(T, bool)
    t = 0
    while t < T:
        if rng.random() < rate:
            L = int(rng.geometric(1.0 / mean_len))
            m[t: t + L] = True
            t += L
        else:
            t += 1
    return m


def make_sequence(rng, T=300, corr=1.0, occ_rate=(0.012, 0.004, 0.015), occ_len=(35, 30, 25),
                  switch_rate=0.004, carry_prob=0.25, track_id=0, bare_det_prob=0.6, bare_fp_prob=0.04) -> TrackSequence:
    z = rng.choice(3, p=CULTURE_P)
    mean_i = CULTURE_P @ CULTURE_PRIOR
    prior = mean_i + corr * (CULTURE_PRIOR[z] - mean_i)

    truth = np.zeros((T, N_ITEMS), int)
    for i in range(N_ITEMS):
        s = int(rng.random() >= prior[i])  # 0 worn, 1 not worn
        for t in range(T):
            if rng.random() < switch_rate:
                s = int(rng.random() >= prior[i])
            truth[t, i] = s

    det = np.zeros((T, N_ITEMS))
    vis = np.zeros((T, N_ITEMS))
    geom = np.ones((T, N_ITEMS))
    label = truth.copy()
    for i in range(N_ITEMS):
        occ = _segments_mask(rng, T, occ_rate[i], occ_len[i])
        v = np.clip(rng.normal(0.95, 0.05, T), 0.6, 1.0)
        v[occ] = rng.uniform(0.0, 0.2, occ.sum())
        vis[:, i] = v
        carried = np.zeros(T, bool)
        if i == 0:  # helmet in the hand: detected but not on the head
            carried = _segments_mask(rng, T, 0.004, 25) & (truth[:, i] == NOT_WORN)
            carried &= rng.random() < carry_prob
        for t in range(T):
            seen = v[t] > 0.5
            if truth[t, i] == WORN:
                if rng.random() < (0.9 if seen else 0.25):
                    det[t, i] = rng.beta(6, 2) if seen else rng.beta(2, 3)
            else:
                if carried[t]:
                    det[t, i] = rng.beta(6, 2)
                    geom[t, i] = rng.uniform(0.0, 0.25)
                elif rng.random() < (0.07 if seen else 0.04):
                    det[t, i] = rng.beta(2, 4)
        label[v < 0.35, i] = UNSEEN
        label[:, i] = np.where(vis[:, i] < 0.35, UNSEEN, truth[:, i])
    # Bare head / bare hand detections (helmet, gloves only; no class for vests). Drawn from a separate
    # generator seeded by the track so adding this evidence does not change anything drawn above.
    r2 = np.random.default_rng([track_id, T, int(truth.sum()), int(vis.sum() * 10)])
    neg = np.zeros((T, N_ITEMS))
    for i in (0, 2):
        seen = vis[:, i] > 0.5
        bare = truth[:, i] == NOT_WORN
        hit = np.where(bare, r2.random(T) < np.where(seen, bare_det_prob, 0.15),
                       r2.random(T) < np.where(seen, bare_fp_prob, 0.02))
        neg[:, i] = np.where(hit, np.where(bare, r2.beta(5, 2, T), r2.beta(2, 4, T)), 0.0)
    return TrackSequence(track_id, np.arange(T), det, vis, geom, label, truth, {"culture": int(z)}, neg_conf=neg)


def make_dataset(n, seed=0, **kw):
    rng = np.random.default_rng(seed)
    return [make_sequence(rng, track_id=k, **kw) for k in range(n)]
