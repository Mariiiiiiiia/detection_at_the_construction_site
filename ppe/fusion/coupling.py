"""Cross-item coupling of one worker's items (helmet / vest / gloves).

Message j -> i at time t. With lift_ij[s_i, s_j] = P(s_i, s_j) / (P(s_i) P(s_j)):

    m(s_i) = sum_{s_j} lift_ij[s_i, s_j] * b_j(s_j)

where b_j is the *posterior* of item j (already temporally smoothed and
visibility-aware), not its raw detector output. The message is a tempered
log-likelihood factor:

    log m_tilde = lam * reliability_j(t) * gate_i(t) * center(log m)   clipped to +-cap

reliability_j = |b_j(worn) - b_j(not)|   only a decisive neighbour speaks
gate_i        = 1 / (1 + (s_i / tau)^2)  weakens when item i's own evidence is
                                          already decisive, so the coupling can
                                          shift undecided frames but cannot
                                          override an explicit "no".
"""
from __future__ import annotations

import numpy as np

from ..schema import N_ITEMS, NOT_WORN, WORN

PAIRS = [(i, j) for i in range(N_ITEMS) for j in range(N_ITEMS) if i != j]


def default_lift(strength: float = 0.3) -> dict:
    m = np.array([[1 + strength, 1 - strength], [1 - strength, 1 + strength]])
    return {(i, j): m.copy() for (i, j) in PAIRS}


def lift_from_counts(joint, alpha: float = 1.0, kappa: float = 1.0) -> np.ndarray:
    """joint[a, b] counts of (s_i=a, s_j=b); returns the shrunk 2x2 lift matrix.

    alpha: Dirichlet smoothing; kappa in [0, 1]: shrink towards independence
    (lift ** kappa), 0 disables the coupling entirely.
    """
    j = np.asarray(joint, float) + alpha
    j = j / j.sum()
    lift = j / np.outer(j.sum(1), j.sum(0))
    return lift**kappa


def fit_lift(label_seqs, alpha: float = 1.0, kappa: float = 1.0) -> dict:
    """Estimate all pairwise lifts from label arrays (T, 3) with codes 0/1/2."""
    out = {}
    for (i, j) in PAIRS:
        cnt = np.zeros((2, 2))
        for lab in label_seqs:
            ok = np.isin(lab[:, i], (WORN, NOT_WORN)) & np.isin(lab[:, j], (WORN, NOT_WORN))
            for a in (WORN, NOT_WORN):
                for b in (WORN, NOT_WORN):
                    cnt[a, b] += np.sum(ok & (lab[:, i] == a) & (lab[:, j] == b))
        out[(i, j)] = lift_from_counts(cnt, alpha, kappa)
    return out


def message(lift_ij, belief_j, own_strength_i, lam=1.0, cap=1.0, tau=2.0):
    """Log-message to item i from the (leave-one-out) belief of item j. Shape (T, 2)."""
    raw = belief_j @ np.asarray(lift_ij).T  # (T, 2): sum_j lift[s_i, s_j] b_j[s_j]
    logm = np.log(np.clip(raw, 1e-6, None))
    logm = logm - logm.mean(axis=1, keepdims=True)
    reliability = np.abs(belief_j[:, 0] - belief_j[:, 1])
    gate = 1.0 / (1.0 + (own_strength_i / tau) ** 2)
    out = (lam * reliability * gate)[:, None] * logm
    return np.clip(out, -cap, cap)
