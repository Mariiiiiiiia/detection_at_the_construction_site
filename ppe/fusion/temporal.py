"""Two-state HMM over one item along a track (forward / forward-backward)."""
from __future__ import annotations

import numpy as np


def transition_matrix(p_stay: float) -> np.ndarray:
    return np.array([[p_stay, 1 - p_stay], [1 - p_stay, p_stay]])


def iid_transition(pi: np.ndarray) -> np.ndarray:
    """Transition that ignores the past: every row equals the prior."""
    return np.tile(np.asarray(pi, float), (2, 1))


def _prep(log_e):
    log_e = np.asarray(log_e, float)
    return np.exp(log_e - log_e.max(axis=1, keepdims=True))  # row scale is irrelevant


def forward(e, A, pi):
    T = len(e)
    alpha = np.empty((T, 2))
    a = pi * e[0]
    alpha[0] = a / a.sum()
    for t in range(1, T):
        a = (alpha[t - 1] @ A) * e[t]
        alpha[t] = a / a.sum()
    return alpha


def smooth(log_e, A, pi, lag=None):
    """Posterior P(state_t | evidence up to t+lag).

    lag=None: full forward-backward (offline); lag=0: filtering (strictly
    online); lag=L: fixed-lag smoothing (online with an L-frame delay).
    """
    e = _prep(log_e)
    T = len(e)
    alpha = forward(e, A, pi)
    if lag == 0 or T == 1:
        return alpha
    if lag is None or lag >= T - 1:
        beta = np.ones((T, 2))
        for t in range(T - 2, -1, -1):
            b = A @ (e[t + 1] * beta[t + 1])
            beta[t] = b / b.sum()
        post = alpha * beta
        return post / post.sum(axis=1, keepdims=True)
    out = np.empty((T, 2))
    for t in range(T):
        end = min(T - 1, t + lag)
        b = np.ones(2)
        for s in range(end - 1, t - 1, -1):
            b = A @ (e[s + 1] * b)
            b = b / b.sum()
        p = alpha[t] * b
        out[t] = p / p.sum()
    return out
