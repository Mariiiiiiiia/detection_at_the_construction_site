"""From posteriors to decisions and alarms."""
from __future__ import annotations

import numpy as np

from ..schema import NOT_WORN, UNSEEN, WORN


def decide(p_worn, tau: float = 0.9):
    """P(worn) (T, 3) -> codes WORN / NOT_WORN / UNSEEN (not decisive enough)."""
    p = np.asarray(p_worn, float)
    out = np.full(p.shape, UNSEEN, dtype=int)
    out[p >= tau] = WORN
    out[p <= 1 - tau] = NOT_WORN
    return out


def segments(mask):
    """Boolean (T,) -> list of (start, end) inclusive runs of True."""
    m = np.asarray(mask, bool)
    if not m.any():
        return []
    d = np.diff(np.concatenate([[0], m.astype(int), [0]]))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0] - 1
    return list(zip(starts.tolist(), ends.tolist()))


def alarms(p_worn, tau_alarm: float = 0.9, min_frames: int = 5):
    """Violation alarms per item: P(not worn) >= tau_alarm for >= min_frames.

    Returns a list of (item, start, end).
    """
    p = np.asarray(p_worn, float)
    out = []
    for i in range(p.shape[1]):
        for s, e in segments((1 - p[:, i]) >= tau_alarm):
            if e - s + 1 >= min_frames:
                out.append((i, s, e))
    return out
