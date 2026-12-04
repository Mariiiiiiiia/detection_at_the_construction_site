"""Causal second opinions on PPE decisions from aligned detector tracks."""

import numpy as np

from .smoothing import _rolling_sum


def review_decisions(primary, reviewer, max_wait, worn_run=1, rescue_run=0,
                     rescue_only_uncertain=False, rescuer=None):
    """Delay a proposed alarm on strong disagreement, and optionally rescue misses.

    Once the primary run is accepted, later disagreements cannot fragment it.
    Rescue requires a consecutive run of missing decisions from the reviewer.
    All durations are measured in sampled frames.
    """
    output = primary.copy()
    if max_wait:
        history = _rolling_sum(reviewer == 1., worn_run) >= worn_run
        waiting = np.zeros(primary.shape[1], dtype=int)
        accepted = np.zeros(primary.shape[1], dtype=bool)
        for t, missing in enumerate(primary == 0.):
            waiting = np.where(missing, waiting + 1, 0)
            accepted = missing & (accepted | ~history[t] | (waiting > max_wait))
            output[t, missing & ~accepted] = .5
    if rescue_run:
        evidence = reviewer if rescuer is None else rescuer
        rescues = _rolling_sum(evidence == 0., rescue_run) >= rescue_run
        if rescue_only_uncertain:
            rescues &= primary == .5
        output[rescues] = 0.
    return output
