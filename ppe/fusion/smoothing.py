"""Causal sliding-window PPE smoothing within each worker track."""

import numpy as np
from scipy.signal import lfilter


def _chunks(seq):
    boundaries = np.r_[0, np.flatnonzero(np.diff(seq.frames) != 1) + 1, len(seq)]
    return [slice(a, b) for a, b in zip(boundaries[:-1], boundaries[1:]) if b > a]


def _rolling_sum(values, window):
    cumulative = np.vstack([np.zeros((1, values.shape[1])), values.cumsum(axis=0)])
    end = np.arange(1, len(values) + 1)
    return cumulative[end] - cumulative[np.maximum(0, end - window)]


def _vote_fraction(votes, window):
    count = np.minimum(np.arange(1, len(votes) + 1), window)[:, None]
    return _rolling_sum(votes, window) / count


def _decisions(fraction, missing, worn):
    return np.where(fraction <= missing, 0.0, np.where(fraction >= worn, 1.0, 0.5))


def track_window(seq, window=30, missing_fraction=0.25, worn_fraction=0.8,
                 threshold=0.5):
    """Return scores 0 (missing), 1 (worn), or 0.5 (undecided).

    The window uses the current and preceding sampled frames. Each item votes
    independently. Start a fresh window after a discontinuity in frame indices.
    """
    if window < 1:
        raise ValueError("window must be at least one sampled frame")
    if not 0 <= missing_fraction < worn_fraction <= 1:
        raise ValueError("expected 0 <= missing_fraction < worn_fraction <= 1")
    votes = seq.det_conf > threshold
    scores = np.empty(votes.shape, dtype=float)
    for chunk in _chunks(seq):
        scores[chunk] = _decisions(_vote_fraction(votes[chunk], window), missing_fraction, worn_fraction)
    return scores


def track_ema(seq, alpha=0.03, missing_fraction=0.30, worn_fraction=0.65, source="binary"):
    """Exponentially decay previous evidence and abstain between two thresholds."""
    votes = seq.det_conf > 0.5 if source == "binary" else np.nan_to_num(seq.det_conf, nan=0.0)
    scores = np.empty(votes.shape, dtype=float)
    for chunk in _chunks(seq):
        x = votes[chunk]
        ema, _ = lfilter([alpha], [1, alpha - 1], x, axis=0, zi=(1 - alpha) * x[:1])
        scores[chunk] = _decisions(ema, missing_fraction, worn_fraction)
    return scores


def track_ema_helmet_visibility(seq, min_visibility=0.2, hold_frames=25, alpha=0.03):
    """Freeze helmet evidence at low head visibility and expire it after a timeout.

    After expiration the next observable sample initiates a fresh helmet EMA.
    Vest and gloves use the original EMA.
    """
    scores = track_ema(seq, alpha=alpha)
    for chunk in _chunks(seq):
        belief = None
        hidden = 0
        for t in range(chunk.start, chunk.stop):
            if seq.vis[t, 0] > min_visibility:
                vote = float(seq.det_conf[t, 0] > 0.5)
                belief = vote if belief is None else alpha * vote + (1 - alpha) * belief
                hidden = 0
            else:
                hidden += 1
                if hidden > hold_frames:
                    belief = None
            if belief is None:
                scores[t, 0] = 0.5
            else:
                scores[t, 0] = 0.0 if belief <= 0.30 else 1.0 if belief >= 0.65 else 0.5
    return scores


def track_majority(seq, window=45, threshold=0.30):
    """Apply a single decision threshold to the rolling vote fraction."""
    votes = seq.det_conf > 0.5
    scores = np.empty(votes.shape, dtype=float)
    for chunk in _chunks(seq):
        scores[chunk] = _vote_fraction(votes[chunk], window) > threshold
    return scores


def track_hysteresis(seq, window=45, missing_fraction=0.20, worn_fraction=0.70):
    """Retain the most recent confirmed state between two switching thresholds."""
    votes = seq.det_conf > 0.5
    scores = np.empty(votes.shape, dtype=float)
    for chunk in _chunks(seq):
        fraction = _vote_fraction(votes[chunk], window)
        frame = np.arange(len(fraction))[:, None]
        last_missing = np.maximum.accumulate(np.where(fraction <= missing_fraction, frame, -1), axis=0)
        last_worn = np.maximum.accumulate(np.where(fraction >= worn_fraction, frame, -1), axis=0)
        scores[chunk] = np.where(last_worn > last_missing, 1.0, np.where(last_worn < last_missing, 0.0, 0.5))
    return scores


def track_visibility_window(seq, window=45, missing_fraction=0.25, worn_fraction=0.8,
                            min_visibility=(0.0, 0.0, 0.0), min_observed=1, gate_current=False):
    """Exclude non-detections in unobservable zones from the window denominator."""
    votes = seq.det_conf > 0.5
    observable = votes | (seq.vis > min_visibility)
    scores = np.empty(votes.shape, dtype=float)
    for chunk in _chunks(seq):
        count = _rolling_sum(observable[chunk], window)
        fraction = _rolling_sum(votes[chunk], window) / np.maximum(count, 1)
        enough = count >= np.minimum(min_observed, np.arange(1, len(count) + 1)[:, None])
        if gate_current:
            enough &= observable[chunk]
        scores[chunk] = np.where(enough, _decisions(fraction, missing_fraction, worn_fraction), 0.5)
    return scores


def track_short_hold(seq, hold_frames=1, window=30, missing_fraction=0.35, worn_fraction=0.8):
    """Treat brief dropouts after a positive vote as continued positive evidence."""
    votes = seq.det_conf > 0.5
    scores = np.empty(votes.shape, dtype=float)
    for chunk in _chunks(seq):
        x = votes[chunk]
        frame = np.arange(len(x))[:, None]
        last_presence = np.maximum.accumulate(np.where(x, frame, -hold_frames - 1), axis=0)
        fraction = _vote_fraction(frame - last_presence <= hold_frames, window)
        scores[chunk] = _decisions(fraction, missing_fraction, worn_fraction)
    return scores
