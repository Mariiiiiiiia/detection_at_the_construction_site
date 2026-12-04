"""Causal fusion of saved detector, crop and visibility evidence."""

from math import ceil

import numpy as np
from scipy.signal import lfilter

from .smoothing import _chunks, _rolling_sum, track_ema, track_ema_helmet_visibility


def crop_window(crop, window, missing, min_observed, require_current=False):
    observed = np.isfinite(crop)
    count = _rolling_sum(observed, window)
    total = _rolling_sum(np.where(observed, crop, 0.), window)
    avg = total / np.maximum(count, 1)
    enough = count >= min_observed
    if require_current:
        enough &= observed
    return np.where(enough, np.where(avg <= missing, 0., np.where(avg >= max(.8, missing + .02), 1., .5)), .5)


def track_ensemble(seq, sample_stride=1):
    """Vote between EMA, helmet visibility EMA and an observed crop window."""
    crop = seq.crop_p if seq.crop_p is not None else np.full_like(seq.det_conf, np.nan)
    crop_score = np.empty(crop.shape, dtype=float)
    alpha = 1 - .97 ** sample_stride
    for window in _chunks(seq):
        crop_score[window] = crop_window(crop[window], ceil(10 / sample_stride), .90, ceil(5 / sample_stride))
    scores = (track_ema(seq, alpha=alpha),
              track_ema_helmet_visibility(seq, hold_frames=ceil(25 / sample_stride), alpha=alpha),
              crop_score)
    return late_fusion(np.stack(scores), "majority")


def early_fusion(det, crop, bare, vis, crop_weight, bare_threshold, vis_floor, memory, cutoff):
    """Blend available evidence before temporal filtering."""
    worn = (det > .5).astype(float)
    if crop_weight:
        worn = np.where(np.isfinite(crop), (1 - crop_weight) * worn + crop_weight * crop, worn)
    if bare_threshold is not None:
        worn = np.where(bare >= bare_threshold, 0., worn)
    observed = np.ones_like(worn, dtype=bool) if vis_floor is None else (
        (vis > vis_floor) | (det > .5) | (bare >= .5)
    )
    index = np.arange(len(det))
    result = np.full(det.shape, .5)
    for item in range(det.shape[1]):
        available = np.flatnonzero(observed[:, item])
        if not available.size:
            continue
        x = worn[available, item]
        if memory == "ema":
            smoothed, _ = lfilter([.03], [1., -.97], x, zi=[.97 * x[0]])
        else:
            smoothed = _rolling_sum(x[:, None], 15)[:, 0] / np.minimum(np.arange(1, len(x) + 1), 15)
        last = np.searchsorted(available, index, side="right") - 1
        age = index - available[last]
        active = (last >= 0) & (age <= 15)
        scores = smoothed[last[active]]
        result[active, item] = np.where(scores <= cutoff, 0., np.where(scores >= .70, 1., .5))
    return result


def late_fusion(scores, rule):
    """Combine confirmed states; undecided streams do not vote."""
    missing = np.count_nonzero(scores == 0., axis=0)
    worn = np.count_nonzero(scores == 1., axis=0)
    if rule == "unanimous":
        return np.where(missing == len(scores), 0., np.where(worn == len(scores), 1., .5))
    if rule == "any_missing":
        return np.where(missing > 0, 0., np.where(worn > 0, 1., .5))
    return np.where(missing > worn, 0., np.where(worn > missing, 1., .5))


def rescue_missing(base, det, crop, bare, items, run, evidence, confirm_threshold=.5):
    """Recover clear runs of missing detections in a selected body region."""
    missing = det <= confirm_threshold
    if evidence == "crop":
        missing &= (crop <= .65) | (bare >= .5)
    elif evidence == "bare":
        missing &= bare >= .35
    rescue = _rolling_sum(missing[:, items], run) >= run
    output = base.copy()
    output[:, items] = np.where(rescue, 0., base[:, items])
    return output
