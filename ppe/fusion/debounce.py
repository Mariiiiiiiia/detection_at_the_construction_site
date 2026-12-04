"""Causal PPE decisions from consecutive observations on a single worker track."""

import numpy as np


def track_debounce(seq, missing_frames=5, present_frames=1, hold_frames=5,
                   min_visibility=(0.0, 0.0, 0.0), threshold=0.5):
    """Return scores 1 (worn), 0 (missing), or 0.5 (undecided).

    Positive detections count as evidence. A missing detection only counts when
    the relevant zone is observable. A confirmed worn state survives a brief
    loss of visibility. A hidden zone cannot start or extend a missing run.
    All frame counts refer to sampled frames within this track.
    """
    scores = np.full(seq.det_conf.shape, 0.5)
    for item, visibility_threshold in enumerate(min_visibility):
        state = 0.5
        present = missing = hidden = 0
        last_frame = None
        for t, frame in enumerate(seq.frames):
            if last_frame is not None and frame != last_frame + 1:
                state = 0.5
                present = missing = hidden = 0
            last_frame = frame
            if seq.det_conf[t, item] > threshold:
                present += 1
                missing = hidden = 0
                if present >= present_frames:
                    state = 1.0
            elif seq.vis[t, item] > visibility_threshold:
                missing += 1
                present = hidden = 0
                if missing >= missing_frames:
                    state = 0.0
            else:
                hidden += 1
                present = missing = 0
                if state != 1.0 or hidden > hold_frames:
                    state = 0.5
            scores[t, item] = state
    return scores
