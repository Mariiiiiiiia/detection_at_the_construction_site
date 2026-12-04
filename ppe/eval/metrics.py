"""Worker-level and event-level metrics for the fusion output.

All inputs are per-track arrays: `p` = P(worn) (T, 3) and `label` (T, 3) with
codes WORN / NOT_WORN / UNSEEN. "Dangerous" errors are NOT_WORN frames that
the method calls worn ("false ok").
"""
from __future__ import annotations

import numpy as np

from ..calibration import ece
from ..fusion.decision import alarms, decide, segments
from ..schema import NOT_WORN, UNSEEN, WORN


def bootstrap(ps, labels, keys=("acc", "false_ok", "hidden_acc"), truths=None, n=200, seed=0, **kw):
    """Percentile 95% CI of metrics, resampling whole tracks (the independent unit)."""
    rng = np.random.default_rng(seed)
    vals = {k: [] for k in keys}
    for _ in range(n):
        idx = rng.integers(0, len(ps), len(ps))
        r = evaluate([ps[i] for i in idx], [labels[i] for i in idx],
                     None if truths is None else [truths[i] for i in idx], **kw)
        for k in keys:
            vals[k].append(r.get(k, float("nan")))
    return {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for k, v in vals.items()}


def _safe_div(a, b):
    return float(a / b) if b else float("nan")


def evaluate(ps, labels, truths=None, tau_decide=0.9, tau_alarm=0.9, min_frames=5,
             min_event=5, causal_alarms=False):
    """Aggregate metrics over tracks, optionally scoring from actual alarm issuance."""
    P = np.concatenate(ps)
    L = np.concatenate(labels)
    vis_mask = np.isin(L, (WORN, NOT_WORN))
    y_worn = (L == WORN)

    hard = (P >= 0.5)
    acc = _safe_div(np.sum((hard == y_worn) & vis_mask), vis_mask.sum())

    dec = decide(P, tau_decide)
    decided = vis_mask & (dec != UNSEEN)
    coverage = _safe_div(decided.sum(), vis_mask.sum())
    sel_acc = _safe_div(np.sum((dec == L) & decided), decided.sum())

    neg = L == NOT_WORN
    false_ok = _safe_div(np.sum(neg & hard), neg.sum())  # no abstention
    false_ok_dec = _safe_div(np.sum(neg & (dec == WORN)), neg.sum())  # with abstention
    viol_recall = _safe_div(np.sum(neg & ((1 - P) >= tau_alarm)), neg.sum())
    flagged = (1 - P) >= tau_alarm
    viol_prec = _safe_div(np.sum(neg & flagged), np.sum(flagged & vis_mask))

    unseen = L == UNSEEN
    unseen_abstain = _safe_div(np.sum(unseen & (dec == UNSEEN)), unseen.sum())

    out = {
        "acc": acc, "coverage": coverage, "selective_acc": sel_acc,
        "false_ok": false_ok, "false_ok_abstain": false_ok_dec,
        "viol_recall": viol_recall, "viol_precision": viol_prec,
        "unseen_abstain": unseen_abstain,
        "violation_frame_tp": int(np.count_nonzero(neg & flagged)),
        "violation_frame_fn": int(np.count_nonzero(neg & ~flagged)),
        "violation_frame_fp": int(np.count_nonzero(y_worn & flagged)),
        "violation_frame_unseen": int(np.count_nonzero(unseen & flagged)),
        "ece": ece(P[vis_mask], y_worn[vis_mask]),
        "brier": _safe_div(np.sum((P[vis_mask] - y_worn[vis_mask]) ** 2), vis_mask.sum()),
    }

    if truths is not None and all(t is not None for t in truths):
        Tr = np.concatenate(truths)
        occ = unseen
        out["hidden_acc"] = _safe_div(np.sum(((P >= 0.5) == (Tr == WORN)) & occ), occ.sum())

    # event level
    n_events = detected = newly_detected = 0
    delays = []
    true_alarms = false_alarms = unseen_only_alarms = false_alarm_frames = worn_alarm_frames = 0
    frames = 0
    for p, lab in zip(ps, labels):
        frames += len(p)
        al = alarms(p, tau_alarm, min_frames)
        if causal_alarms:
            al = [(item, start + min_frames - 1, end) for item, start, end in al]
        for (i, s, e) in al:
            active = lab[s: e + 1, i]
            worn_alarm_frames += np.count_nonzero(active == WORN)
            if (active == NOT_WORN).any():
                true_alarms += 1
            else:
                false_alarms += 1
                false_alarm_frames += len(active)
                unseen_only_alarms += int((active == UNSEEN).all())
        for i in range(lab.shape[1]):
            for s, e in segments(lab[:, i] == NOT_WORN):
                if e - s + 1 < min_event:
                    continue
                n_events += 1
                hit = [a for (ii, a, b) in al if ii == i and b >= s and a <= e]
                if hit:
                    detected += 1
                    newly_detected += int(any(a >= s for a in hit))
                    delays.append(max(0, min(hit) - s))
    out.update({
        "event_recall": _safe_div(detected, n_events),
        "events_detected": detected,
        "events_missed": n_events - detected,
        "events_with_alarm_start_inside": newly_detected,
        "events_with_prior_alarm_only": detected - newly_detected,
        "true_alarms": true_alarms,
        "false_alarms": false_alarms,
        "unseen_only_alarms": unseen_only_alarms,
        "alarm_precision": _safe_div(true_alarms, true_alarms + false_alarms),
        "time_to_alarm": float(np.mean(delays)) if delays else float("nan"),
        "false_alarms_per_1k": 1000.0 * false_alarms / max(frames, 1),
        "false_alarm_frames": int(false_alarm_frames),
        "worn_alarm_frames": int(worn_alarm_frames),
    })
    return out
