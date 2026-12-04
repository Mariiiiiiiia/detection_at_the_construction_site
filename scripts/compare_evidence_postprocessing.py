"""Compare separate causal decision rules for D1, D2, C and F on saved tracks."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from compare_video_postprocessing import evaluate_slices, event_rows, load_clips
from ppe.crop_head import CropModel
from ppe.eval.metrics import evaluate
from ppe.eval.runner import save_rows
from ppe.fusion.ensemble import crop_window
from ppe.fusion.smoothing import _rolling_sum, track_ema


def fused_fallback(fused, ema, missing, worn, window):
    history = np.minimum(np.arange(1, len(fused) + 1), window)[:, None]
    missing_confirmed = _rolling_sum(fused <= missing, window) >= history
    worn_confirmed = _rolling_sum(fused >= worn, window) >= history
    return np.where(missing_confirmed, 0., np.where(worn_confirmed, 1., ema))


def fused_onset_veto(fused, ema, worn, window, max_wait):
    """Delay a proposed missing run on strong worn evidence, without dividing the run."""
    history = np.minimum(np.arange(1, len(fused) + 1), window)[:, None]
    strong_worn = _rolling_sum(fused >= worn, window) >= history
    output = ema.copy()
    waiting = np.zeros(ema.shape[1], dtype=int)
    accepted = np.zeros(ema.shape[1], dtype=bool)
    for t, missing in enumerate(ema == 0.):
        waiting = np.where(missing, waiting + 1, 0)
        accepted = missing & (accepted | ~strong_worn[t] | (waiting > max_wait))
        output[t, missing & ~accepted] = .5
    return output


def evidence(seq, model):
    crop = seq.crop_p if seq.crop_p is not None else np.full_like(seq.det_conf, np.nan)
    bare = seq.neg_conf if seq.neg_conf is not None else np.zeros_like(seq.det_conf)
    fallback = np.full(len(seq), np.nan)
    d2 = np.column_stack([model.fused(i, seq.det_conf[:, i], bare[:, i], fallback) for i in range(3)])
    fused = np.column_stack([model.fused(i, seq.det_conf[:, i], bare[:, i], crop[:, i]) for i in range(3)])
    return crop, bare, d2, fused


def select(name, candidates, labels, sweeps):
    options = []
    for params, predictions in candidates:
        row = dict(method=name, parameters=repr(params), **evaluate(predictions, labels, causal_alarms=True))
        options.append((row, params))
    options.sort(key=lambda t: (
        t[0]["events_missed"], t[0]["false_alarms"], t[0]["violation_frame_fn"], t[0]["time_to_alarm"],
    ))
    sweeps.extend(row for row, _ in options)
    return options[0][1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("crop_model", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/evidence_postprocessing"))
    args = parser.parse_args()
    clips = load_clips(args.archive)
    if len(clips) != 8:
        parser.error("expected eight labeled clips")
    model = CropModel.load(args.crop_model)
    train_clips = list(clips)[:6]
    dev = [s for c in train_clips for s in clips[c]]
    dev_labels = [s.label for s in dev]
    dev_inputs = [evidence(s, model) for s in dev]
    dev_ema = [track_ema(s) for s in dev]

    sweeps = []
    bare_threshold, = select("D2_bare_override", (
        ((cut,), [np.where(bare >= cut, 0., score) for (_, bare, _, _), score in zip(dev_inputs, dev_ema)])
        for cut in (.15, .25, .35, .50, .65, .80)
    ), dev_labels, sweeps)
    crop_params = select("C_observed_window", (
        (params, [crop_window(crop, *params) for crop, _, _, _ in dev_inputs])
        for params in product((5, 10, 20, 35), (.40, .55, .65, .75, .85, .90), (1, 3, 5), (False, True))
    ), dev_labels, sweeps)
    veto_params = select("F_onset_veto", (
        (params, [fused_onset_veto(fused, score, *params) for (_, _, _, fused), score in zip(dev_inputs, dev_ema)])
        for params in product((.85, .95, .99), (1, 5, 15), (3, 8, 15))
    ), dev_labels, sweeps)
    fusion_params = select("F_detector_fallback", (
        (params, [fused_fallback(fused, score, *params) for (_, _, _, fused), score in zip(dev_inputs, dev_ema)])
        for params in product((.10, .25, .40, .55), (.70, .85, .95, .99), (1, 5, 15))
    ), dev_labels, sweeps)

    results, events = [], []
    for group, names in (
        ("DEV", train_clips), ("TEST", list(clips)[6:]),
        *((clip, [clip]) for clip in clips),
    ):
        seqs = [s for name in names for s in clips[name]]
        inputs = [evidence(s, model) for s in seqs]
        ema = [track_ema(s) for s in seqs]
        methods = {
            "D1_frame": [(s.det_conf > .5).astype(float) for s in seqs],
            "D1_E14": ema,
            "D2_photo_fusion": [d2 for _, _, d2, _ in inputs],
            "D2_bare_override": [np.where(bare >= bare_threshold, 0., score)
                                  for (_, bare, _, _), score in zip(inputs, ema)],
            "C_frame": [np.nan_to_num(crop, nan=.5) for crop, _, _, _ in inputs],
            "C_observed_window": [crop_window(crop, *crop_params) for crop, _, _, _ in inputs],
            "F_photo_fusion": [fused for _, _, _, fused in inputs],
            "F_detector_fallback": [fused_fallback(fused, score, *fusion_params)
                                     for (_, _, _, fused), score in zip(inputs, ema)],
            "F_onset_veto": [fused_onset_veto(fused, score, *veto_params)
                             for (_, _, _, fused), score in zip(inputs, ema)],
        }
        for name, scores in methods.items():
            results.extend(evaluate_slices(name, group, seqs, scores))
            if group in names:
                events.extend(event_rows(name, group, seqs, scores))
    save_rows(results, args.out / "metrics.csv")
    save_rows(events, args.out / "events.csv")
    save_rows(sweeps, args.out / "dev_sweep.csv")
    print(f"D2 bare threshold {bare_threshold}; C window/cutoff/minimum {crop_params}; F cutoffs {fusion_params}")
    print(f"F onset veto cutoff/window/wait {veto_params}")


if __name__ == "__main__":
    main()
