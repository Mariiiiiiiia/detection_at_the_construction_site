"""Reproduce the video ablations directly from the annotation ZIP."""

import argparse
import io
from itertools import product
from pathlib import Path, PurePosixPath
import sys
import zipfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ppe.eval.metrics import evaluate  # noqa: E402
from ppe.eval.runner import fit_all, fit_all_neg, has_neg, save_rows  # noqa: E402
from ppe.fusion.baselines import CROP_METHODS, FUSION_METHODS, METHOD_NAMES, TRACK_METHODS, run_method, uses_neg  # noqa: E402
from ppe.fusion.decision import alarms, segments  # noqa: E402
from ppe.io import load_sequences  # noqa: E402
from ppe.schema import ITEMS, NOT_WORN  # noqa: E402


def load_clips(archive):
    with zipfile.ZipFile(archive) as z:
        members = [
            name for name in z.namelist()
            if PurePosixPath(name).parent.name == "labeled"
            and PurePosixPath(name).name.startswith("clip")
            and name.endswith("_labeled.npz")
        ]
        return {
            PurePosixPath(name).name.removesuffix("_labeled.npz"): load_sequences(io.BytesIO(z.read(name)))
            for name in sorted(members, key=lambda member: PurePosixPath(member).name)
        }


def predict_clips(clips, dev_names, methods, crop_model):
    """Train each DEV fold on the other DEV clips, and each TEST fold on all DEV."""
    for clip, seqs in clips.items():
        train = [s for name in dev_names if name != clip for s in clips[name]]
        cals, lifts = fit_all(train)
        cals_neg = fit_all_neg(train)[0] if has_neg(train) else None
        predictions = {}
        for method in methods:
            if uses_neg(method) and cals_neg is None:
                continue
            predictions[method] = [
                run_method(method, s, cals_neg if uses_neg(method) else cals, lifts, crop_model=crop_model)
                for s in seqs
            ]
        if any(s.crop_p is not None and np.isfinite(s.crop_p).any() for s in seqs):
            predictions["crop_scores_only"] = [
                np.nan_to_num(s.crop_p, nan=0.5) if s.crop_p is not None
                else np.full_like(s.det_conf, 0.5)
                for s in seqs
            ]
        yield clip, seqs, predictions


def evaluate_slices(method, group, seqs, scores):
    config = FUSION_METHODS.get(method) or CROP_METHODS.get(method)
    retrospective = config is not None and config.use_temporal and config.lag is None
    fields = dict(method=method, group=group, retrospective=retrospective)
    labels = [s.label for s in seqs]
    for name, sl in [("all", slice(None)), *[(item, slice(i, i + 1)) for i, item in enumerate(ITEMS)]]:
        yield dict(**fields, item=name, **evaluate(
            [p[:, sl] for p in scores], [lab[:, sl] for lab in labels], causal_alarms=True,
        ))


def event_rows(method, clip, seqs, scores):
    for seq, score in zip(seqs, scores):
        confirmed = [(i, s + 4, e) for i, s, e in alarms(score, min_frames=5)]
        for i, item in enumerate(ITEMS):
            for start, end in segments(seq.label[:, i] == NOT_WORN):
                length = end - start + 1
                if length < 5:
                    continue
                hits = [a for k, a, b in confirmed if i == k and a <= end and b >= start]
                yield dict(method=method, clip=clip, track=seq.track_id, item=item,
                           first_frame=int(seq.frames[start]), last_frame=int(seq.frames[end]),
                           frames=length, hit=bool(hits),
                           alarm_start_inside=any(a >= start for a in hits),
                           delay_frames=max(0, min(hits) - start) if hits else "")


def dev_sweep(seqs):
    """Evaluate every candidate on DEV only, using the same causal alarm rules."""
    windows = (5, 9, 15, 21, 30, 45)
    candidates = {
        "E14_track_ema": product((.03, .05, .075, .1, .15, .25), (.1, .2, .3, .4), (.65, .8, .9),
                                 ("binary", "soft")),
        "E15_track_majority": product(windows, (.3, .4, .5, .6)),
        "E16_track_hysteresis": product(windows, (.1, .2, .25, .35, .45), (.6, .7, .8, .9)),
        "E17_track_visibility_window": product(
            (15, 30, 45), (.1, .25, .35), (.8, .9), ((0., 0., 0.), (.25, .25, 0.), (.35, .25, 0.), (.2, .2, .25)),
            (1, 5, 12), (False, True),
        ),
        "E18_track_short_hold": product((1, 2, 3, 5), (5, 15, 30), (.1, .25, .35), (.8, .9)),
    }
    labels = [s.label for s in seqs]
    for method, grid in candidates.items():
        rows = []
        for params in grid:
            scores = [TRACK_METHODS[method](s, *params) for s in seqs]
            rows.append(dict(method=method, parameters=repr(params), **evaluate(scores, labels, causal_alarms=True)))
        yield from sorted(rows, key=lambda r: (
            -r["event_recall"], r["false_alarms_per_1k"], r["time_to_alarm"], -r["coverage"],
        ))
    scores = [TRACK_METHODS["E12_track_window"](s) for s in seqs]
    for length in (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15):
        yield dict(method="E12_alarm_confirmation", parameters=repr((length,)),
                   **evaluate(scores, labels, min_frames=length, causal_alarms=True))


def dev_helmet_visibility_sweep(seqs):
    labels = [s.label for s in seqs]
    method = TRACK_METHODS["E19_ema_helmet_visibility"]
    rows = []
    for visibility, hold in product((0., .1, .2, .3, .4, .5), (2, 5, 10, 15, 25, 40)):
        scores = [method(s, visibility, hold) for s in seqs]
        rows.append(dict(min_visibility=visibility, hold_frames=hold,
                         **evaluate(scores, labels, causal_alarms=True)))
    return sorted(rows, key=lambda row: (
        row["events_missed"], row["violation_frame_fn"], row["false_alarms"],
        row["time_to_alarm"], row["hold_frames"], row["min_visibility"],
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/video_postprocessing"))
    parser.add_argument("--crop-model", type=Path, help="fitted CropModel NPZ from notebook 10")
    parser.add_argument("--sweep", action="store_true", help="also save the full DEV temporal filter sweep")
    args = parser.parse_args()
    clips = load_clips(args.archive)
    if len(clips) != 8:
        parser.error(f"expected exactly eight labeled clips, got {len(clips)}")
    dev_names = list(clips)[:6]
    crop_model = None
    if args.crop_model:
        from ppe.crop_head import CropModel

        crop_model = CropModel.load(args.crop_model)
    methods = METHOD_NAMES + (list(CROP_METHODS) if crop_model is not None else [])
    groups = {"DEV_LOCO": {}, "TEST": {}}
    metrics, events = [], []
    for clip, seqs, predictions in predict_clips(clips, dev_names, methods, crop_model):
        group = "DEV_LOCO" if clip in dev_names else "TEST"
        for method, scores in predictions.items():
            groups[group].setdefault(method, []).append((seqs, scores))
            metrics.extend(evaluate_slices(method, clip, seqs, scores))
            events.extend(event_rows(method, clip, seqs, scores))
    for group, predictions in groups.items():
        expected = 6 if group == "DEV_LOCO" else 2
        for method, folds in predictions.items():
            if len(folds) == expected:
                seqs = [s for fold_seqs, _ in folds for s in fold_seqs]
                scores = [p for _, fold_scores in folds for p in fold_scores]
                metrics.extend(evaluate_slices(method, group, seqs, scores))
    save_rows(metrics, args.out / "metrics.csv")
    save_rows(events, args.out / "events.csv")
    if args.sweep:
        dev_seqs = [s for name in dev_names for s in clips[name]]
        rows = list(dev_sweep(dev_seqs))
        save_rows(rows, args.out / "dev_sweep.csv")
        save_rows(dev_helmet_visibility_sweep(dev_seqs), args.out / "helmet_visibility_sweep.csv")
        print(f"Saved {len(rows)} DEV parameter combinations")
    if crop_model is None:
        print("E11 requires the fitted crop model from notebook 10; pass --crop-model to include it.")
    print(f"Saved {len(metrics)} metric rows and {len(events)} event rows in {args.out}")


if __name__ == "__main__":
    main()
