"""Compare fusion orders and evidence combinations on a fixed video split."""

import argparse
from dataclasses import dataclass
from functools import partial
from itertools import combinations, product
from pathlib import Path

import numpy as np

from compare_evidence_postprocessing import crop_window, evidence, fused_onset_veto
from compare_video_postprocessing import evaluate_slices, event_rows, load_clips
from ppe.crop_head import CropModel
from ppe.eval.metrics import evaluate
from ppe.eval.runner import save_rows
from ppe.fusion.ensemble import early_fusion, late_fusion, rescue_missing, track_ensemble
from ppe.fusion.smoothing import track_ema, track_ema_helmet_visibility, track_visibility_window, track_window


@dataclass
class TrackInputs:
    seq: object
    crop: np.ndarray
    bare: np.ndarray
    votes: dict


def prepare(seq, model):
    crop, bare, _, fused = evidence(seq, model)
    ema = track_ema(seq)
    return TrackInputs(seq, crop, bare, {
        "ema": ema,
        "window": track_window(seq),
        "visible_window": track_visibility_window(seq),
        "helmet_timeout": track_ema_helmet_visibility(seq),
        "crop_window": crop_window(crop, 10, .90, 5),
        "crop_onset": fused_onset_veto(fused, ema, .99, 1, 3),
    })


def run_early(track, params):
    return early_fusion(track.seq.det_conf, track.crop, track.bare, track.seq.vis, *params)


def run_late(track, names, rule):
    return late_fusion(np.stack([track.votes[name] for name in names]), rule)


def run_rescue(track, base, items, run, extra):
    return rescue_missing(track.votes[base], track.seq.det_conf, track.crop, track.bare, items, run, extra)


def run_base(track, name):
    return track.votes[name]


def make_grid():
    grid = {
        "early": [],
        "late": [],
        "rescue": [],
        "helmet_rescue": [],
    }
    for params in product((0., .2, .5, .8), (None, .35), (None, 0., .2), ("ema", "window"), (.20, .35, .50)):
        grid["early"].append((params, partial(run_early, params=params)))
    names = ("ema", "window", "visible_window", "helmet_timeout", "crop_window", "crop_onset")
    for width in range(2, len(names) + 1):
        for selected, rule in product(combinations(names, width), ("majority", "unanimous", "any_missing")):
            grid["late"].append(((selected, rule), partial(run_late, names=selected, rule=rule)))
    for base, items, run, extra in product(
        ("ema", "visible_window", "crop_onset"), ((0,), (1,), (2,), (0, 1, 2)), (2, 4, 6, 10), ("raw", "crop", "bare"),
    ):
        entry = ((base, items, run, extra), partial(run_rescue, base=base, items=list(items), run=run, extra=extra))
        grid["helmet_rescue" if items == (0,) else "rescue"].append(entry)
    return grid


def rank(rows):
    fields = ("events_missed", "false_alarms", "violation_frame_fn")
    return tuple(sum(row[key] for row in rows) for key in fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("crop_model", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/ensembles"))
    args = parser.parse_args()
    clips = load_clips(args.archive)
    if len(clips) != 8:
        parser.error("expected eight labeled clips")
    model = CropModel.load(args.crop_model)
    prepared = {name: [prepare(seq, model) for seq in seqs] for name, seqs in clips.items()}
    dev_names = list(clips)[:6]
    test_names = list(clips)[6:]
    results, events, grid_rows, folds = [], [], [], []

    def report(method, group, names, predictor):
        tracks = [track for name in names for track in prepared[name]]
        seqs = [track.seq for track in tracks]
        scores = [predictor(track, name) for name in names for track in prepared[name]]
        results.extend(evaluate_slices(method, group, seqs, scores))
        if group in names:
            events.extend(event_rows(method, group, seqs, scores))

    fixed = {name: partial(run_base, name=name) for name in ("ema", "visible_window", "crop_onset")}
    fixed["helmet_fast_path_probe"] = partial(run_rescue, base="crop_onset", items=[0], run=4, extra="raw")
    fixed["E20_track_ensemble"] = lambda track: track_ensemble(track.seq)
    for family, options in make_grid().items():
        evaluated = []
        for params, predictor in options:
            metrics = {
                name: evaluate([predictor(t) for t in prepared[name]], [s.label for s in clips[name]],
                               causal_alarms=True)
                for name in dev_names
            }
            evaluated.append((params, predictor, metrics))
        ranked = sorted(evaluated, key=lambda t: rank(t[2].values()))
        for params, _, metrics in ranked:
            missed, false, frame_missed = rank(metrics.values())
            grid_rows.append(dict(family=family, parameters=repr(params), events_missed=missed,
                                  false_alarms=false, violation_frame_fn=frame_missed))
        params, predictor, _ = ranked[0]
        fixed[family] = predictor
        print(f"{family}: {params}", flush=True)
        fold_predictors = {}
        for held in dev_names:
            fold = min(evaluated, key=lambda t: rank(r for name, r in t[2].items() if name != held))
            fold_predictors[held] = fold[1]
            row = fold[2][held]
            folds.append(dict(family=family, clip=held, parameters=repr(fold[0]), **row))
        report(family, "DEV_LOCO", dev_names, lambda track, name: fold_predictors[name](track))

    for method, predictor in fixed.items():
        def fixed_predict(track, _clip):
            return predictor(track)

        report(method, "DEV_FIXED", dev_names, fixed_predict)
        report(method, "TEST", test_names, fixed_predict)
        for name in clips:
            report(method, name, [name], fixed_predict)

    save_rows(grid_rows, args.out / "dev_grid.csv")
    save_rows(folds, args.out / "dev_folds.csv")
    save_rows(results, args.out / "metrics.csv")
    save_rows(events, args.out / "events.csv")
    print(f"Saved {len(grid_rows)} combinations and their selected results in {args.out}")


if __name__ == "__main__":
    main()
