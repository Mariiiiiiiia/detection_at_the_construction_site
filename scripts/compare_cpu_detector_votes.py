"""Compare votes across CPU detectors using only completed saved predictions."""

import argparse
import csv
from itertools import combinations
from math import ceil
from pathlib import Path

import numpy as np

from compare_detectors_cpu import apply_trial, load_clips, load_sequences, postprocessing_rules, score_original_events
from ppe.eval.metrics import evaluate
from ppe.eval.runner import save_rows
from ppe.fusion.ensemble import late_fusion
from ppe.schema import N_ITEMS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--stride", type=int, default=5)
    args = parser.parse_args()
    clips = load_clips(args.archive)
    with (args.results / "metrics.csv").open(newline="", encoding="utf-8") as file:
        settings = {r["model"]: r for r in csv.DictReader(file)
                    if r["group"] == "DEV" and r["item"] == "all" and r["selected_on_dev"] == "True"
                    and r["model"] != "archive_sampled"}
    if len(settings) < 2:
        parser.error("at least two completed detector evaluations are required")
    models = {name: {c: load_sequences(args.results / name / f"{c}.npz") for c in clips}
              for name in settings}
    for model, predictions in models.items():
        for clip, seqs in predictions.items():
            first = models[next(iter(models))][clip]
            for a, b in zip(seqs, first, strict=True):
                if a.track_id != b.track_id or not np.array_equal(a.frames, b.frames) or not np.array_equal(a.label, b.label):
                    parser.error(f"{model} has incompatible tracks in {clip}")
    scores = {
        model: {c: [apply_trial(s, postprocessing_rules(args.stride)[settings[model]["method"]],
                                float(settings[model]["threshold"])) for s in seqs]
                for c, seqs in predictions.items()}
        for model, predictions in models.items()
    }
    rows = []
    for size in range(2, len(models) + 1):
        for members in combinations(models, size):
            reference = models[members[0]]
            subset = []
            for rule in ("majority", "unanimous", "any_missing"):
                for confirm in range(ceil(5 / args.stride), ceil(5 / args.stride) + 3):
                    for group, names in (("DEV", list(clips)[:6]), ("TEST", list(clips)[6:])):
                        seqs = [s for c in names for s in reference[c]]
                        decisions = [late_fusion(np.stack(x), rule) for c in names
                                     for x in zip(*(scores[m][c] for m in members), strict=True)]
                        gt = {c: {s.track_id: s for s in clips[c]} for c in names}
                        originals = [gt[c][s.track_id] for c in names for s in reference[c]]
                        score = evaluate(decisions, [s.label for s in seqs], min_frames=confirm,
                                         causal_alarms=True)
                        events = score_original_events(seqs, decisions, originals, args.stride, confirm, range(N_ITEMS))
                        subset.append(dict(models="+".join(members), group=group, rule=rule, alarm_samples=confirm,
                                           **score, **events))
            chosen = min((r for r in subset if r["group"] == "DEV"),
                         key=lambda r: (r["original_events_missed"], r["false_alarms"], r["violation_frame_fn"]))
            for row in subset:
                row["selected_on_dev"] = all(row[k] == chosen[k] for k in ("rule", "alarm_samples"))
            rows.extend(subset)
    save_rows(rows, args.results / "detector_votes.csv")


if __name__ == "__main__":
    main()
