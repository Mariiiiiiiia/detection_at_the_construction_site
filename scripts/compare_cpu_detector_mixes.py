"""Reproduce detector voting, cross-checks and mixes on saved CPU tracks."""

import argparse
from dataclasses import replace
from itertools import combinations, permutations, product
import json
from math import ceil
from pathlib import Path

import numpy as np

from compare_detectors_cpu import apply_trial, load_clips, load_sequences, postprocessing_rules, score_original_events
from ppe.eval.metrics import evaluate
from ppe.eval.runner import save_rows
from ppe.fusion.detector_review import review_decisions
from ppe.fusion.ensemble import late_fusion
from ppe.schema import ITEMS


def build_grid(models):
    subsets = [*combinations(models, 2), tuple(models)]
    for members, rule, temporal, threshold in product(
        subsets, ("majority", "unanimous", "any_missing"), ("window", "ema", "ensemble"), (.4, .5, .6)
    ):
        yield "late_vote", (members, rule, temporal, threshold)
    for members, rule, temporal, threshold in product(
        subsets, ("at_least_one", "majority", "all"), ("window", "ema", "ensemble"), (.4, .5, .6)
    ):
        yield "early_vote", (members, rule, temporal, threshold)
    pairs = list(permutations(models, 2))
    for pair, temporal, threshold, max_wait, worn_run in product(
        pairs, ("window", "ensemble"), (.4, .5, .6), (1, 2, 4), (1, 2)
    ):
        yield "onset_review", (*pair, temporal, threshold, max_wait, worn_run)
    for pair, temporal, threshold, max_wait, rescue_run, uncertain_only in product(
        pairs, ("window", "ensemble"), (.4, .5, .6), (0, 2), (1, 2, 3), (False, True)
    ):
        yield "review_and_rescue", (*pair, temporal, threshold, max_wait, rescue_run, uncertain_only)
    for roles, thresholds, max_wait, rescue_run, corroborate in product(
        list(permutations(models)), ((.4, .4, .4), (.5, .5, .4), (.5, .6, .4)),
        (0, 2, 4), (1, 2, 3), (False, True),
    ):
        yield "three_roles", (roles, thresholds, max_wait, rescue_run, corroborate)


class Bench:
    def __init__(self, path, archive, stride):
        manifest_path = path / "run_manifest.json"
        if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8"))["sample_stride"] != stride:
            raise ValueError("stride differs from saved CPU run")
        self.clips = load_clips(archive)
        if len(self.clips) != 8:
            raise ValueError("expected six development and two test clips")
        self.stride = stride
        self.dev = list(self.clips)[:6]
        self.test = list(self.clips)[6:]
        self.models = ("yolo07", "r1", "rtdetr")
        self.reference, self.seqs, self.cache = {}, {}, {}
        self.transforms = postprocessing_rules(stride)
        for clip, originals in self.clips.items():
            saved = {model: load_sequences(path / model / f"{clip}.npz") for model in self.models}
            seqs = saved[self.models[0]]
            orig = {s.track_id: s for s in originals}
            self.reference[clip] = [orig[s.track_id] for s in seqs]
            for model, tracks in saved.items():
                for a, b in zip(seqs, tracks, strict=True):
                    if a.track_id != b.track_id or not np.array_equal(a.frames, b.frames) or not np.array_equal(a.label, b.label):
                        raise ValueError(f"{model} has incompatible tracks in {clip}")
            self.seqs[clip] = saved

    def transformed(self, clip, model, method, threshold):
        key = (clip, model, method, threshold)
        if key not in self.cache:
            self.cache[key] = [apply_trial(s, self.transforms[method], threshold) for s in self.seqs[clip][model]]
        return self.cache[key]

    def predictions(self, clip, family, params):
        if family == "three_roles":
            roles, thresholds, max_wait, rescue_run, corroborate = params
            streams = [self.transformed(clip, model, "ensemble", threshold)
                       for model, threshold in zip(roles, thresholds, strict=True)]
            result = []
            for primary, reviewer, rescue in zip(*streams, strict=True):
                signal = np.where(reviewer == 0., rescue, .5) if corroborate else rescue
                result.append(review_decisions(primary, reviewer, max_wait, rescue_run=rescue_run, rescuer=signal))
            return result
        if family == "late_vote":
            members, rule, method, threshold = params
            return [late_fusion(np.stack(x), rule) for x in
                    zip(*(self.transformed(clip, m, method, threshold) for m in members), strict=True)]
        if family == "early_vote":
            members, rule, method, threshold = params
            minimum = {"at_least_one": 1, "majority": len(members) // 2 + 1, "all": len(members)}[rule]
            out = []
            for tracks in zip(*(self.seqs[clip][m] for m in members), strict=True):
                counts = np.count_nonzero(np.stack([s.det_conf > threshold for s in tracks]), axis=0)
                out.append(apply_trial(replace(tracks[0], det_conf=(counts >= minimum).astype(float)),
                                       self.transforms[method], .5))
            return out
        base, reviewer, method, threshold, *timing = params
        first = self.transformed(clip, base, method, threshold)
        second = self.transformed(clip, reviewer, method, threshold)
        if family == "onset_review":
            max_wait, worn_run = timing
            return [review_decisions(a, b, max_wait, worn_run=worn_run) for a, b in zip(first, second, strict=True)]
        max_wait, rescue_run, uncertain_only = timing
        return [review_decisions(a, b, max_wait, rescue_run=rescue_run, rescue_only_uncertain=uncertain_only)
                for a, b in zip(first, second, strict=True)]

    def measure(self, family, params, confirm, clips, item=None, precomputed=None):
        seqs = [s for c in clips for s in self.seqs[c][self.models[0]]]
        predictions = [p for c in clips for p in (
            precomputed[c] if precomputed is not None else self.predictions(c, family, params)
        )]
        refs = [s for c in clips for s in self.reference[c]]
        sl = slice(None) if item is None else slice(item, item + 1)
        result = evaluate([p[:, sl] for p in predictions], [s.label[:, sl] for s in seqs], min_frames=confirm,
                          causal_alarms=True)
        event_items = range(len(ITEMS)) if item is None else (item,)
        result.update(score_original_events(seqs, predictions, refs, self.stride, confirm, event_items))
        return result


def rank(rows):
    return tuple(sum(r[key] for r in rows) for key in
                 ("original_events_missed", "false_alarms", "violation_frame_fn"))


def replay(bench, family, params, confirm, out):
    dest = out / "predictions" / family
    dest.mkdir(parents=True, exist_ok=True)
    for clip in bench.clips:
        seqs = bench.seqs[clip][bench.models[0]]
        predictions = bench.predictions(clip, family, params)
        arrays = dict(n=np.array(len(seqs)), stride=np.array(bench.stride), confirm=np.array(confirm))
        for i, (seq, score) in enumerate(zip(seqs, predictions, strict=True)):
            arrays.update({f"{i}_track": np.array(seq.track_id), f"{i}_frames": seq.frames * bench.stride,
                           f"{i}_score": score})
        np.savez_compressed(dest / f"{clip}.npz", **arrays)
    print(f"Saved combined predictions for {len(bench.clips)} clips in {dest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("cpu_results", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/detector_cpu_mixes"))
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--replay", help="apply one saved family from selected.json and export its predictions")
    args = parser.parse_args()
    bench = Bench(args.cpu_results, args.archive, args.stride)
    if args.replay:
        selected = json.loads((args.out / "selected.json").read_text(encoding="utf-8"))
        if args.replay not in selected:
            parser.error(f"unknown saved family {args.replay}")
        params, confirm = selected[args.replay]
        replay(bench, args.replay, params, confirm, args.out)
        return
    grid, folds, results, winners = [], [], [], {}
    candidates = {}
    minimum = ceil(5 / args.stride)
    for family, params in build_grid(bench.models):
        outputs = {c: bench.predictions(c, family, params) for c in bench.dev}
        for confirm in (minimum, minimum + 1):
            per_clip = {c: bench.measure(family, params, confirm, [c], precomputed=outputs) for c in bench.dev}
            candidates.setdefault(family, []).append((params, confirm, per_clip))
    for family, specs in candidates.items():
        ordered = sorted(specs, key=lambda x: rank(x[2].values()))
        for params, confirm, scores in ordered:
            missed, false, frame_missed = rank(scores.values())
            grid.append(dict(family=family, params=repr(params), confirm=confirm,
                             events_missed=missed, false_alarms=false, violation_frame_fn=frame_missed))
        params, confirm, _ = ordered[0]
        winners[family] = (params, confirm)
        for held in bench.dev:
            p, c, data = min(specs, key=lambda x: rank(r for name, r in x[2].items() if name != held))
            folds.append(dict(family=family, clip=held, params=repr(p), confirm=c, **data[held]))
        for group, clips in (("DEV", bench.dev), ("TEST", bench.test),
                             *((c, [c]) for c in bench.clips)):
            for i, item in [(None, "all"), *enumerate(ITEMS)]:
                results.append(dict(family=family, group=group, item=item, params=repr(params), confirm=confirm,
                                    **bench.measure(family, params, confirm, clips, item=i)))
        print(f"{family}: {params}, confirmation {confirm}", flush=True)

    save_rows(grid, args.out / "dev_grid.csv")
    save_rows(folds, args.out / "dev_folds.csv")
    save_rows(results, args.out / "metrics.csv")
    (args.out / "selected.json").write_text(json.dumps(winners, indent=2), encoding="utf-8")
    print(f"Compared {len(grid)} combinations on DEV", flush=True)


if __name__ == "__main__":
    main()
