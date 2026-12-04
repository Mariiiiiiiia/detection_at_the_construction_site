"""Re-run detectors on identical sampled video frames and fixed annotated tracks."""

import argparse
from dataclasses import replace
import json
from math import ceil
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import time
import zipfile

import numpy as np
from scipy.optimize import linear_sum_assignment

from compare_video_postprocessing import load_clips
from ppe.association import associate
from ppe.detect import PPEDetector, PoseEstimator
from ppe.eval.metrics import evaluate
from ppe.eval.runner import save_rows
from ppe.fusion.decision import alarms, segments
from ppe.fusion.ensemble import track_ensemble
from ppe.fusion.smoothing import track_ema, track_visibility_window, track_window
from ppe.io import load_sequences, save_sequences
from ppe.pipeline import iter_frames
from ppe.schema import ITEMS, NOT_WORN, PersonObs
from ppe.track import iou_matrix


def video_frames(archive, clip, stride, max_frames):
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory() as tmp:
        member = next(n for n in z.namelist() if PurePosixPath(n).parent.name == "videos"
                      and PurePosixPath(n).name == f"{clip}.mp4")
        path = Path(tmp) / f"{clip}.mp4"
        with z.open(member) as source, path.open("wb") as target:
            shutil.copyfileobj(source, target)
        yield from iter_frames(path, stride, max_frames)


def sampled_sequences(seqs, stride, max_frames):
    sampled = []
    for seq in seqs:
        keep = seq.frames % stride == 0
        if max_frames:
            keep &= seq.frames < max_frames * stride
        if keep.any():
            sampled.append(replace(
                seq, frames=seq.frames[keep] // stride, det_conf=seq.det_conf[keep], vis=seq.vis[keep],
                geom=seq.geom[keep], label=seq.label[keep], truth=None,
                neg_conf=None if seq.neg_conf is None else seq.neg_conf[keep],
                crop_p=None if seq.crop_p is None else seq.crop_p[keep],
                meta={**seq.meta, "boxes": seq.meta["boxes"][keep]},
            ))
    return sampled


def cache_pose(archive, clip, path, pose, stride, limit):
    offsets, boxes, keypoints = [0], [], []
    start = time.monotonic()
    for _, frame in video_frames(archive, clip, stride, limit):
        people = pose(frame)
        boxes.extend(p.bbox for p in people)
        keypoints.extend(p.kpts for p in people)
        offsets.append(len(boxes))
    np.savez_compressed(path, offsets=offsets, boxes=np.asarray(boxes).reshape(-1, 4),
                        keypoints=np.asarray(keypoints).reshape(-1, 17, 3))
    print(f"pose {clip}: {len(offsets)-1} sampled frames in {time.monotonic()-start:.1f}s", flush=True)


def predict(archive, clip, seqs, cached_pose, detector, stride, limit):
    rows_by_sample = {}
    output = [replace(s, det_conf=np.zeros_like(s.det_conf), vis=np.zeros_like(s.vis),
                      geom=np.ones_like(s.geom), neg_conf=np.zeros_like(s.det_conf)) for s in seqs]
    matched = [np.zeros(len(s), bool) for s in seqs]
    for key, seq in enumerate(seqs):
        for row, (idx, box) in enumerate(zip(seq.frames, seq.meta["boxes"])):
            if np.isfinite(box).all():
                rows_by_sample.setdefault(idx, []).append((key, row, box))
    start = time.monotonic()
    with np.load(cached_pose, allow_pickle=False) as cache:
        offsets, boxes, kpts = (cache[k] for k in ("offsets", "boxes", "keypoints"))
        for frame_num, frame in video_frames(archive, clip, stride, limit):
            i = frame_num // stride
            targets = rows_by_sample.get(i)
            begin, end = offsets[i:i + 2]
            if not targets or begin == end:
                continue
            poses = [PersonObs(box, kp) for box, kp in zip(boxes[begin:end], kpts[begin:end])]
            overlap = iou_matrix(np.array([box for _, _, box in targets]), boxes[begin:end])
            gt_ids, pose_ids = linear_sum_assignment(-overlap)
            pairs = [(r, c) for r, c in zip(gt_ids, pose_ids) if overlap[r, c] >= .30]
            if not pairs:
                continue
            h, w = frame.shape[:2]
            obs = associate(poses, detector(frame), w, h)
            for r, c in pairs:
                key, row, _ = targets[r]
                matched[key][row] = True
                for item, o in enumerate(obs[c]):
                    output[key].det_conf[row, item] = o.conf
                    output[key].vis[row, item] = o.vis
                    output[key].geom[row, item] = o.geom
                    output[key].neg_conf[row, item] = o.neg
    print(f"detector {clip}: {sum(map(np.count_nonzero, matched))}/{sum(map(len, seqs))} track frames matched,"
          f" {time.monotonic()-start:.1f}s", flush=True)
    return output, matched


def score_original_events(seqs, decisions, references, stride, min_run, items):
    """Keep the original event intact even when sampled pose rows are missing."""
    events = detected = new_alarms = unscorable = 0
    for seq, score, original in zip(seqs, decisions, references, strict=True):
        source_frames = seq.frames * stride
        confirmed = [(i, s + min_run - 1, e) for i, s, e in alarms(score, min_frames=min_run)]
        for item in items:
            for start, end in segments(original.label[:, item] == NOT_WORN):
                if end - start + 1 < 5:
                    continue
                first, last = original.frames[[start, end]]
                valid = (source_frames >= first) & (source_frames <= last) & (seq.label[:, item] >= 0)
                events += 1
                if not valid.any():
                    unscorable += 1
                    continue
                if any(i == item and valid[a:b + 1].any() for i, a, b in confirmed):
                    detected += 1
                if any(i == item and first <= source_frames[a] <= last for i, a, _ in confirmed):
                    new_alarms += 1
    return dict(original_events=events, original_events_unscorable=unscorable,
                original_events_detected=detected, original_events_missed=events - detected,
                original_events_with_alarm_start_inside=new_alarms)


def ensemble_with_bare(seq, stride):
    smoothed = track_ensemble(seq, sample_stride=stride)
    if seq.neg_conf is None:
        return smoothed
    return np.where(seq.neg_conf >= .5, 0., smoothed)


def postprocessing_rules(stride):
    return dict((
        ("frame", lambda s: (s.det_conf > .5).astype(float)),
        ("window", lambda s: track_window(s, window=ceil(30 / stride))),
        ("ema", lambda s: track_ema(s, alpha=1 - .97 ** stride)),
        ("visible_window", lambda s: track_visibility_window(s, window=ceil(45 / stride))),
        ("ensemble", lambda s: track_ensemble(s, sample_stride=stride)),
        ("ensemble_with_bare", lambda s: ensemble_with_bare(s, stride)),
    ))


def apply_trial(seq, transform, threshold):
    votes = (seq.det_conf > threshold).astype(float)
    return np.where(seq.label >= 0, transform(replace(seq, det_conf=votes)), .5)


def evaluate_model(model, by_clip, stride, original_clips):
    """Choose one rule on DEV and retain all candidates as an ablation."""
    rows = []
    min_event = ceil(5 / stride)
    for (method, transform), threshold in ((rule, t) for rule in postprocessing_rules(stride).items()
                                           for t in (.4, .5, .6)):
        scores_by_clip = {
            name: [apply_trial(s, transform, threshold) for s in seqs]
            for name, seqs in by_clip.items()
        }
        for name, clips in [("DEV", list(by_clip)[:6]), ("TEST", list(by_clip)[6:]),
                            *((c, [c]) for c in by_clip)]:
            if not clips:
                continue
            seqs = [s for c in clips for s in by_clip[c]]
            if not seqs:
                continue
            decisions = [d for c in clips for d in scores_by_clip[c]]
            original_maps = {c: {s.track_id: s for s in original_clips[c]} for c in clips}
            references = [original_maps[c][s.track_id] for c in clips for s in by_clip[c]]
            for item, sl in [("all", slice(None)), *[(x, slice(i, i + 1)) for i, x in enumerate(ITEMS)]]:
                labels = [s.label[:, sl] for s in seqs]
                items = range(len(ITEMS)) if item == "all" else (sl.start,)
                for min_run in (min_event, min_event + 1, min_event + 2):
                    score = evaluate([d[:, sl] for d in decisions], labels, min_frames=min_run,
                                     min_event=min_event, causal_alarms=True)
                    original = score_original_events(seqs, decisions, references, stride, min_run, items)
                    rows.append(dict(model=model, group=name, method=method, threshold=threshold,
                                     alarm_samples=min_run, item=item, **score, **original))
    dev = [r for r in rows if r["group"] == "DEV" and r["item"] == "all"]
    winner = min(dev, key=lambda r: (r["original_events_missed"], r["false_alarms"], r["violation_frame_fn"]))
    for row in rows:
        row["selected_on_dev"] = all(row[key] == winner[key] for key in ("method", "threshold", "alarm_samples"))
    return rows


def dev_clip_selection(rows, dev_clips):
    """Audit the parameter choice on each held-out DEV clip."""
    audit = []
    for model in dict.fromkeys(r["model"] for r in rows):
        options = {}
        for row in rows:
            if row["model"] == model and row["item"] == "all" and row["group"] in dev_clips:
                options.setdefault((row["method"], row["threshold"], row["alarm_samples"]), {})[row["group"]] = row
        for clip in dev_clips:
            def rank(option):
                return tuple(sum(r[key] for name, r in option.items() if name != clip)
                             for key in ("original_events_missed", "false_alarms", "violation_frame_fn"))

            winner = min(options.values(), key=rank)
            audit.append(winner[clip])
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--pose", type=Path, required=True)
    parser.add_argument("--model", action="append", nargs=3, required=True, metavar=("NAME", "ARCH", "PT"))
    parser.add_argument("--out", type=Path, default=Path("results/detector_cpu"))
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--clip", action="append")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--reuse", action="store_true", help="reuse completed NPZs with the same run settings")
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be positive")
    manifest_path = args.out / "run_manifest.json"
    if args.reuse and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (manifest["sample_stride"], manifest["imgsz"]) != (args.stride, args.imgsz):
            parser.error("--reuse requires the stride and image size recorded in the run manifest")
    import torch

    torch.set_num_threads(args.threads)
    original_clips = {name: seqs for name, seqs in load_clips(args.archive).items()
                      if not args.clip or name in args.clip}
    clips = {name: sampled_sequences(seqs, args.stride, args.max_frames)
             for name, seqs in original_clips.items()}
    if not clips:
        parser.error("no matching clips")
    cache_dir = args.out / f"pose_s{args.stride}_r{args.imgsz}_n{args.max_frames or 'all'}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    pose = PoseEstimator(str(args.pose), imgsz=args.imgsz, device="cpu")
    for name in clips:
        path = cache_dir / f"{name}.npz"
        if not path.exists():
            cache_pose(args.archive, name, path, pose, args.stride, args.max_frames)
    del pose
    metrics = []
    for model, architecture, weights in args.model:
        print(f"Starting {model} ({architecture}) on CPU", flush=True)
        detector = None
        measured, archived = {}, {}
        for name, seqs in clips.items():
            saved = args.out / model / f"{name}.npz"
            if args.reuse and saved.exists():
                measured[name] = load_sequences(saved)
                pairs = list(zip(seqs, measured[name], strict=True))
                if any(s.track_id != p.track_id or not np.array_equal(s.frames, p.frames) for s, p in pairs):
                    parser.error(f"cached frames in {saved} differ from requested frames")
                archived[name] = [replace(s, label=p.label) for s, p in pairs]
                continue
            if detector is None:
                detector = PPEDetector(weights, imgsz=args.imgsz, device="cpu", architecture=architecture)
            predictions, matched = predict(args.archive, name, seqs, cache_dir / f"{name}.npz",
                                          detector, args.stride, args.max_frames)
            measured[name] = [replace(s, label=np.where(mask[:, None], s.label, -1))
                              for s, mask in zip(predictions, matched)]
            archived[name] = [replace(s, label=np.where(mask[:, None], s.label, -1))
                              for s, mask in zip(seqs, matched)]
            save_sequences(measured[name], saved, video=name)
        if not metrics:
            metrics.extend(evaluate_model("archive_sampled", archived, args.stride, original_clips))
        metrics.extend(evaluate_model(model, measured, args.stride, original_clips))
        save_rows(metrics, args.out / "metrics.csv")
        save_rows(dev_clip_selection(metrics, list(clips)[:6]), args.out / "dev_folds.csv")
        del detector


if __name__ == "__main__":
    main()
