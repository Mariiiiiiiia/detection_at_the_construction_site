"""End-to-end demo: video -> annotated video + alarms.

Usage:
  python scripts/run_video.py --video clip.mp4 --out out.mp4 [--params results/params.json]
  python scripts/run_video.py --sequences seq/clip.npz --video clip.mp4 --out out.mp4   # skip models
  python scripts/run_video.py --video clip.mp4 --out out.mp4 --detector ... --crop-model ... --postprocess E21_crop_logit_veto
  python scripts/run_video.py --video clip.mp4 --out out.mp4 --detector ... --reviewer-detector ... --crop-model ... --postprocess E21_crop_logit_veto
"""
import argparse
from dataclasses import replace
from math import ceil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ppe.association import associate  # noqa: E402
from ppe.config import fusion_config, load_yaml  # noqa: E402
from ppe.eval.runner import load_params, load_params_neg  # noqa: E402
from ppe.fusion import alarms  # noqa: E402
from ppe.fusion.baselines import TRACK_METHODS  # noqa: E402
from ppe.fusion.crop_veto import apply_crop_logit_veto, track_crop_logit_veto  # noqa: E402
from ppe.fusion.detector_review import review_decisions  # noqa: E402
from ppe.fusion.ensemble import track_ensemble  # noqa: E402
from ppe.io import load_sequences, save_sequences  # noqa: E402
from ppe.pipeline import SequenceBuilder, fuse, iter_frames  # noqa: E402
from ppe.schema import ITEMS  # noqa: E402
from ppe.track import make_tracker  # noqa: E402
from ppe.viz import render_video  # noqa: E402


def _video_info(video_path):
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return fps, total


def _extract_with_progress(video_path, frontend, reviewer_detector=None, stride=1, max_frames=None, min_len=10):
    """Run pose, tracker, crops once and primary (+ optional reviewer) detector with progress logging."""
    _, total_raw = _video_info(video_path)
    est_total = min(max_frames, ceil(total_raw / stride)) if (max_frames and total_raw) else (
        max_frames or (ceil(total_raw / stride) if total_raw else 0)
    )
    primary_builder = SequenceBuilder(min_len)
    reviewer_builder = SequenceBuilder(min_len) if reviewer_detector is not None else None
    t0 = time.monotonic()
    processed = 0
    for k, frame in iter_frames(video_path, stride, max_frames):
        h, w = frame.shape[:2]
        persons, obs_primary = frontend.process(frame)
        idx = k // stride
        primary_builder.add(idx, persons, obs_primary)
        if reviewer_detector is not None:
            obs_reviewer = associate(persons, reviewer_detector(frame), w, h)
            for o_p, o_r in zip(obs_primary, obs_reviewer):
                for i in range(len(ITEMS)):
                    o_r[i].crop = o_p[i].crop
            reviewer_builder.add(idx, persons, obs_reviewer)
        processed += 1
        if processed == 1 or processed % 25 == 0 or (est_total and processed == est_total):
            elapsed = time.monotonic() - t0
            rate = processed / max(elapsed, 1e-6)
            eta = (est_total - processed) / rate if (est_total and rate > 0) else 0.0
            total_s = str(est_total) if est_total else "?"
            print(f"[{processed}/{total_s}] {elapsed:.1f}s elapsed ({rate:.2f} fps, ETA {eta:.0f}s)", flush=True)
    primary_seqs = primary_builder.build()
    reviewer_seqs = reviewer_builder.build() if reviewer_builder is not None else None
    return primary_seqs, reviewer_seqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--params", help="calibrators + coupling json from fit_params.py")
    ap.add_argument("--sequences", help="precomputed .npz from extract_sequences.py")
    ap.add_argument("--detector")
    ap.add_argument("--reviewer-detector", help="optional second detector (e.g. RT-DETR) for review_and_rescue")
    ap.add_argument("--reviewer-arch", default="rtdetr", choices=("yolo", "rtdetr"))
    ap.add_argument("--pose")
    ap.add_argument("--device")
    ap.add_argument("--tracker", default="bytetrack", choices=("bytetrack", "iou"),
                    help="person tracker: Kalman+ByteTrack (default) or zero-dependency IoU")
    ap.add_argument("--imgsz", type=int, help="override model inference image size")
    ap.add_argument("--stride", type=int, help="override video frame stride")
    ap.add_argument("--crop-model", help="crop_head.npz from notebook 10: fuse DINOv2 crop evidence with the detector")
    ap.add_argument("--postprocess", choices=TRACK_METHODS, help="use a causal per-worker filter")
    ap.add_argument("--max-frames", type=int)
    a = ap.parse_args()

    cfg = load_yaml(a.config)
    if a.imgsz:
        cfg.setdefault("models", {})["imgsz"] = a.imgsz
    stride = a.stride or cfg.get("video", {}).get("stride", 1)
    min_track_len = max(1, ceil(cfg.get("video", {}).get("min_track_len", 10) / stride))
    crop_path = a.crop_model or cfg.get("models", {}).get("crop_model")
    if a.postprocess in ("E20_track_ensemble", "E21_crop_logit_veto") and not (a.sequences or crop_path):
        ap.error(f"{a.postprocess} on fresh video needs --crop-model to extract crop scores")

    reviewer_seqs = None
    if a.sequences:
        seqs = load_sequences(a.sequences)
    else:
        from extract_sequences import build_frontend  # lazy: needs ultralytics

        fps, _ = _video_info(a.video)
        fe = build_frontend(cfg, a.detector, a.pose, a.device, a.crop_model)
        fe.tracker = make_tracker(a.tracker, frame_rate=max(1, int(round(fps / stride))))
        rev_det = None
        if a.reviewer_detector:
            from ppe.detect import PPEDetector

            m_cfg = cfg["models"]
            rev_det = PPEDetector(
                a.reviewer_detector, conf=m_cfg.get("det_conf", 0.05),
                imgsz=m_cfg.get("imgsz", 960), device=a.device, architecture=a.reviewer_arch,
            )
        seqs, reviewer_seqs = _extract_with_progress(
            a.video, fe, rev_det, stride, a.max_frames, min_track_len
        )
        save_sequences(seqs, Path(a.out).with_suffix(".npz"), a.video)
        if reviewer_seqs is not None:
            save_sequences(reviewer_seqs, Path(a.out).with_name(Path(a.out).stem + "_reviewer.npz"), a.video)

    cals, lifts = load_params(a.params) if a.params else (None, None)
    fcfg = fusion_config(cfg.get("fusion", {}))
    if fcfg.use_neg:  # bare head / hand evidence needs the two-feature calibrators
        cals = (load_params_neg(a.params) if a.params else None) or cals
    crop_model = None
    if crop_path:
        from ppe.crop_head import CropModel

        crop_model, fcfg = CropModel.load(crop_path), fcfg.with_(use_crop=True)

    if reviewer_seqs is not None:
        posts = []
        for s_p, s_r in zip(seqs, reviewer_seqs):
            p_bin = replace(s_p, det_conf=(s_p.det_conf > 0.4).astype(float))
            r_bin = replace(s_r, det_conf=(s_r.det_conf > 0.4).astype(float))
            base = review_decisions(
                track_ensemble(p_bin, sample_stride=stride),
                track_ensemble(r_bin, sample_stride=stride),
                max_wait=max(1, ceil(10 / stride)),
                rescue_run=max(1, ceil(10 / stride)),
            )
            if a.postprocess == "E21_crop_logit_veto":
                base = apply_crop_logit_veto(
                    base, s_p, sample_stride=stride,
                    veto_hi=(0.85, 0.80, 1.1), veto_lo=(0.65, 0.60, 1.1),
                )
            posts.append(base)
    elif a.postprocess == "E20_track_ensemble":
        posts = [track_ensemble(s, sample_stride=stride) for s in seqs]
    elif a.postprocess == "E21_crop_logit_veto":
        posts = [track_crop_logit_veto(s, sample_stride=stride) for s in seqs]
    elif a.postprocess:
        posts = [TRACK_METHODS[a.postprocess](s) for s in seqs]
    else:
        posts = fuse(seqs, fcfg, cals, lifts, crop_model)

    render_video(a.video, a.out, seqs, posts, fcfg.tau_decide, stride)

    al = cfg.get("alarm", {})
    min_frames = max(1, ceil(al.get("min_frames", 5) / stride))
    for s, p in zip(seqs, posts):
        for i, st, en in alarms(p, al.get("tau", 0.9), min_frames):
            issued = s.frames[st + min_frames - 1] * stride
            print(f"worker #{s.track_id}: {ITEMS[i]} missing, alarm at frame {issued}, "
                  f"interval {s.frames[st] * stride}..{s.frames[en] * stride}")
    print("saved", a.out)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
