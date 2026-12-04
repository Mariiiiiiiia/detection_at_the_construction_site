"""Reproduce E21 (logit-space Platt-recalibrated hysteretic crop veto) on 25fps and cpu_stride5."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from compare_cpu_detector_mixes import Bench  # noqa: E402
from compare_video_postprocessing import evaluate_slices, load_clips  # noqa: E402
from ppe.eval.runner import save_rows  # noqa: E402
from ppe.fusion.crop_veto import CropLogitCalibrator, apply_crop_logit_veto, track_crop_logit_veto  # noqa: E402
from ppe.fusion.ensemble import track_ensemble  # noqa: E402
from ppe.fusion.smoothing import track_ema  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--cpu-dir", type=Path, default=Path("results/detector_cpu_s5"))
    ap.add_argument("--out", type=Path, default=Path("results/crop_logit_veto"))
    args = ap.parse_args()

    rows = []

    # 1. 25 fps tracks
    clips = load_clips(args.archive)
    dev_names = list(clips)[:6]
    test_names = list(clips)[6:]
    dev_seqs = [s for n in dev_names for s in clips[n]]
    test_seqs = [s for n in test_names for s in clips[n]]

    loco_cal = {
        held: CropLogitCalibrator.fit([s for n in dev_names if n != held for s in clips[n]])
        for held in dev_names
    }
    dev_cal = CropLogitCalibrator.fit(dev_seqs)

    for method, fn_loco, fn_test in [
        ("E14_track_ema", lambda s, _c: track_ema(s), lambda s: track_ema(s)),
        ("E20_track_ensemble", lambda s, _c: track_ensemble(s), lambda s: track_ensemble(s)),
        ("E21_crop_logit_veto_095_080",
         lambda s, c: track_crop_logit_veto(s, calibrator=loco_cal[c], veto_hi=(0.95, 0.80, 1.1), veto_lo=(0.75, 0.60, 1.1)),
         lambda s: track_crop_logit_veto(s, calibrator=dev_cal, veto_hi=(0.95, 0.80, 1.1), veto_lo=(0.75, 0.60, 1.1))),
        ("E21_crop_logit_veto_085_080",
         lambda s, c: track_crop_logit_veto(s, calibrator=loco_cal[c], veto_hi=(0.85, 0.80, 1.1), veto_lo=(0.65, 0.60, 1.1)),
         lambda s: track_crop_logit_veto(s, calibrator=dev_cal, veto_hi=(0.85, 0.80, 1.1), veto_lo=(0.65, 0.60, 1.1))),
    ]:
        loco_scores = [fn_loco(s, n) for n in dev_names for s in clips[n]]
        for r in evaluate_slices(method, "DEV_LOCO", dev_seqs, loco_scores):
            rows.append({"protocol": "video_25fps", **r})
        test_scores = [fn_test(s) for s in test_seqs]
        for r in evaluate_slices(method, "TEST", test_seqs, test_scores):
            rows.append({"protocol": "video_25fps", **r})

    # 2. Multi-detector CPU stride-5
    if args.cpu_dir.exists():
        bench = Bench(args.cpu_dir, args.archive, 5)
        loco_s5 = {
            held: CropLogitCalibrator.fit([s for c in bench.dev if c != held for s in bench.seqs[c]["yolo07"]])
            for held in bench.dev
        }
        dev_s5 = CropLogitCalibrator.fit([s for c in bench.dev for s in bench.seqs[c]["yolo07"]])
        rr_params = ("yolo07", "rtdetr", "ensemble", 0.4, 2, 2, False)

        for group, split_clips, cal_map in [
            ("DEV_LOCO", bench.dev, loco_s5),
            ("TEST", bench.test, {c: dev_s5 for c in bench.test}),
        ]:
            m_base = bench.measure("review_and_rescue", rr_params, 1, split_clips)
            rows.append({"protocol": "cpu_stride5", "method": "review_and_rescue", "group": group, "slice": "all", **m_base})
            for label, vhi, vlo in [
                ("review_and_rescue_E21_095_080", (0.95, 0.80, 1.1), (0.75, 0.60, 1.1)),
                ("review_and_rescue_E21_085_080", (0.85, 0.80, 1.1), (0.65, 0.60, 1.1)),
            ]:
                precomp = {}
                for c in split_clips:
                    base_p = bench.predictions(c, "review_and_rescue", rr_params)
                    precomp[c] = [
                        np.where(s.label >= 0,
                                 apply_crop_logit_veto(bp, s, calibrator=cal_map[c], sample_stride=5,
                                                       veto_hi=vhi, veto_lo=vlo),
                                 0.5)
                        for s, bp in zip(bench.seqs[c]["yolo07"], base_p)
                    ]
                m = bench.measure("custom", None, 1, split_clips, precomputed=precomp)
                rows.append({"protocol": "cpu_stride5", "method": label, "group": group, "slice": "all", **m})

    save_rows(rows, args.out / "metrics.csv")
    print(f"Saved {len(rows)} rows to {args.out / 'metrics.csv'}")


if __name__ == "__main__":
    main()
