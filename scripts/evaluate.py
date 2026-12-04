"""Ablation table on labeled test sequences.

Usage:
  python scripts/evaluate.py --train seq/a_labeled.npz seq/b_labeled.npz --test seq/c_labeled.npz --out results/real_ablation.csv
If --params is given, calibrators/couplings are loaded instead of fitted on --train.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ppe.eval.metrics import evaluate  # noqa: E402
from ppe.eval.runner import fit_all, load_params, load_params_neg, run_ablation, save_rows  # noqa: E402
from ppe.fusion.baselines import CROP_METHODS, METHOD_NAMES, run_method, uses_neg  # noqa: E402
from ppe.io import load_sequences  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="*", default=[])
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--params")
    ap.add_argument("--out", default="results/real_ablation.csv")
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--causal-alarms", action="store_true", help="score alarms from their confirmation frame")
    ap.add_argument("--crop-model", help="crop_head.npz: also evaluate E11 (needs test sequences extracted with --crop-model)")
    a = ap.parse_args()
    test = [s for f in a.test for s in load_sequences(f)]
    if a.params:
        cals, lifts = load_params(a.params)
        cals_neg = load_params_neg(a.params)
        rows = []
        for m in METHOD_NAMES:
            if uses_neg(m) and cals_neg is None:
                continue
            ps = [run_method(m, s, cals_neg if uses_neg(m) else cals, lifts) for s in test]
            rows.append({"method": m, **evaluate(ps, [s.label for s in test], causal_alarms=a.causal_alarms)})
    else:
        train = [s for f in a.train for s in load_sequences(f)]
        rows = run_ablation(train, test, kappa=a.kappa, causal_alarms=a.causal_alarms)
    if a.crop_model:
        from ppe.crop_head import CropModel

        cm = CropModel.load(a.crop_model)
        for m in CROP_METHODS:
            ps = [run_method(m, s, crop_model=cm) for s in test]
            rows.append({"method": m, **evaluate(ps, [s.label for s in test], causal_alarms=a.causal_alarms)})
    save_rows(rows, a.out)
    for r in rows:
        print(r["method"].ljust(18), " ".join(f"{k}={v:.3f}" for k, v in r.items() if isinstance(v, float)))


if __name__ == "__main__":
    main()
