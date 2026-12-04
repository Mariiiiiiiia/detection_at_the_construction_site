"""Fit calibrators and cross-item coupling from *labeled* sequences (.npz).

Usage:
  python scripts/fit_params.py --labeled seq/clipA_labeled.npz seq/clipB_labeled.npz --out results/params.json
Frames with label -1 (not annotated) are ignored. Fit on training clips only,
never on the clips used for the final evaluation.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ppe.eval.runner import fit_all, fit_all_neg, has_neg, save_params  # noqa: E402
from ppe.io import load_sequences  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labeled", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kappa", type=float, default=1.0, help="shrink the coupling towards independence (0 = off)")
    a = ap.parse_args()
    seqs = [s for f in a.labeled for s in load_sequences(f)]
    assert all(s.label is not None for s in seqs), "sequences must be labeled"
    cals, lifts = fit_all(seqs, a.kappa)
    cals_neg = fit_all_neg(seqs, a.kappa)[0] if has_neg(seqs) else None
    save_params(cals, lifts, a.out, cals_neg)
    print(f"fitted on {len(seqs)} tracks, {sum(len(s) for s in seqs)} frames -> {a.out}")
    for i, c in enumerate(cals):
        print(" calibrator", i, c)
    if cals_neg:
        for i, c in enumerate(cals_neg):
            print(" calibrator(+bare part)", i, c)


if __name__ == "__main__":
    main()
