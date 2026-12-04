"""Sanity-check ablations on synthetic tracks -> results/synthetic_*.csv

Usage: python scripts/synthetic_ablation.py [--n 200]
The numbers only test the mechanics; they depend on the generator's assumptions.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ppe.eval.metrics import evaluate  # noqa: E402
from ppe.eval.runner import fit_all, run_ablation, save_rows  # noqa: E402
from ppe.eval.synthetic import make_dataset  # noqa: E402
from ppe.fusion.baselines import BASE, run_method  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)

    tr, va, te = (make_dataset(a.n, seed=s) for s in (1, 3, 2))

    # main table (lam fixed from the validation sweep below)
    save_rows(run_ablation(tr, te), out / "synthetic_ablation.csv")

    # lambda / cap sweep on the validation split
    cals, lifts = fit_all(tr)
    rows = []
    for lam in (0.0, 0.05, 0.1, 0.2, 0.5, 1.0):
        for cap in (0.25, 1.0):
            cfg = BASE.with_(lam=lam, cap=cap)
            ps = [run_method("E6_joint", s, cals, lifts, cfg) for s in va]
            rows.append({"lam": lam, "cap": cap,
                         **evaluate(ps, [s.label for s in va], [s.truth for s in va])})
    save_rows(rows, out / "synthetic_sweep_lam.csv")

    # does coupling help only when items are correlated?
    rows = []
    for corr in (0.0, 0.5, 1.0):
        trc, tec = make_dataset(a.n, seed=11, corr=corr), make_dataset(a.n, seed=12, corr=corr)
        rows += run_ablation(trc, tec, ["E4_temporal", "E6_joint"], extra={"corr": corr})
    save_rows(rows, out / "synthetic_sweep_corr.csv")

    # occlusion difficulty: does fusion degrade gracefully?
    rows = []
    for k in (0.5, 1.0, 2.0):
        occ = tuple(k * x for x in (0.012, 0.004, 0.015))
        trc, tec = make_dataset(a.n, seed=21, occ_rate=occ), make_dataset(a.n, seed=22, occ_rate=occ)
        rows += run_ablation(trc, tec, ["E0_raw", "E2_ema", "E4_temporal", "E6_joint"],
                             extra={"occlusion_x": k})
    save_rows(rows, out / "synthetic_sweep_occlusion.csv")
    print("written to", out)


if __name__ == "__main__":
    main()
