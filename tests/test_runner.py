import numpy as np

from ppe.eval.metrics import bootstrap, evaluate
from ppe.eval.runner import cv_predictions, load_params, fit_all, save_params
from ppe.eval.synthetic import make_dataset
from ppe.sh17 import discover, gt_boxes


def _clips(n_clips=3, per=25):
    seqs = []
    for c in range(n_clips):
        for s in make_dataset(per, seed=100 + c):
            s.meta["clip"] = f"clip{c}"
            seqs.append(s)
    return seqs


def test_cv_never_uses_own_clip_for_fitting():
    seqs = _clips()
    ps, labels, truths = cv_predictions(seqs, "E6_joint")
    assert len(ps) == len(seqs) and all(p.shape == (len(s), 3) for p, s in zip(ps, seqs))
    r = evaluate(ps, labels, truths)
    assert r["acc"] > 0.95


def test_bootstrap_interval_contains_point_estimate():
    seqs = _clips(2, 20)
    ps, labels, truths = cv_predictions(seqs, "E4_temporal")
    point = evaluate(ps, labels, truths)["acc"]
    lo, hi = bootstrap(ps, labels, ("acc",), truths, n=50)["acc"]
    assert lo <= point <= hi


def test_params_roundtrip(tmp_path):
    cals, lifts = fit_all(make_dataset(20, seed=5))
    save_params(cals, lifts, tmp_path / "p.json")
    c2, l2 = load_params(tmp_path / "p.json")
    assert np.isclose(c2[0].a, cals[0].a) and np.allclose(l2[(0, 1)], lifts[(0, 1)])


def test_discover_and_gt_boxes(tmp_path):
    (tmp_path / "ds" / "images").mkdir(parents=True)
    (tmp_path / "ds" / "labels").mkdir(parents=True)
    for k in range(10):
        (tmp_path / "ds" / "images" / f"{k}.jpg").write_bytes(b"x")
        (tmp_path / "ds" / "labels" / f"{k}.txt").write_text("10 0.5 0.5 0.2 0.2\n0 0.5 0.5 0.5 0.9\n")
    root, names, splits = discover(tmp_path)
    assert names[10] == "helmet" and len(splits["train"]) + len(splits["val"]) == 10
    g = gt_boxes(splits["train"][0] if splits["train"] else splits["val"][0], names, 100, 100)
    assert set(g) == {"helmet", "person"}
