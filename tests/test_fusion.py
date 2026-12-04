import numpy as np
import pytest

from ppe.calibration import Calibrator, ece
from ppe.eval.metrics import evaluate
from ppe.eval.runner import fit_all
from ppe.eval.synthetic import make_dataset, make_sequence
from ppe.fusion import FusionConfig, alarms, decide, fit_lift, infer
from ppe.fusion.coupling import default_lift, lift_from_counts, message
from ppe.fusion.evidence import log_emission
from ppe.fusion.temporal import iid_transition, smooth, transition_matrix
from ppe.schema import NOT_WORN, UNSEEN, WORN, TrackSequence


def _seq(det, vis=None, geom=None):
    det = np.asarray(det, float)
    T = len(det)
    vis = np.ones_like(det) if vis is None else np.asarray(vis, float)
    geom = np.ones_like(det) if geom is None else np.asarray(geom, float)
    return TrackSequence(0, np.arange(T), det, vis, geom)


def test_emission_uninformative_when_invisible():
    le = log_emission(np.array([0.99, 0.01]), np.array([0.0, 0.0]))
    assert np.allclose(le[:, 0], le[:, 1])


def test_emission_informative_when_visible():
    le = log_emission(np.array([0.9]), np.array([1.0]))
    assert le[0, 0] > le[0, 1]


def test_iid_hmm_equals_per_frame_bayes():
    pi = np.array([0.5, 0.5])
    le = log_emission(np.array([0.9, 0.2, 0.6]), np.ones(3))
    post = smooth(le, iid_transition(pi), pi)
    e = np.exp(le)
    assert np.allclose(post, e / e.sum(1, keepdims=True))


def test_smoothing_fixes_single_frame_dropout():
    p = np.full(40, 0.9)
    p[20] = 0.02  # one missed frame
    le = log_emission(p, np.ones(40))
    pi = np.array([0.5, 0.5])
    iid = smooth(le, iid_transition(pi), pi)[20, 0]
    hmm = smooth(le, transition_matrix(0.98), pi)[20, 0]
    assert iid < 0.1 and hmm > 0.9


def test_state_survives_occlusion_then_forgets():
    p = np.concatenate([np.full(20, 0.95), np.full(200, 0.5)])
    vis = np.concatenate([np.ones(20), np.zeros(200)])
    post = smooth(log_emission(p, vis), transition_matrix(0.98), np.array([.5, .5]), lag=0)
    assert post[25, 0] > 0.8  # still remembers right after the occlusion
    assert abs(post[-1, 0] - 0.5) < 0.05  # and honestly forgets later


def test_lag_orderings():
    rng = np.random.default_rng(0)
    p = np.clip(rng.normal(0.7, 0.2, 60), 0.01, 0.99)
    le = log_emission(p, np.ones(60))
    A, pi = transition_matrix(0.95), np.array([.5, .5])
    full = smooth(le, A, pi)
    assert np.allclose(smooth(le, A, pi, lag=200), full)
    assert np.allclose(smooth(le, A, pi, lag=0)[-1], full[-1])


def test_lift_independent_is_one_and_correlated_is_not():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 2, 5000)
    ind = np.stack([a, rng.integers(0, 2, 5000), a], 1)
    lifts = fit_lift([ind], alpha=1.0)
    assert np.allclose(lifts[(0, 1)], 1.0, atol=0.1)
    assert lifts[(0, 2)][0, 0] > 1.8  # perfectly correlated
    shrunk = lift_from_counts(np.array([[50, 0], [0, 50]]), kappa=0.0)
    assert np.allclose(shrunk, 1.0)


def test_message_silent_when_neighbour_unsure_or_own_evidence_strong():
    lift = default_lift(0.9)[(0, 1)]
    unsure = np.tile([0.5, 0.5], (4, 1))
    assert np.allclose(message(lift, unsure, np.zeros(4)), 0)
    sure = np.tile([0.99, 0.01], (4, 1))
    weak = message(lift, sure, np.zeros(4), lam=1, cap=5)
    strong_own = message(lift, sure, np.full(4, 20.0), lam=1, cap=5)
    assert np.abs(weak).max() > 10 * np.abs(strong_own).max()
    assert np.abs(message(lift, sure, np.zeros(4), lam=1, cap=0.2)).max() <= 0.2 + 1e-9


def test_zero_coupling_equals_temporal_only():
    rng = np.random.default_rng(1)
    s = make_sequence(rng, T=120)
    a = infer(s, FusionConfig(lam=0.0))
    b = infer(s, FusionConfig(use_coupling=False))
    assert np.allclose(a, b)


def test_coupling_does_not_override_explicit_negative():
    # helmet clearly missing & visible for the whole track, vest+gloves clearly worn
    T = 80
    det = np.zeros((T, 3))
    det[:, 1:] = 0.95
    s = TrackSequence(0, np.arange(T), det, np.ones((T, 3)), np.ones((T, 3)))
    lifts = default_lift(0.9)
    p = infer(s, FusionConfig(lam=1.0, cap=1.0), None, lifts)
    assert p[:, 0].max() < 0.2  # helmet stays "not worn"


def test_coupling_helps_when_hidden_and_correlated():
    tr = make_dataset(120, seed=11)
    te = make_dataset(120, seed=12)
    cals, lifts = fit_all(tr)
    base = FusionConfig(lam=0.0)
    coup = FusionConfig(lam=0.1)
    def hid(cfg):
        ps = [infer(s, cfg, cals, lifts) for s in te]
        return evaluate(ps, [s.label for s in te], [s.truth for s in te])
    h0, h1 = hid(base), hid(coup)
    assert h1["hidden_acc"] > h0["hidden_acc"] + 0.03
    assert h1["acc"] > h0["acc"] - 0.01  # no visible-frame penalty


def test_coupling_harmless_when_items_independent():
    tr = make_dataset(120, seed=21, corr=0.0)
    te = make_dataset(120, seed=22, corr=0.0)
    cals, lifts = fit_all(tr)  # fitted lift ~ 1 -> nothing to exploit
    def run(lam):
        ps = [infer(s, FusionConfig(lam=lam), cals, lifts) for s in te]
        return evaluate(ps, [s.label for s in te], [s.truth for s in te])
    r0, r1 = run(0.0), run(0.1)
    assert abs(r1["acc"] - r0["acc"]) < 0.01
    assert abs(r1["hidden_acc"] - r0["hidden_acc"]) < 0.03


def test_calibrator_fixes_overconfidence():
    rng = np.random.default_rng(0)
    conf = rng.uniform(0.05, 0.99, 4000)
    y = (rng.random(4000) < 0.5 * conf + 0.25).astype(float)  # true P is flatter than conf
    cal = Calibrator.fit(conf, y)
    assert ece(cal(conf), y) < ece(conf, y)
    assert cal(np.array([0.0]))[0] == cal.p_none


def test_decide_and_alarms():
    p = np.array([[0.99, 0.5, 0.01]] * 6)
    d = decide(p, 0.9)
    assert list(d[0]) == [WORN, UNSEEN, NOT_WORN]
    al = alarms(p, 0.9, 5)
    assert al == [(2, 0, 5)]


def test_metrics_perfect_prediction():
    s = make_dataset(5, seed=3)
    ps = [np.where(x.label == WORN, 1.0, np.where(x.label == NOT_WORN, 0.0, 0.5)) for x in s]
    r = evaluate(ps, [x.label for x in s])
    assert r["acc"] == 1.0 and r["false_ok"] == 0.0 and r["unseen_abstain"] == 1.0


# ---- bare head / bare hand evidence (use_neg, Calibrator2)

def test_calibrator2_learns_that_bare_part_means_not_worn():
    from ppe.calibration import Calibrator2
    rng = np.random.default_rng(0)
    n = 4000
    worn = rng.random(n) < 0.5
    conf = np.where(worn, rng.beta(4, 2, n), np.where(rng.random(n) < 0.15, rng.beta(2, 4, n), 0.0))
    neg = np.where(~worn & (rng.random(n) < 0.7), rng.beta(5, 2, n), 0.0)  # bare part found on 70% of bare frames
    cal = Calibrator2.fit(conf, neg, worn.astype(float))
    assert cal.a2 < -0.3  # confident bare part pushes towards "not worn"
    assert cal(np.array([0.0]), np.array([0.9]))[0] < cal(np.array([0.0]), np.array([0.0]))[0]


def test_use_neg_changes_nothing_without_neg_data():
    rng = np.random.default_rng(1)
    s = make_sequence(rng, T=100)
    s.neg_conf = None
    a = infer(s, FusionConfig(use_neg=True))
    b = infer(s, FusionConfig(use_neg=False))
    assert np.allclose(a, b)


def test_neg_evidence_helps_on_synthetic():
    from ppe.eval.runner import fit_all, fit_all_neg
    tr, te = make_dataset(120, seed=31), make_dataset(120, seed=32)
    cals, lifts = fit_all(tr)
    cals_neg, _ = fit_all_neg(tr)
    base = [infer(s, FusionConfig(), cals, lifts) for s in te]
    neg = [infer(s, FusionConfig(use_neg=True), cals_neg, lifts) for s in te]
    r0 = evaluate(base, [s.label for s in te])
    r1 = evaluate(neg, [s.label for s in te])
    assert r1["false_ok"] <= r0["false_ok"] + 1e-3 and r1["acc"] >= r0["acc"] - 1e-3
    assert r1["viol_recall"] >= r0["viol_recall"] - 1e-3


def test_params_roundtrip_with_neg(tmp_path):
    from ppe.eval.runner import fit_all, fit_all_neg, load_params, load_params_neg, save_params
    tr = make_dataset(40, seed=5)
    cals, lifts = fit_all(tr)
    cn, _ = fit_all_neg(tr)
    save_params(cals, lifts, tmp_path / "p.json", cn)
    c2, l2 = load_params(tmp_path / "p.json")
    cn2 = load_params_neg(tmp_path / "p.json")
    assert np.isclose(cn2[0].a2, cn[0].a2)
    save_params(cals, lifts, tmp_path / "q.json")
    assert load_params_neg(tmp_path / "q.json") is None


def test_calibrator_all_detections_positive_is_not_the_identity():
    rng = np.random.default_rng(0)
    conf = np.where(rng.random(400) < 0.8, rng.beta(5, 2, 400), 0.0)
    worn = np.where(conf > 0, 1.0, (rng.random(400) < 0.3).astype(float))   # every detection is a positive
    cal = Calibrator.fit(conf, worn)
    assert cal.b > 0.5                                  # detection => worn, learned instead of falling back to a=1, b=0
    assert cal(np.array([0.6]))[0] > 0.8
