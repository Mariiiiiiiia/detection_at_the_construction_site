import numpy as np

from ppe.roi import (center_in, det_features, evaluate_item, expand_box, fit_logreg, grouped_folds, person_regions, predict_logreg,
                     region_label)


def test_expand_and_clamp():
    assert expand_box([10, 10, 30, 30], 0.5, 100, 100) == (0, 0, 40, 40)
    assert expand_box([0, 0, 20, 20], 0.5, 25, 25) == (0, 0, 25, 25)             # clamped to the image
    assert expand_box([10, 10, 14, 14], 0.1, 100, 100) is None                      # too small to classify


def test_region_label_uses_centres_and_rejects_contradictions():
    region = [0, 0, 100, 100]
    inside, outside = np.array([40, 40, 60, 60.]), np.array([200, 200, 220, 220.])
    assert center_in(inside, region) and not center_in(outside, region)
    assert region_label(region, [inside], []) == "worn"
    assert region_label(region, [], [inside]) == "not_worn"
    assert region_label(region, [inside], [inside]) is None and region_label(region, [outside], []) is None


def test_person_regions_keys():
    k = np.zeros((17, 3)); k[:, 2] = 0.9
    k[:, 0] = np.linspace(100, 160, 17); k[:, 1] = np.linspace(50, 300, 17)
    r = person_regions(k, np.array([90, 40, 170, 310.]), 640, 480)
    assert set(r) == {"head", "torso", "wrist0", "wrist1"} and all(len(v) == 2 for v in r.values())


def test_logreg_recovers_a_separable_signal():
    rng = np.random.default_rng(0)
    y = (rng.random(600) < 0.5).astype(float)
    X = np.stack([y * 2 - 1 + rng.normal(0, 0.8, 600)], 1)
    w = fit_logreg(X, y)
    p = predict_logreg(w, X)
    assert w[1] > 1.0 and ((p > 0.5) == (y > 0.5)).mean() > 0.85
    assert det_features(np.array([0.0, 0.9]), np.array([0.5, 0.0])).shape == (2, 4)


def test_grouped_folds_keep_images_together():
    g = np.repeat(np.arange(40), 3)
    f = grouped_folds(g, 5, 0)
    assert all(len(set(f[g == i])) == 1 for i in range(40)) and set(f) == set(range(5))


def test_evaluate_item_fusion_helps_when_the_crop_adds_information():
    rng = np.random.default_rng(1)
    n = 800
    worn = (rng.random(n) < 0.6).astype(float)
    conf = np.where(rng.random(n) < 0.7, np.where(worn == 1, rng.beta(5, 2, n), rng.beta(2, 5, n)), 0.0)    # weak detector evidence
    neg = np.zeros(n)
    p_cls = np.clip(np.where(worn == 1, rng.beta(6, 2, n), rng.beta(2, 6, n)), 0.01, 0.99)               # informative crop
    groups = np.repeat(np.arange(n // 2), 2)
    r = evaluate_item(conf, neg, p_cls, worn, groups, k=5, boot=100)
    assert r["F_fusion"]["logloss"] < r["D1_detector_item"]["logloss"]
    assert r["F_fusion"]["delta_hi"] < 0                       # significantly better than the detector alone (D2 has no bare part here)
    assert r["n"] == n
