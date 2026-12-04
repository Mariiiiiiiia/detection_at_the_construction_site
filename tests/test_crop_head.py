import numpy as np
import pytest

from ppe.crop_head import CropModel, CropScorer, fit_fusion, fit_head
from ppe.fusion import FusionConfig, infer
from ppe.fusion.baselines import CROP_METHODS, run_method
from ppe.io import load_sequences, save_sequences
from ppe.pipeline import SequenceBuilder
from ppe.schema import ItemObs, N_ITEMS, TrackSequence
from test_perception import person


def toy_model(d=8, seed=0):
    rng = np.random.default_rng(seed)
    heads, ff, fd = {}, [], []
    for r in ("head", "torso", "hand"):
        y = (rng.random(300) < 0.5).astype(float)
        X = rng.normal(0, 1, (300, d)); X[:, 0] += 2.0 * (y - 0.5)
        heads[r] = fit_head(X, y)
    for _ in range(N_ITEMS):
        worn = (rng.random(400) < 0.6).astype(float)
        conf = np.where(rng.random(400) < 0.6, np.where(worn == 1, rng.beta(5, 2, 400), rng.beta(2, 5, 400)), 0.0)
        pc = np.clip(np.where(worn == 1, rng.beta(6, 2, 400), rng.beta(2, 6, 400)), 0.01, 0.99)
        w_f, w_d2 = fit_fusion(conf, np.zeros(400), pc, worn)
        ff.append(w_f); fd.append(w_d2)
    return CropModel(heads, ff, fd, "fake", 0.25)


class FakeEncoder:
    """Deterministic stand-in for DINOv2: the feature is the mean brightness of the crop (bright = 'worn')."""

    def embed(self, crops):
        out = np.zeros((len(crops), 8), np.float32)
        out[:, 0] = [(c.mean() / 255.0 - 0.5) * 4 for c in crops]
        return out


def test_head_separates_and_model_roundtrips(tmp_path):
    m = toy_model()
    X = np.zeros((2, 8)); X[0, 0], X[1, 0] = 2.0, -2.0
    p = m.p_worn("head", X)
    assert p[0] > 0.8 > 0.2 > p[1]
    m.save(tmp_path / "m.npz")
    m2 = CropModel.load(tmp_path / "m.npz")
    assert m2.model_id == "fake" and m2.margin == 0.25
    assert np.allclose(m2.p_worn("torso", X), m.p_worn("torso", X))
    assert np.allclose(m2.fused(1, [0.5, 0.0], [0.0, 0.0], [0.9, np.nan]), m.fused(1, [0.5, 0.0], [0.0, 0.0], [0.9, np.nan]))


def test_fused_uses_crop_and_falls_back_without_it():
    m = toy_model()
    conf, neg = np.array([0.5, 0.5]), np.zeros(2)
    p = m.fused(0, conf, neg, np.array([0.95, np.nan]))
    assert p[0] > p[1]                                              # a confident 'worn' crop raises the probability
    assert np.isclose(p[1], m.fused(0, conf[1:], neg[1:], np.array([np.nan]))[0])   # NaN crop = detector-only (D2) weights
    assert m.fused(0, conf, neg, np.array([0.05, 0.05])).max() < 0.5


def test_scorer_writes_crop_only_for_visible_regions():
    img = np.full((480, 640, 3), 220, np.uint8)
    pe = person()
    obs = [[ItemObs() for _ in range(N_ITEMS)]]
    CropScorer(toy_model(), encoder=FakeEncoder()).annotate(img, [pe], obs)
    assert not np.isnan(obs[0][0].crop) and 0.0 <= obs[0][0].crop <= 1.0
    dark = np.full((480, 640, 3), 20, np.uint8)
    obs2 = [[ItemObs() for _ in range(N_ITEMS)]]
    CropScorer(toy_model(), encoder=FakeEncoder()).annotate(dark, [pe], obs2)
    assert obs2[0][0].crop < obs[0][0].crop                          # brighter crop = more 'worn' with the toy encoder
    pe.kpts[:, 2] = 0.0                                             # nothing observable -> nothing is classified
    obs3 = [[ItemObs() for _ in range(N_ITEMS)]]
    CropScorer(toy_model(), encoder=FakeEncoder()).annotate(img, [pe], obs3)
    assert all(np.isnan(o.crop) for o in obs3[0])


def test_sequences_keep_crop_p_through_builder_and_npz(tmp_path):
    b = SequenceBuilder(min_len=2)
    pe = person()
    pe.track_id = 3
    for f in range(4):
        o = [ItemObs(conf=0.6, vis=1.0) for _ in range(N_ITEMS)]
        o[0].crop = 0.9 if f != 2 else float("nan")
        b.add(f, [pe], [o])
    (s,) = b.build()
    assert s.crop_p.shape == (4, 3) and np.isnan(s.crop_p[2, 0]) and s.crop_p[0, 0] == 0.9 and np.isnan(s.crop_p[:, 1]).all()
    save_sequences([s], tmp_path / "s.npz")
    (s2,) = load_sequences(tmp_path / "s.npz")
    assert np.allclose(s.crop_p, s2.crop_p, equal_nan=True)
    # without any crop the field stays None (old sequences and old files unchanged)
    b2 = SequenceBuilder(min_len=2)
    for f in range(4):
        b2.add(f, [pe], [[ItemObs(conf=0.6, vis=1.0) for _ in range(N_ITEMS)]])
    assert b2.build()[0].crop_p is None


def seq_with_crop(p_crop, T=40):
    z = np.zeros((T, 3))
    return TrackSequence(0, np.arange(T), z + 0.5, z + 1.0, z + 1.0, neg_conf=z.copy(), crop_p=np.full((T, 3), p_crop))


def test_infer_with_crop_moves_posterior_and_requires_model():
    m = toy_model()
    hi, lo = infer(seq_with_crop(0.97), FusionConfig(use_crop=True), crop_model=m), infer(seq_with_crop(0.03), FusionConfig(use_crop=True), crop_model=m)
    assert hi[-1].min() > 0.8 and lo[-1].max() < 0.2
    with pytest.raises(ValueError):
        infer(seq_with_crop(0.9), FusionConfig(use_crop=True))
    assert np.allclose(run_method("E11_joint_crop", seq_with_crop(0.9), crop_model=m), infer(seq_with_crop(0.9), CROP_METHODS["E11_joint_crop"], crop_model=m))
    s = seq_with_crop(0.9); s.crop_p = None                          # no crop evidence at all: the D2 fallback still works
    assert infer(s, FusionConfig(use_crop=True), crop_model=m).shape == (40, 3)


def test_leave_one_clip_out_runs_e11_with_a_crop_model():
    from ppe.eval.runner import cv_predictions
    from ppe.eval.synthetic import make_dataset

    seqs = make_dataset(6, seed=3, T=60)
    rng = np.random.default_rng(0)
    for k, s in enumerate(seqs):
        s.meta["clip"] = f"c{k % 3}"
        s.crop_p = np.clip(np.where(s.truth == 0, rng.beta(6, 2, s.truth.shape), rng.beta(2, 6, s.truth.shape)), 0.01, 0.99)
    ps, labels, _ = cv_predictions(seqs, "E11_joint_crop", crop_model=toy_model())
    assert len(ps) == 6 and all(p.shape == s.det_conf.shape for p, s in zip(ps, seqs))


def test_fusion_is_monotone_even_when_few_bare_detections_mislead():
    rng = np.random.default_rng(5)
    n = 300
    worn = (rng.random(n) < 0.75).astype(float)
    conf = np.where(worn == 1, rng.beta(5, 2, n), rng.beta(2, 5, n)) * (rng.random(n) < 0.7)
    neg = np.zeros(n)
    idx = rng.choice(n, 25, replace=False)
    neg[idx] = np.where(worn[idx] == 1, rng.uniform(0.6, 0.95, 25), rng.uniform(0.05, 0.3, 25))   # misleading: confident bare part on worn people
    pc = np.clip(np.where(worn == 1, rng.beta(6, 2, n), rng.beta(2, 6, n)), 0.01, 0.99)
    w_f, w_d2 = fit_fusion(conf, neg, pc, worn)
    m = CropModel({r: dict(w=np.zeros(3), mu=np.zeros(2), sd=np.ones(2)) for r in ("head", "torso", "hand")}, [w_f] * 3, [w_d2] * 3)
    g, z = np.linspace(0.05, 0.95, 10), np.zeros(10)
    assert np.all(np.diff(m.fused(0, z, g, np.full(10, np.nan))) <= 1e-9)        # more bare-part confidence never raises P(worn)
    assert np.all(np.diff(m.fused(0, z, g, np.full(10, 0.5))) <= 1e-9)
    assert np.all(np.diff(m.fused(0, g, z, np.full(10, np.nan))) >= -1e-9)       # more item confidence never lowers it
    assert np.all(np.diff(m.fused(0, z, z, g)) >= -1e-9)                          # nor does a more 'worn' crop
