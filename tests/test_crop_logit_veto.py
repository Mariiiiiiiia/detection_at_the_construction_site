import numpy as np

from ppe.association import associate
from ppe.fusion.baselines import TRACK_METHODS, run_method
from ppe.fusion.crop_veto import (
    CropLogitCalibrator,
    apply_crop_logit_veto,
    causal_crop_prob_ema,
    mask_unseen_prefix,
    track_crop_logit_veto,
)
from ppe.schema import NOT_WORN, WORN, PersonObs, TrackSequence
from ppe.track import SimpleIoUTracker, make_tracker


def _seq(det_h, crop_h=None, neg_h=None, frames=None, label_h=None, vis_h=None):
    T = len(det_h)
    det = np.column_stack((det_h, np.zeros((T, 2))))
    vis = np.ones((T, 3)) if vis_h is None else np.column_stack((vis_h, np.ones((T, 2))))
    geom = np.ones((T, 3))
    neg = None if neg_h is None else np.column_stack((neg_h, np.zeros((T, 2))))
    crop = None if crop_h is None else np.column_stack((crop_h, np.full((T, 2), np.nan)))
    label = None if label_h is None else np.column_stack((label_h, np.zeros((T, 2), dtype=int)))
    return TrackSequence(
        1,
        np.arange(T) if frames is None else np.asarray(frames),
        det, vis, geom,
        label=label, neg_conf=neg, crop_p=crop,
    )


def test_calibrator_separates_compressed_high_crop_probs():
    s1 = _seq([0.0] * 10, crop_h=[0.999] * 10, label_h=[WORN] * 10)
    s2 = _seq([0.0] * 10, crop_h=[0.95] * 10, label_h=[NOT_WORN] * 10)
    cal = CropLogitCalibrator.fit([s1, s2], l2=1.0)
    assert cal.logit_score(0.999, 0) > cal.logit_score(0.95, 0)
    assert CropLogitCalibrator.from_dict(cal.to_dict()) == cal


def test_causal_crop_ema_is_strictly_causal_and_resets_after_gap():
    s = _seq([0.0] * 8, crop_h=[0.999, 0.999, 0.999, 0.999, 0.999, 0.1, 0.1, 0.1])
    full = causal_crop_prob_ema(s, alpha=0.5, min_obs=2, hold_frames=2)
    prefix = causal_crop_prob_ema(_seq([0.0] * 5, crop_h=[0.999] * 5), alpha=0.5, min_obs=2, hold_frames=2)
    np.testing.assert_allclose(full[:5, 0], prefix[:, 0])
    assert np.isnan(full[0, 0]) and np.isfinite(full[1, 0])


def test_hysteretic_veto_suppresses_detector_miss_and_respects_bare_part_guard():
    crop_h = [0.9999] * 8 + [0.9999] * 4
    neg_h = [0.0] * 8 + [0.5] * 4
    s = _seq([0.0] * 12, crop_h=crop_h, neg_h=neg_h)
    base = np.zeros((12, 3))
    out = apply_crop_logit_veto(base, s, veto_hi=(0.80, 0.80, 1.1), veto_lo=(0.60, 0.60, 1.1), neg_guard=0.35)
    assert (out[4:8, 0] == 1.0).all()
    assert (out[8:, 0] == 0.0).all()


def test_mask_unseen_prefix_abstains_until_first_observable_frame():
    s = _seq([0.0] * 6, vis_h=[0.0, 0.0, 0.1, 0.8, 0.9, 0.9])
    out = mask_unseen_prefix(np.zeros((6, 3)), s, min_visibility=0.2)
    assert (out[:3, 0] == 0.5).all()
    assert (out[3:, 0] == 0.0).all()


def test_e21_registered_and_handles_missing_crop():
    assert "E21_crop_logit_veto" in TRACK_METHODS
    s = _seq([1.0, 1.0, 0.0, 0.0])
    scores = run_method("E21_crop_logit_veto", s)
    assert scores.shape == (4, 3)
    np.testing.assert_array_equal(scores, track_crop_logit_veto(s))


def test_simple_iou_tracker_propagates_box_during_short_occlusion():
    tr = SimpleIoUTracker(iou_thr=0.25, max_age=10)
    id0 = tr.update([[10, 10, 50, 90]])[0]
    id1 = tr.update([[25, 10, 65, 90]])[0]
    assert id0 == id1
    assert tr.update([]) == []
    assert tr.update([]) == []
    id_back = tr.update([[45, 10, 85, 90]])[0]
    assert id_back == id0


def test_make_tracker_bytetrack_tracks_moving_boxes():
    tr = make_tracker("bytetrack", frame_rate=25)
    a = tr.update([[10, 20, 60, 120], [200, 30, 260, 160]], [0.9, 0.85])
    b = tr.update([[14, 20, 64, 120], [204, 30, 264, 160]], [0.88, 0.82])
    assert a == b and len(set(a)) == 2


def test_border_clipped_head_sets_helmet_vis_to_zero():
    kpts = np.zeros((17, 3))
    kpts[0] = [100, 2, 0.9]   # nose right at top edge
    kpts[5] = [80, 40, 0.9]   # left shoulder
    kpts[6] = [120, 40, 0.9]  # right shoulder
    person_clipped = PersonObs(np.array([60.0, 0.0, 140.0, 180.0]), kpts, 0.9)
    obs = associate([person_clipped], [], 640, 480)
    assert obs[0][0].vis == 0.0
