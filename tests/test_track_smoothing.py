import numpy as np

from ppe.eval.metrics import evaluate
from ppe.fusion.debounce import track_debounce
from ppe.fusion.detector_review import review_decisions
from ppe.fusion.ensemble import late_fusion, track_ensemble
from ppe.fusion.smoothing import track_ema, track_ema_helmet_visibility, track_window
from ppe.schema import NOT_WORN, WORN, TrackSequence


def _track(conf, frames=None, vis=None):
    conf = np.column_stack((conf, np.zeros((len(conf), 2))))
    visibility = np.ones_like(conf)
    if vis is not None:
        visibility[:, 0] = vis
    return TrackSequence(1, np.arange(len(conf)) if frames is None else np.array(frames),
                         conf, visibility, np.ones_like(conf))


def test_window_bridges_single_dropout_and_detects_persistent_loss():
    seq = _track([1, 1, 1, 1, 0, 1, 0, 0, 0, 0])
    scores = track_window(seq, window=5)
    assert scores[4, 0] == 1
    assert scores[7, 0] == 0.5
    assert scores[9, 0] == 0
    assert (scores[:, 1:] == 0).all()
    np.testing.assert_array_equal(track_window(_track([1, 0], [0, 10]))[:, 0], [1, 0])


def test_debounce_holds_worn_briefly_and_expires_when_zone_is_hidden():
    seq = _track([1, 0, 0, 0, 0, 0], vis=[1, 0, 0, 0, 1, 1])
    np.testing.assert_array_equal(
        track_debounce(seq, missing_frames=2, hold_frames=2)[:, 0], [1, 1, 1, 0.5, 0.5, 0]
    )


def test_ema_updates_causally_and_restarts_at_gap():
    seq = _track([1, 0, 0, 1, 0], frames=[0, 1, 2, 3, 10])
    expected = [1, 0.5, 0, 0.5, 0]
    np.testing.assert_array_equal(track_ema(seq, alpha=0.5)[:, 0], expected)
    np.testing.assert_array_equal(track_ema(_track([1, 0]), alpha=0.5)[:, 0], expected[:2])


def test_helmet_ema_freezes_then_expires_and_restarts():
    seq = _track([1, 0, 0, 1, 0, 1], vis=[1, 0, 0, 0, 1, 1])
    scores = track_ema_helmet_visibility(seq, min_visibility=0.2, hold_frames=2)
    np.testing.assert_array_equal(scores[:, 0], [1, 1, 1, 0.5, 0, 0])
    np.testing.assert_array_equal(scores[:, 1:], track_ema(seq)[:, 1:])


def test_ensemble_abstentions_do_not_vote_and_missing_crop_is_supported():
    votes = np.array([[[0., 0., 0.]], [[1., .5, 0.]], [[.5, 1., .5]]])
    np.testing.assert_array_equal(late_fusion(votes, "majority"), [[.5, .5, 0.]])
    np.testing.assert_array_equal(track_ensemble(_track([1, 1]))[:, 0], [1., 1.])


def test_second_opinion_delays_without_fragmenting_a_confirmed_run():
    primary = np.array([[0.], [0.], [0.], [0.], [1.], [.5], [.5]])
    reviewer = np.array([[1.], [1.], [1.], [1.], [0.], [0.], [0.]])
    output = review_decisions(primary, reviewer, max_wait=2, rescue_run=2, rescue_only_uncertain=True)
    np.testing.assert_array_equal(output[:, 0], [.5, .5, 0., 0., 1., 0., 0.])


def test_causal_metric_counts_only_confirmed_interval():
    p = np.zeros((5, 1))
    lab = np.array([[NOT_WORN], [NOT_WORN], [NOT_WORN], [NOT_WORN], [WORN]])
    assert evaluate([p], [lab], min_event=1)["event_recall"] == 1
    result = evaluate([p], [lab], min_event=1, causal_alarms=True)
    assert result["event_recall"] == 0
    assert result["false_alarms_per_1k"] == 200
    assert result["false_alarm_frames"] == result["worn_alarm_frames"] == 1


def test_event_distinguishes_new_alert_from_alert_already_active():
    p = np.zeros((8, 1))
    lab = np.array([[WORN]] * 3 + [[NOT_WORN]] * 5)
    result = evaluate([p], [lab], min_frames=2, causal_alarms=True)
    assert result["events_detected"] == 1
    assert result["events_with_alarm_start_inside"] == 0
    assert result["events_with_prior_alarm_only"] == 1
