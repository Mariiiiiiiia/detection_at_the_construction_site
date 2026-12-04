import numpy as np

from ppe.association import associate
from ppe.io import load_sequences, save_sequences
from ppe.pipeline import SequenceBuilder
from ppe.schema import Detection, ItemObs, PersonObs
from ppe.track import SimpleIoUTracker


def person(x=100, y=50, w=80, h=250, conf=0.9):
    """Upright person with plausible COCO keypoints."""
    k = np.zeros((17, 3))
    cx = x + w / 2
    k[0] = [cx, y + 20, conf]
    k[1] = [cx - 8, y + 15, conf]
    k[2] = [cx + 8, y + 15, conf]
    k[3] = [cx - 16, y + 20, conf]
    k[4] = [cx + 16, y + 20, conf]
    k[5] = [cx - 35, y + 60, conf]
    k[6] = [cx + 35, y + 60, conf]
    k[9] = [cx - 45, y + 150, conf]
    k[10] = [cx + 45, y + 150, conf]
    k[11] = [cx - 20, y + 140, conf]
    k[12] = [cx + 20, y + 140, conf]
    return PersonObs(np.array([x, y, x + w, y + h], float), k)


def box(cx, cy, w, h):
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], float)


def test_all_items_attached():
    p = person()
    cx = 140
    dets = [
        Detection(box(cx, 55, 40, 30), "helmet", 0.8),
        Detection(box(cx, 110, 90, 90), "vest", 0.7),
        Detection(box(cx - 45, 200, 18, 18), "gloves", 0.6),
        Detection(box(cx + 45, 200, 18, 18), "gloves", 0.5),
    ]
    (o,) = associate([p], dets, 640, 480)
    assert o[0].conf == 0.8 and o[0].geom == 1.0
    assert o[1].conf == 0.7
    assert o[2].conf == 0.5  # worst visible hand decides
    assert all(x.vis > 0.5 for x in o)


def test_helmet_in_hand_has_low_geometry_score():
    p = person()
    held = Detection(box(95, 200, 30, 25), "helmet", 0.9)
    wide_head = Detection(box(140, 55, 40, 30), "helmet", 0.0)
    (o,) = associate([p], [held], 640, 480)
    # the held helmet is far from the head region -> not attached at all
    assert o[0].conf == 0.0
    p2 = person()
    low = Detection(box(140, 95, 40, 30), "helmet", 0.9)  # below the eye line
    (o2,) = associate([p2], [low], 640, 480)
    assert o2[0].conf == 0.0 or o2[0].geom < 0.5


def test_detection_goes_to_the_right_person():
    a, b = person(x=50), person(x=400)
    d = [Detection(box(440, 55, 40, 30), "helmet", 0.8)]
    oa, ob = associate([a, b], d, 800, 480)
    assert oa[0].conf == 0.0 and ob[0].conf == 0.8


def test_hidden_head_gives_low_visibility_and_no_penalty_source():
    p = person()
    p.kpts[:5, 2] = 0.0
    (o,) = associate([p], [], 640, 480)
    assert o[0].vis < 0.1 and o[1].vis > 0.5


def test_out_of_frame_hands_not_visible():
    p = person()
    p.kpts[9:11, 1] = 600  # wrists below a 480 px frame
    (o,) = associate([p], [], 640, 480)
    assert o[2].vis < 0.1


def test_tracker_keeps_ids_and_creates_new():
    tr = SimpleIoUTracker()
    a = np.array([[10, 10, 60, 160]], float)
    ids = [tr.update(a + [i * 3, 0, i * 3, 0])[0] for i in range(10)]
    assert len(set(ids)) == 1
    both = np.vstack([a + [30, 0, 30, 0], [300, 10, 350, 160]])
    out = tr.update(both)
    assert out[0] == ids[0] and out[1] != ids[0]


def test_sequence_builder_fills_gaps_and_roundtrip(tmp_path):
    sb = SequenceBuilder(min_len=2)
    p = person()
    p.track_id = 3
    for f in (0, 1, 4, 5):  # frames 2,3 missing
        sb.add(f, [p], [[ItemObs(0.9, 1.0), ItemObs(0.8, 1.0), ItemObs(0.0, 0.5)]])
    (s,) = sb.build()
    assert len(s) == 6 and s.vis[2:4].sum() == 0 and s.det_conf[0, 0] == 0.9
    save_sequences([s], tmp_path / "a.npz", "v.mp4")
    (r,) = load_sequences(tmp_path / "a.npz")
    assert np.allclose(r.vis, s.vis) and r.track_id == 3


def test_bare_head_and_hand_become_negative_evidence():
    p = person()
    dets = [
        Detection(box(140, 55, 36, 30), "head", 0.8),          # bare head on the head
        Detection(box(95, 200, 18, 18), "hand", 0.7),           # bare left hand at the wrist
        Detection(box(185, 200, 18, 18), "gloves", 0.6),        # right hand gloved
    ]
    (o,) = associate([p], dets, 640, 480)
    assert o[0].neg == 0.8 and o[0].conf == 0.0
    assert o[2].neg == 0.7          # a visible bare hand = explicit evidence
    assert o[1].neg == 0.0          # vests have no bare-part class


def test_neg_survives_sequence_roundtrip(tmp_path):
    sb = SequenceBuilder(min_len=2)
    p = person()
    p.track_id = 1
    for f in range(4):
        sb.add(f, [p], [[ItemObs(0.0, 1.0, 1.0, 0.9), ItemObs(0.8, 1.0), ItemObs(0.0, 0.8, 1.0, 0.5)]])
    (s,) = sb.build()
    assert s.neg_conf[0, 0] == 0.9 and s.neg_conf[0, 2] == 0.5
    save_sequences([s], tmp_path / "n.npz", "v.mp4")
    (r,) = load_sequences(tmp_path / "n.npz")
    assert np.allclose(r.neg_conf, s.neg_conf)


def test_none_detection_is_negative_evidence_for_the_vest():
    p = person()
    (o,) = associate([p], [Detection(box(140, 110, 90, 90), "novest", 0.7)], 640, 480)
    assert o[1].neg == 0.7 and o[1].conf == 0.0
