import numpy as np

from ppe.cppe import CPPE_NAMES, OUR_NAMES, TO_OURS, explicit_states
from ppe.schema import NOT_WORN, UNSEEN, WORN


def b(x1, y1, x2, y2):
    return np.array([x1, y1, x2, y2], float)


def test_explicit_negatives_and_positives():
    person = b(0, 0, 100, 300)
    s = explicit_states({
        "person": [person, b(200, 0, 300, 300)],
        "helmet": [b(30, 0, 70, 30)],
        "no_gloves": [b(5, 200, 20, 215)],
        "vest": [b(20, 50, 80, 160)],
        "no_helmet": [b(230, 5, 270, 35)],      # second person: bare head, no gloves info, no vest
    })
    assert list(s[0]) == [WORN, WORN, NOT_WORN]
    assert list(s[1]) == [NOT_WORN, UNSEEN, UNSEEN]


def test_none_class_is_the_explicit_no_vest_label():
    s = explicit_states({"person": [b(0, 0, 100, 300), b(200, 0, 300, 300)],
                         "none": [b(220, 60, 280, 170)], "vest": [b(20, 50, 80, 160)]})
    assert s[0, 1] == WORN and s[1, 1] == NOT_WORN


def test_contradictory_helmet_is_unknown():
    s = explicit_states({"person": [b(0, 0, 100, 300)], "helmet": [b(30, 0, 70, 30)], "no_helmet": [b(35, 2, 65, 28)]})
    assert s[0, 0] == UNSEEN


def test_class_tables_are_consistent():
    assert len(CPPE_NAMES) == 11 and set(TO_OURS) <= set(CPPE_NAMES) and set(TO_OURS.values()) == set(OUR_NAMES)


def test_detector_class_map_covers_native_construction_ppe_names():
    from ppe.detect import DEFAULT_CLASS_MAP
    ours = {DEFAULT_CLASS_MAP[n.lower()] for n in ("helmet", "gloves", "vest", "Person", "no_helmet", "no_gloves", "none")}
    assert ours == {"helmet", "gloves", "vest", "person", "head", "hand", "novest"}
    for ignored in ("boots", "goggles", "no_goggle", "no_boots"):
        assert ignored not in DEFAULT_CLASS_MAP      # classes we do not use must be dropped, not guessed
