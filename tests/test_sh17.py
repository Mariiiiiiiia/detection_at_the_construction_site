import numpy as np

from ppe.fusion.coupling import fit_lift
from ppe.schema import NOT_WORN, UNSEEN, WORN
from ppe.sh17 import image_states, read_yolo_labels


def b(x1, y1, x2, y2):
    return np.array([x1, y1, x2, y2], float)


def test_states():
    person = b(0, 0, 100, 300)
    s = image_states({
        "person": [person],
        "helmet": [b(30, 0, 70, 30)],
        "vest": [b(20, 50, 80, 160)],
        "hand": [b(5, 200, 20, 215)],
    }, 480)
    assert list(s[0]) == [WORN, WORN, NOT_WORN]  # hand without glove -> NOT_WORN


def test_bare_head_is_not_worn_and_tiny_person_unseen_vest():
    s = image_states({"person": [b(0, 0, 40, 60)], "head": [b(10, 0, 30, 15)]}, 480)
    assert s[0, 0] == NOT_WORN and s[0, 1] == UNSEEN and s[0, 2] == UNSEEN


def test_labels_reader_and_lift(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("3 0.5 0.5 0.2 0.4\n")
    (c, bx), = read_yolo_labels(f, 100, 100)
    assert c == 3 and np.allclose(bx, [40, 30, 60, 70])
    rows = np.array([[WORN, WORN, WORN]] * 30 + [[NOT_WORN, NOT_WORN, NOT_WORN]] * 30)
    assert fit_lift([rows])[(0, 1)][0, 0] > 1.5


def _write_labels(tmp_path, names, n=40, seed=0):
    """People with head/helmet/vest/hands/shoes boxes placed anatomically; class ids follow `names`."""
    rng = np.random.default_rng(seed)
    idx = {nm: i for i, nm in enumerate(names)}
    files = []
    for k in range(n):
        x, y, w, h = rng.uniform(0.2, 0.6), rng.uniform(0.05, 0.2), rng.uniform(0.1, 0.2), rng.uniform(0.5, 0.7)
        rows = [("person", x + w / 2, y + h / 2, w, h),
                ("head", x + w / 2, y + 0.07 * h, 0.4 * w, 0.12 * h),
                ("helmet", x + w / 2, y + 0.04 * h, 0.45 * w, 0.08 * h),
                ("safety-vest", x + w / 2, y + 0.4 * h, 0.9 * w, 0.3 * h),
                ("hands", x, y + 0.5 * h, 0.2 * w, 0.06 * h),
                ("gloves", x + w, y + 0.5 * h, 0.2 * w, 0.06 * h),
                ("shoes", x + w / 2, y + 0.97 * h, 0.5 * w, 0.06 * h)]
        f = tmp_path / f"{k}.txt"
        f.write_text("\n".join(f"{idx[n_]} {cx:.4f} {cy:.4f} {ww:.4f} {hh:.4f}" for n_, cx, cy, ww, hh in rows))
        files.append(f)
    return files


def test_class_order_detection_picks_the_right_order(tmp_path):
    from ppe.sh17 import CANDIDATE_ORDERS, detect_class_order
    for true in ("yaml", "readme"):
        d = tmp_path / true
        d.mkdir()
        files = _write_labels(d, CANDIDATE_ORDERS[true])
        best, names, rep = detect_class_order(files)
        assert best == true, (true, rep["scores"])
        assert names[0] == "person"
