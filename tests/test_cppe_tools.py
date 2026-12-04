import numpy as np

from ppe.cppe import CPPE_NAMES
from ppe.cppe_tools import auc, bootstrap_delta_logloss, build_variant, logloss


def _fake_root(tmp_path, n=6):
    root = tmp_path / "src"
    for s in ("train", "val", "test"):
        (root / "images" / s).mkdir(parents=True)
        (root / "labels" / s).mkdir(parents=True)
        for k in range(n):
            (root / "images" / s / f"{s}{k}.jpg").write_bytes(b"x")
            rows = [f"{CPPE_NAMES.index('person')} 0.5 0.5 0.3 0.8", f"{CPPE_NAMES.index('helmet')} 0.5 0.2 0.1 0.1",
                    f"{CPPE_NAMES.index('boots')} 0.5 0.9 0.1 0.05"]
            if k % 2 == 0:
                rows.append(f"{CPPE_NAMES.index('no_helmet')} 0.5 0.2 0.1 0.1")
            (root / "labels" / s / f"{s}{k}.txt").write_text("\n".join(rows))
    return root


def test_subset_keeps_names_and_remaps_ids(tmp_path):
    root = _fake_root(tmp_path)
    keep = ["helmet", "person", "no_helmet"]
    y, names = build_variant(root, tmp_path / "v7", CPPE_NAMES, keep=keep, tag="t")
    assert names == keep and "  1: person" in y.read_text()
    lab = (tmp_path / "v7" / "labels" / "train" / "train0.txt").read_text().split("\n")
    ids = sorted(int(l.split()[0]) for l in lab)
    assert ids == [0, 1, 2]                       # boots dropped, helmet=0, person=1, no_helmet=2
    assert all(int(l.split()[0]) < 3 for l in lab)


def test_oversampling_duplicates_only_train_images_with_the_chosen_classes(tmp_path):
    root = _fake_root(tmp_path)
    build_variant(root, tmp_path / "os", CPPE_NAMES, oversample_if=["no_helmet"], factor=3, tag="t")
    tr = sorted(p.name for p in (tmp_path / "os" / "images" / "train").iterdir())
    assert len(tr) == 3 * 3 + 3                   # 3 images with no_helmet x3, 3 without x1
    assert len(list((tmp_path / "os" / "images" / "val").iterdir())) == 6      # val untouched
    assert len(list((tmp_path / "os" / "labels" / "train").iterdir())) == len(tr)


def test_metrics():
    y = np.array([1, 1, 0, 0, 1, 0])
    assert abs(auc(y, np.array([.9, .8, .2, .1, .7, .3])) - 1.0) < 1e-9
    assert abs(auc(y, np.array([.1, .2, .8, .9, .3, .7])) - 0.0) < 1e-9
    assert logloss(y, np.full(6, .5)) > logloss(y, np.array([.9, .8, .2, .1, .7, .3]))
    m, lo, hi = bootstrap_delta_logloss(y.repeat(20), np.full(120, .5), np.array([.9, .8, .2, .1, .7, .3]).repeat(20), n=200)
    assert hi < 0 and lo < m < hi                 # the better score has a significantly lower logloss
