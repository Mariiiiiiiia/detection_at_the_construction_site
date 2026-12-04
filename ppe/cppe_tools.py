"""Dataset variants and metrics for the Construction-PPE experiments (notebook 08).

All variants keep the dataset's *native class names*; only the integer ids may change (class subset), and every variant is
written together with a yaml whose `names` are generated from the very same table used to rewrite the labels, so labels and
names cannot drift apart. Notebook 08 additionally re-checks the geometry of the rewritten labels.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

SPLITS = ("train", "val", "test")


def _link(src: Path, dst: Path):
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy(src, dst)


def _images(root: Path, split: str):
    return sorted(p for p in (root / "images" / split).glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))


def _read_rows(path: Path):
    if not path.exists():
        return []
    return [l.split() for l in path.read_text().splitlines() if len(l.split()) >= 5]


def write_yaml(dst: Path, names: list[str], tag: str) -> Path:
    y = dst / f"ppe_{tag}.yaml"
    y.write_text(f"path: {dst}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n"
                 + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))
    return y


def build_variant(root, dst, names, keep=None, oversample_if=None, factor=1, tag="variant"):
    """Copy the dataset to `dst` keeping only classes `keep` (native names, in the order given), optionally duplicating
    train images that contain any class in `oversample_if` (factor copies in total). Returns (yaml path, new names)."""
    root, dst = Path(root), Path(dst)
    keep = list(keep) if keep is not None else list(names)
    assert all(k in names for k in keep), f"unknown classes in keep: {set(keep) - set(names)}"
    old2new = {names.index(k): i for i, k in enumerate(keep)}
    over = {names.index(k) for k in (oversample_if or [])}
    for split in SPLITS:
        (dst / "images" / split).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / split).mkdir(parents=True, exist_ok=True)
        for p in _images(root, split):
            rows = _read_rows(root / "labels" / split / (p.stem + ".txt"))
            has_over = any(int(r[0]) in over for r in rows)
            new_rows = [" ".join([str(old2new[int(r[0])])] + r[1:5]) for r in rows if int(r[0]) in old2new]
            copies = factor if (split == "train" and has_over) else 1
            for c in range(copies):
                stem = p.stem + ("" if c == 0 else f"_dup{c}")
                _link(p, dst / "images" / split / (stem + p.suffix))
                (dst / "labels" / split / (stem + ".txt")).write_text("\n".join(new_rows))
    return write_yaml(dst, keep, tag), keep


def logloss(y, p) -> float:
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def auc(y, score) -> float:
    """ROC-AUC of `score` for the positive class y=1 (rank formula)."""
    y, score = np.asarray(y, int), np.asarray(score, float)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def bootstrap_delta_logloss(y, p_base, p_new, n=1000, seed=0):
    """Mean and 95% CI of logloss(p_new) - logloss(p_base), resampling persons. Negative = the new feature helps."""
    y, p_base, p_new = (np.asarray(v, float) for v in (y, p_base, p_new))
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        d.append(logloss(y[i], p_new[i]) - logloss(y[i], p_base[i]))
    return float(np.mean(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
