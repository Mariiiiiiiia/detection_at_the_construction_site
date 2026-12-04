"""Save / load track sequences (npz) so the heavy front end runs once."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .schema import TrackSequence


def save_sequences(seqs: list[TrackSequence], path, video: str = ""):
    d = {"n": np.array(len(seqs)), "video": np.array(video)}
    for k, s in enumerate(seqs):
        d[f"{k}_id"] = np.array(s.track_id)
        d[f"{k}_frames"] = s.frames
        d[f"{k}_det"], d[f"{k}_vis"], d[f"{k}_geom"] = s.det_conf, s.vis, s.geom
        if s.label is not None:
            d[f"{k}_label"] = s.label
        if s.truth is not None:
            d[f"{k}_truth"] = s.truth
        if s.neg_conf is not None:
            d[f"{k}_neg"] = s.neg_conf
        if s.crop_p is not None:
            d[f"{k}_crop"] = s.crop_p
        if "boxes" in s.meta:
            d[f"{k}_boxes"] = np.asarray(s.meta["boxes"])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **d)


def load_sequences(path) -> list[TrackSequence]:
    z = np.load(path, allow_pickle=False)
    out = []
    for k in range(int(z["n"])):
        meta = {"video": str(z["video"])}
        if f"{k}_boxes" in z:
            meta["boxes"] = z[f"{k}_boxes"]
        out.append(TrackSequence(
            int(z[f"{k}_id"]), z[f"{k}_frames"], z[f"{k}_det"], z[f"{k}_vis"], z[f"{k}_geom"],
            z[f"{k}_label"] if f"{k}_label" in z else None,
            z[f"{k}_truth"] if f"{k}_truth" in z else None, meta,
            z[f"{k}_neg"] if f"{k}_neg" in z else None,
            z[f"{k}_crop"] if f"{k}_crop" in z else None))
    return out
