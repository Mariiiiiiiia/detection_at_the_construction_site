"""Video -> per-worker evidence sequences -> fused posteriors."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .association import associate
from .fusion import FusionConfig, infer
from .schema import N_ITEMS, ItemObs, TrackSequence
from .track import SimpleIoUTracker


class FrontEnd:
    """pose + detector + tracker + association (+ optional crop classifier), one frame at a time."""

    def __init__(self, detector, pose, tracker=None, crops=None):
        self.detector, self.pose, self.crops = detector, pose, crops  # crops: ppe.crop_head.CropScorer or None
        self.tracker = tracker or SimpleIoUTracker()

    def process(self, frame):
        h, w = frame.shape[:2]
        persons = self.pose(frame)
        dets = self.detector(frame)
        try:
            ids = self.tracker.update([p.bbox for p in persons], [p.conf for p in persons])
        except TypeError:
            ids = self.tracker.update([p.bbox for p in persons])
        for p, i in zip(persons, ids):
            p.track_id = i
        obs = associate(persons, dets, w, h)
        if self.crops is not None:
            self.crops.annotate(frame, persons, obs)
        return persons, obs


class SequenceBuilder:
    """Collects frame observations per track; gaps inside a track become
    'unobserved' frames (vis = 0), so time stays regular for the HMM."""

    def __init__(self, min_len: int = 10):
        self.rows = defaultdict(dict)  # track -> frame -> (obs, bbox)
        self.min_len = min_len

    def add(self, frame_idx: int, persons, obs):
        for p, o in zip(persons, obs):
            self.rows[p.track_id][frame_idx] = (o, p.bbox)

    def build(self) -> list[TrackSequence]:
        seqs = []
        for tid, fr in self.rows.items():
            idx = sorted(fr)
            if len(idx) < self.min_len:
                continue
            frames = np.arange(idx[0], idx[-1] + 1)
            T = len(frames)
            det, vis, geom = np.zeros((T, N_ITEMS)), np.zeros((T, N_ITEMS)), np.ones((T, N_ITEMS))
            neg = np.zeros((T, N_ITEMS))
            crop = np.full((T, N_ITEMS), np.nan)
            boxes = np.full((T, 4), np.nan)
            for f, (o, b) in fr.items():
                t = f - frames[0]
                for i in range(N_ITEMS):
                    det[t, i], vis[t, i], geom[t, i], neg[t, i] = o[i].conf, o[i].vis, o[i].geom, o[i].neg
                    crop[t, i] = o[i].crop
                boxes[t] = b
            seqs.append(TrackSequence(tid, frames, det, vis, geom, meta={"boxes": boxes}, neg_conf=neg,
                                     crop_p=None if np.isnan(crop).all() else crop))
        return seqs


def iter_frames(video_path, stride: int = 1, max_frames: int | None = None):
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    k = n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if k % stride == 0:
            yield k, frame
            n += 1
            if max_frames and n >= max_frames:
                break
        k += 1
    cap.release()


def extract_sequences(video_path, frontend: FrontEnd, stride=1, max_frames=None, min_len=10):
    builder = SequenceBuilder(min_len)
    for k, frame in iter_frames(video_path, stride, max_frames):
        persons, obs = frontend.process(frame)
        builder.add(k // stride, persons, obs)
    return builder.build()


def fuse(seqs, cfg: FusionConfig | None = None, calibrators=None, lifts=None, crop_model=None):
    cfg = cfg or FusionConfig()
    return [infer(s, cfg, calibrators, lifts, crop_model) for s in seqs]
