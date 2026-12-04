"""Person trackers: Kalman+ByteTrack (via ultralytics) and zero-dependency IoU fallback.

Any tracker that returns a stable track id per person box can be plugged into
`FrontEnd` - only `update(boxes, scores=None) -> list[int]` is required.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    out = np.zeros((len(a), len(b)))
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            w = min(x[2], y[2]) - max(x[0], y[0])
            h = min(x[3], y[3]) - max(x[1], y[1])
            if w > 0 and h > 0:
                inter = w * h
                u = (x[2] - x[0]) * (x[3] - x[1]) + (y[2] - y[0]) * (y[3] - y[1]) - inter
                out[i, j] = inter / u
    return out


class SimpleIoUTracker:
    """IoU tracker with Hungarian matching and damped constant-velocity propagation."""

    def __init__(self, iou_thr: float = 0.25, max_age: int = 30, vel_decay: float = 0.8):
        self.iou_thr, self.max_age, self.vel_decay = iou_thr, max_age, vel_decay
        self.tracks: dict[int, dict] = {}
        self.next_id = 0

    def update(self, boxes, scores=None) -> list[int]:
        del scores
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        ids = list(self.tracks)
        pred = [self.tracks[i]["box"] + self.tracks[i]["vel"] for i in ids]
        out = [-1] * len(boxes)
        if ids and len(boxes):
            cost = 1.0 - iou_matrix(pred, boxes)
            for r, c in zip(*linear_sum_assignment(cost)):
                if 1.0 - cost[r, c] >= self.iou_thr:
                    t = self.tracks[ids[r]]
                    t["vel"] = 0.5 * t["vel"] + 0.5 * (boxes[c] - t["box"])
                    t["box"], t["age"] = boxes[c], 0
                    out[c] = ids[r]
        for k in range(len(boxes)):
            if out[k] < 0:
                self.tracks[self.next_id] = {"box": boxes[k], "vel": np.zeros(4), "age": 0}
                out[k] = self.next_id
                self.next_id += 1
        used = set(out)
        for i in list(self.tracks):
            if i not in used:
                t = self.tracks[i]
                t["box"] = t["box"] + t["vel"]
                t["vel"] = t["vel"] * self.vel_decay
                t["age"] += 1
                if t["age"] > self.max_age:
                    del self.tracks[i]
        return out


class _DetResults:
    """Minimal Results adapter expected by ultralytics BYTETracker."""

    def __init__(self, xyxy, conf):
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        cx = 0.5 * (self.xyxy[:, 0] + self.xyxy[:, 2])
        cy = 0.5 * (self.xyxy[:, 1] + self.xyxy[:, 3])
        w = np.maximum(self.xyxy[:, 2] - self.xyxy[:, 0], 1e-3)
        h = np.maximum(self.xyxy[:, 3] - self.xyxy[:, 1], 1e-3)
        self.xywh = np.stack([cx, cy, w, h], axis=1) if len(self.xyxy) else np.zeros((0, 4), dtype=np.float32)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.zeros(len(self.conf), dtype=np.float32)

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, idx):
        out = _DetResults.__new__(_DetResults)
        out.xyxy = self.xyxy[idx]
        out.xywh = self.xywh[idx]
        out.conf = self.conf[idx]
        out.cls = self.cls[idx]
        return out


class ByteTrackWrapper:
    """Kalman-filtered two-stage ByteTrack tracker backed by ultralytics."""

    def __init__(self, frame_rate: int = 25, track_high_thresh: float = 0.25,
                 track_low_thresh: float = 0.10, new_track_thresh: float = 0.25,
                 track_buffer: int = 30, match_thresh: float = 0.80):
        from ultralytics.trackers.byte_tracker import BYTETracker

        args = SimpleNamespace(
            track_high_thresh=track_high_thresh,
            track_low_thresh=track_low_thresh,
            new_track_thresh=new_track_thresh,
            track_buffer=track_buffer,
            match_thresh=match_thresh,
            fuse_score=True,
        )
        self._tracker = BYTETracker(args, frame_rate=frame_rate)
        self._fallback_id = 100000

    def update(self, boxes, scores=None) -> list[int]:
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        n = len(boxes)
        if n == 0:
            self._tracker.update(_DetResults(np.zeros((0, 4), dtype=np.float32), np.zeros(0, dtype=np.float32)))
            return []
        conf = np.ones(n, dtype=np.float32) if scores is None else np.asarray(scores, dtype=np.float32).reshape(-1)
        tracked = self._tracker.update(_DetResults(boxes, conf))
        out = [-1] * n
        for row in tracked:
            tid = int(row[4])
            det_idx = int(row[7])
            if 0 <= det_idx < n:
                out[det_idx] = tid
        for k in range(n):
            if out[k] < 0:
                self._fallback_id += 1
                out[k] = self._fallback_id
        return out


def make_tracker(kind: str = "bytetrack", frame_rate: int = 25):
    """Build requested tracker, falling back to SimpleIoUTracker if ultralytics/lap is absent."""
    if kind == "iou":
        return SimpleIoUTracker()
    try:
        return ByteTrackWrapper(frame_rate=frame_rate)
    except Exception:
        return SimpleIoUTracker()
