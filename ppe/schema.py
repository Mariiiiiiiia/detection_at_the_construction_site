"""Shared data structures.

Latent state of one item of one worker is binary (WORN / NOT_WORN). "Unseen" is
not a latent state: it is a label code used in annotation and an output of the
decision rule (the posterior is not decisive because evidence is old/invisible).
Keeping it out of the latent space lets the filter remember the state across
an occlusion instead of forgetting it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

ITEMS = ("helmet", "vest", "gloves")
N_ITEMS = len(ITEMS)

WORN, NOT_WORN, UNSEEN = 0, 1, 2  # label / decision codes


@dataclass
class Detection:
    bbox: np.ndarray  # xyxy, pixels
    cls: str
    conf: float


@dataclass
class PersonObs:
    bbox: np.ndarray  # xyxy
    kpts: np.ndarray  # (17, 3) COCO keypoints: x, y, conf
    conf: float = 1.0
    track_id: int = -1


@dataclass
class ItemObs:
    """What the front end observed for one item of one person in one frame."""

    conf: float = 0.0  # raw detector confidence of the associated box, 0 = none
    vis: float = 0.0  # 0..1, is the relevant body part observable
    geom: float = 1.0  # 0..1, is the item placed as if worn (helmet on head)
    neg: float = 0.0  # confidence of a *bare* head / hand detected in the region (explicit 'not worn'), 0 = none
    crop: float = float("nan")  # P(worn) of the crop classifier on the pose region (ppe/crop_head.py), NaN = not computed / not visible


@dataclass
class TrackSequence:
    """Per-worker evidence over time, the input to the fusion stage."""

    track_id: int
    frames: np.ndarray  # (T,) frame indices
    det_conf: np.ndarray  # (T, 3)
    vis: np.ndarray  # (T, 3)
    geom: np.ndarray  # (T, 3)
    label: Optional[np.ndarray] = None  # (T, 3) codes WORN/NOT_WORN/UNSEEN
    truth: Optional[np.ndarray] = None  # (T, 3) hidden latent state (synthetic only)
    meta: dict = field(default_factory=dict)
    neg_conf: Optional[np.ndarray] = None  # (T, 3) bare head / bare hand evidence; None = detector has no such classes
    crop_p: Optional[np.ndarray] = None  # (T, 3) crop-classifier P(worn), NaN where not computed; None = no crop classifier was used

    def __len__(self) -> int:
        return len(self.frames)

    @staticmethod
    def from_obs(track_id: int, frames, obs: list[list[ItemObs]]) -> "TrackSequence":
        """obs[t][i] -> ItemObs for frame t, item i."""
        T = len(frames)
        c = np.zeros((T, N_ITEMS))
        v = np.zeros((T, N_ITEMS))
        g = np.ones((T, N_ITEMS))
        n = np.zeros((T, N_ITEMS))
        k = np.full((T, N_ITEMS), np.nan)
        for t in range(T):
            for i in range(N_ITEMS):
                c[t, i], v[t, i], g[t, i] = obs[t][i].conf, obs[t][i].vis, obs[t][i].geom
                n[t, i], k[t, i] = obs[t][i].neg, obs[t][i].crop
        return TrackSequence(track_id, np.asarray(frames), c, v, g, neg_conf=n, crop_p=None if np.isnan(k).all() else k)
