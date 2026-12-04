"""Method registry for ablations. Every entry maps a track to P(worn) (T, 3)."""
from __future__ import annotations

import numpy as np

from .crop_veto import track_crop_logit_veto
from .debounce import track_debounce
from .ensemble import track_ensemble
from .joint import FusionConfig, infer
from .smoothing import (
    track_ema, track_ema_helmet_visibility, track_hysteresis, track_majority,
    track_short_hold, track_visibility_window, track_window,
)


def raw_hard(seq, thr: float = 0.5):
    """E0: per-frame detector output, no calibration, no memory."""
    return (seq.det_conf > thr).astype(float)


def ema_hard(seq, win: int = 15, thr: float = 0.5):
    """E2: HKUST-style integration of the raw per-frame decision over the track."""
    x = (seq.det_conf > thr).astype(float)
    out = np.empty_like(x)
    for t in range(len(x)):
        out[t] = x[max(0, t - win + 1): t + 1].mean(axis=0)
    return out


BASE = FusionConfig()

FUSION_METHODS = {
    "E3_evidence": BASE.with_(use_temporal=False, use_coupling=False),
    "E4_temporal": BASE.with_(use_coupling=False),
    "E5_coupling_only": BASE.with_(use_temporal=False),
    "E6_joint": BASE,
    "E7_joint_nocalib": BASE.with_(calibrate=False),
    "E8_joint_novis": BASE.with_(use_vis=False),
    "E9_joint_online": BASE.with_(lag=0),
    "E10_joint_negevidence": BASE.with_(use_neg=True),
}

# needs a CropModel and sequences extracted with a crop scorer; kept out of METHOD_NAMES so that plain ablations skip it
CROP_METHODS = {"E11_joint_crop": BASE.with_(use_crop=True)}

TRACK_METHODS = {
    "E12_track_window": track_window,
    "E13_track_debounce": track_debounce,
    "E14_track_ema": track_ema,
    "E15_track_majority": track_majority,
    "E16_track_hysteresis": track_hysteresis,
    "E17_track_visibility_window": track_visibility_window,
    "E18_track_short_hold": track_short_hold,
    "E19_ema_helmet_visibility": track_ema_helmet_visibility,
    "E20_track_ensemble": track_ensemble,
    "E21_crop_logit_veto": track_crop_logit_veto,
}
METHOD_NAMES = ["E0_raw", "E2_ema"] + list(FUSION_METHODS) + list(TRACK_METHODS)


def uses_neg(name) -> bool:
    return name in FUSION_METHODS and FUSION_METHODS[name].use_neg


def run_method(name, seq, calibrators=None, lifts=None, cfg_override=None, crop_model=None):
    if name == "E0_raw":
        return raw_hard(seq)
    if name == "E2_ema":
        return ema_hard(seq)
    if name in TRACK_METHODS:
        return TRACK_METHODS[name](seq)
    cfg = cfg_override or FUSION_METHODS.get(name) or CROP_METHODS[name]
    return infer(seq, cfg, calibrators, lifts, crop_model)
