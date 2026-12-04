"""Thin wrappers around ultralytics models (imported lazily).

Detector confidence threshold is deliberately low: the fusion stage works on
calibrated probabilities, and weak detections are exactly the evidence it needs.
"""
from __future__ import annotations

import numpy as np

from .schema import Detection, PersonObs

# model class name -> canonical name used by the pipeline (SH17 naming by default)
DEFAULT_CLASS_MAP = {
    "helmet": "helmet", "hard-hat": "helmet", "hardhat": "helmet",
    "safety-vest": "vest", "vest": "vest",
    "gloves": "gloves", "glove": "gloves",
    "head": "head", "hands": "hand", "hand": "hand", "person": "person",
    # models trained on Ultralytics Construction-PPE with its own class names (no remapping at training time):
    # no_helmet / no_gloves are the explicit "bare head / bare hand" evidence classes
    "no_helmet": "head", "no_gloves": "hand",
    "none": "novest",     # Construction-PPE `none` = explicit "no vest" (see ppe/cppe.py); only meaningful for models trained there
}


class PPEDetector:
    def __init__(self, weights: str, class_map=None, conf: float = 0.05, imgsz: int = 960,
                 device=None, architecture="yolo"):
        if architecture == "rtdetr":
            from ultralytics import RTDETR

            self.model = RTDETR(weights)
        else:
            from ultralytics import YOLO

            self.model = YOLO(weights)
        self.class_map = class_map or DEFAULT_CLASS_MAP
        self.conf, self.imgsz, self.device = conf, imgsz, device

    def __call__(self, frame) -> list[Detection]:
        r = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz, device=self.device,
                               verbose=False)[0]
        names = r.names
        out = []
        for b, c, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                           r.boxes.cls.cpu().numpy()):
            name = self.class_map.get(str(names[int(k)]).lower())
            if name:
                out.append(Detection(b.astype(float), name, float(c)))
        return out


class PoseEstimator:
    def __init__(self, weights: str = "yolo11n-pose.pt", conf: float = 0.25, imgsz: int = 960,
                 device=None):
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.conf, self.imgsz, self.device = conf, imgsz, device

    def __call__(self, frame) -> list[PersonObs]:
        r = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz, device=self.device,
                               verbose=False)[0]
        if r.keypoints is None or r.boxes is None or len(r.boxes) == 0:
            return []
        kp = r.keypoints.data.cpu().numpy()  # (N, 17, 3)
        bx = r.boxes.xyxy.cpu().numpy()
        cf = r.boxes.conf.cpu().numpy()
        return [PersonObs(bx[i].astype(float), kp[i].astype(float), float(cf[i])) for i in range(len(bx))]
