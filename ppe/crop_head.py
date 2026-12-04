"""Crop evidence for the pipeline: frozen DINOv2 on pose-defined regions + a linear head + fusion with the detector.

Notebook 09/09b showed that a linear layer on frozen DINOv2 features of the pose crops (head / torso / wrist) fused with the
detector evidence beats a fine-tuned crop CNN. Nothing but the linear layers is trained, and they are tiny: everything lives in
one `.npz` (`CropModel`) that notebook 10 produces and `scripts/run_video.py --crop-model` consumes.

CropEncoder   frozen DINOv2 (transformers, imported lazily): list of RGB crops -> L2-normalised CLS features
CropModel     per-region logistic heads (P(worn) of a crop) and, per item, the logistic fusion with the detector evidence
CropScorer    runs the crops of all visible people of a frame through the encoder and writes ItemObs.crop
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .roi import det_features, expand_box, fit_logreg, logit, person_regions, predict_logreg
from .schema import N_ITEMS

REGION_OF_ITEM = ("head", "torso", "hand")          # helmet, vest, gloves
KEYS_OF_REGION = {"head": ("head",), "torso": ("torso",), "hand": ("wrist0", "wrist1")}
VIS_MIN = 0.3                                         # a region below this visibility is not classified (as when training)
MODEL_ID = "facebook/dinov2-small"
MARGIN = 0.25


class CropEncoder:
    """Frozen DINOv2 -> normalised CLS embedding. Lazy: transformers/torch are imported on first use."""

    def __init__(self, model_id: str = MODEL_ID, device=None, batch: int = 64):
        self.model_id, self.device, self.batch = model_id, device, batch
        self._m = self._proc = None

    def _load(self):
        import torch
        from transformers import AutoImageProcessor, AutoModel

        self._torch = torch
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._m = AutoModel.from_pretrained(self.model_id).to(self.device).eval()
        self._proc = AutoImageProcessor.from_pretrained(self.model_id)

    def embed(self, crops) -> np.ndarray:
        """crops: list of RGB uint8 images (H, W, 3). Returns (n, d) float32."""
        if not len(crops):
            return np.zeros((0, 0), np.float32)
        if self._m is None:
            self._load()
        from PIL import Image

        out = []
        with self._torch.no_grad():
            for i in range(0, len(crops), self.batch):
                x = self._proc(images=[Image.fromarray(np.ascontiguousarray(c)) for c in crops[i:i + self.batch]],
                               return_tensors="pt").to(self.device)
                f = self._m(**x).last_hidden_state[:, 0]
                out.append(self._torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy())
        return np.concatenate(out)


def fit_head(X, y, l2: float = 2e-3) -> dict:
    """Standardise on the training set and fit a logistic layer. y = 1 for 'worn'."""
    X = np.asarray(X, float)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    return dict(w=fit_logreg((X - mu) / sd, np.asarray(y, float), l2=l2), mu=mu, sd=sd)


# sign constraints of the fusion: more detector confidence / more crop "worn" can only raise P(worn), more confidence of a
# *bare* part can only lower it (intercept and the "was detected" flags are free). Without them a few dozen bare-part
# detections let the fit learn "a confident bare head means worn".
_DET_BOUNDS = [(None, None), (0, None), (None, None), (None, 0), (None, None)]     # intercept, logit(conf), flag, logit(neg), flag
_F_BOUNDS = _DET_BOUNDS + [(0, None)]                                                # + crop logit


def fit_fusion(conf, neg, p_crop, worn):
    """Logistic fusion weights of one item: F = detector (+ bare part) + crop logit, D2 = detector (+ bare part) only.

    D2 is the fallback for frames without a crop probability (region not visible)."""
    conf, neg, p_crop, worn = (np.asarray(v, float) for v in (conf, neg, p_crop, worn))
    det = det_features(conf, neg)
    w_d2 = fit_logreg(det, worn, bounds=_DET_BOUNDS)
    ok = ~np.isnan(p_crop)
    w_f = fit_logreg(np.hstack([det[ok], logit(p_crop[ok])[:, None]]), worn[ok], bounds=_F_BOUNDS)
    return w_f, w_d2


class CropModel:
    """heads[region] = dict(w, mu, sd); fuse_f[item], fuse_d2[item] = logistic weights (item order helmet, vest, gloves)."""

    def __init__(self, heads: dict, fuse_f: list, fuse_d2: list, model_id: str = MODEL_ID, margin: float = MARGIN):
        assert set(heads) == set(REGION_OF_ITEM) and len(fuse_f) == len(fuse_d2) == N_ITEMS
        self.heads, self.fuse_f, self.fuse_d2 = heads, fuse_f, fuse_d2
        self.model_id, self.margin = model_id, margin

    def p_worn(self, region: str, feats) -> np.ndarray:
        h = self.heads[region]
        return predict_logreg(h["w"], (np.asarray(feats, float) - h["mu"]) / h["sd"])

    def fused(self, item: int, conf, neg, crop_p) -> np.ndarray:
        """P(worn) from detector evidence and, where available (not NaN), the crop probability."""
        conf, neg, crop_p = (np.asarray(v, float) for v in (conf, neg, crop_p))
        det = det_features(conf, neg)
        p = predict_logreg(self.fuse_d2[item], det)
        has = ~np.isnan(crop_p)
        if has.any():
            p[has] = predict_logreg(self.fuse_f[item], np.hstack([det[has], logit(crop_p[has])[:, None]]))
        return p

    def save(self, path):
        d = {"model_id": np.array(self.model_id), "margin": np.array(self.margin)}
        for r, h in self.heads.items():
            d[f"head_{r}_w"], d[f"head_{r}_mu"], d[f"head_{r}_sd"] = h["w"], h["mu"], h["sd"]
        for i in range(N_ITEMS):
            d[f"fuse_{i}_F"], d[f"fuse_{i}_D2"] = self.fuse_f[i], self.fuse_d2[i]
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **d)

    @classmethod
    def load(cls, path) -> "CropModel":
        z = np.load(path, allow_pickle=False)
        heads = {r: dict(w=z[f"head_{r}_w"], mu=z[f"head_{r}_mu"], sd=z[f"head_{r}_sd"]) for r in REGION_OF_ITEM}
        return cls(heads, [z[f"fuse_{i}_F"] for i in range(N_ITEMS)], [z[f"fuse_{i}_D2"] for i in range(N_ITEMS)],
                   str(z["model_id"]), float(z["margin"]))


class CropScorer:
    """Frame-level front-end stage: fills ItemObs.crop for every person and item whose region is visible."""

    def __init__(self, model: CropModel, encoder=None, device=None):
        self.model = model
        self.encoder = encoder or CropEncoder(model.model_id, device)

    def annotate(self, frame_bgr, persons, obs):
        h, w = frame_bgr.shape[:2]
        crops, owners = [], []
        for pi, p in enumerate(persons):
            regs = person_regions(p.kpts, p.bbox, w, h)
            for item, region in enumerate(REGION_OF_ITEM):
                for key in KEYS_OF_REGION[region]:
                    box, vis = regs[key]
                    eb = expand_box(box, self.model.margin, w, h) if vis > VIS_MIN else None
                    if eb is None:
                        continue
                    crops.append(frame_bgr[eb[1]:eb[3], eb[0]:eb[2], ::-1])    # BGR -> RGB
                    owners.append((pi, item, region))
        if not crops:
            return obs
        feats = self.encoder.embed(crops)
        per = {}
        for (pi, item, region), f in zip(owners, feats):
            per.setdefault((pi, item), []).append((region, f))
        for (pi, item), lst in per.items():
            ps = [float(self.model.p_worn(region, f[None])[0]) for region, f in lst]
            obs[pi][item].crop = min(ps)            # gloves: the worst visible hand decides (as for the detector)
        return obs
