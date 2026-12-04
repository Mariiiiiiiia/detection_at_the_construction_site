"""Run the heavy front end once: video -> per-worker evidence sequences (.npz).

Usage:
  python scripts/extract_sequences.py --video clip.mp4 --detector weights/ppe_best.pt --out seq/clip.npz
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ppe.config import load_yaml  # noqa: E402
from ppe.detect import PPEDetector, PoseEstimator  # noqa: E402
from ppe.io import save_sequences  # noqa: E402
from ppe.pipeline import FrontEnd, extract_sequences  # noqa: E402


def build_frontend(cfg, detector=None, pose=None, device=None, crop_model=None):
    m = cfg["models"]
    det = PPEDetector(detector or m["detector"], conf=m.get("det_conf", 0.05),
                      imgsz=m.get("imgsz", 960), device=device)
    pos = PoseEstimator(pose or m["pose"], imgsz=m.get("imgsz", 960), device=device)
    crop_path = crop_model or m.get("crop_model")
    crops = None
    if crop_path:  # DINOv2 + linear heads on pose crops (notebook 10): adds ItemObs.crop
        from ppe.crop_head import CropModel, CropScorer

        crops = CropScorer(CropModel.load(crop_path), device=device)
    return FrontEnd(det, pos, crops=crops)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--detector")
    ap.add_argument("--pose")
    ap.add_argument("--device")
    ap.add_argument("--crop-model", help="crop_head.npz from notebook 10 (adds crop-classifier evidence)")
    ap.add_argument("--max-frames", type=int)
    a = ap.parse_args()
    cfg = load_yaml(a.config)
    fe = build_frontend(cfg, a.detector, a.pose, a.device, a.crop_model)
    v = cfg.get("video", {})
    seqs = extract_sequences(a.video, fe, v.get("stride", 1), a.max_frames, v.get("min_track_len", 10))
    save_sequences(seqs, a.out, a.video)
    print(f"{len(seqs)} tracks -> {a.out}")


if __name__ == "__main__":
    main()
