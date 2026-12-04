"""Draw tracks and per-item status on a video."""
from __future__ import annotations

import numpy as np

from .fusion.decision import decide
from .schema import ITEMS, NOT_WORN, UNSEEN, WORN

COLORS = {WORN: (60, 180, 75), NOT_WORN: (40, 40, 230), UNSEEN: (160, 160, 160)}  # BGR
TEXT = {WORN: "ok", NOT_WORN: "NO", UNSEEN: "?"}


def render_video(video_path, out_path, seqs, posts, tau=0.9, stride=1, fps=None):
    import cv2

    from .pipeline import iter_frames

    lookup = {}
    for s, p in zip(seqs, posts):
        dec = decide(p, tau)
        for t, f in enumerate(s.frames):
            b = s.meta["boxes"][t]
            if not np.isnan(b).any():
                lookup.setdefault(int(f), []).append((s.track_id, b, dec[t], p[t]))
    cap = cv2.VideoCapture(str(video_path))
    fps = fps or cap.get(cv2.CAP_PROP_FPS) or 25
    cap.release()
    writer = None
    for k, frame in iter_frames(video_path, stride):
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps / stride, (w, h))
        h, w = frame.shape[:2]
        for tid, b, dec, p in lookup.get(k // stride, []):
            x1, y1, x2, y2 = map(int, b)
            bad = (dec == NOT_WORN).any()
            cv2.rectangle(frame, (x1, y1), (x2, y2), (40, 40, 230) if bad else (60, 180, 75), 2)
            # Place the 3-line status stack above the box when there is room, else neatly inside the top.
            inside = y1 < 48
            base_y = min(h - 46, max(16, y1 + 16)) if inside else y1 - 6
            tx = max(4, min(w - 100, x1 + (4 if inside else 0)))
            for i, name in enumerate(ITEMS):
                ty = base_y + 15 * i if inside else base_y - 15 * i
                label = f"{name[:3]} {TEXT[int(dec[i])]} {p[i]:.2f}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                cv2.rectangle(frame, (tx - 2, ty - th - 2), (tx + tw + 2, ty + 3), (20, 20, 20), -1)
                cv2.putText(frame, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, COLORS[int(dec[i])], 1, cv2.LINE_AA)
            cv2.putText(frame, f"#{tid}", (max(4, x1), min(h - 6, y2 + 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        writer.write(frame)
    if writer:
        writer.release()
