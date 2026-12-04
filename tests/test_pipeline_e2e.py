import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from ppe.fusion import FusionConfig
from ppe.pipeline import FrontEnd, extract_sequences, fuse
from ppe.schema import Detection
from ppe.viz import render_video
from test_perception import box, person


class StubPose:
    def __call__(self, frame):
        return [person()]


class StubDetector:
    """Helmet visible on every frame, vest never detected."""

    def __call__(self, frame):
        return [Detection(box(140, 55, 40, 30), "helmet", 0.9)]


def make_video(path, n=30, size=(640, 480)):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, size)
    for _ in range(n):
        w.write(np.zeros((size[1], size[0], 3), np.uint8))
    w.release()


def test_video_to_posteriors_to_render(tmp_path):
    vid = tmp_path / "in.mp4"
    make_video(vid)
    seqs = extract_sequences(vid, FrontEnd(StubDetector(), StubPose()), min_len=5)
    assert len(seqs) == 1 and len(seqs[0]) == 30
    (p,) = fuse(seqs, FusionConfig())
    assert p[-1, 0] > 0.9  # helmet seen
    assert p[-1, 1] < 0.1  # vest visible but never detected -> not worn
    out = tmp_path / "out.mp4"
    render_video(vid, out, seqs, [p])
    assert out.exists() and out.stat().st_size > 0
