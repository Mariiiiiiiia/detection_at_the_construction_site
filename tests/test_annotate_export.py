import importlib.util
import sys
from pathlib import Path

import numpy as np

from ppe.schema import NOT_WORN, UNSEEN, WORN, TrackSequence

spec = importlib.util.spec_from_file_location(
    "annotate_export", Path(__file__).resolve().parents[1] / "scripts" / "annotate_export.py")
ae = importlib.util.module_from_spec(spec)
sys.modules["annotate_export"] = ae
spec.loader.exec_module(ae)

XML = """<annotations>
<track id="7" label="person">
 <box frame="0" outside="0" xtl="10" ytl="10" xbr="60" ybr="160"><attribute name="helmet">worn</attribute><attribute name="vest">worn</attribute><attribute name="gloves">unseen</attribute></box>
 <box frame="1" outside="0" xtl="12" ytl="10" xbr="62" ybr="160"/>
 <box frame="2" outside="0" xtl="14" ytl="10" xbr="64" ybr="160"><attribute name="helmet">not_worn</attribute></box>
 <box frame="3" outside="1" xtl="14" ytl="10" xbr="64" ybr="160"/>
</track></annotations>"""


def test_parse_and_label(tmp_path):
    p = tmp_path / "a.xml"
    p.write_text(XML)
    gt = ae.parse_cvat_video(p)
    assert len(gt) == 1 and sorted(gt[0]["frames"]) == [0, 1, 2]
    assert gt[0]["frames"][1][1]["helmet"] == WORN  # carried forward
    assert gt[0]["frames"][2][1]["helmet"] == NOT_WORN

    T = 4
    boxes = np.array([[10, 10, 60, 160], [12, 10, 62, 160], [14, 10, 64, 160], [14, 10, 64, 160]], float)
    other = np.array([[300, 10, 350, 160]] * T, float)
    mk = lambda tid, b: TrackSequence(tid, np.arange(T), np.zeros((T, 3)), np.ones((T, 3)),  # noqa: E731
                                      np.ones((T, 3)), meta={"boxes": b})
    out = ae.label_sequences([mk(0, other), mk(1, boxes)], gt)
    assert len(out) == 1 and out[0].track_id == 1
    lab = out[0].label
    assert list(lab[0]) == [WORN, WORN, UNSEEN]
    assert lab[2, 0] == NOT_WORN
    assert (lab[3] == ae.IGNORE).all()
