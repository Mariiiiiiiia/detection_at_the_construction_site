"""Ultralytics Construction-PPE (11 classes, with explicit "no_*" classes) -> our schema.

The class `none` is used as the explicit "no vest" label (hypothesis from the label statistics: a `none` box is on 79% of persons
without a vest box and on 9% of persons with one; the docs list no `no_vest`). Verify before quoting it in a paper.

Unlike SH17 this dataset has real negative labels (no_helmet, no_gloves), so per-person states
come from annotation, not from "a bare head box without a helmet box". There is no
`no_vest` class, so the vest state is WORN with a vest box, NOT_WORN with a `none` box and no vest box, otherwise UNSEEN.
"""
from __future__ import annotations

import numpy as np

from .schema import NOT_WORN, UNSEEN, WORN

# index order as published in the Ultralytics docs (verify with the geometry check in notebook 06)
CPPE_NAMES = ["helmet", "gloves", "vest", "boots", "goggles", "none", "person",
              "no_helmet", "no_goggle", "no_gloves", "no_boots"]
# our 6-class detector schema: person, head (bare), hand (bare), gloves, helmet, vest
TO_OURS = {"person": "person", "no_helmet": "head", "no_gloves": "hand",
           "gloves": "gloves", "helmet": "helmet", "vest": "vest"}
OUR_NAMES = ["person", "head", "hand", "gloves", "helmet", "vest"]


def _centre_in(box, person):
    cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
    return person[0] <= cx <= person[2] and person[1] <= cy <= person[3]


def explicit_states(boxes: dict) -> np.ndarray:
    """boxes: {'person': [...], 'helmet': [...], 'no_helmet': [...], 'gloves': [...], 'no_gloves': [...],
    'vest': [...]} xyxy -> (P, 3) codes WORN / NOT_WORN / UNSEEN for (helmet, vest, gloves)."""
    get = lambda k: boxes.get(k, [])  # noqa: E731
    out = []
    for person in get("person"):
        inside = lambda k: [b for b in get(k) if _centre_in(b, person)]  # noqa: E731
        pos_h, neg_h = inside("helmet"), inside("no_helmet")
        pos_g, neg_g = inside("gloves"), inside("no_gloves")
        if neg_h and not pos_h:
            helmet = NOT_WORN
        elif pos_h and not neg_h:
            helmet = WORN
        else:
            helmet = UNSEEN  # nothing annotated, or contradictory
        if neg_g:
            gloves = NOT_WORN  # any visible bare hand
        elif pos_g:
            gloves = WORN
        else:
            gloves = UNSEEN
        pos_v, neg_v = inside("vest"), inside("none")
        if neg_v and not pos_v:
            vest = NOT_WORN
        elif pos_v and not neg_v:
            vest = WORN
        else:
            vest = UNSEEN
        out.append([helmet, vest, gloves])
    return np.asarray(out, int).reshape(-1, 3)
