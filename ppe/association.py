"""Attach PPE detections to people through body-part regions of the pose."""
from __future__ import annotations

import numpy as np

from . import geometry as G
from .schema import Detection, ItemObs, PersonObs

MIN_CONTAIN = {"helmet": 0.4, "vest": 0.4, "gloves": 0.3}
BARE_CONTAIN = {"head": 0.4, "hand": 0.3, "novest": 0.4}  # bare head / bare hand = explicit evidence of "not worn"
GLOVE_VIS_THR = 0.3


def _greedy(scores, owners_key):
    """scores: list of (score, det_idx, owner) -> {det_idx: owner}, one owner per det,
    and at most one det per owner key."""
    taken_d, taken_o, out = set(), set(), {}
    for sc, d, o in sorted(scores, key=lambda x: -x[0]):
        key = owners_key(o)
        if d in taken_d or key in taken_o:
            continue
        taken_d.add(d)
        taken_o.add(key)
        out[d] = o
    return out


def associate(persons: list[PersonObs], dets: list[Detection], img_w: int, img_h: int):
    """Returns, per person, [ItemObs(helmet), ItemObs(vest), ItemObs(gloves)]."""
    obs = [[ItemObs(), ItemObs(), ItemObs()] for _ in persons]
    heads = [G.head_region(p.kpts, p.bbox, img_w, img_h) for p in persons]
    torsos = [G.torso_region(p.kpts, p.bbox, img_w, img_h) for p in persons]
    wrists = [G.wrist_regions(p.kpts, p.bbox, img_w, img_h) for p in persons]

    for pi in range(len(persons)):
        # If the head box is clipped by the top edge of the frame, helmet observability is zero.
        head_clipped = heads[pi][0][1] <= 2.0 and persons[pi].bbox[1] <= 2.0
        obs[pi][0].vis = 0.0 if head_clipped else heads[pi][1]
        obs[pi][1].vis = torsos[pi][1]
        w = [v for _, v in wrists[pi]]
        obs[pi][2].vis = float(max(w)) if w else 0.0

    by_cls = {c: [(k, d) for k, d in enumerate(dets) if d.cls == c] for c in list(MIN_CONTAIN) + list(BARE_CONTAIN)}

    # helmet / vest: one box per person
    for item, c in ((0, "helmet"), (1, "vest")):
        cand = []
        for k, d in by_cls[c]:
            for pi in range(len(persons)):
                region = heads[pi][0] if item == 0 else torsos[pi][0]
                cont = G.containment(d.bbox, region)
                if cont >= MIN_CONTAIN[c]:
                    cand.append((d.conf * cont, k, pi))
        for k, pi in _greedy(cand, owners_key=lambda o: o).items():
            d = dets[k]
            obs[pi][item].conf = float(d.conf)
            if item == 0:
                _, _, eye_y, s = heads[pi]
                hc = 0.5 * (heads[pi][0][0] + heads[pi][0][2])
                obs[pi][item].geom = G.helmet_on_head(d.bbox, eye_y, hc, s)

    # bare head: explicit "no helmet" evidence, one box per person
    cand = []
    for k, d in by_cls["head"]:
        for pi in range(len(persons)):
            hb = heads[pi][0]
            cx, cy = 0.5 * (d.bbox[0] + d.bbox[2]), 0.5 * (d.bbox[1] + d.bbox[3])
            if G.containment(d.bbox, hb) >= BARE_CONTAIN["head"] or (hb[0] <= cx <= hb[2] and hb[1] <= cy <= hb[3]):
                cand.append((d.conf, k, pi))
    for k, pi in _greedy(cand, owners_key=lambda o: o).items():
        obs[pi][0].neg = float(dets[k].conf)

    # bare torso (`none` = "no vest"): explicit negative evidence for the vest, one box per person
    cand = []
    for k, d in by_cls["novest"]:
        for pi in range(len(persons)):
            tb = torsos[pi][0]
            cx, cy = 0.5 * (d.bbox[0] + d.bbox[2]), 0.5 * (d.bbox[1] + d.bbox[3])
            if G.containment(d.bbox, tb) >= BARE_CONTAIN["novest"] or (tb[0] <= cx <= tb[2] and tb[1] <= cy <= tb[3]):
                cand.append((d.conf, k, pi))
    for k, pi in _greedy(cand, owners_key=lambda o: o).items():
        obs[pi][1].neg = float(dets[k].conf)

    # gloves: one box per (person, wrist)
    cand = []
    for k, d in by_cls["gloves"]:
        for pi in range(len(persons)):
            for wi, (wb, _) in enumerate(wrists[pi]):
                cont = G.containment(d.bbox, wb)
                cx, cy = 0.5 * (d.bbox[0] + d.bbox[2]), 0.5 * (d.bbox[1] + d.bbox[3])
                centre_in = wb[0] <= cx <= wb[2] and wb[1] <= cy <= wb[3]
                if cont >= MIN_CONTAIN["gloves"] or centre_in:
                    cand.append((d.conf * max(cont, 0.3), k, (pi, wi)))
    assigned = _greedy(cand, owners_key=lambda o: o)
    per_wrist = {}
    for k, (pi, wi) in assigned.items():
        per_wrist[(pi, wi)] = float(dets[k].conf)
    for pi in range(len(persons)):
        vals = []
        for wi, (_, v) in enumerate(wrists[pi]):
            if v >= GLOVE_VIS_THR:  # only visible hands vote
                vals.append(per_wrist.get((pi, wi), 0.0))
        if vals:
            obs[pi][2].conf = float(min(vals))  # worst visible hand decides

    # bare hands: any visible bare hand is explicit "no gloves" evidence
    cand = []
    for k, d in by_cls["hand"]:
        for pi in range(len(persons)):
            for wi, (wb, _) in enumerate(wrists[pi]):
                cx, cy = 0.5 * (d.bbox[0] + d.bbox[2]), 0.5 * (d.bbox[1] + d.bbox[3])
                if G.containment(d.bbox, wb) >= BARE_CONTAIN["hand"] or (wb[0] <= cx <= wb[2] and wb[1] <= cy <= wb[3]):
                    cand.append((d.conf, k, (pi, wi)))
    for k, (pi, wi) in _greedy(cand, owners_key=lambda o: o).items():
        if wrists[pi][wi][1] >= GLOVE_VIS_THR:
            obs[pi][2].neg = max(obs[pi][2].neg, float(dets[k].conf))
    return obs
