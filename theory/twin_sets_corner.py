#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
twin_sets_corner.py -- correction of twin_sets.py, twin_flip.py and finite_optimum.network_rule for one place on the path.

What was wrong: the window of path edge r (counted from 0 at the end 'top') is complete, so those programs took its decision
from the table of the interior.  But the receptive field at that edge still sees the corner of the patch, and the law keeps a
table of its own for it (law_r.Tables.top).  For the Accurate network that decision differs from the interior's in 40 of the
16,064 corner windows (20 windows of 13 events, all with an output close to zero); for the Fast network in none.

Here edge r is a class of its own.  Commands:

    python twin_sets_corner.py pairs                     the 260 announced pairs again: strings left, twins or not; against the runs
    python twin_sets_corner.py bound MODEL d [d ...]     twins with one event left, and with the same flip, as in the two programs
    python twin_sets_corner.py matching MODEL d [d ...]  least failing size with matching (equal weights) with the corrected class
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import finite_optimum as FO  # noqa: E402
import twin_flip as TF  # noqa: E402
import twin_sets as TS  # noqa: E402

BIG = TS.BIG


def rule(model, d):
    P, f, t = TS.rule(model, d)
    r = TS.REACH[model][0]
    c = "edge r"
    P.bits[c], P.offset[c] = P.W, P.size
    P.idx[c] = P.idx[(0, 0)] - P.offset[(0, 0)] + P.size
    P.size += 1 << P.W
    assert P.cls[r] == (0, 0)
    P.cls[r] = c
    P.classes = list(P.classes) + [c]
    f = np.concatenate([f, np.full(1 << P.W, -1, dtype=f.dtype)])
    for key, val in t.top.items():
        if not val[-1]:
            continue
        v = val[0]
        for k in range(r):
            v ^= val[1 + k]
        e = P.offset[c] + int(key[0:2 * r + 1], 2)
        assert f[e] in (-1, v), "the decision at edge r depends on more than its window"
        f[e] = v
    return P, f, t


def pairs():
    pred = json.load(open(os.path.join(HERE, "predictions_twins.json"), encoding="utf-8"))["models"]
    res = os.path.join(os.path.dirname(HERE), "runs", "output")
    for model, by_d in pred.items():
        tag = {"fast": "twins_fast", "accurate": "twins_acc"}[model]
        for d, spec in by_d.items():
            P, f, _t = rule(model, int(d))
            rows = {}
            for path in glob.glob(os.path.join(res, "law-twins-%s" % ("fast" if model == "fast" else "acc"), "%s_d%s_records.jsonl" % (tag, d))):
                for line in open(path, encoding="utf-8"):
                    o = json.loads(line)
                    if not o.get("header"):
                        rows[o["F"]] = o
            twins = left_ok = left_n = moved = 0
            no = []
            for q in spec["pairs"]:
                LF, LG = (P.left(f, [int(v) for v in q[k]]) for k in ("F", "G"))
                is_twin = all(u ^ v for u, v in zip(LF, LG))
                twins += is_twin
                if not is_twin:
                    no.append((q["kind"], q["F"], q["G"]))
                for k, L in (("F", LF), ("G", LG)):
                    s = "".join(map(str, L))
                    moved += int(s != q["left_" + k])
                    if q[k] in rows:
                        left_n += 1
                        left_ok += int(rows[q[k]]["R"] == s)
            print("%-8s d = %s: %d of %d announced pairs are twins under the corrected rule; strings that change %d; strings left in the run as the corrected rule says: %d of %d  %s"
                  % (model, d, twins, len(spec["pairs"]), moved, left_ok, left_n, no), flush=True)


def bound(model, ds):
    old = json.load(open(os.path.join(HERE, "twin_bounds.json"), encoding="utf-8"))[model]
    oldf = {}
    for path in glob.glob(os.path.join(HERE, "twin_flip_%s_*.json" % model)):
        oldf.update(json.load(open(path, encoding="utf-8")))
    law = json.load(open(os.path.join(HERE, "trust_law_results.json"), encoding="utf-8"))
    for d in ds:
        t0 = time.time()
        P, f, _t = rule(model, d)
        best, rows = np.full(d, BIG, dtype=np.int64), []
        for j in range(d - 1):
            L = TS.one_event(d, j)
            c1, c0 = TF.through(P, f, L), TF.through(P, f, TS.comp(L))
            m1, m0 = int(c1[0].min()), int(c0[0].min())
            rows.append((max(m0, m1), j, m0, m1))
            for v in (0, 1):
                best = np.minimum(best, np.maximum(c1[:, v], c0[:, 1 - v]))
        b = min(rows)
        w = law[model]["by_d"].get(str(d), {}).get("2")
        o, of = old.get(str(d)), oldf.get(str(d))
        rec = {"model": model, "d": d, "least_failing_with_matching": w, "twins_with_one_event_from": b[0], "same_flip": [int(v) for v in best],
               "before": {"twins": o and o["twins_with_one_event_from"], "same_flip": of and of["by_edge"]}}
        same = (o and o["twins_with_one_event_from"]) == b[0], (of and of["by_edge"]) == rec["same_flip"]
        print("%-8s d = %3d: matching %s; twins from %d (before %s); same flip: edge 0 %d, last %d, best edge %d; unchanged: %r; %.0f s"
              % (model, d, w, b[0], o and o["twins_with_one_event_from"], best[0], best[-1], best.max(), same, time.time() - t0), flush=True)
        json.dump(rec, open(os.path.join(HERE, "twin_corner_%s_d%d.json" % (model, d)), "w", encoding="utf-8"), indent=1)


def matching(model, ds):
    law = json.load(open(os.path.join(HERE, "trust_law_results.json"), encoding="utf-8"))
    for d in ds:
        P, f, _t = rule(model, d)
        g = np.where(f < 0, 0, f)
        P0, f0, _ = TS.rule(model, d)
        print("%-8s d = %3d: least failing size, equal weights: corrected class %s; before %s; law %s"
              % (model, d, P.fewest(g)[0], P0.fewest(np.where(f0 < 0, 0, f0))[0], law[model]["by_d"].get(str(d), {}).get("2")), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["pairs"]:
        pairs()
    elif a[:1] == ["bound"]:
        bound(a[1], [int(v) for v in a[2:]])
    elif a[:1] == ["matching"]:
        matching(a[1], [int(v) for v in a[2:]])
    else:
        print(__doc__)
