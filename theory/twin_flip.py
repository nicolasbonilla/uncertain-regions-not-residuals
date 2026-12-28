#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
twin_flip.py -- twins for a second decoder that is ALSO told the network's own flip of the observable.

The pipeline adds the network's flip pre_L to the answer of the second decoder.  A second decoder could be told that bit.
Then two sets defeat it only if they leave the same residual, need opposite answers AND have the same pre_L.  On the path
the observable crosses one edge j (which one depends on the representative chosen: at one end of the path in our circuits),
pre_L is the network's decision at edge j, so the two sets must differ at edge j.
Theorem (half_code_theorem.py): the halves A = 1..t, B = t+1..2t differ in the network's answer only at edge 0, the mirror
images only at edge 2t.  The observable crosses the path at one edge, so for at least one of the two pairs the flip is the
same: the statement holds for a second decoder that is told the flip, if both ends satisfy its conditions.

    python twin_flip.py bound fast|accurate [d ...]     least size of such twins with ONE residual event, for EVERY edge j,
                                                         against the least failing size with matching (a lower bound)
    python twin_flip.py records                          the same question in the complete lists already evaluated
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import twin_sets as TS  # noqa: E402

BIG = TS.BIG


def through(P, f, L):
    """cost[j][v] = fewest faults of a string F with F_j = v that leaves L"""
    b, d, W = P.b, P.d, P.W
    NS, mask = 1 << W, (1 << W) - 1
    V = TS.cost_to_go(P, f, L)
    st = np.arange(NS)
    U = np.full(NS, BIG, dtype=np.int64)
    U[0] = 0
    out = np.full((d, 2), BIG, dtype=np.int64)
    for m in range(d + b):
        n = m - b
        new = np.full(NS, BIG, dtype=np.int64)
        for bit in ((0, 1) if m < d else (0,)):
            x = (st << 1) | bit
            c = U + bit
            if n >= 0:
                v = f[P.idx[P.cls[n]][x]]
                c = np.where((v < 0) | ((P.Fc[x] ^ v) != L[n]), BIG, c)
            np.minimum.at(new, x & mask, c)
            if m < d:
                out[m, bit] = min(int((c + V[m + 1][x & mask]).min()), BIG)
        U = np.minimum(new, BIG)
    assert int(min(out[0])) == int(min(BIG, V[0][0])), (out[0], V[0][0])
    return out


def bound(model, ds):
    law = json.load(open(os.path.join(HERE, "trust_law_results.json"), encoding="utf-8"))
    res = {}
    for d in ds:
        P, f, _t = TS.rule(model, d)
        best = np.full(d, BIG, dtype=np.int64)
        for j in range(d - 1):
            L = TS.one_event(d, j)
            c1, c0 = through(P, f, L), through(P, f, TS.comp(L))
            for v in (0, 1):
                best = np.minimum(best, np.maximum(c1[:, v], c0[:, 1 - v]))
        w = law[model]["by_d"].get(str(d), {}).get("2")
        res[d] = {"least_failing_with_matching": w, "observable_at_edge_0": int(best[0]), "observable_at_last_edge": int(best[-1]),
                  "best_edge_for_the_second_decoder": int(best.max()), "edges_equal_to_matching": int((best == w).sum()), "edges": d,
                  "plain_matching_corrects_up_to": (d - 1) // 2, "by_edge": [int(v) for v in best]}
        print("%-8s d = %3d: least failing size with matching %s; twins with the same flip from %d (observable at edge 0), %d (last edge), at most %d (best edge); equal to matching at %d of %d edges; plain matching corrects up to %d"
              % (model, d, w, best[0], best[-1], best.max(), (best == w).sum(), d, (d - 1) // 2), flush=True)
    name = os.path.join(HERE, "twin_flip_%s_%s.json" % (model, "_".join(map(str, ds)) if len(ds) < 4 else "%d_to_%d" % (ds[0], ds[-1])))
    json.dump(res, open(name, "w", encoding="utf-8"), indent=1)


def records():
    RES = os.path.join(os.path.dirname(HERE), "runs", "output")
    out = []
    for model, folder, tag in (("fast", "law-x-fast-*", "xfast"), ("accurate", "law-x-acc-*", "xacc"), ("quantispect", "law-qs-*", "xqs")):
        for d in (7, 9, 11, 13, 15, 17):
            for rnd in (1, 2, 3):
                files = sorted(glob.glob(os.path.join(RES, folder, "%s_d%d_r%d_records.jsonl" % (tag, d, rnd))))
                if not files:
                    continue
                A, B, seen, wrong = {}, {}, set(), None
                for path in files:
                    with open(path, encoding="utf-8") as fh:
                        for line in fh:
                            if line.startswith('{"header"'):
                                continue
                            o = json.loads(line)
                            F = o["F"]
                            if F in seen:
                                continue
                            seen.add(F)
                            k = F.count("1")
                            if o["wrong"] and (wrong is None or k < wrong):
                                wrong = k
                            if len(o["off_path"]) >= 12:
                                continue
                            key = (o["res"], tuple(tuple(e) for e in o["off_path"]))
                            for D, q, ans in ((A, key, o["obs"] ^ o["pre_L"]), (B, key + (o["pre_L"],), o["obs"])):
                                v = D.setdefault(q, {})
                                if ans not in v or k < v[ans]:
                                    v[ans] = k
                m = [min((max(v.values()) for v in D.values() if len(v) == 2), default=None) for D in (A, B)]
                out.append({"model": model, "d": d, "round": rnd, "sets": len(seen), "least_failing_with_matching": wrong,
                            "twins_from": m[0], "twins_with_the_same_flip_from": m[1], "plain_matching_corrects_up_to": (d - 1) // 2})
                print("%-11s d = %2d round %d: with matching %s; twins %s; twins with the same flip %s; plain matching corrects up to %d"
                      % (model, d, rnd, wrong, m[0], m[1], (d - 1) // 2), flush=True)
    print("rows %d; same flip equal to matching in %d" % (len(out), sum(r["twins_with_the_same_flip_from"] == r["least_failing_with_matching"] for r in out)))
    json.dump(out, open(os.path.join(HERE, "twin_flip_records.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "records":
        records()
    else:
        ds = [int(v) for v in a[2:]] or (list(range(19 if a[1] == "fast" else 27, 42, 2)) + [51, 61, 81, 101])
        bound(a[1], ds)
