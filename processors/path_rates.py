#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
path_rates.py -- from the exhaustive path records (every set of 1 to (d-1)/2 faults on the diagonal path, d = 7..17):
the EXACT probability that a decoder answers the wrong class when faults fall only on the path, as a function of the
physical error rate, and the effective exponent  t = d ln P / d ln p  that a fit of sampled data would read.

Model (stated, not hidden): faults only on the d path edges, independent; edge odds lam_e(p) = lam_e(0.006) * p / 0.006,
with lam_e(0.006) = exp(-w_e) read from the matcher's graph (file ml_bound/ml_bound_d{d}_r{r}.npz).  A set F and its
complement on the path have the same syndrome and opposite classes, and every decoder here is a function of the
syndrome, so the answer on every subset of the path follows from the records:
    P_wrong = sum over sets F of at most (d-1)/2 faults of  [ wrong(F) P(F) + (1 - wrong(F)) P(complement of F) ].
Matching alone is right on every such F (checked in the cross table), so its P_wrong is the weight of the complements.

    python -I -B path_rates.py
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cross_table as CT  # noqa: E402

P0 = 0.006
PS = [0.006, 0.005, 0.004, 0.003, 0.002, 0.001, 5e-4, 2e-4, 1e-4, 5e-5, 1e-5]


def decoders(d, rnd):
    """{name: {F string: wrong}} over the same sets, and the path edge odds at p = 0.006."""
    out = {}
    for model, tag in CT.MODELS:
        got = CT.nvidia(tag, d, rnd)
        if got is None or not got[0]:
            continue
        rows = got[0]
        if len(rows) != 2 ** (d - 1) - 1:
            continue                                               # incomplete list: left out
        out[model] = {F: bool(r["wrong"]) for F, r in rows.items()}
    same = {r["d"]: r for r in json.load(open(os.path.join(HERE, "same_path_results.json"), encoding="utf-8"))["rows"]}
    rec = json.load(open(os.path.join(HERE, "codecoder_path_results.json"), encoding="utf-8"))
    m = same[d]["rounds"].get(str(rnd))
    ref = next(iter(out.values())) if out else None
    if m is not None and ref is not None:
        taus = None
        for p in rec["paths"]:
            if p["d"] == d and p["path"] == m["their_path"]:
                taus = dict((n, v["tau"]) for n, v in p["networks"].items())
        if taus is not None:
            cod = CT.codecoder(d, m["their_path"], taus)
            idx = lambda F: cod["index"][CT.their_mask(F, m["edge_order"])]
            out["colorado network alone"] = {F: bool(cod["net_wrong"][idx(F)]) for F in ref}
            out["colorado as published"] = {F: bool(cod["comp_wrong"][idx(F)]) for F in ref}
    if ref is not None:
        out["matching alone"] = {F: False for F in ref}
    z = np.load(os.path.join(HERE, "ml_bound", "ml_bound_d%d_r%d.npz" % (d, rnd)))
    return out, np.asarray(z["lam_path"], dtype=np.float64)


def p_wrong(wrong, lam0, p):
    lam = lam0 * (p / P0)
    norm = float(np.prod(1.0 + lam))
    loglam = np.log(lam)
    total_log = float(loglam.sum())
    low = high = 0.0                                               # low: wrong on a set of at most (d-1)/2 faults
    for F, w in wrong.items():
        bits = np.frombuffer(F.encode(), dtype=np.uint8) == 49
        lf = float(loglam[bits].sum())
        if w:
            low += math.exp(lf)
        else:
            high += math.exp(total_log - lf)
    return (low + high) / norm, low / norm, high / norm


def main():
    res = []
    for d in (7, 9, 11, 13, 15, 17):
        dec, lam0 = decoders(d, 1)
        print("d = %d, round 1: path edge odds at p = 0.006 from %.4g to %.4g (mean %.4g); decoders %s"
              % (d, lam0.min(), lam0.max(), lam0.mean(), ", ".join(dec)))
        for name, wrong in dec.items():
            vals = [p_wrong(wrong, lam0, p) for p in PS]
            row = {"d": d, "round": 1, "decoder": name, "p": PS, "P_wrong": [v[0] for v in vals],
                   "share_from_sets_below_half": [v[1] / v[0] if v[0] > 0 else None for v in vals],
                   "smallest_failing": min([F.count("1") for F, w in wrong.items() if w] or [(d + 1) // 2])}
            t = []
            for i in range(len(PS) - 1):
                t.append((math.log(vals[i][0]) - math.log(vals[i + 1][0])) / (math.log(PS[i]) - math.log(PS[i + 1])))
            row["exponent_between_neighbours"] = t
            res.append(row)
            print("   %-24s smallest failing %d | P_wrong at p=0.5%%: %.3e, 0.1%%: %.3e, 0.01%%: %.3e | share of sets below "
                  "half the distance: %.3f, %.3f, %.3f | exponent 0.6-0.5%%: %.2f, 0.3-0.2%%: %.2f, 0.1-0.05%%: %.2f, "
                  "0.01-0.005%%: %.2f, last: %.2f"
                  % (name, row["smallest_failing"], vals[1][0], vals[5][0], vals[8][0],
                     row["share_from_sets_below_half"][1], row["share_from_sets_below_half"][5],
                     row["share_from_sets_below_half"][8], t[0], t[3], t[5], t[8], t[-1]))
    json.dump({"model": "faults on the path only; edge odds scaled linearly in p from p = 0.006", "rows": res},
              open(os.path.join(HERE, "path_rates_results.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
