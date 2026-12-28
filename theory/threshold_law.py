#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
threshold_law.py -- the law of a released network as a function of the decision threshold (no new network pass).

The records of the advice runs hold, for every fault set of the list, the network's logit for the correction of each
path edge (three decimals).  For a complete window the logit depends on the window only; read it for every window, check
that it is the same wherever it is read, and that the decisions 'logit >= 0' are the table of the law.  Then, for every
threshold theta, the rule 'correct when logit >= theta' has an exact ratio rho(theta), a level (the largest k such that
every pattern of up to k faults in the window is still corrected) and, with the windows cut by the ends of the path, a
fewest number of faults at every distance.

    python threshold_law.py fast|accurate [d ...]
"""
from __future__ import annotations

import json
import os
import sys
import time
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import finite_optimum as FO  # noqa: E402
import repair as RP  # noqa: E402
from optimal_rule import Chain  # noqa: E402

RES = os.path.join(os.path.dirname(HERE), "runs", "output")
FILES = {"fast": [("law-soft-fast-b", 17), ("law-soft-fast-c", 17)], "accurate": [("law-soft-acc-b", 17), ("law-soft-acc-a", 15), ("law-soft-acc-c", 17)]}
TAG = {"fast": "softfast", "accurate": "softacc"}


def readings(model, a, b):
    """{class: (min, max, count) arrays over windows} from the stored logits"""
    out = {}
    nsets = 0
    for folder, d in FILES[model]:
        path = os.path.join(RES, folder, "%s_d%d_records.jsonl" % (TAG[model], d))
        if not os.path.isfile(path):
            continue
        Fs, Ls = [], []
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.startswith('{"header"'):
                    continue
                i = line.index('"lp": [') + 7
                Ls.append(line[i:line.index("]", i)])
                Fs.append(line[7:7 + d])
        F = np.frombuffer("".join(Fs).encode(), dtype=np.uint8).reshape(-1, d) - 48
        L = np.array(",".join(Ls).split(","), dtype=np.float64).reshape(-1, d)
        s = F[:, :-1] ^ F[:, 1:]
        nsets += len(F)
        for n in range(d):
            lo, hi = max(0, n - a), min(d - 2, n + b - 1)
            c = (lo - (n - a), (n + b - 1) - hi)
            m = hi - lo + 1
            key = (s[:, lo:hi + 1].astype(np.int64) << np.arange(m - 1, -1, -1)).sum(axis=1)
            if c not in out:
                out[c] = [np.full(1 << m, np.inf), np.full(1 << m, -np.inf), np.zeros(1 << m, dtype=np.int64)]
            np.minimum.at(out[c][0], key, L[:, n])
            np.maximum.at(out[c][1], key, L[:, n])
            np.add.at(out[c][2], key, 1)
    return out, nsets


def level(rule, w1, w0):
    """largest k such that every window with a strictly lighter explanation of at most k faults follows it"""
    top = int(np.minimum(w1, w0).max())
    k = -1
    for j in range(top + 1):
        sel = (np.minimum(w1, w0) == j) & (w1 != w0)
        if not np.array_equal(rule[sel], (w1[sel] < w0[sel]).astype(rule.dtype)):
            break
        k = j
    return k


def main():
    model = sys.argv[1]
    dists = [int(x) for x in sys.argv[2:]] or [9, 11, 13, 15, 17, 19, 21, 25, 31, 41]
    r, table = RP.table_of(model)
    a, b = r, r + 1
    t0 = time.time()
    rd, nsets = readings(model, a, b)
    lo, hi, cnt = rd[(0, 0)]
    seen = cnt > 0
    spread = float((hi[seen] - lo[seen]).max())
    logit = np.where(seen, 0.5 * (lo + hi), np.nan)
    agree = int(((logit[seen] >= 0).astype(int) == table[seen]).sum())
    print("%s: %d sets read, %d of %d complete windows seen; largest spread of one window's logit %.4f; decisions at 0 equal the "
          "table of the law on %d of %d; %.0f s" % (model, nsets, int(seen.sum()), len(seen), spread, agree, int(seen.sum()), time.time() - t0))
    out = {"model": model, "sets": nsets, "windows": len(seen), "windows_seen": int(seen.sum()), "spread": spread,
           "agree_with_table": agree}
    if agree != int(seen.sum()):
        json.dump(out, open(os.path.join(HERE, "threshold_law_%s.json" % model), "w"), indent=1)
        raise SystemExit("the stored logits do not give the table: stop")
    if not seen.all():
        logit = np.where(seen, logit, np.where(table > 0, np.inf, -np.inf))     # unseen windows: decision of the law kept
    ch = Chain(a, b)
    P0 = FO.Path(a, b, 4 * r + 9)
    w1, w0 = P0.explanations((0, 0))
    light = np.minimum(w1, w0)
    tie = w1 == w0
    stats = {}
    for j in range(int(light.max()) + 1):
        for nm, sel in (("edge in the lighter", (light == j) & (w1 < w0)), ("edge not in it", (light == j) & (w1 > w0)), ("tie", (light == j) & tie)):
            v = logit[sel & seen]
            if len(v):
                stats["%d %s" % (j, nm)] = [round(float(np.min(v)), 3), round(float(np.median(v)), 3), round(float(np.max(v)), 3), int(len(v))]
    out["logit_by_lighter_explanation"] = stats
    for q, v in stats.items():
        print("   lighter explanation %-24s windows %4d   logit min %8.3f  median %8.3f  max %8.3f" % (q, v[3], v[0], v[1], v[2]))
    # rho as a function of the threshold: it only changes at the logits of windows
    marks = [0.0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 9, 10, 11, 12]
    if model == "fast":
        vals = sorted(set(float(v) for v in logit[(logit >= -2) & np.isfinite(logit)]))
        grid = [0.0] + [v + 5e-4 for v in vals if v >= 0]
    else:
        grid = marks
    curve, last = [], None
    for th in grid:
        f = (logit >= th).astype(np.int64)
        frac, F, _R = ch.rho(f)
        k = level(f, w1, w0)
        rec = (str(frac), k)
        if rec != last:
            curve.append({"threshold_above": round(th, 4), "rho": str(frac), "rho_float": float(frac), "level": k, "windows_corrected": int(f.sum()), "worst": F})
            last = rec
    out["curve"] = curve
    print("rho as a function of the threshold (each line holds from that threshold on):")
    for c in curve:
        print("   from %7.3f: rho %-7s = %.4f, corrects every pattern of up to %d faults, %3d windows corrected, worst pattern %s"
              % (c["threshold_above"], c["rho"], c["rho_float"], c["level"], c["windows_corrected"], c["worst"]))
    out["at_marks"] = []
    for th in marks:
        f = (logit >= th).astype(np.int64)
        frac, _F, _R = ch.rho(f)
        out["at_marks"].append({"threshold": th, "rho": str(frac), "level": level(f, w1, w0), "windows_corrected": int(f.sum())})
    # the finite path: the windows cut by the ends, from the logit of the path's own correction
    law = None
    fin = []
    for d in dists:
        if d < 4 * r + 3 and d < 9:
            continue
        P = FO.Path(a, b, d)
        if any(c not in rd for c in P.classes):
            continue
        row = {"d": d, "plain": (d + 1) // 2}
        for th in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0):
            f = np.zeros(P.size, dtype=np.int64)
            miss = 0
            for c in P.classes:
                l0, h0, n0 = rd[c]
                v = np.where(n0 > 0, 0.5 * (l0 + h0), -np.inf)
                miss += int((n0 == 0).sum())
                f[P.offset[c]:P.offset[c] + (1 << P.bits[c])] = (v >= th).astype(np.int64)
            m, _sets = P.fewest(f)
            row["%g" % th] = m
            row["windows_not_seen"] = miss
        fin.append(row)
        print("   d=%d: plain matching %d; path's own corrections at threshold 0, 1, 2, 3, 4, 5, 6, 8: %s (windows not seen: %d)"
              % (d, row["plain"], [row["%g" % q] for q in (0, 1, 2, 3, 4, 5, 6, 8)], row["windows_not_seen"]), flush=True)
    out["finite"] = fin
    json.dump(out, open(os.path.join(HERE, "threshold_law_%s.json" % model), "w"), indent=1)


if __name__ == "__main__":
    main()
