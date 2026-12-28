#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
what_networks_know.py -- how often matching (weights of the shot) is wrong, by the gap between its two lightest explanations and by the vote of the two released
networks (Fast and Accurate), on the 13-cycle shots of the processor on which both networks were run.  Descriptive, on known shots; no test and no choice depends on it.
The answers of the networks count only if they have a proof (weights of the shot), as in the check.

usage: python -I -X utf8 -B what_networks_know.py OUT.json
"""
import glob
import json
import math
import os
import sys

import numpy as np

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs", "output")
BINS = ((0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 3.0), (3.0, 4.0), (4.0, 6.0))
VOTES = ("both agree with matching", "Fast contradicts", "Accurate contradicts", "both contradict")


def main(argv):
    D = {}
    for f in sorted(glob.glob(os.path.join(RES, "law-device-acc", "devacc[357]_d*_13.npz"))):
        name = os.path.basename(f).split("_", 1)[1][:-4]
        fa = [x for p in ("law-device-a/deva_", "law-device-b/devb%s_" % name[1]) for x in glob.glob(os.path.join(RES, p + name + ".npz"))]
        a, q, w = np.load(f), np.load(fa[0]), np.load(os.path.join(RES, "law-device-w", "devw_%s.npz" % name))
        n = len(a["obs"])
        assert len(fa) == 1 and (a["obs"] == q["obs"][:n]).all() and (a["obs"] == w["obs"][:n]).all()
        D.setdefault(int(name[1]), []).append([x.astype(float) for x in (a["obs"], w["a0_conditional"][:n], q["ans_released"][:n], a["ans_released"], w["both_conditional"][:n], w["gap_conditional"][:n])])
    out = {"bins": BINS, "votes": VOTES, "sizes": {}}
    for d, v in sorted(D.items()):
        ob, m, fast, acc, both, gap = [np.concatenate(x) for x in zip(*v)]
        rows = []
        for lo, hi in BINS:
            k = (both == 1) & (gap >= lo if lo == 0 else gap > lo) & (gap <= hi)
            cells = []
            for t in ((fast == m) & (acc == m), (fast != m) & (acc == m), (fast == m) & (acc != m), (fast != m) & (acc != m)):
                z = k & t
                cells.append([int(z.sum()), int((m != ob)[z].sum())])
            rows.append({"gap": [lo, hi], "cells": cells, "all": [int(k.sum()), int((m != ob)[k].sum())], "calibrated": float(np.mean(1 / (1 + np.exp(gap[k]))))})
        # what a vote is worth: logistic regression of "matching is wrong" on the gap and the two votes (shots in which both answers have a proof and the gap is at most 6)
        k = (both == 1) & (gap <= 6)
        X = np.stack([np.ones(k.sum()), gap[k], (fast != m)[k].astype(float), (acc != m)[k].astype(float)], 1)
        y, b = (m != ob)[k].astype(float), np.zeros(4)
        for _ in range(60):
            s = 1 / (1 + np.exp(-X @ b))
            H = X.T @ (X * (s * (1 - s))[:, None])
            b += np.linalg.solve(H, X.T @ (y - s))
        se = np.sqrt(np.diag(np.linalg.inv(H)))
        out["sizes"]["d%d" % d] = {"shots": len(ob), "rows": rows, "logistic": {"names": ["constant", "gap", "Fast contradicts", "Accurate contradicts"], "value": list(map(float, b)), "standard_error": list(map(float, se)), "shots": int(k.sum())}}
        print("d = %d, %d shots" % (d, len(ob)))
        for r in rows:
            print("  gap %3.1f-%3.1f  all %6d wrong %4.1f %% (calibrated %4.1f %%) | %s" % (r["gap"][0], r["gap"][1], r["all"][0], 100.0 * r["all"][1] / r["all"][0], 100 * r["calibrated"],
                  " | ".join("%s %d: %4.1f %%" % (t, c[0], 100.0 * c[1] / max(1, c[0])) for t, c in zip(VOTES, r["cells"]))))
        print("  log-odds that matching is wrong = " + " + ".join("%.2f (%.2f) %s" % (x, e, t) for x, e, t in zip(b, se, ("", "gap", "Fast", "Accurate"))))
    json.dump(out, open(argv[0], "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
