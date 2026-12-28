#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
behind_leftovers.py -- does it matter how good the second decoder is?  Plain matching (own kind of detectors, weights of the noise or of the device) and
correlated matching (both kinds), once on all events and once on what the released network leaves, on the same shots.

Read from what the cloud runs stored for every shot (device_runs.py: processor of 2024).
    python -I -X utf8 -B behind_leftovers.py ../runs/output behind_leftovers.json
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import device_runs as DR


def paired(a, b):
    """errors of a against errors of b on the same shots: ratio with its 95 % interval given the numbers of shots on which they differ"""
    w, g = int((a & ~b).sum()), int((~a & b).sum())
    n, m = int(a.sum()), int(b.sum())
    s = 1.96 * math.sqrt(w + g) / m
    return {"errors": n, "against": m, "worse": w, "better": g, "ratio": [n / m, n / m - s, n / m + s]}


def main(root, out):
    res = {"processor": {}, "simulated": {}}
    pool = {}
    for model, r, z in DR.experiments(root):
        names = [str(x) for x in z["names"]]
        wrong = np.unpackbits(z["ans"], axis=0, count=len(names)) != z["obs"][None]
        key = "%s d%d c%d" % (model, int(r["d"]), int(r["T"]))
        pool.setdefault(key, []).append(wrong[[names.index(k) for k in ("plain", "strong", "released", "commit")]])
    for k, a in pool.items():
        res["processor"][k] = a = np.concatenate(a, axis=1)
    for m in ("fast", "accurate"):
        res["processor"][m + " pooled"] = np.concatenate([a for k, a in res["processor"].items() if k.startswith(m) and " d3 " not in k], axis=1)
    for k, a in res["processor"].items():
        res["processor"][k] = {"shots": int(a.shape[1]), "all events: correlated against plain": paired(a[1], a[0]), "leftovers: correlated against plain": paired(a[3], a[2]),
                               "either way wrong on the leftovers": int((a[2] & a[3]).sum()), "leftovers with correlated against all events with plain": paired(a[3], a[0])}
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1)
    for k, a in res["processor"].items():
        x, y = a["all events: correlated against plain"], a["leftovers: correlated against plain"]
        print("%-16s %7d | all events %6d against %6d  %.3f | leftovers %6d against %6d  %.4f [%.4f, %.4f]  worse %d better %d" % (k, a["shots"], x["errors"], x["against"], x["ratio"][0], y["errors"], y["against"], *y["ratio"], y["worse"], y["better"]))


main(*sys.argv[1:3])
