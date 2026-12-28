#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
signs_read.py -- each of the two signs of doubt alone, on the recorded runs of the processor (the runs of log entry 259, decoded again with the exact place of a doubt, log entry 461).

A round is in doubt if delta(t) < 10 ("delta only"), if its room is below D/2 ("room only"), or in either case ("both", the rule of the paper); four rounds are added on
each side.  Accounting as in called_read.py: in a run without a round in doubt the answer of network and plain matching stands and nothing is sent.
Also: how the errors of the released pipeline and of the strong decoder are spread over the runs with no sign, one sign, both signs.
    python -I -X utf8 -B signs_read.py ../runs/output signs_read.json
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import device_runs as DR


def ratio(w, s):
    a, b, c = int(s.sum()), int((w & ~s).sum()), int((~w & s).sum())
    h, x = 1.96 * math.sqrt(b + c) / max(1, a), int(w.sum()) / max(1, a)
    return {"errors": int(w.sum()), "strong": a, "worse": b, "better": c, "ratio": [x, x - h, x + h]}


def main(root, out):
    parts = {}
    for model, r, z in DR.experiments(root, exact=True):
        names, lv = z["names"].tolist(), z["levels"].tolist()
        wrong = np.unpackbits(z["ans"], axis=0, count=len(names)) != z["obs"][None]
        q = {"events": z["events"].astype(np.int64), "strong": wrong[names.index("strong")], "released": wrong[names.index("released")],
             "d": z["margin"][lv.index("commit")] < 10, "r": z["room"][0] < float(z["D"]) / 2 - 1e-3}
        for k in ("win10_4", "room0_4", "safe10_4"):
            q["w:" + k], q["l:" + k] = wrong[names.index(k)], z["left"][lv.index(k)].astype(np.int64)
        parts.setdefault((model, int(r["d"]), int(r["T"])), []).append(q)
    res = {}
    for m, keys in DR.main_sets(root).items():
        g = [q for d, c in keys for q in parts[(m, d, c)]]
        q = {k: np.concatenate([a[k] for a in g]) for k in g[0]}
        s, rel, ev = q["strong"], q["released"], q["events"]
        res[m] = {"runs": len(s), "strong": int(s.sum()), "released": int(rel.sum())}
        for name, k, hot in (("delta only", "win10_4", q["d"]), ("room only", "room0_4", q["r"]), ("both", "safe10_4", q["d"] | q["r"])):
            res[m][name] = {**ratio(np.where(hot, q["w:" + k], rel), s), "share": float(q["l:" + k][hot].sum() / ev.sum()), "runs in doubt": float(hot.mean()), "answers that differ": int((np.where(hot, q["w:" + k], rel) != q["w:" + k]).sum())}
        for name, h in (("no sign", ~q["d"] & ~q["r"]), ("only delta", q["d"] & ~q["r"]), ("only room", ~q["d"] & q["r"]), ("both signs", q["d"] & q["r"])):
            res[m]["runs with " + name] = {"runs": int(h.sum()), "released": int(rel[h].sum()), "strong": int(s[h].sum())}
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(res, indent=1))


main(*sys.argv[1:3])
