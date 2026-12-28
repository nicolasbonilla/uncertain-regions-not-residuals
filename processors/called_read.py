#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
called_read.py -- the strong matching is called only in runs with a round in doubt.

The cloud runs gave the strong matching what the network leaves in EVERY run.  In a run without a round in doubt (every delta(t) >= G and every room >= D/2) step 1 has
already an explanation of what is left, that of plain matching.  Read here, shot by shot: is the answer the same (then the strong matching need not be called), how many
runs and events remain for it, and what whole runs in doubt would cost instead.  Nothing is chosen here: the rules are those of windows_read.py (log entries 259 and 430).
    python -I -X utf8 -B called_read.py ../runs/output called_read.json
"""
import glob
import json
import math
import os
import sys

import numpy as np

DEVICE = {"first": ["law-redev-a", "law-redev-b", "law-redev-acc"], "new": ["law-redev-l1", "law-redev-l2", "law-redev-l3", "law-redev-s1", "law-redev-r1", "law-redev-r2"]}
SIM = {"first": ["law-win-9", "law-win-9b", "law-win-13", "law-win-g1", "law-win-g2", "law-win-acc"], "new": ["law-win-s1", "law-win-s2", "law-win-s3", "law-win-s4"]}
MAIN = {"fast": [(5, 13), (7, 10), (7, 13), (7, 30), (7, 50)], "accurate": [(5, 13), (7, 13), (7, 30)]}


def ratio(w, s):
    a, b, c = int(s.sum()), int((w & ~s).sum()), int((~w & s).sum())
    h = 1.96 * math.sqrt(b + c) / max(1, a)
    x = int(w.sum()) / max(1, a)
    return {"errors": int(w.sum()), "strong": a, "worse": b, "better": c, "ratio": [x, x - h, x + h] if a else None}


def score(q, G):
    """q: arrays of one group joined; G: name of the rule and which runs are in doubt"""
    out = {}
    ev, s, rel = q["events"], q["strong"], q["released"]
    for rule, hot in G.items():
        left, w = q["left:" + rule], q["wrong:" + rule]
        mine = np.where(hot, w, rel)
        r = ratio(mine, s)
        r.update({"runs": len(s), "runs in doubt": float(hot.mean()), "share": float(left[hot].sum() / ev.sum()), "share with leftovers everywhere": float(left.sum() / ev.sum()), "answers that differ": int((mine != w).sum()),
                  "calm": ratio(rel[~hot], s[~hot]), "in doubt": ratio(w[hot], s[hot]), "events": int(ev.sum()),
                  "whole runs in doubt": {**ratio(np.where(hot, s, rel), s), "share": float(ev[hot].sum() / ev.sum())}})
        if "proof" in q and rule == "safe10_4":
            pf = q["proof"]
            r["with the last check"] = {**ratio(np.where(pf, mine, s), s), "share": float((np.where(hot, left, 0) + np.where(pf, 0, ev)).sum() / ev.sum()), "proof": float(pf.mean())}
        out[rule] = r
    left = q["left:commit"]
    out["leftovers"] = {**ratio(q["wrong:commit"], s), "share": float(left.sum() / ev.sum()), "runs with leftovers": float((left > 0).mean()), "runs": len(s)}
    for k in [k[5:] for k in q if k.startswith("left:box")]:
        out[k] = {**ratio(q["wrong:" + k], s), "share": float(q["left:" + k].sum() / ev.sum()), "runs": len(s)}
    if "nothing" in q:
        ok = q["nothing"]
        out["whole runs with leftovers"] = {**ratio(np.where(ok, rel, s), s), "share": float(ev[~ok].sum() / ev.sum()), "runs kept": float(ok.mean()), "runs": len(s)}
    return out


def join(g):
    return {k: np.concatenate([q[k] for q in g]) for k in g[0]}


def device(root, jobs):
    parts = {}
    for j in jobs:
        for f in sorted(glob.glob(os.path.join(root, j, "*_reopen_device.json"))):
            x = json.load(open(f, encoding="utf-8"))
            for r in x["experiments"]:
                z = np.load(os.path.join(root, j, r["name"] + ".npz"), allow_pickle=False)
                names, lv = z["names"].tolist(), z["levels"].tolist()
                wrong = np.unpackbits(z["ans"], axis=0, count=len(names)) != z["obs"][None]
                q = {"events": z["events"].astype(np.int64), "strong": wrong[names.index("strong")], "released": wrong[names.index("released")], "proof": z["proof_final"][z["final"].tolist().index("safe10_4")] == 1,
                     "nothing": (z["left"][lv.index("commit")] == 0) & (z["proof"][0] == 1)}
                for k in ("commit", "box0", "box1", "box2", "box3", "box4", "safe6_4", "safe10_4", "safe15_4"):
                    q["wrong:" + k], q["left:" + k] = wrong[names.index(k)], z["left"][lv.index(k)].astype(np.int64)
                half = float(z["D"]) / 2 - 1e-3
                for g in (6, 10, 15):
                    q["hot:safe%d_4" % g] = (z["margin"][lv.index("commit")] < g) | (z["room"][0] < half)
                parts.setdefault(("sycamore" if r["source"].startswith("syc:") else "willow", x["model"], int(r["d"]), int(r["T"])), []).append(q)
    return {k: join(g) for k, g in sorted(parts.items())}


def simulated(root, jobs):
    parts = {}
    for j in jobs:
        for f in sorted(glob.glob(os.path.join(root, j, "*_win.json"))):
            x = json.load(open(f, encoding="utf-8"))
            for r in x["cases"]:
                if not r.get("blocks"):
                    continue
                z = np.load(os.path.join(root, j, r["name"] + ".npz"), allow_pickle=False)
                names = r["names"]
                n = len(z["obs"])
                wrong = np.unpackbits(z["ans"], axis=0, count=len(names))[:, :n].astype(bool) != z["obs"].astype(bool)[None]
                q = {"events": z["events"].astype(np.int64), "strong": wrong[names.index("strong")], "released": wrong[names.index("released")]}
                for k in ("commit", "safe35_4", "safe50_4"):
                    q["wrong:" + k], q["left:" + k] = wrong[names.index(k)], z["left"][names.index(k) - 3].astype(np.int64)
                half = float(r["D"]) / 2 - 1e-3
                for g in (35, 50):
                    q["hot:safe%d_4" % g] = (z["margin"] < g / 100.0 * float(r["D"])) | (z["least_room"] < half)
                parts.setdefault((x["model"], int(r["d"]), "%g" % (100 * float(r["p"]))), []).append(q)
    return {k: join(g) for k, g in sorted(parts.items())}


def rules(q):
    return {k[4:]: q[k] for k in q if k.startswith("hot:")}


def main(root, out):
    res = {"plan": "rules of log entries 259 and 430; only the accounting of the calls is new", "processor": {}, "processor_new": {}, "simulated": {}, "simulated_new": {}, "pooled": {}}
    for part, jobs in DEVICE.items():
        D = device(root, jobs)
        for k, q in D.items():
            res["processor" if part == "first" else "processor_new"]["%s %s d%d c%d" % k] = score(q, rules(q))
        if part == "first":
            for m, keys in MAIN.items():                                                     # all runs of the main groups together; shares are shares of all their events
                q = join([D[("willow", m, d, c)] for d, c in keys])
                res["pooled"][m] = score(q, rules(q))
    for part, jobs in SIM.items():
        S = simulated(root, jobs)
        for k, q in S.items():
            res["simulated" if part == "first" else "simulated_new"]["%s d%d p%s" % k] = score(q, rules(q))
        big = [q for k, q in S.items() if k[0] == "fast" and (k[1], k[2]) in ((13, "0.4"), (17, "0.5"), (21, "0.5"))]
        if big:
            res["pooled"]["large codes " + part] = score(join(big), rules(join(big)))
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1)
    for part in ("pooled", "processor", "processor_new", "simulated", "simulated_new"):
        for name, a in res[part].items():
            r = a.get("safe10_4") or a["safe50_4"]
            w = a.get("whole runs with leftovers")
            print("%-22s %7d doubt %.3f share %.3f (%.3f) differ %d ratio %.3f [%.3f, %.3f] | calm %.3f doubt %.3f | whole in doubt %.3f share %.3f%s" % (
                name, r["runs"], r["runs in doubt"], r["share"], r["share with leftovers everywhere"], r["answers that differ"], *r["ratio"], (r["calm"]["ratio"] or [0])[0], (r["in doubt"]["ratio"] or [0])[0],
                r["whole runs in doubt"]["ratio"][0], r["whole runs in doubt"]["share"], " | any leftover %.3f" % w["share"] if w else ""))


main(*sys.argv[1:3])
