#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
long_read.py -- computations three times as long as the code is wide, with a zone that grows with the code (jobs law-win-t1, -t2, -t3; tests: log entry 434).

Simulated circuit noise of 0.5 %, Fast; d = 13 with 39 rounds, d = 17 with 51.  Rules safeG_W: a round is in doubt if delta(t) < G % of D or room < D/2; W rounds on each side.
A run without a round in doubt keeps the answer of the released pipeline (the strong decoder is not called there); shares are shares of all events.
    python -I -X utf8 -B long_read.py ../runs/output long_read.json
"""
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import front_doubt


def ratio(w, s):
    r = front_doubt.ratio(w, s)
    return {**r, "ratio": r["ratio"] or [float("nan")] * 3}


JOBS = ["law-win-t1", "law-win-t2", "law-win-t3"]
WIDE = {13: 6, 17: 8}


def tail(b, c):
    """probability of at most b of b + c fair coins"""
    n = b + c
    return sum(math.comb(n, i) for i in range(b + 1)) / 2 ** n if n else 1.0


def main(root, dest):
    P = {}
    for j in JOBS:
        for f in sorted(glob.glob(os.path.join(root, j, "*_win.json"))):
            for r in json.load(open(f, encoding="utf-8"))["cases"]:
                if not r.get("blocks"):
                    continue
                z = np.load(os.path.join(root, j, r["name"] + ".npz"), allow_pickle=False)
                names, n, D = r["names"], len(z["obs"]), float(r["D"])
                wrong = np.unpackbits(z["ans"], axis=0, count=len(names))[:, :n].astype(bool) != z["obs"].astype(bool)[None]
                q = {"events": z["events"].astype(np.int64), "strong": wrong[names.index("strong")], "released": wrong[names.index("released")], "plain": wrong[names.index("plain")], "commit": wrong[names.index("commit")]}
                q["left"] = z["left"][names.index("commit") - 3].astype(np.int64)
                for g in (35, 50):
                    q["hot%d" % g] = (z["margin"] < g / 100.0 * D) | (z["least_room"] < D / 2 - 1e-3)
                    for w in (4, WIDE[int(r["d"])]):
                        k = "safe%d_%d" % (g, w)
                        q["wrong:" + k], q["left:" + k] = wrong[names.index(k)], z["left"][names.index(k) - 3].astype(np.int64)
                P.setdefault((int(r["d"]), int(r["T"])), []).append(q)
    res = {"plan": "log entry 434", "groups": {}, "tests": None}
    for (d, T), g in sorted(P.items()):
        q = {k: np.concatenate([a[k] for a in g]) for k in g[0]}
        s, ev = q["strong"], q["events"]
        x = {"runs": len(s), "strong": int(s.sum()), "plain": int(q["plain"].sum()), "leftovers": {**ratio(q["commit"], s), "share": float(q["left"].sum() / ev.sum())}, "rules": {}}
        for G in (35, 50):
            hot = q["hot%d" % G]
            x["rules"]["whole %d" % G] = {**ratio(np.where(hot, s, q["released"]), s), "share": float(ev[hot].sum() / ev.sum()), "runs in doubt": float(hot.mean())}
            for w in (4, WIDE[d]):
                k = "safe%d_%d" % (G, w)
                mine = np.where(hot, q["wrong:" + k], q["released"])
                x["rules"][k] = {**ratio(mine, s), "share": float(q["left:" + k][hot].sum() / ev.sum()), "answers that differ in calm runs": int((q["wrong:" + k] != q["released"])[~hot].sum())}
                q["mine:" + k] = mine
            a, b = q["mine:safe%d_4" % G], q["mine:safe%d_%d" % (G, WIDE[d])]
            more, fewer = int((b & ~a).sum()), int((a & ~b).sum())
            x["wide against four, %d" % G] = {"wide alone wrong": more, "four alone wrong": fewer, "p, one-sided": tail(more, fewer)}
        res["groups"]["d%d T%d" % (d, T)] = x
        print("d", d, "rounds", T, "runs", x["runs"], "strong", x["strong"], "plain", x["plain"], "leftovers %.2f" % x["leftovers"]["ratio"][0])
        for k, a in x["rules"].items():
            print("   %-10s %.3f [%.3f, %.3f]  share %.3f  %s" % (k, *a["ratio"], a["share"], {b: c for b, c in a.items() if "doubt" in b or "calm" in b}))
        print("  ", {k: x[k] for k in x if k.startswith("wide")})
    G = res["groups"]
    if "d13 T39" in G and "d17 T51" in G:
        a, b = G["d13 T39"], G["d17 T51"]
        L = lambda x, k, top: {"ratio": x["rules"][k]["ratio"], "holds": x["rules"][k]["ratio"][2] < top}                      # noqa: E731
        res["tests"] = {"LT1": L(a, "safe50_6", 1.03), "LT2": L(b, "safe50_8", 1.10), "LT3 d13": L(a, "safe35_6", 1.10), "LT3 d17": L(b, "safe35_8", 1.10),
                        "LG1": {"p": b["wide against four, 35"]["p, one-sided"], "holds": b["wide against four, 35"]["p, one-sided"] < 0.05},
                        "LG2": {"d13": a["rules"]["safe50_6"]["share"], "d17": b["rules"]["safe50_8"]["share"], "below": all(x["rules"][k]["share"] < 0.75 * x["rules"]["whole 50"]["share"] for x, k in ((a, "safe50_6"), (b, "safe50_8")))},
                        "LG3": {"d13": a["leftovers"]["ratio"][0], "d17": b["leftovers"]["ratio"][0]}}
        print(json.dumps(res["tests"]))
    json.dump(res, open(dest, "w", encoding="utf-8", newline="\n"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
