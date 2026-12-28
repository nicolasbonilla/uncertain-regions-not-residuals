#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cross_read.py -- who errs less, the released pipeline or the strong decoder, if the runs are sorted by their least delta(t)?  (log entry 433; exploratory)

Runs of a real processor (device_runs.py), joined with the answers deposited with the data (front_doubt.py).  For every threshold G: errors of the rule "a run whose
least delta(t) is below G, or whose least room is below D/2, is answered by the strong decoder" and the share of the runs handed on.  Sets: "libra" = d = 7 with 10, 30, 50 cycles
(all decoders deposited), "all" = the runs of the main table.  The bins are in units of D, the least weight of a path (one value per experiment).
Simulated noise (jobs law-win-*): the same bins, correlated matching as the strong decoder, by distance and noise; first and new runs together, because nothing is tested here.
Control: the same with plain matching in the place of the network, the runs sorted by the gap of plain matching.
    python -I -X utf8 -B cross_read.py ../runs/output cross_read.json
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import device_runs as DR
import front_doubt as F

EDGES = [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 9]
WIDE = [0, .1, .2, .3, .4, .6, 9]
SIM = ["law-win-9", "law-win-9b", "law-win-13", "law-win-g1", "law-win-g2", "law-win-s1", "law-win-s2", "law-win-s3", "law-win-s4"]


def sets(root):
    """the groups of runs: all of the main table, d = 7, and d = 7 with 10, 30 and 50 cycles, where the answers of Libra are deposited"""
    s = {"%s, all" % m: (m, keys) for m, keys in DR.main_sets(root).items()}
    s["accurate, d = 7"] = ("accurate", [k for k in s["accurate, all"][1] if k[0] == 7])
    for m in ("fast", "accurate"):
        if (7, 50) in s["%s, all" % m][1]:
            s["%s, libra" % m] = (m, [(7, 10), (7, 30), (7, 50)])
    return s


def load(root):
    out = {}
    for model, r, z in DR.experiments(root):
        if int(r["d"]) == 3:
            continue
        names, lv, obs = z["names"].tolist(), z["levels"].tolist(), z["obs"].astype(np.uint8)
        theirs, _ = F.published(root, "willow", r["name"].split("_", 1)[1], obs)
        wrong = np.unpackbits(z["ans"], axis=0, count=len(names))[:, :len(obs)] != obs[None]
        q = {"released": wrong[names.index("released")], "library": wrong[names.index("strong")], "harmony": theirs["harmony_rl"], "delta": z["margin"][lv.index("commit")].astype(np.float64), "x": z["margin"][lv.index("commit")].astype(np.float64) / float(z["D"]), "D": np.full(len(obs), float(z["D"])),
             "blind": z["room"][0] < float(z["D"]) / 2 - 1e-3}
        if "libra_rl" in theirs:
            q["libra"] = theirs["libra_rl"]
        q["plain"], q["y"] = wrong[names.index("plain")], F.own(root, r["name"].split("_", 1)[1], obs)[2] / float(z["D"])                # matching of one kind on all events and its gap
        out.setdefault((model, int(r["d"]), int(r["T"])), []).append(q)
    return out


def simulated(root, jobs=SIM):
    out = {}
    for j in jobs:
        for f in sorted(__import__("glob").glob(os.path.join(root, j, "*_win.json"))):
            x = json.load(open(f, encoding="utf-8"))
            for r in x["cases"]:
                if not r.get("blocks") or r["T"] != r["d"]:
                    continue
                z = np.load(os.path.join(root, j, r["name"] + ".npz"), allow_pickle=False)
                names, n, D = r["names"], len(z["obs"]), float(r["D"])
                wrong = np.unpackbits(z["ans"], axis=0, count=len(names))[:, :n].astype(bool) != z["obs"].astype(bool)[None]
                out.setdefault((x["model"], int(r["d"]), "%g" % (100 * float(r["p"]))), []).append({"released": wrong[names.index("released")], "library": wrong[names.index("strong")], "x": z["margin"].astype(np.float64) / D,
                                                                                                "blind": z["least_room"] < D / 2 - 1e-3, "D": np.full(n, D),
                                                                                                "rounds": wrong[names.index("safe35_4")] if "safe35_4" in names else np.zeros(n, bool)})
    return out


def table(q, strong, least=200, edges=EDGES):
    bins = []
    for a, b in zip(edges[:-1], edges[1:]):
        u = (q["x"] >= a) & (q["x"] < b)
        if u.sum() >= least:
            c = {"from": a, "to": b, "mean": float(q["x"][u].mean()), "runs": int(u.sum()), "released": int(q["released"][u].sum())}
            for k in strong:
                c[k], c[k + " more"], c[k + " less"] = int(q[k][u].sum()), int((q["released"] & ~q[k])[u].sum()), int((~q["released"] & q[k])[u].sum())
            bins.append(c)
    return bins


def crossing(q, k, draws=1000, seed=5):
    """where released pipeline and strong decoder are wrong equally often: logistic regression, quadratic in x = delta / D, on the runs in which exactly one of the two is wrong
    (ends of the scale included; bins of 0.02); 95 % interval from Poisson draws of the counts"""
    e = np.linspace(0, 1.0001, 51)
    c = .5 * (e[1:] + e[:-1])
    more, less = (np.histogram(np.minimum(q["x"][u], 1.0), e)[0].astype(float) for u in (q["released"] & ~q[k], ~q["released"] & q[k]))
    A = np.stack([np.ones_like(c), c, c * c], 1)

    def root(a, b):
        w = np.zeros(3)
        for _ in range(40):
            s = 1 / (1 + np.exp(-np.clip(A @ w, -30, 30)))
            H = (A * ((a + b) * s * (1 - s))[:, None]).T @ A + 1e-6 * np.eye(3)
            step = np.linalg.solve(H, A.T @ (a - (a + b) * s))
            w += step
            if abs(step).max() < 1e-9:
                break
        y = A @ w
        i = np.flatnonzero((y[:-1] > 0) & (y[1:] <= 0))
        return float(c[i[0]] + (c[1] - c[0]) * y[i[0]] / (y[i[0]] - y[i[0] + 1])) if len(i) else (0.0 if y[0] <= 0 else 1.0)
    g = np.random.default_rng(seed)
    v = np.sort([root(g.poisson(more), g.poisson(less)) for _ in range(draws)])
    return {"at": root(more, less), "from": float(v[int(.025 * draws)]), "to": float(v[int(.975 * draws)]), "released alone wrong": int(more.sum()), "strong alone wrong": int(less.sum())}


def show(bins, strong):
    for b in bins:
        print("   %.1f-%-3.1f %7d released %5d  %s" % (b["from"], min(b["to"], 1), b["runs"], b["released"], "  ".join("%s %5d (%.2f +- %.2f)" % (
            k, b[k], b["released"] / max(1, b[k]), 1.96 * math.sqrt(b[k + " more"] + b[k + " less"]) / max(1, b[k])) for k in strong)))


def main(root, dest):
    P, res = load(root), {}
    for name, (m, keys) in sets(root).items():
        q = F.join([a for d, c in keys for a in P[(m, d, c)]])
        strong = [k for k in ("library", "harmony", "libra") if k in q]
        n = len(q["delta"])
        bins = table(q, strong)
        curve = {}
        for k in strong:
            c = []
            for G in range(0, 27):
                hot = (q["delta"] < G) | q["blind"]
                w = np.where(hot, q[k], q["released"])
                more, less = int((w & ~q[k]).sum()), int((~w & q[k]).sum())
                c.append({"G": G, "handed on": float(hot.mean()), "ratio": float(w.sum() / q[k].sum()), "half": 1.96 * math.sqrt(more + less) / float(q[k].sum())})
            curve[k] = {"alone": int(q[k].sum()), "points": c, "least at": min(c, key=lambda y: y["ratio"])["G"]}
        res[name] = {"runs": n, "released": int(q["released"].sum()), "bins": bins, "rule": curve, "crossing": {k: crossing(q, k) for k in strong}, "D": sorted(set(np.round(q["D"], 2).tolist()))}
        print("   crossing", {k: "%.2f [%.2f, %.2f]" % (x["at"], x["from"], x["to"]) for k, x in res[name]["crossing"].items()})
        one = {**{k: q[k] for k in strong}, "x": q["y"], "released": q["plain"]}                            # control: matching of one kind in the place of the network
        gap, curve1 = q["y"] * q["D"], {}
        for k in strong:
            c = []
            for G in [.5 * i for i in range(0, 41)]:
                w = np.where(gap < G, q[k], q["plain"])
                more, less = int((w & ~q[k]).sum()), int((~w & q[k]).sum())
                c.append({"G": G, "handed on": float((gap < G).mean()), "ratio": float(w.sum() / q[k].sum()), "half": 1.96 * math.sqrt(more + less) / float(q[k].sum())})
            curve1[k] = c
        res[name]["matching first"] = {"bins": table(one, strong), "crossing": {k: crossing(one, k) for k in strong}, "rule": curve1}
        print("   matching first: crossing", {k: "%.2f [%.2f, %.2f]" % (x["at"], x["from"], x["to"]) for k, x in res[name]["matching first"]["crossing"].items()})
        show(res[name]["matching first"]["bins"], strong)
        for k in strong:
            print("   matching before %-8s %s" % (k, "  ".join("%g: %.1f%% %.3f(%.0f)" % (y["G"], 100 * y["handed on"], y["ratio"], 1000 * y["half"]) for y in curve1[k] if y["G"] in (1, 2, 3, 4, 5, 6, 8, 10))))
        print(name, n, {k: (curve[k]["alone"], curve[k]["least at"]) for k in strong})
        show(bins, strong)
        for k in strong:
            print("   rule before %-8s %s" % (k, "  ".join("%d: %.1f%% %.3f(%.0f)" % (y["G"], 100 * y["handed on"], y["ratio"], 1000 * y["half"]) for y in curve[k]["points"] if y["G"] in (0, 4, 6, 8, 10, 12, 14, 15, 16, 18, 20, 22, 24, 26))))
    S = {k: F.join(g) for k, g in sorted(simulated(root).items())}
    res["simulated"] = {}
    for (m, d, x), q in S.items():
        hot = {"%g" % G: (q["x"] < G) | q["blind"] for G in (.35, .5)}
        res["simulated"]["%s d%d p%s" % (m, d, x)] = {"runs": len(q["x"]), "D": float(q["D"][0]), "released": int(q["released"].sum()), "library": int(q["library"].sum()), "bins": table(q, ["library"], 20), "wide": table(q, ["library"], 20, WIDE), "crossing": crossing(q, "library"),
                                                    "whole runs": {G: {"handed on": float(h.mean()), "errors": int(np.where(h, q["library"], q["released"]).sum())} for G, h in hot.items()}}
        print(m, "d", d, "noise", x, "runs", len(q["x"]), "D %.1f" % q["D"][0])
        show(res["simulated"]["%s d%d p%s" % (m, d, x)]["bins"], ["library"])
        print("   crossing", "%.2f [%.2f, %.2f]" % tuple(res["simulated"]["%s d%d p%s" % (m, d, x)]["crossing"][a] for a in ("at", "from", "to")))
    z = F.join([a for g in simulated(root, ["law-win-g1", "law-win-g2"]).values() for a in g])        # the runs of test W11 (entry 262): the zone of four rounds against whole runs, same threshold
    hot = (z["x"] < .35) | z["blind"]
    res["zone"] = {"runs": len(hot), "in doubt": float(hot.mean()), "rounds": F.ratio(np.where(hot, z["rounds"], z["released"]), z["library"]), "whole": F.ratio(np.where(hot, z["library"], z["released"]), z["library"])}
    print("zone", res["zone"])
    q = F.join([{k: v for k, v in a.items()} for a in S.values()])
    res["simulated, all"] = {"runs": len(q["x"]), "bins": table(q, ["library"]), "crossing": crossing(q, "library")}
    print("simulated, all"); show(res["simulated, all"]["bins"], ["library"]); print("   crossing", res["simulated, all"]["crossing"])
    json.dump(res, open(dest, "w", encoding="utf-8", newline="\n"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
