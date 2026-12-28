#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
own_read.py -- the network's own confidence as the sign of a doubt (own_doubt.py), against the doubts with a place, on the same runs of the real processor; planned in log entry 435.

In every group (distance, cycles) the runs of which the network is least sure are handed on as whole runs to correlated matching, as many as the rule of the main table has with a round in
doubt (delta < 10 in the units of the weights, or room < D/2).  "Least sure": largest `lost_own`, the sum of ln(1 + exp(-distance from the threshold)) over the decisions that act on the
graph of the observable, minus the logarithm of the probability that all of them are right.  The other runs keep the answer of the released pipeline.
Test OD1: own confidence makes more errors than the doubts (paired over all runs, one-sided, 0.01).  Guesses OG1 to OG3.  Also read, not tested: the seven other numbers that the program
stores, and the ratio for other shares of the runs handed on.
    python -I -X utf8 -B own_read.py ../runs/output own_read.json [JOB MODEL]
"""
import glob
import json
import math
import os
import sys

import numpy as np

STORED = {"fast": ["law-redev-a", "law-redev-b"], "accurate": ["law-redev-acc"]}
MAIN = {"fast": [(5, 13), (7, 10), (7, 13), (7, 30), (7, 50)], "accurate": [(5, 13), (7, 13), (7, 30)]}
SIGNS = ["lost_own", "least_own", "wrong_own", "on_own", "lost_all", "least_all", "wrong_all", "on_all"]
PARTS = [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]


def ratio(w, s):
    a, b, c = int(s.sum()), int((w & ~s).sum()), int((~w & s).sum())
    h = 1.96 * math.sqrt(b + c) / max(1, a)
    x = int(w.sum()) / max(1, a)
    return {"errors": int(w.sum()), "worse": b, "better": c, "ratio": [x, x - h, x + h] if a else None}


def tail(k, n):
    """probability that a fair coin shows k or more heads in n throws"""
    if n == 0:
        return 1.0
    x = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2) for i in range(k, n + 1)]
    m = max(x)
    return min(1.0, math.exp(m) * sum(math.exp(y - m) for y in x))


def load(root, job, model):
    own = {}
    for f in sorted(glob.glob(os.path.join(root, job, "*_own_doubt.json"))):
        x = json.load(open(f, encoding="utf-8"))
        if x["not_done"]:
            print("not done:", x["not_done"])
        for r in x["experiments"]:
            z = np.load(os.path.join(root, job, r["name"] + ".npz"), allow_pickle=False)
            own[z["obs"][:400].tobytes()] = ({k: z[k] for k in z.files if k != "by_round"}, r)
    parts, n = {}, 0
    for j in STORED[model]:
        for f in sorted(glob.glob(os.path.join(root, j, "*_reopen_device.json"))):
            x = json.load(open(f, encoding="utf-8"))
            for r in x["experiments"]:
                z = np.load(os.path.join(root, j, r["name"] + ".npz"), allow_pickle=False)
                obs = z["obs"].astype(np.uint8)
                k = obs[:400].tobytes()
                if k not in own:
                    continue
                o, names, lv = own[k][0], z["names"].tolist(), z["levels"].tolist()
                m = min(len(obs), len(o["obs"]))
                if not (obs[:m] == o["obs"][:m]).all():
                    raise SystemExit("other runs: stop")
                wrong = np.unpackbits(z["ans"], axis=0, count=len(names))[:, :len(obs)][:, :m] != obs[None, :m]
                q = {a: o[a][:m] for a in SIGNS}
                q.update({"released": wrong[names.index("released")], "strong": wrong[names.index("strong")], "least": z["margin"][lv.index("commit")][:m].astype(np.float64)})
                q["narrow"] = z["room"][0][:m] < float(z["D"]) / 2 - 1e-3
                q["hot"] = (q["least"] < 10) | q["narrow"]
                parts.setdefault((int(r["d"]), int(r["T"])), []).append(q)
                n += 1
    return parts, {"experiments with the outputs": len(own), "joined": n}


def unsure(q, sign):
    """larger = less sure"""
    return -q[sign].astype(np.float64) if sign.startswith("least") else q[sign].astype(np.float64)


def pick(q, sign, number):
    hot = np.zeros(len(q["hot"]), bool)
    hot[np.argsort(-unsure(q, sign), kind="stable")[:number]] = True
    return hot


def main(root, dest, job="law-sure-1", model="fast"):
    parts, control = load(root, job, model)
    G = {k: {a: np.concatenate([q[a] for q in v]) for a in v[0]} for k, v in sorted(parts.items())}
    res = {"plan": "log entry 435", "control": control, "groups": {}, "pooled": {}, "tests": {}, "guesses": {}}
    marks = {s: {} for s in SIGNS}
    for k, q in G.items():
        r = res["groups"]["d%d c%d" % k] = {"runs": len(q["hot"]), "strong": int(q["strong"].sum()), "released": int(q["released"].sum()), "handed on": float(q["hot"].mean()),
                                              "doubts": ratio(np.where(q["hot"], q["strong"], q["released"]), q["strong"])}
        for s in SIGNS:
            marks[s][k] = pick(q, s, int(q["hot"].sum()))
            r[s] = ratio(np.where(marks[s][k], q["strong"], q["released"]), q["strong"])
    keys = [k for k in MAIN[model] if k in G]
    if len(keys) == len(MAIN[model]):
        q = {a: np.concatenate([G[k][a] for k in keys]) for a in G[keys[0]]}
        doubt = np.where(q["hot"], q["strong"], q["released"])
        P = res["pooled"] = {"runs": len(doubt), "strong": int(q["strong"].sum()), "released": int(q["released"].sum()), "handed on": float(q["hot"].mean()), "doubts": ratio(doubt, q["strong"])}
        for s in SIGNS:
            hot = np.concatenate([marks[s][k] for k in keys])
            w = np.where(hot, q["strong"], q["released"])
            a, b = int((w & ~doubt).sum()), int((~w & doubt).sum())
            P[s] = {**ratio(w, q["strong"]), "against the doubts": {"worse": a, "better": b, "one-sided p": tail(a, a + b)}, "in both": float((hot & q["hot"]).sum() / q["hot"].sum()),
                    "kept runs": {"errors": int(q["released"][~hot].sum()), "strong": int(q["strong"][~hot].sum())}}
            kept_wrong = ~hot & q["released"]
            P[s]["kept and wrong"] = {"runs": int(kept_wrong.sum()), "with a doubt": int((kept_wrong & q["hot"]).sum()), "with a small delta": int((kept_wrong & (q["least"] < 10)).sum())}
        P["other shares"] = {}
        for x in PARTS:                                                              # the same part of the runs in every group
            line = {}
            for name in SIGNS + ["delta alone"]:
                w = np.concatenate([np.where(pick(g, name, int(round(x * len(g["hot"])))) if name != "delta alone" else np.isin(np.arange(len(g["hot"])), np.argsort(g["least"], kind="stable")[:int(round(x * len(g["hot"])))]),
                                             g["strong"], g["released"]) for g in (G[k] for k in keys)])
                line[name] = ratio(w, q["strong"])
            P["other shares"]["%g" % x] = line
        o, best = P["lost_own"], min(SIGNS, key=lambda s: P[s]["errors"])
        res["tests"]["OD1"] = {**o["against the doubts"], "holds": o["against the doubts"]["one-sided p"] < 0.01}
        res["guesses"]["OG1"] = {"ratio": o["ratio"][0], "holds": 1.05 <= o["ratio"][0] <= 1.25}
        res["guesses"]["OG2"] = {"best": best, "errors": P[best]["errors"], "doubts": P["doubts"]["errors"], "ratio": P[best]["ratio"], "holds": P[best]["errors"] > P["doubts"]["errors"]}
        k = o["kept and wrong"]
        res["guesses"]["OG3"] = {"part": k["with a doubt"] / max(1, k["runs"]), "with a small delta": k["with a small delta"] / max(1, k["runs"]), "holds": k["with a doubt"] > k["runs"] / 2}
    with open(dest, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(res, fh, indent=1)
    for k, r in list(res["groups"].items()) + ([("all", res["pooled"])] if res["pooled"] else []):
        print("%-8s runs %7d strong %6d released %6d  handed on %.3f  doubts %.3f  own (lost) %.3f [%.3f, %.3f]" % (k, r["runs"], r["strong"], r["released"], r["handed on"], r["doubts"]["ratio"][0], *r["lost_own"]["ratio"]),
              " ".join("%s %.3f" % (s, r[s]["ratio"][0]) for s in SIGNS[1:]))
    for q in ("tests", "guesses"):
        for k, x in res[q].items():
            print(k, x)


if __name__ == "__main__":
    main(*sys.argv[1:])
