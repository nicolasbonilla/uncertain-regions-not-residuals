#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
device_acc_read.py -- the second released network (Accurate) on the 13-cycle shots of Willow: guesses A1 to A5 of the log (2026-12-24,
entry 228).  Joins law-device-acc with law-device-a, -b (Fast, same shots) and law-device-w (weights of the shot), shot by shot.
The rule is the one fixed in entry 212: the network's answer is kept if it is the one of the lightest explanation, or if both answers
have a proof and the two weights differ by at most 3.

usage: python -I -X utf8 -B device_acc_read.py OUT.json
"""
import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "runs", "output")


def sign_test(b, c):
    n, k = b + c, min(b, c)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2)) for i in range(k + 1)))


def per_cycle(e, n, c=13):
    return 0.5 * (1 - (1 - 2 * e / n) ** (1 / c))


def main():
    T, bad, pair = {}, [], {}
    for f in sorted(glob.glob(os.path.join(RES, "law-device-acc", "devacc[357]_d*_13.npz"))):
        name = os.path.basename(f).split("_", 1)[1][:-4]
        d = int(name[1])
        fast = [x for p in ("law-device-a/deva_", "law-device-b/devb%d_" % d) for x in glob.glob(os.path.join(RES, p + name + ".npz"))]
        w = np.load(os.path.join(RES, "law-device-w", "devw_%s.npz" % name))
        a, q = np.load(f), np.load(fast[0])
        n = len(a["obs"])
        ob = a["obs"]
        if (q["obs"][:n] != ob).any() or (w["obs"][:n] != ob).any() or (q["ans_plain"][:n] != a["ans_plain"]).any():
            bad.append(name)
        m0, both, gap = w["a0_conditional"][:n], w["both_conditional"][:n], w["gap_conditional"][:n]
        v = {"accurate": a["ans_released"], "accurate_list": a["ans_list"], "plain": a["ans_plain"], "fast": q["ans_released"][:n], "matching": m0}
        v["accurate_proof"] = np.where((a["ans_released"] == m0) | both, a["ans_released"], m0)
        v["accurate_rule"] = np.where((a["ans_released"] == m0) | (both & (gap <= 3)), a["ans_released"], m0)
        v["fast_rule"] = np.where((v["fast"] == m0) | (both & (gap <= 3)), v["fast"], m0)
        t = T.setdefault(d, {"shots": 0})
        t["shots"] += n
        for k, x in v.items():
            t[k] = t.get(k, 0) + int((x != ob).sum())
        for x, y in (("accurate", "fast"), ("accurate", "plain"), ("matching", "accurate"), ("accurate_rule", "accurate"), ("accurate_rule", "matching")):
            r = pair.setdefault((d, x, y), [0, 0])
            r[0] += int(((v[x] != ob) & (v[y] == ob)).sum())
            r[1] += int(((v[x] == ob) & (v[y] != ob)).sum())
    print("controls: same shots and same plain matching in all files: %s" % ("yes" if not bad else bad))
    out = {"controls": bad, "sizes": {}, "guesses": {}}
    for d, t in sorted(T.items()):
        r = {k: v for k, v in t.items()}
        r["per_cycle"] = {k: per_cycle(v, t["shots"]) for k, v in t.items() if k != "shots"}
        r["pairs"] = {"%s against %s" % (x, y): {"only_first_wrong": b, "only_second_wrong": c, "p": sign_test(b, c)} for (dd, x, y), (b, c) in pair.items() if dd == d}
        out["sizes"]["d%d" % d] = r
        print("d=%d, %d shots: matching one kind %d, Fast %d, Accurate %d (list free %d); matching with the weights of the shot %d; under the rule: Accurate %d (proof only %d), Fast %d; per cycle Accurate %.4f %%"
              % (d, t["shots"], t["plain"], t["fast"], t["accurate"], t["accurate_list"], t["matching"], t["accurate_rule"], t["accurate_proof"], t["fast_rule"], 100 * r["per_cycle"]["accurate"]))
        for k, x in r["pairs"].items():
            print("     %-34s only first wrong %5d, only second wrong %5d, p %.2g" % (k, x["only_first_wrong"], x["only_second_wrong"], x["p"]))
    q = {d: T[d]["accurate"] / T[d]["plain"] for d in T}
    g = out["guesses"]
    g["A1"] = {"values": q, "holds": {3: .80 <= q[3] <= .90, 5: .72 <= q[5] <= .83, 7: .70 <= q[7] <= .88}}
    e = {d: per_cycle(T[d]["accurate"], T[d]["shots"]) for d in T}
    g["A2"] = {"values": e, "holds": e[3] > e[5] > e[7]}
    g["A3"] = {"values": {d: T[d]["accurate"] / T[d]["fast"] for d in T}, "holds": all(T[d]["accurate"] < T[d]["fast"] for d in (5, 7))}
    r = {d: T[d]["accurate_rule"] / T[d]["accurate"] for d in T}
    g["A4"] = {"values": r, "holds": {3: .96 <= r[3] <= 1.0, 5: .85 <= r[5] <= .99, 7: .60 <= r[7] <= .98}}
    g["A5"] = {"values": {d: T[d]["matching"] / T[d]["accurate"] for d in T}, "holds": T[7]["matching"] < T[7]["accurate"]}
    g["against"] = {"met": bool(q[5] >= 1 or q[7] >= 1 or not e[7] < e[5])}
    for k, x in g.items():
        print(k, x)
    json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
