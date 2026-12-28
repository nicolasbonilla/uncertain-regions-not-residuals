#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
windows_read.py -- what the strong decoder has to see if the first stage hands on its doubts and not its leftovers.

Reads the stored shots of reopen_device.py (two processors: law-redev-*) and of reopen_win.py (simulated circuit noise: law-win-*).
Plan, tests and guesses: log entry 430 (2026-12-27, 20:33 UTC), written before the jobs law-win-s1..s4 and law-redev-l1..l3, -s1, -r1,
-r2 were sent; this program was written before any of their results was opened.  The earlier jobs are read again with the same code.

Rules.  whole shots: the answer of the first stage stands if it leaves nothing and its correction has a proof in number of faults, else the
strong matching decodes the whole experiment.  windows: the rounds with a doubt, and W rounds on each side, go back to the strong matching.
safeG_W + proof: the same, and if the final correction has no proof the strong matching decodes the whole experiment.
Share = events given to the strong matching / all events; events of an experiment that is decoded again are counted again.
Intervals: errors of a rule / errors of the strong matching = (a + b - c)/a, +- 1.96 sqrt(b + c)/a (b, c: shots only one of them gets wrong).

usage: python -I -X utf8 -B windows_read.py RESULTS_FOLDER OUT.json
"""
import glob
import json
import math
import os
import sys

import numpy as np

DEVICE_OLD = ("law-redev-a", "law-redev-b", "law-redev-acc")
DEVICE_NEW = ("law-redev-l1", "law-redev-l2", "law-redev-l3", "law-redev-s1", "law-redev-r1", "law-redev-r2")
SIM_OLD = ("law-win-9", "law-win-9b", "law-win-13", "law-win-g1", "law-win-g2")
SIM_NEW = ("law-win-s1", "law-win-s2", "law-win-s3", "law-win-s4")
FIVE = [("willow", "fast", 5, 13), ("willow", "fast", 7, 10), ("willow", "fast", 7, 13), ("willow", "fast", 7, 30), ("willow", "fast", 7, 50)]
LONG = [("willow", "fast", 7, 110), ("willow", "fast", 7, 250), ("willow", "fast", 5, 30), ("willow", "fast", 5, 50), ("willow", "fast", 5, 110)]


def ratio(b, c, a):
    if not a:
        return None
    x, h = (a + b - c) / a, 1.96 * math.sqrt(b + c) / a
    return [x, x - h, x + h]


def sign(b, c):
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    if n > 2000:
        return math.erfc(max(0.0, abs(b - c) - 1) / math.sqrt(2.0 * n))
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def score(w, s, handed, events):
    """w, s: wrong answers of the rule and of the strong matching, shot by shot; handed, events: events given to the strong matching and all events"""
    b, c, a = int((w & ~s).sum()), int((~w & s).sum()), int(s.sum())
    return {"errors": int(w.sum()), "strong": a, "worse": b, "better": c, "ratio": ratio(b, c, a), "p": sign(b, c), "share": float(handed.sum() / max(1, events.sum())), "shots": len(w)}


def add(q):
    """pooled over groups: errors add up; the share is the mean over the groups"""
    q = [x for x in q if x]
    if not q:
        return None
    a, b, c = sum(x["strong"] for x in q), sum(x["worse"] for x in q), sum(x["better"] for x in q)
    return {"errors": sum(x["errors"] for x in q), "strong": a, "worse": b, "better": c, "ratio": ratio(b, c, a), "p": sign(b, c), "share": sum(x["share"] for x in q) / len(q),
            "share_min": min(x["share"] for x in q), "share_max": max(x["share"] for x in q), "shots": sum(x["shots"] for x in q), "groups": len(q)}


def device(root, jobs):
    parts, bad = {}, []
    for j in jobs:
        for q in sorted(glob.glob(os.path.join(root, j, "*_reopen_device.json"))):
            x = json.load(open(q, encoding="utf-8"))
            bad += ["%s: not done %s" % (x["tag"], k) for k in x["not_done"]]
            for r in x["experiments"]:
                z = np.load(os.path.join(root, j, r["name"] + ".npz"), allow_pickle=False)
                names, levels, final = z["names"].tolist(), z["levels"].tolist(), z["final"].tolist()
                wrong = np.unpackbits(z["ans"], axis=0, count=len(names)) != z["obs"][None]
                if wrong.sum(axis=1).tolist() != [r["errors"][k] for k in r["names"]]:
                    bad.append("%s: errors in the file and in the record differ" % r["name"])
                if r["corrections_that_are_no_edge_of_the_device"]:
                    bad.append("%s: corrections that are no edge of the device" % r["name"])
                if r["cut"]:
                    bad.append("%s: cut by the clock after %d shots" % (r["name"], r["shots"]))
                machine = "sycamore" if r["source"].startswith("syc:") else "willow"
                key = (machine, x["model"], int(r["d"]), int(r["T"]))
                ev, left = z["events"].astype(np.int64), z["left"].astype(np.int64)
                nothing = (left[levels.index("commit")] == 0) & z["proof"][0].astype(bool)
                e = {"events": ev, "strong": wrong[2], "nothing": nothing, "wrong": {k: wrong[i] for i, k in enumerate(names)}, "left": {k: left[i] for i, k in enumerate(levels)},
                     "proof": z["proof_final"][final.index("safe10_4")].astype(bool), "D": float(z["D"]), "rounds": np.full(len(ev), 0)}
                parts.setdefault(key, []).append(e)
    out, keep = {}, {}
    for key, g in sorted(parts.items()):
        ev, s = np.concatenate([e["events"] for e in g]), np.concatenate([e["strong"] for e in g])
        ok, pf = np.concatenate([e["nothing"] for e in g]), np.concatenate([e["proof"] for e in g])
        W = {k: np.concatenate([e["wrong"][k] for e in g]) for k in g[0]["wrong"]}
        L = {k: np.concatenate([e["left"][k] for e in g]) for k in g[0]["left"]}
        rules = {k: score(W[k], s, L[k], ev) for k in L}
        rules["whole shots"] = score(np.where(ok, W["commit"], s), s, np.where(ok, 0, ev), ev)
        rules["safe10_4 + proof"] = score(np.where(pf, W["safe10_4"], s), s, L["safe10_4"] + np.where(pf, 0, ev), ev)
        out["%s %s d%d c%d" % key] = {"shots": len(s), "files": len(g), "D": [min(e["D"] for e in g), max(e["D"] for e in g)], "events": int(ev.sum()), "plain": int(W["plain"].sum()), "released": int(W["released"].sum()),
                                      "strong": int(s.sum()), "whole_shots_kept": float(ok.mean()), "final_proof": float(pf.mean()), "no_window": float((L["safe10_4"] == 0).mean()), "rules": rules}
        keep[key] = rules
    return out, keep, bad


def simulated(root, jobs):
    parts, bad, D = {}, [], {}
    for j in jobs:
        for q in sorted(glob.glob(os.path.join(root, j, "*_win.json"))):
            x = json.load(open(q, encoding="utf-8"))
            for r in x["cases"]:
                if not r.get("blocks"):
                    continue
                c = r["controls"]
                if c["margin_differs"] or c["all_rounds_back_differs"] or c["no_round_back_differs"] or not c["postprocess_blocks"]:
                    bad.append("%s: a control failed" % r["name"])
                if r.get("cut"):
                    bad.append("%s: cut by the clock after %d shots" % (r["name"], r["shots"]))
                z = np.load(os.path.join(root, j, r["name"] + ".npz"), allow_pickle=False)
                names, obs = r["names"], z["obs"].astype(bool)
                n = len(obs)
                wrong = np.unpackbits(z["ans"], axis=0, count=len(names))[:, :n].astype(bool) != obs[None]
                if [int(v) for v in wrong.sum(axis=1)] != r["errors"]:
                    bad.append("%s: errors in the file and in the record differ" % r["name"])
                ev, left = z["events"].astype(np.int64), z["left"].astype(np.int64)
                key = (x["model"], int(r["d"]), float(r["p"]))
                D.setdefault(key, []).append(r["D"])
                parts.setdefault(key, []).append((ev, {k: wrong[i] for i, k in enumerate(names)}, {k: left[i] for i, k in enumerate(names[3:])}, r["proofs"]))
    out, keep = {}, {}
    for key, g in sorted(parts.items()):
        common = [k for k in g[0][2] if all(k in q[2] for q in g)]
        ev, s = np.concatenate([q[0] for q in g]), np.concatenate([q[1]["strong"] for q in g])
        rules = {k: score(np.concatenate([q[1][k] for q in g]), s, np.concatenate([q[2][k] for q in g]), ev) for k in common}
        pr = {k: [sum(q[3].get(k, [0, 0, 0])[i] for q in g) for i in range(2)] for k in ("safe50_4", "safe35_4")}
        out["%s d%d p%g" % (key[0], key[1], 100 * key[2])] = {"shots": len(s), "events_per_shot": float(ev.mean()), "D": [min(D[key]), max(D[key])], "strong": int(s.sum()), "released": int(sum(q[1]["released"].sum() for q in g)),
                                                             "plain": int(sum(q[1]["plain"].sum() for q in g)), "proofs": pr, "rules": rules}
        keep[key] = rules
    return out, keep, bad


def main(argv):
    root, js = argv[0], argv[1]
    out = {"plan": "log entry 430", "controls": {}, "tests": {}}
    dev_old, KO, b1 = device(root, DEVICE_OLD)
    dev_new, KN, b2 = device(root, DEVICE_NEW)
    sim_old, SO, b3 = simulated(root, SIM_OLD)
    sim_new, SN, b4 = simulated(root, SIM_NEW)
    out.update(device_first=dev_old, device_new=dev_new, simulated_first=sim_old, simulated_new=sim_new)
    out["controls"] = {"device_first": b1, "device_new": b2, "simulated_first": b3, "simulated_new": b4}
    T = out["tests"]

    def test(name, q, limit=1.05):
        T[name] = {"pooled": q, "holds": None if not q or not q["ratio"] else bool(q["ratio"][2] < limit)}
        print("%-60s %s %s" % (name, {True: "HOLDS", False: "FAILS", None: "OPEN"}[T[name]["holds"]], q and (["%.4f" % x for x in q["ratio"]], q["errors"], q["strong"], "share %.3f to %.3f" % (q["share_min"], q["share_max"]))))

    big = [("fast", 13, 0.004), ("fast", 17, 0.005), ("fast", 21, 0.005)]
    test("PT1 safe50_4, simulated, d = 13, 17, 21", add([SN[k]["safe50_4"] for k in big if k in SN]))
    T["PT2 every setting at most 1.10"] = {"%d %g" % (k[1], 100 * k[2]): SN[k]["safe50_4"]["ratio"] for k in big if k in SN}
    T["PT3 share against the distance"] = {"%g" % (100 * p): {str(d): SN[("fast", d, p)]["safe50_4"]["share"] for d in (9, 13, 17, 21) if ("fast", d, p) in SN} for p in (0.002, 0.003)}
    print("PT2", T["PT2 every setting at most 1.10"]); print("PT3", T["PT3 share against the distance"])
    test("PL1 safe10_4, processor of 2024, long computations", add([KN[k]["safe10_4"] for k in LONG if k in KN]))
    T["PL2 share at d = 7"] = {str(k[3]): KN[k]["safe10_4"]["share"] for k in LONG if k in KN and k[2] == 7}
    T["PG6 whole shots at d = 7"] = {str(k[3]): KN[k]["whole shots"]["share"] for k in LONG if k in KN and k[2] == 7}
    print("PL2", T["PL2 share at d = 7"], "PG6", T["PG6 whole shots at d = 7"])
    test("PL3 the same with a proof at the end", add([KN[k]["safe10_4 + proof"] for k in LONG if k in KN]))
    syc = [k for k in KN if k[0] == "sycamore" and k[2] == 5]
    test("PS1 safe10_4, processor of 2022, d = 5", add([KN[k]["safe10_4"] for k in syc]))
    T["PS1 by rounds"] = {str(k[3]): {"ratio": KN[k]["safe10_4"]["ratio"], "share": KN[k]["safe10_4"]["share"]} for k in syc}
    a, b = add([KO[k]["safe10_4"] for k in FIVE if k in KO]), add([KN[k]["safe10_4"] for k in FIVE if k in KN])
    T["PR1 the exact place against the first definition"] = {"first": a, "exact": b, "holds": None if not b or b["groups"] < 5 else bool(abs(b["errors"] / a["errors"] - 1) < 0.01)}
    print("PR1", a and a["errors"], b and b["errors"], T["PR1 the exact place against the first definition"]["holds"])
    # one row per setting, for the tables and the figure
    pool = {}
    for name, K, keys in (("fast", KO, FIVE), ("accurate", KO, [("willow", "accurate", 5, 13), ("willow", "accurate", 7, 13), ("willow", "accurate", 7, 30)])):
        ks = [k for k in keys if k in K]
        pool[name] = {r: add([K[k][r] for k in ks]) for r in K[ks[0]]}
    out["pooled"] = pool
    json.dump(out, open(js, "w", encoding="utf-8"), indent=1)
    for k, v in out["controls"].items():
        print("controls", k, v or "passed")


if __name__ == "__main__":
    main(sys.argv[1:])
