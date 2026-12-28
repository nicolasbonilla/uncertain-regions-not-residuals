#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
front_doubt.py -- a released pre-decoder in front of the best published decoders: only the runs with a round in doubt go to them, as a whole.

Rule and tests: log entries 432 and 433 (written before the runs in question were read).  A run is in doubt if the least delta(t) < G or the least room < D/2 (called_read.py); G = 10 is
the rule of entry 259, the others are read, not tested.  A run without a doubt keeps the answer of the released pipeline.  With the last check a run without a proof of its
correction goes to the second decoder too.  Second decoders: the answers deposited with the data (harmony: ensemble of matchings; Libra where it was deposited; the deposited
correlated matching), the correlated matching of the library and our matching with weights of the shot, joined by experiment and number of the shot; the observable has to
agree shot by shot.  Control (after the third reading of the paper): plain matching instead of the network as the first stage, same signs, same runs.  Processor of 2022: the deposited tensor network and the others.
    python -I -X utf8 -B front_doubt.py ../runs/output front_doubt.json
"""
import glob
import json
import math
import os
import sys

import numpy as np

JOBS = {"willow": ["law-redev-a", "law-redev-b", "law-redev-acc"], "long": ["law-redev-l1", "law-redev-l2b", "law-redev-l3"], "sycamore": ["law-redev-s1"]}
LONG = [(5, 30), (5, 50), (5, 110), (7, 110), (7, 250)]
MAIN = {"fast": [(5, 13), (7, 10), (7, 13), (7, 30), (7, 50)], "accurate": [(5, 13), (7, 13), (7, 30)]}
WHERE = {"willow": ["law-device-a", "law-device-b", "law-device-c", "law-device-n"], "long": ["law-device-n"], "sycamore": ["law-syc-fast", "law-syc-fast2", "law-syc-fast3"]}


def ratio(w, s):
    a, b, c = int(s.sum()), int((w & ~s).sum()), int((~w & s).sum())
    h = 1.96 * math.sqrt(b + c) / max(1, a)
    x = int(w.sum()) / max(1, a)
    return {"errors": int(w.sum()), "alone": a, "worse": b, "better": c, "ratio": [x, x - h, x + h] if a else None}


def published(root, machine, name, obs):
    """the deposited answers for the first len(obs) runs of an experiment -> {decoder: wrong}"""
    for j in WHERE[machine]:
        for f in sorted(glob.glob(os.path.join(root, j, "*_%s.npz" % name))):
            if "uniform" in f or "model_" in f:
                continue
            z = np.load(f, allow_pickle=False)
            if len(z["obs"]) < len(obs) or not (z["obs"][:len(obs)] == obs).all():
                continue
            out = {k[10:]: z[k][:len(obs)].astype(np.uint8) != obs for k in z.files if k.startswith("ans_their_")}
            if out:
                return out, os.path.basename(f)
    return {}, None


def own(root, name, obs):
    """conditional.py for the same runs -> (our matching with weights that depend on the shot is wrong, plain matching is wrong, gap between the two answers of plain matching on all events)"""
    for j, tag in (("law-device-w", "devw*"), ("law-margin-dev", "mdev*")):
        for f in sorted(glob.glob(os.path.join(root, j, "%s_%s.npz" % (tag, name)))):
            z = np.load(f, allow_pickle=False)
            if "a0_conditional" in z.files and len(z["obs"]) >= len(obs) and (z["obs"][:len(obs)] == obs).all():
                return z["a0_conditional"][:len(obs)].astype(np.uint8) != obs, z["a0_plain"][:len(obs)].astype(np.uint8) != obs, z["gap_plain"][:len(obs)].astype(np.float64)
    return None


def load(root, machine):
    parts, control = {}, {"experiments": 0, "joined": 0, "shots": 0}
    for j in JOBS[machine]:
        for f in sorted(glob.glob(os.path.join(root, j, "*_reopen_device.json"))):
            x = json.load(open(f, encoding="utf-8"))
            for r in x["experiments"]:
                z = np.load(os.path.join(root, j, r["name"] + ".npz"), allow_pickle=False)
                names, lv, obs = z["names"].tolist(), z["levels"].tolist(), z["obs"].astype(np.uint8)
                control["experiments"] += 1
                theirs, src = published(root, machine, r["name"].split("_", 1)[1], obs)
                if not theirs:
                    continue
                mine = own(root, r["name"].split("_", 1)[1], obs) if machine == "willow" else None
                if mine is not None:
                    theirs["own"] = mine[0]
                    control["with our own"] = control.get("with our own", 0) + 1
                control["joined"] += 1
                control["shots"] += len(obs)
                wrong = np.unpackbits(z["ans"], axis=0, count=len(names))[:, :len(obs)] != obs[None]
                q = {"events": z["events"].astype(np.int64), "released": wrong[names.index("released")], "strong": wrong[names.index("strong")], "proof": z["proof"][0] == 1}
                half = float(z["D"]) / 2 - 1e-3
                least, room = z["margin"][lv.index("commit")], z["room"][0]
                for g in (6, 10, 15, 20):
                    q["hot%d" % g] = (least < g) | (room < half)
                q["their:library"] = q["strong"]
                for k, w in theirs.items():
                    q["their:" + k] = w
                q["plain"] = wrong[names.index("plain")]
                if mine is not None:                                             # control: matching of one kind as the first stage; its least delta is its gap on all events
                    q["gap"] = mine[2]
                    control["plain matching: another answer in the two programs"] = control.get("plain matching: another answer in the two programs", 0) + int((mine[1] != q["plain"]).sum())
                parts.setdefault((x["model"], int(r["d"]), int(r["T"])), []).append(q)
    return parts, control


def join(g):
    keys = set(g[0]).intersection(*[set(q) for q in g[1:]]) if len(g) > 1 else set(g[0])
    return {k: np.concatenate([q[k] for q in g]) for k in keys}


def score(q):
    out = {"runs": len(q["events"]), "released": int(q["released"].sum()), "library correlated": int(q["strong"].sum()), "plain": int(q["plain"].sum())}
    for k in sorted(x[6:] for x in q if x.startswith("their:")):
        s = q["their:" + k]
        r = {"alone": int(s.sum())}
        for g in (6, 10, 15, 20):
            hot = q["hot%d" % g]
            r["G%d" % g] = {**ratio(np.where(hot, s, q["released"]), s), "runs handed on": float(hot.mean()), "share": float(q["events"][hot].sum() / q["events"].sum()),
                            "calm": ratio(q["released"][~hot], s[~hot])}
        hot = q["hot10"] | ~q["proof"]
        r["G10 with the last check"] = {**ratio(np.where(hot, s, q["released"]), s), "runs handed on": float(hot.mean()), "share": float(q["events"][hot].sum() / q["events"].sum())}
        # the same rule with plain matching instead of the network as the first stage; and as many runs as the network hands on, those with the smallest gap
        first = {}
        order = np.argsort(q["gap"], kind="stable") if "gap" in q else []
        for g in (6, 10, 15, "same number") if "gap" in q else ():
            if g == "same number":
                hot = np.zeros(len(order), bool)
                hot[order[:int(q["hot10"].sum())]] = True
            else:
                hot = q["gap"] < g
            first["G%s" % g if g != "same number" else g] = {**ratio(np.where(hot, s, q["plain"]), s), "runs handed on": float(hot.mean()), "share": float(q["events"][hot].sum() / q["events"].sum()), "calm": ratio(q["plain"][~hot], s[~hot])}
        r["matching first"] = first
        out[k] = r
    return out


def main(root, dest):
    res = {"plan": "log entry 432"}
    for machine in JOBS:
        parts, control = load(root, machine)
        G = {k: join(v) for k, v in sorted(parts.items())}
        res[machine] = {"control": control, "groups": {"%s d%d c%d" % k: score(q) for k, q in G.items()}, "pooled": {}}
        sets = ({"%s, all" % m: [(m, d, c) for d, c in keys] for m, keys in MAIN.items()} | {"fast, d = 7, 10, 30, 50": [("fast", 7, c) for c in (10, 30, 50)]}) if machine == "willow" else \
            {"fast, long": [("fast", d, c) for d, c in LONG]} if machine == "long" else {"fast, d = 5, 5 to 25": [k for k in G if k[1] == 5 and k[2] >= 5]}
        for name, keys in sets.items():
            if keys and all(k in G for k in keys):
                res[machine]["pooled"][name] = score(join([G[k] for k in keys]))
    p = res["willow"]["pooled"]
    T = {}
    for t, name in (("FT1", "fast, all"), ("FT2", "accurate, all")):
        r = p[name]["harmony_rl"]["G10"]
        T[t] = {"ratio": r["ratio"], "holds": r["ratio"][2] < 1.05}
    s = res["sycamore"]["pooled"].get("fast, d = 5, 5 to 25")
    if s:
        T["FT3"] = {"decoder": "tensor", "ratio": s["tensor"]["G10"]["ratio"], "holds": s["tensor"]["G10"]["ratio"][2] < 1.03}
    s = res["long"]["pooled"].get("fast, long")
    if s:
        for t, dec, g, top in (("FT4", "harmony_rl", "G15", 1.02), ("FT5", "libra_rl", "G15", 1.03), ("FG6", "harmony_rl", "G10", 1.05)):
            T[t] = {"decoder": dec, "rule": g, "ratio": s[dec][g]["ratio"], "holds": s[dec][g]["ratio"][2] < top if t != "FG6" else 1.00 <= s[dec][g]["ratio"][0] <= top}
    res["tests"] = T
    json.dump(res, open(dest, "w", encoding="utf-8", newline="\n"), indent=1)
    for machine in JOBS:
        print(machine, res[machine]["control"])
        for name, x in list(res[machine]["groups"].items()) + list(res[machine]["pooled"].items()):
            print("  %-24s runs %7d released %6d library %6d" % (name, x["runs"], x["released"], x["library correlated"]))
            for k in x:
                if isinstance(x[k], dict):
                    print("      %-12s alone %6d | %s | check %.3f [%.3f, %.3f] %.1f%%" % (k, x[k]["alone"], "; ".join("G%d %.3f [%.3f, %.3f] runs %.1f%% ev %.1f%% calm %d/%d" % (
                        (g,) + tuple(x[k]["G%d" % g]["ratio"]) + (100 * x[k]["G%d" % g]["runs handed on"], 100 * x[k]["G%d" % g]["share"], x[k]["G%d" % g]["calm"]["errors"], x[k]["G%d" % g]["calm"]["alone"])) for g in (10, 15)),
                        *x[k]["G10 with the last check"]["ratio"], 100 * x[k]["G10 with the last check"]["share"]))
                    if "," in name and x[k]["matching first"]:
                        print("         matching first: " + "; ".join("%s %.3f runs %.1f%% calm %d/%d" % (g, y["ratio"][0], 100 * y["runs handed on"], y["calm"]["errors"], y["calm"]["alone"]) for g, y in x[k]["matching first"].items()))
    print(json.dumps(T))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
