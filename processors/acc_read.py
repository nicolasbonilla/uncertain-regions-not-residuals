#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
acc_read.py -- the larger released network on all runs of the processor, and in front of the best decoders deposited with the data

Plan, tests FA1 to FA3 and guesses FAG1 to FAG6: log entry 443, written before the jobs law-acc-new-1 and law-acc-new-2 were sent; this program was written before any of their results
was opened.  Fresh runs: those on which the network Accurate had not been run before (all at d = 7 with 10 and 50 cycles, runs 20,001 to 50,000 of each experiment at d = 7 with 30 and at
d = 5 with 13 cycles).  A run is in doubt if its least delta(t) < G or its least room < D/2.  FA1, FA3: runs in doubt at G = 15 get the deposited answer of the whole run, the others keep
the answer of the released pipeline.  FA2: the rule of the main table (G = 10, rounds in doubt with four rounds on each side) with the correlated matching of the library.
Controls: the observable agrees with the deposit run by run; the answers on runs that had been decoded before are the same as then.
    python -I -X utf8 -B acc_read.py ../runs/output dev_packs acc_read.json
"""
import glob
import json
import os
import re
import sys
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import front_doubt as FD
import windows_read as WR

HERE = os.path.dirname(os.path.abspath(__file__))
CR = types.ModuleType("called_read")                                                  # its functions only: the program itself starts when it is imported
exec(compile(open(os.path.join(HERE, "called_read.py"), encoding="utf-8").read().rsplit("\nmain(", 1)[0], "called_read.py", "exec"), CR.__dict__)

NEW, OLD = ("law-acc-new-1", "law-acc-new-2"), ("law-redev-acc",)
FRESH = {(7, 10): 0, (7, 30): 20000, (7, 50): 0, (5, 13): 20000}
MAIN = {(5, 13): 50000, (7, 10): 50000, (7, 13): 50000, (7, 30): 50000, (7, 50): 20000}      # runs of each experiment in the main table, the same as for Fast


def experiment(root, job, tag, r, packs):
    z = np.load(os.path.join(root, job, r["name"] + ".npz"), allow_pickle=False)
    names, lv, final, obs = z["names"].tolist(), z["levels"].tolist(), z["final"].tolist(), z["obs"].astype(np.uint8)
    n = len(obs)
    wrong = np.unpackbits(z["ans"], axis=0, count=len(names))[:, :n] != obs[None]
    p, q, b, t = re.fullmatch(r"(d\d)_at_(q\d+_\d+):([XZ]):(\d+)", r["source"]).groups()
    y = np.load(os.path.join(packs, "dev_%s_%s_%s_r%03d.npz" % (p, q, b, int(t))), allow_pickle=False)
    same = bool((y["obs_flips_actual"][:n] == obs).all())
    e = {"events": z["events"].astype(np.int64), "proof": z["proof"][0] == 1, "sound": z["proof_final"][final.index("safe10_4")].astype(bool)}
    for k in ("released", "strong", "plain"):
        e[k] = wrong[names.index(k)]
    for k in ("commit", "box0", "box1", "box2", "box3", "box4", "safe6_4", "safe10_4", "safe15_4"):
        e["wrong:" + k], e["left:" + k] = wrong[names.index(k)], z["left"][lv.index(k)].astype(np.int64)
    least, room, half = z["margin"][lv.index("commit")], z["room"][0], float(z["D"]) / 2 - 1e-3
    for g in (6, 10, 15, 20):
        e["hot%d" % g] = (least < g) | (room < half)
    e["their:library"] = e["strong"]
    for k in y.files:
        if k.startswith("pred_"):
            e["their:" + k[5:]] = y[k][:n].astype(np.uint8) != obs
    mine = FD.own(root, "%s_at_%s_%s_%s" % (p, q, b, t), obs)
    if mine is None and n > 20000:                                                   # 50 cycles: our own matching was run on the first 20,000 runs only
        mine = FD.own(root, "%s_at_%s_%s_%s" % (p, q, b, t), obs[:20000])
    if mine is not None:
        for k, x, empty in (("their:own", mine[0], False), ("gap", mine[2], np.nan)):
            e[k] = np.concatenate([x, np.full(n - len(x), empty, dtype=x.dtype)]) if len(x) < n else x
        e["own runs"] = np.arange(n) < len(mine[0])
    return e, {"runs": n, "observable agrees with the deposit": same, "cut": bool(r["cut"]), "corrections that are no edge": int(r["corrections_that_are_no_edge_of_the_device"])}


def cut(e, a, b):
    return {k: v[a:b] for k, v in e.items()}


def join(g):
    keys = set.intersection(*[set(q) for q in g])
    return {k: np.concatenate([q[k] for q in g]) for k in keys}


def table(q):
    """the row of the main table, counted as in called_read.py: the strong decoder is called only in runs with a round in doubt"""
    x = {k: v for k, v in q.items() if k.startswith(("wrong:", "left:")) or k in ("events", "strong", "released")}
    x.update({"proof": q["sound"], "nothing": (q["left:commit"] == 0) & q["proof"]}, **{"hot:safe%d_4" % g: q["hot%d" % g] for g in (6, 10, 15)})
    return {**CR.score(x, CR.rules(x)), "plain": int(q["plain"].sum()), "released": int(q["released"].sum()), "strong": int(q["strong"].sum())}


def front(q):
    """in front of the deposited decoders, as front_doubt.py"""
    drop = [] if "gap" in q and np.isfinite(q["gap"]).all() else ["gap", "their:own"]
    return FD.score({k: v for k, v in q.items() if not k.startswith(("wrong:", "left:")) and k not in drop + ["own runs", "sound"]})


def main(root, packs, dest):
    E, control = {}, {"experiments": 0, "observable differs": 0, "cut": [], "corrections that are no edge": 0, "answers that differ from the earlier runs": 0, "runs compared with the earlier ones": 0}
    old = {}
    for job in OLD + NEW:
        for f in sorted(glob.glob(os.path.join(root, job, "*_reopen_device.json"))):
            x = json.load(open(f, encoding="utf-8"))
            assert x["model"] == "accurate"
            for r in x["experiments"]:
                if int(r["d"]) == 3:
                    continue
                e, c = experiment(root, job, x["tag"], r, packs)
                control["experiments"] += 1
                control["observable differs"] += not c["observable agrees with the deposit"]
                control["corrections that are no edge"] += c["corrections that are no edge"]
                if c["cut"]:
                    control["cut"].append([r["source"], c["runs"]])
                if job in OLD:
                    old[r["source"]] = e
                    if (int(r["d"]), int(r["T"])) != (7, 13):
                        continue
                elif r["source"] in old:
                    n = len(old[r["source"]]["events"])
                    for k in ("released", "strong", "plain"):
                        control["answers that differ from the earlier runs"] += int((old[r["source"]][k] != e[k][:n]).sum())
                    control["runs compared with the earlier ones"] += n
                E.setdefault((int(r["d"]), int(r["T"])), []).append(e)
    print("control", control)
    out = {"plan": "log entry 443", "control": control, "tests": {}, "guesses": {}, "groups": {}, "front": {}}
    fresh = {k: join([cut(e, a, None) for e in E[k]]) for k, a in FRESH.items() if k in E}
    if set(fresh) == set(FRESH):
        F = join(list(fresh.values()))
        L = join([fresh[(7, c)] for c in (10, 30, 50)])
        h, s, li = F["their:harmony_rl"], F["strong"], L["their:libra_rl"]
        one = lambda w, t: {**FD.ratio(w, t), "p": WR.sign(int((w & ~t).sum()), int((~w & t).sum()))}                                   # noqa: E731
        a = one(np.where(F["hot15"], h, F["released"]), h)
        b = one(F["wrong:safe10_4"], s)
        c = one(np.where(L["hot15"], li, L["released"]), li)
        out["tests"] = {"FA1": {**a, "runs": len(h), "holds": a["ratio"][0] < 1 and a["p"] < 0.01}, "FA2": {**b, "runs": len(s), "holds": b["ratio"][0] < 1 and b["p"] < 0.01},
                        "FA3": {**c, "runs": len(li), "holds": c["ratio"][2] < 1.02}}
        T = {"all": table(F), **{"d%d c%d" % k: table(q) for k, q in fresh.items()}}
        lo, share = T["d7 c50"]["leftovers"]["ratio"][0], T["all"]["safe10_4"]["share"]
        G = {"FAG1": (a["ratio"][0], 0.980, 1.000), "FAG2": (b["ratio"][0], 0.90, 0.94), "FAG3": (c["ratio"][0], 0.985, 1.015), "FAG4": (float(F["hot15"].mean()), 0.15, 0.27), "FAG5": (lo, 1.15, 1.30), "FAG6": (share, 0.07, 0.12)}
        out["guesses"] = {k: {"value": v, "from": x, "to": y, "holds": x <= v <= y} for k, (v, x, y) in G.items()}
        out["fresh"], out["fresh rounds"] = {"all": front(F), **{"d%d c%d" % k: front(q) for k, q in fresh.items()}}, T
    G = {k: join([cut(e, 0, n) for e in E[k]]) for k, n in MAIN.items() if k in E}
    for k, q in G.items():
        out["groups"]["d%d c%d" % k], out["front"]["d%d c%d" % k] = table(q), front(q)
    if set(G) == set(MAIN):
        q = join(list(G.values()))
        out["groups"]["all"], out["front"]["all"] = table(q), front(q)
        out["front"]["d = 7, 10, 30, 50"] = front(join([G[(7, c)] for c in (10, 30, 50)]))
    json.dump(out, open(dest, "w", encoding="utf-8", newline="\n"), indent=1)
    for k, v in out["tests"].items():
        print(k, "HOLDS" if v["holds"] else "FAILS", v)
    for k, v in out["guesses"].items():
        print(k, "holds" if v["holds"] else "FAILS", v)
    for k, v in out["groups"].items():
        print(k, v["safe10_4"]["runs"], v["strong"], {r: ["%.4f" % x for x in z["ratio"]] + ["%.3f" % z["share"]] for r, z in v.items() if isinstance(z, dict) and r in ("leftovers", "whole runs with leftovers", "safe10_4")},
              "check", ["%.4f" % x for x in v["safe10_4"]["with the last check"]["ratio"]], "%.3f" % v["safe10_4"]["with the last check"]["share"])


if __name__ == "__main__":
    main(*sys.argv[1:4])
