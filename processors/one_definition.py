#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
one_definition.py -- the main table with one definition of the place of a doubt, that of Eq. (1) of the paper

The first runs of the processor (law-redev-a, -b, -acc) were decoded with a slightly wider definition: the edges at the side in the other rounds only had to keep the parity of their number.
law-redev-r1, -r1b (copied into law-redev-r1) and -r2 repeat the runs of Fast with the exact place, law-acc-new-1 and -2 those of Accurate, except d = 7 with 13 cycles, which stay as they
are.  Nothing is tested here; counted with the functions of called_read.py through acc_read.py.  Control: network, matching and strong decoder give the same answers as in the first runs.
    python -I -X utf8 -B one_definition.py ../runs/output dev_packs one_definition.json
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import acc_read as A

JOBS = {"fast": (("law-redev-r1", "law-redev-r2"), ("law-redev-a", "law-redev-b")), "accurate": (("law-acc-new-1", "law-acc-new-2"), ("law-redev-acc",))}
SMALL = {(3, 13): 50000}                                                               # distance 3, of which the supplement speaks; not in the table
WIDER = {"accurate": {(7, 13)}, "fast": set()}                                        # groups for which only the first runs exist


def alone(root, job, r):
    """An experiment of distance 3, read from its own file only (the deposited answers of other decoders at d = 3 are not used)."""
    z = np.load(os.path.join(root, job, r["name"] + ".npz"), allow_pickle=False)
    names, lv, final, obs = z["names"].tolist(), z["levels"].tolist(), z["final"].tolist(), z["obs"].astype(np.uint8)
    wrong = np.unpackbits(z["ans"], axis=0, count=len(names))[:, :len(obs)] != obs[None]
    e = {"events": z["events"].astype(np.int64), "proof": z["proof"][0] == 1, "sound": z["proof_final"][final.index("safe10_4")].astype(bool)}
    for k in ("released", "strong", "plain"):
        e[k] = wrong[names.index(k)]
    for k in ("commit", "box0", "box1", "box2", "box3", "box4", "safe6_4", "safe10_4", "safe15_4"):
        e["wrong:" + k], e["left:" + k] = wrong[names.index(k)], z["left"][lv.index(k)].astype(np.int64)
    least, room, half = z["margin"][lv.index("commit")], z["room"][0], float(z["D"]) / 2 - 1e-3
    for g in (6, 10, 15, 20):
        e["hot%d" % g] = (least < g) | (room < half)
    return e, {"observable agrees with the deposit": True}


def main(root, packs, dest):
    res = {"plan": "log entry 461", "control": {}, "groups": {}}
    for model, (new, old) in JOBS.items():
        runs = {**A.MAIN, **(SMALL if model == "fast" else {})}
        E, first, c = {}, {}, {"experiments": 0, "observable differs": 0, "answers that differ": 0, "runs compared": 0, "missing": []}
        for job in old + new:
            for f in sorted(glob.glob(os.path.join(root, job, "*_reopen_device.json"))):
                x = json.load(open(f, encoding="utf-8"))
                assert x["model"] == model
                for r in x["experiments"]:
                    k = (int(r["d"]), int(r["T"]))
                    if k not in runs:
                        continue
                    e, note = alone(root, job, r) if k in SMALL else A.experiment(root, job, x["tag"], r, packs)
                    e = {a: b for a, b in e.items() if not a.startswith("their:") and a not in ("gap", "own runs")}
                    c["observable differs"] += not note["observable agrees with the deposit"]
                    if job in old:
                        first[r["source"]] = {a: e[a] for a in ("released", "strong", "plain")}
                        if k not in WIDER[model]:
                            continue
                    elif r["source"] in first:
                        n = min(len(first[r["source"]]["strong"]), len(e["strong"]))
                        c["answers that differ"] += sum(int((first[r["source"]][a][:n] != e[a][:n]).sum()) for a in ("released", "strong", "plain"))
                        c["runs compared"] += n
                    c["experiments"] += 1
                    E.setdefault(k, []).append(A.cut(e, 0, runs[k]))
        G = {k: A.join(q) for k, q in E.items()}
        want = {k: {3: 18, 5: 8, 7: 2}[k[0]] * n for k, n in runs.items()}
        c["missing"] = [str(k) for k in want if k not in G or len(G[k]["events"]) != want[k]]
        out = {"d%d c%d" % k: A.table(q) for k, q in G.items()}
        if not any(str(k) in c["missing"] for k in A.MAIN):
            out["all"] = A.table(A.join([G[k] for k in A.MAIN]))
        res["control"][model], res["groups"][model] = c, out
        print(model, c)
        for k, v in out.items():
            z = v["safe10_4"]
            print("  %-7s runs %d strong %d rule %d %s share %.4f, with the check %.4f, share %.4f" % (k, z["runs"], v["strong"], z["errors"], ["%.4f" % a for a in z["ratio"]], z["share"], z["with the last check"]["ratio"][0], z["with the last check"]["share"]))
    json.dump(res, open(dest, "w", encoding="utf-8", newline="\n"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:4])
