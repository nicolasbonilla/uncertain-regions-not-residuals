#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
last_read.py -- the last check made round by round on the real processor (local_check.py), read as planned in log entry 436.

Groups = (distance, cycles), all patches and both bases together.  Compared on the same runs: correlated matching on all events ("strong"), the rule before its last check, the rule
with the check of the whole run, and the rule with the check round by round (largest half-width 8 or 16 rounds, or none).  Ratios with 95 % intervals conditional on the runs on which
the two answers differ.  Shares are events of the last call (which contain those of the earlier ones) over all events; "sum" counts every call.
Tests LC1 to LC4, PR1 (the rule with the exact place of a doubt against the stored answers of law-redev-a and -b) and the guesses LCG1 to LCG4.
    python -I -X utf8 -B last_read.py ../runs/output last_read.json
"""
import glob
import json
import math
import os
import sys

import numpy as np

JOBS, STORED = ["law-last-1", "law-last-2"], ["law-redev-a", "law-redev-b"]
MAIN = [(5, 13), (7, 10), (7, 13), (7, 30), (7, 50)]


def ratio(w, s):
    a, b, c = int(s.sum()), int((w & ~s).sum()), int((~w & s).sum())
    h = 1.96 * math.sqrt(b + c) / max(1, a)
    x = int(w.sum()) / max(1, a)
    return {"errors": int(w.sum()), "worse": b, "better": c, "ratio": [x, x - h, x + h] if a else None}


def load(root):
    parts, record = {}, []
    for j in JOBS:
        for f in sorted(glob.glob(os.path.join(root, j, "*_local_check.json"))):
            x = json.load(open(f, encoding="utf-8"))
            for r in x["experiments"]:
                z = np.load(os.path.join(root, j, r["name"] + ".npz"), allow_pickle=False)
                q = {k: z[k] for k in z.files}
                q["key"] = q["obs"][:400].tobytes()
                parts.setdefault((int(r["d"]), int(r["T"])), []).append(q)
                record.append({"job": j, "name": r["name"], "shots": r["shots"], "cut": r["cut"], "corrections not found": r["corrections not found"]})
            record += [{"job": j, "not done": s} for s in x["not_done"]]
    return parts, record


def stored(root):
    """answers of the rule of the main table with the earlier, wider definition of delta: {first 400 observables: (observable, safe10_4, strong)}"""
    out = {}
    for j in STORED:
        for f in sorted(glob.glob(os.path.join(root, j, "*_reopen_device.json"))):
            x = json.load(open(f, encoding="utf-8"))
            for r in x["experiments"]:
                z = np.load(os.path.join(root, j, r["name"] + ".npz"), allow_pickle=False)
                names = z["names"].tolist()
                a = np.unpackbits(z["ans"], axis=0, count=len(names))[:, :len(z["obs"])]
                obs = z["obs"].astype(np.uint8)
                out[obs[:400].tobytes()] = (obs, a[names.index("safe10_4")], a[names.index("strong")])
    return out


def score(qs):
    q = {k: np.concatenate([p[k] for p in qs]) for k in qs[0] if k != "key"}
    obs, ev = q["obs"], float(q["events"].sum())
    wrong = {k: q[k] != obs for k in ("strong", "before")}
    kept = q["first"] | q["whole1"]                                                  # the first check passed, or everything was given in the first call
    wrong["whole run"] = np.where(kept, q["before"], q["strong"]) != obs
    share = {"before": q["left1"].sum() / ev, "whole run": np.where(kept, q["left1"], q["events"]).sum() / ev}
    caps = sorted(int(k[6:]) for k in q if k.startswith("after_"))
    out = {"runs": len(obs), "events per run": ev / len(obs), "strong": int(wrong["strong"].sum()), "runs in doubt": float(q["doubt"].mean()), "first check fails": int((~q["first"]).sum()),
           "whole runs in the first call": int(q["whole1"].sum()), "runs given whole by the check of the run": int((~kept).sum()), "corrections not found": int(q["lost"].sum())}
    for c in caps:
        wrong["local %d" % c] = q["after_%d" % c] != obs
        share["local %d" % c] = q["last_%d" % c].sum() / ev
        share["local %d, sum" % c] = q["total_%d" % c].sum() / ev
        out["local %d" % c] = {"no room at the end": int((~q["room_%d" % c]).sum()), "runs given whole": int(q["whole_%d" % c].sum()), "largest number of calls": int(q["calls_%d" % c].max()),
                               "calls per run": float(q["calls_%d" % c].mean())}
    out["share"] = {k: float(v) for k, v in share.items()}
    out["added"] = {k: float(v - share["before"]) for k, v in share.items() if k != "before"}
    out["against strong"] = {k: ratio(w, wrong["strong"]) for k, w in wrong.items() if k != "strong"}
    if 0 in caps and 8 in caps:
        fail = ~q["first"]
        out["room only beyond 8"] = int((~q["room_8"] & q["room_0"]).sum())             # an upper limit for the runs that the whole run would give room and half-width 8 does not
        out["fails, and no room with all events either"] = int((fail & ~q["room_0"]).sum())
        out["fails, room with half-width 8"] = int((fail & q["room_8"]).sum())
        out["8 against the check of the whole run"] = ratio(wrong["local 8"], wrong["whole run"])
    return out


def main(root, dest):
    parts, record = load(root)
    res = {"plan": "log entry 436", "experiments": record, "groups": {"d%d c%d" % k: score(v) for k, v in sorted(parts.items())}, "tests": {}, "guesses": {}}
    G, T, W = res["groups"], res["tests"], res["guesses"]
    if all(k in parts for k in MAIN):
        p = res["pooled"] = score([q for k in MAIN for q in parts[k]])
        r = p["against strong"]["local 8"]["ratio"]
        T["LC1"] = {"ratio": r, "holds": r[2] < 1}
        T["LC3"] = {"runs": p["room only beyond 8"], "of": p["runs"], "holds": p["room only beyond 8"] <= p["runs"] / 1000}
        W["LCG2"] = {"ratio": r[0], "holds": 0.95 <= r[0] <= 0.98}
        W["LCG4"] = {"part": p["fails, and no room with all events either"] / max(1, p["first check fails"])}
        W["LCG4"]["holds"] = W["LCG4"]["part"] >= 0.5
        old, new, was, n = stored(root), 0, 0, 0
        for k in MAIN:
            for q in parts[k]:
                obs, a, s = old[q["key"]]
                m = len(q["obs"])
                if not (obs[:m] == q["obs"]).all() or (s[:m] != q["strong"]).any():
                    raise SystemExit("other runs, or another answer of the strong matching: stop")
                new, was, n = new + int((q["before"] != q["obs"]).sum()), was + int((a[:m] != obs[:m]).sum()), n + m
        T["PR1"] = {"runs": n, "exact place": new, "stored": was, "ratio": new / was, "holds": abs(new / was - 1) < 0.01}
    if (7, 30) in parts and (7, 50) in parts:
        s = res["d7 c30 and c50"] = score(parts[(7, 30)] + parts[(7, 50)])
        T["LC2"] = {"local 8": s["added"]["local 8"], "whole run": s["added"]["whole run"], "ratio": s["added"]["local 8"] / s["added"]["whole run"]}
        T["LC2"]["holds"] = T["LC2"]["ratio"] <= 0.6
    if (7, 30) in parts and (7, 110) in parts:
        a, b = G["d7 c30"]["added"], G["d7 c110"]["added"]
        T["LC4"] = {"30 cycles": a["local 8"], "110 cycles": b["local 8"], "ratio": b["local 8"] / a["local 8"], "holds": b["local 8"] <= 1.3 * a["local 8"]}
        W["LCG3"] = {"whole run": b["whole run"], "local 8": b["local 8"], "holds": 0.12 <= b["whole run"] <= 0.25 and 0.015 <= b["local 8"] <= 0.035}
    if set(T) == {"LC1", "LC2", "LC3", "LC4", "PR1"}:
        W["LCG1"] = {"holds": all(T[k]["holds"] for k in ("LC1", "LC2", "LC3", "LC4"))}
    long = [k for k in parts if k not in MAIN]
    if long:
        res["long"] = score([q for k in long for q in parts[k]])
    with open(dest, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(res, fh, indent=1)
    for k, g in G.items():
        print("%-9s runs %7d  strong %6d  ratio: before %.3f, whole run %.3f, local 8 %.3f [%.3f, %.3f]  share %.3f -> %.3f / %.3f  fails %d (room at 8: %s, never: %s)"
              % (k, g["runs"], g["strong"], g["against strong"]["before"]["ratio"][0], g["against strong"]["whole run"]["ratio"][0], *g["against strong"]["local 8"]["ratio"], g["share"]["before"],
                 g["share"]["whole run"], g["share"]["local 8"], g["first check fails"], g.get("fails, room with half-width 8"), g.get("fails, and no room with all events either")))
    for q in (T, W):
        for k in sorted(q):
            print(k, q[k])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
