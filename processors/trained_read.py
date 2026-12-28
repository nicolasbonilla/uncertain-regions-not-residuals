#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
trained_read.py -- the run law-trained: networks another group trained on the data of real processors (arXiv:2610.03869), their
answers for each shot, and the guard put on them with the arrays of our own runs (lightest explanations with the weights of the shot).
Rule fixed before: an answer is kept if it is the one of the lightest explanation, or if the lightest explanation with that answer has a
proof AND the difference of the two weights is at most 3.  Guesses V1 to V5: log, 2026-12-23 23:39 and 2026-12-24 00:27 UTC.
Written before the run was opened.

usage: python -I -X utf8 -B trained_read.py OUT.json published_2610_03869.json TRAINED_FOLDER GUARD_FOLDER [GUARD_FOLDER ...]
"""
import glob
import json
import math
import os
import sys

import numpy as np

G = 3.0


def ratio(a, r, s):
    if not a:
        return None
    x, h = (a - r + s) / a, 1.96 * math.sqrt(r + s) / a
    return [x, x - h, x + h]


def main(argv):
    js, pub, folder, guards = argv[0], json.load(open(argv[1], encoding="utf-8"))["rows"], argv[2], argv[3:]
    j = json.load(open(glob.glob(os.path.join(folder, "*_trained.json"))[0], encoding="utf-8"))
    print("runs %d, not done %d; %r" % (len(j["runs"]), len(j["not_done"]), j["versions"]))
    arrays, bad, rows, missing = {}, [], [], []

    def ours(place, T):
        if (place, T) not in arrays:
            arrays[(place, T)] = None
            for f in guards:
                q = glob.glob(os.path.join(f, "*_ibm_%s_%d.npz" % (place, T))) if place.startswith("memory_") else [x for x in glob.glob(os.path.join(f, "*_%s_Z_%d.npz" % (place, T))) if "model_" not in x and "outcomes" not in x]
                for x in q:
                    z = np.load(x, allow_pickle=False)
                    if "a0_conditional" in z.files and (arrays[(place, T)] is None or len(z["obs"]) > len(arrays[(place, T)]["obs"])):   # the longest one
                        arrays[(place, T)] = {k: z[k] for k in ("obs", "a0_conditional", "both_conditional", "gap_conditional", "both_plain")}
        return arrays[(place, T)]
    for r in j["runs"]:
        z = np.load(os.path.join(folder, "%s_%s__%s__%d__%s.npz" % (j["tag"], r["model"], r["place"], r["T"], r["which"])), allow_pickle=False)
        idx, ob, v = z["index"], z["obs"], z["pred"]
        own = r["model"] in ("google_" + r["place"].replace("_at", ""), "google_" + r["place"].replace("_at", "") + "_wide", "ibm_" + r["place"])
        sim = r["model"].startswith("memory_") or "si1000" in r["model"]
        row = {"model": r["model"], "place": r["place"], "T": r["T"], "which": r["which"], "kind": "simulation" if sim else "own" if own else "moved", "d": int(r["place"].split("_d")[1][0]) if r["place"].startswith("memory") else int(r["place"][1]),
               "record": "ibm" if r["place"].startswith("memory") else "willow", "shots": len(ob), "wanted": r["wanted"], "errors": int((v != ob).sum())}
        p = pub.get(r["model"], {}).get("nn|%d" % r["T"]) if own and r["which"] == "test" else None
        if p:
            row["published"] = p
        c = ours(r["place"], r["T"])
        if c is None or (len(idx) and idx.max() >= len(c["obs"])):
            missing.append((r["place"], r["T"]))
        else:
            if (c["obs"][idx] != ob).any():
                bad.append("%s %d: other shots" % (r["place"], r["T"]))
            a0, both, gap = c["a0_conditional"][idx], c["both_conditional"][idx], c["gap_conditional"][idx]
            e = v != ob
            row["matching"] = int((a0 != ob).sum())
            for name, keep in (("rule", (v == a0) | (both & (gap <= G))), ("no_margin", (v == a0) | both)):
                u = np.where(keep, v, a0) != ob
                row[name] = {"errors": int(u.sum()), "repairs": int((e & ~u).sum()), "spoils": int((~e & u).sum()), "kept": float(keep.mean())}
        rows.append(row)
    print("CONTROLS: %s; no arrays of ours for %r" % ("same shots everywhere" if not bad else "FAILED %r" % bad, sorted(set(missing))))
    out = {"rows": rows, "controls_failed": bad, "missing": [list(x) for x in sorted(set(missing))], "scores": {}}

    def pool(sel):
        s = [x for x in rows if "rule" in x and sel(x)]
        if not s:
            return None
        a = sum(x["errors"] for x in s)
        t = {"runs": len(s), "shots": sum(x["shots"] for x in s), "errors": a, "matching": sum(x["matching"] for x in s)}
        for n in ("rule", "no_margin"):
            r, q = sum(x[n]["repairs"] for x in s), sum(x[n]["spoils"] for x in s)
            t[n] = {"errors": a - r + q, "ratio": ratio(a, r, q), "kept": sum(x[n]["kept"] * x["shots"] for x in s) / t["shots"]}
        return t
    out["pools"] = {}
    print("\n%-46s %8s %8s %8s   %-30s %-30s %s" % ("", "shots", "errors", "matching", "proof and margin 3", "proof only", "kept"))
    for rec in ("willow", "ibm"):
        for kind in ("own", "moved", "simulation"):
            for d in (3, 5, 7):
                for T in [None] + sorted({x["T"] for x in rows if x["record"] == rec and x["kind"] == kind and x["d"] == d}):
                    t = pool(lambda x: x["record"] == rec and x["kind"] == kind and x["d"] == d and (T is None or x["T"] == T))
                    if not t:
                        continue
                    name = "%s, %s, d=%d, %s" % (rec, kind, d, "all rounds" if T is None else "%d rounds" % T)
                    out["pools"][name] = t
                    f = lambda n: "%6d = %.4f [%.4f, %.4f]" % ((t[n]["errors"],) + tuple(t[n]["ratio"])) if t[n]["ratio"] else "%6d" % t[n]["errors"]   # noqa: E731
                    print("%-46s %8d %8d %8d   %-30s %-30s %.5f" % (name, t["shots"], t["errors"], t["matching"], f("rule"), f("no_margin"), t["rule"]["kept"]))
    print("\nGUESSES")

    def say(t, ok, x):
        print("  %-116s %s   %s" % (t, "-" if ok is None else "HOLDS" if ok else "FAILS", x))
        out["scores"][t] = {"holds": None if ok is None else bool(ok), "numbers": str(x)}
    P = [x for x in rows if "published" in x]
    dif = [(x["model"], x["T"], x["errors"], x["shots"], x["published"]) for x in P if [x["errors"], x["shots"]] != x["published"]]
    say("V1 their published counts on their held-out shots come out exactly", bool(P) and not dif, "%d of %d the same; %r" % (len(P) - len(dif), len(P), dif[:8]))
    o = out["pools"]
    v2 = {d: o["willow, own, d=%d, all rounds" % d]["rule"]["ratio"][0] for d in (3, 5, 7) if "willow, own, d=%d, all rounds" % d in o}
    v2i = {"ibm d=%d" % d: o["ibm, own, d=%d, all rounds" % d]["rule"]["ratio"][0] for d in (3, 5) if "ibm, own, d=%d, all rounds" % d in o}
    say("V2 the rule costs networks trained on the device at most 1 % (d = 5, 7) and 1.5 % (d = 3)", all(v <= (1.015 if d == 3 else 1.01) for d, v in v2.items()) and all(v <= (1.015 if "3" in d else 1.01) for d, v in v2i.items()), dict({k: round(v, 4) for k, v in v2.items()}, **{k: round(v, 4) for k, v in v2i.items()}))
    say("AGAINST V2: more than 2 % at d = 5 or 7 (HOLDS = the case against is met)", any(v > 1.02 for d, v in v2.items() if d != 3), {k: round(v, 4) for k, v in v2.items()})
    x3 = {}
    for d in (3, 5):
        a, b = o.get("willow, moved, d=%d, 13 rounds" % d), o.get("willow, own, d=%d, 13 rounds" % d)
        if a and b:
            ra, rb, rg = a["errors"] / a["shots"], b["errors"] / b["shots"], a["rule"]["errors"] / a["shots"]
            x3[d] = [round(ra / rb, 4), round((ra - rg) / (ra - rb), 4) if ra > rb else None]
    say("V3 a network used on another patch errs 5 to 30 % more than the own one, and the rule wins back less than a quarter", bool(x3) and all(1.05 <= v[0] <= 1.30 and v[1] is not None and v[1] < .25 for v in x3.values()), x3)
    x4 = {}
    for d in (3, 5, 7):
        t = {}
        for x in rows:
            if x["kind"] == "simulation" and x["d"] == d and "rule" in x:
                q = t.setdefault(x["model"], [0, 0, 0])
                q[0] += x["errors"]
                q[1] += x["matching"]
                q[2] += x["rule"]["errors"]
        for m, q in t.items():
            x4["%s d=%d" % (m, d)] = [round(q[0] / q[1], 4), round(q[2] / q[1], 4)]
    say("V4 networks trained on simulations: 0.9 to 1.8 times matching with the weights of the shot; with the rule at most 1.15", bool(x4) and all(.9 <= v[0] <= 1.8 and v[1] <= 1.15 for v in x4.values()), x4)
    m5 = o.get("willow, moved, d=5, all rounds")
    say("V5 moved networks at d = 5 do not err more with the rule than without", None if not m5 else m5["rule"]["ratio"][0] <= 1, m5 and [round(v, 4) for v in m5["rule"]["ratio"]])
    json.dump(out, open(js, "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
