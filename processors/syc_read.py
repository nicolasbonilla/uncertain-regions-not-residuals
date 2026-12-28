#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
syc_read.py -- the released network on a second processor (public record 10.5281/zenodo.6804040, 2022: distances 3 and 5, 1 to 25 rounds,
both bases, every other shot, weights calibrated on the other half), with the arrays of law-margin-rec for the weights of the shot.
Guesses P1 to P4: log, 2026-12-23 23:57 UTC.  Written before both runs were opened.

usage: python -X utf8 -B syc_read.py OUT.json NETWORK_FOLDER[,NETWORK_FOLDER...] WEIGHTS_FOLDER
"""
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from margin_read import per_round  # noqa: E402

G = 3.0
RULES = ("released", "list", "plain", "own proof, else matching", "any witness, else matching", "matching, weights of the shot", "guard, weights of the shot", "guard and margin 3, weights of the shot")


def ratio(a, r, s):
    if not a:
        return None
    x, h = (a - r + s) / a, 1.96 * math.sqrt(r + s) / a
    return [x, x - h, x + h]


def main(argv):
    js, net, wts = argv
    T, bad, alone, pub = {}, [], [], {}
    files = sorted(f for folder in net.split(",") for f in glob.glob(os.path.join(folder, "syc[35]*_syc_*.npz")))
    if len({os.path.basename(f) for f in files}) != len(files):
        raise SystemExit("an experiment appears twice: stop")
    for f in files:
        name = os.path.basename(f)[:-4].split("_syc_", 1)[1]                # d5_5_5_X_25_odd
        q, r0, c0, b, t, half = name.split("_")
        d, t = int(q[1]), int(t)
        z = np.load(f, allow_pickle=False)
        ob = z["obs"]
        A = {k: z["ans_" + k] for k in ("released", "list", "plain")}
        back = np.where(2 * z["other_plain"].astype(int) >= d, z["ans_plain"], z["ans_fewest"])
        A["own proof, else matching"] = np.where((2 * z["other_released"].astype(int) >= d) & ~z["no_edge"], A["released"], back)
        A["any witness, else matching"] = np.where(z["witness_released"] < 9, A["released"], back)
        g = os.path.join(wts, "msyc_syc_%s.npz" % name)
        if os.path.exists(g):
            c = np.load(g, allow_pickle=False)
            n = min(len(ob), len(c["obs"]))
            if (c["obs"][:n] != ob[:n]).any():
                bad.append("%s: other shots" % name)
            w = (c["a0_plain"][:n] != A["plain"][:n]) & (c["gap_plain"][:n] > 1e-3)
            if w.any():
                bad.append("%s: %d plain matchings differ beyond ties" % (name, int(w.sum())))
            ob, A = ob[:n], {k: v[:n] for k, v in A.items()}
            a0, both, gap, v = c["a0_conditional"][:n], c["both_conditional"][:n], c["gap_conditional"][:n], A["released"]
            A["matching, weights of the shot"] = a0
            A["guard, weights of the shot"] = np.where((v == a0) | both, v, a0)
            A["guard and margin 3, weights of the shot"] = np.where((v == a0) | (both & (gap <= G)), v, a0)
            for k in c.files:
                if k.startswith("pub_"):
                    A["published " + k[4:]] = c[k][:n]
        else:
            alone.append(name)
        R = T.setdefault(d, {}).setdefault(t, {"shots": 0})
        R["shots"] += len(ob)
        e0 = A["released"] != ob
        for k, v in A.items():
            e = v != ob
            x = R.setdefault(k, [0, 0, 0, 0])                               # errors; against released: repaired, spoiled; shots
            x[0] += int(e.sum())
            x[1] += int((e0 & ~e).sum())
            x[2] += int((~e0 & e).sum())
            x[3] += len(ob)
        p0 = A["plain"] != ob
        x = R.setdefault("released against plain", [0, 0, 0])
        x[0] += int(p0.sum())
        x[1] += int((p0 & ~e0).sum())
        x[2] += int((~p0 & e0).sum())
    print("%d experiments; CONTROLS: %s; without weights of the shot: %d %r" % (len(files), "same shots, same plain matching up to ties" if not bad else "FAILED %r" % bad[:6], len(alone), alone[:4]))
    out = {"experiments": len(files), "controls_failed": bad, "without_weights": alone, "distances": {}, "scores": {}}
    P = {}
    for d in sorted(T):
        full = {t: R for t, R in T[d].items()}
        n = sum(R["shots"] for R in full.values())
        keys = [k for k in next(iter(full.values())) if k != "shots"]
        tot = {k: [sum(R[k][i] for R in full.values() if k in R) for i in range(len(next(iter(full.values()))[k]))] for k in keys}
        eps = {k: per_round({t: (R[k][3], R[k][0]) for t, R in full.items() if k in R}) for k in keys if k != "released against plain"}
        P[d] = {"shots": n, "tot": tot, "eps": eps}
        out["distances"][str(d)] = {"shots": n, "errors": {k: v[0] for k, v in tot.items() if k != "released against plain"}, "per_round_percent": eps,
                                    "released_against_plain": ratio(*tot["released against plain"]), "against_released": {k: ratio(tot["released"][0], v[1], v[2]) for k, v in tot.items() if k not in ("released", "released against plain")},
                                    "by_rounds": {str(t): {k: R[k][0] for k in keys if k in R and k != "released against plain"} for t, R in sorted(full.items())}}
        print("\nd = %d, %d shots, 1 to 25 rounds pooled; released / plain matching %.4f [%.4f, %.4f]" % ((d, n) + tuple(ratio(*tot["released against plain"]))))
        for k in keys:
            if k == "released against plain":
                continue
            r = None if k == "released" else ratio(tot["released"][0], tot[k][1], tot[k][2])
            print("    %-42s %7d errors, %s %% per round%s" % (k, tot[k][0], "-" if eps[k] is None else "%.3f" % eps[k], "" if r is None else "; / released %.4f [%.4f, %.4f]" % tuple(r)))
        print("    by rounds, released / plain: " + "  ".join("%d: %.3f" % (t, R["released"][0] / max(1, R["plain"][0])) for t, R in sorted(full.items())))
    print("\nGUESSES")

    def say(t, ok, x):
        print("  %-112s %s   %s" % (t, "-" if ok is None else "HOLDS" if ok else "FAILS", x))
        out["scores"][t] = {"holds": None if ok is None else bool(ok), "numbers": str(x)}
    r = {d: ratio(*P[d]["tot"]["released against plain"]) for d in P}
    say("P1 released / plain matching: 0.85 to 0.97 at d = 3, 0.92 to 1.06 at d = 5", (.85 <= r[3][0] <= .97 and .92 <= r[5][0] <= 1.06) if 3 in r and 5 in r else None, {d: [round(x, 4) for x in v] for d, v in r.items()})
    if 3 in P and 5 in P:
        q = P[5]["eps"]["released"] / P[3]["eps"]["released"]
        say("P2 error per round of the released pipeline, d = 5 / d = 3, between 1.00 and 1.15", 1.0 <= q <= 1.15, round(q, 4))
    k = "guard and margin 3, weights of the shot"
    if all(k in P[d]["tot"] for d in P):
        x = {d: [round(ratio(P[d]["tot"]["released"][0], *P[d]["tot"][k][1:3])[0], 4), round(P[d]["tot"][k][0] / P[d]["tot"]["matching, weights of the shot"][0], 4)] for d in P}
        say("P3 proof and margin 3: 0.80 to 0.95 of the errors of the released, and at most 1.01 times matching with the weights of the shot", all(.80 <= v[0] <= .95 and v[1] <= 1.01 for v in x.values()), x)
        y = {d: round(ratio(P[d]["tot"]["released"][0], *P[d]["tot"]["guard, weights of the shot"][1:3])[0], 4) for d in P}
        say("P4 proof only: 0.93 to 1.00 of the errors of the released", all(.93 <= v <= 1 for v in y.values()), y)
    say("AGAINST: released more than 10 % worse than plain at d = 5, or not better at d = 3 (HOLDS = the case against is met)", (5 in r and r[5][0] > 1.10) or (3 in r and r[3][0] >= 1), {d: round(v[0], 4) for d, v in r.items()})
    json.dump(out, open(js, "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
