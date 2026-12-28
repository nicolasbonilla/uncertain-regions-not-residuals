#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dist_read.py -- the runs law-dist-a and law-dist-b: the released network at distances 9, 13, 17, 21 near threshold (uniform circuit
noise 0.6 per cent, basis X, d rounds) with its proofs in number of faults, and on the same shots the weights of the shot.
Guesses Y1 to Y4: log, 2026-12-23 23:39 UTC; R1, R2: log, 2026-12-24 (written before the runs were opened, as this program).
Everything is recomputed from the arrays per shot.

usage: python -I -X utf8 -B dist_read.py OUT.json FOLDER [FOLDER ...]
"""
import glob
import json
import math
import os
import re
import sys

import numpy as np

G = 3.0
WANTED = {9: 100000, 13: 60000, 17: 60000, 21: 20000}                       # shots asked for in launch.py; the slices are quarters of them


def ratio(e0, e1):
    """errors of rule 1 / errors of rule 0 on the same shots, 95 % interval from the shots that change"""
    a, r, s = int(e0.sum()), int((e0 & ~e1).sum()), int((~e0 & e1).sum())
    if not a:
        return None
    x, h = (a - r + s) / a, 1.96 * math.sqrt(r + s) / a
    return [x, x - h, x + h, r, s]


def main(argv):
    js, folders = argv[0], argv[1:]
    if folders and folders[0].startswith("--wanted="):                      # only for the test of this program on a few shots
        WANTED.update({int(x.split(":")[0]): int(x.split(":")[1]) for x in folders[0][9:].split(",")})
        folders = folders[1:]
    dev, sl = {}, {}
    for f in folders:
        for q in glob.glob(os.path.join(f, "*.npz")):
            m = re.match(r"dist(w?)(\d+)_uniform_(\d+)_X_\d+_0006(?:_slice(\d+)of(\d+))?\.npz$", os.path.basename(q))
            if not m:
                continue
            d = int(m.group(3))
            if m.group(1):
                sl.setdefault(d, {})[int(m.group(4))] = (q, int(m.group(5)))
            else:
                dev[d] = q
    out, bad = {"distances": {}}, []
    for d in sorted(dev):
        z = np.load(dev[d], allow_pickle=False)
        ob, n = z["obs"], len(z["obs"])
        E = {k: z["ans_" + k] != ob for k in ("released", "list", "plain", "fewest")}
        own = (2 * z["other_released"].astype(int) >= d) & ~z["no_edge"]
        back = np.where(2 * z["other_plain"].astype(int) >= d, z["ans_plain"], z["ans_fewest"])
        any_w = z["witness_released"] < 9
        E["own proof, else matching"] = np.where(own, z["ans_released"], back) != ob
        E["any witness, else matching"] = np.where(any_w, z["ans_released"], back) != ob
        row = {"shots": n, "own_proof": float(own.mean()), "certified": float(any_w.mean()), "errors": {k: int(v.sum()) for k, v in E.items()},
               "own_proofs_among_errors": int((own & E["released"]).sum()), "against_released": {k: ratio(E["released"], v) for k, v in E.items() if k != "released"}}
        if d in sl:
            k = next(iter(sl[d].values()))[1]
            idx, got = [], []
            for i in sorted(sl[d]):                                         # slice i starts at the shot WANTED * i // k; it may be cut by the clock
                x = np.load(sl[d][i][0], allow_pickle=False)
                x = {q: x[q] for q in ("obs", "a0_conditional", "both_conditional", "gap_conditional", "a0_plain", "gap_plain")}
                a = WANTED[d] * i // k
                keep = np.arange(a, a + len(x["obs"])) < n
                idx.append(np.arange(a, a + len(x["obs"]))[keep])
                got.append({q: v[keep] for q, v in x.items()})
            idx = np.concatenate(idx)
            c = {q: np.concatenate([x[q] for x in got]) for q in got[0]}
            m = len(idx)
            if (c["obs"] != ob[idx]).any():
                bad.append("d = %d: the two programs did not see the same shots" % d)
            if m < n:
                bad.append("d = %d: %d of %d shots have the weights of the shot (cut by the clock)" % (d, m, n))
            o, rel = ob[idx], z["ans_released"][idx]
            e0 = rel != o
            keep0 = (rel == c["a0_conditional"]) | c["both_conditional"]
            keep3 = (rel == c["a0_conditional"]) | (c["both_conditional"] & (c["gap_conditional"] <= G))
            q = {"matching, weights of the shot": c["a0_conditional"] != o, "guard, weights of the shot": np.where(keep0, rel, c["a0_conditional"]) != o,
                 "guard and margin 3, weights of the shot": np.where(keep3, rel, c["a0_conditional"]) != o}
            free3 = c["both_conditional"] & (c["gap_conditional"] <= G)
            row["weights_of_the_shot"] = {"shots": m, "released": int(e0.sum()), "both_proven": float(c["both_conditional"].mean()), "errors": {a: int(b.sum()) for a, b in q.items()}, "against_released": {a: ratio(e0, b) for a, b in q.items()},
                                          "kept": float(keep0.mean()), "kept_margin": float(keep3.mean()), "ends_margin": [int((q["matching, weights of the shot"] & ~free3).sum()), int((q["matching, weights of the shot"] | free3).sum())]}
            w = c["a0_plain"] != z["ans_plain"][idx]
            if (w & (c["gap_plain"] > 1e-3)).any():
                bad.append("d = %d: the plain matchings of the two programs differ beyond ties" % d)
        out["distances"][str(d)] = row
        print("\nd = %2d, %6d shots: own proof %.4f, certified with a witness tried %.4f; proofs among the errors of the released pipeline %d" % (d, n, row["own_proof"], row["certified"], row["own_proofs_among_errors"]))
        for k, v in row["errors"].items():
            r = row["against_released"].get(k)
            print("    %-42s %6d errors%s" % (k, v, "" if not r else "   / released %.4f [%.4f, %.4f] (%d repaired, %d spoiled)" % tuple(r)))
        if "weights_of_the_shot" in row:
            s = row["weights_of_the_shot"]
            print("    on %d shots with the weights of the shot (released %d errors; both proven %.4f; kept %.5f, with margin %.5f; ends with margin %r)" % (s["shots"], s["released"], s["both_proven"], s["kept"], s["kept_margin"], s["ends_margin"]))
            for k, v in s["errors"].items():
                r = s["against_released"][k]
                print("    %-42s %6d errors%s" % (k, v, "" if not r else "   / released %.4f [%.4f, %.4f] (%d repaired, %d spoiled)" % tuple(r)))
    print("\nCONTROLS: %s" % ("same shots in both programs, same plain matching up to ties" if not bad else "LOOK: %r" % bad))
    out["controls"], out["scores"] = bad, {}
    D = {int(k): v for k, v in out["distances"].items()}

    def say(t, ok, x):
        print("  %-108s %s   %s" % (t, "-" if ok is None else "HOLDS" if ok else "FAILS", x))
        out["scores"][t] = {"holds": None if ok is None else bool(ok), "numbers": str(x)}
    print("\nGUESSES")
    R = {d: v["against_released"]["own proof, else matching"] for d, v in D.items()}
    lim = {9: (.87, 1.0), 13: (.80, .97), 17: (.55, .90), 21: (.40, .90)}
    x = {d: round(r[0], 4) for d, r in R.items() if r}
    say("Y1 own-proof rule / released in 0.87-1.00, 0.80-0.97, 0.55-0.90, 0.40-0.90 (d = 9, 13, 17, 21), falling", all(lim[d][0] <= v <= lim[d][1] for d, v in x.items()) and all(x[a] > x[b] for a, b in zip(sorted(x), sorted(x)[1:])), x)
    y = {d: round(v["against_released"]["any witness, else matching"][0], 4) for d, v in D.items() if v["against_released"]["any witness, else matching"]}
    say("Y2 any witness, number of faults: at most 1.00 of the released from d = 13", all(v <= 1 for d, v in y.items() if d >= 13), y)
    say("Y3 released and both rules below plain matching at every distance", all(max(v["errors"][k] for k in ("released", "own proof, else matching", "any witness, else matching")) < v["errors"]["plain"] for v in D.values()), {d: v["errors"] for d, v in D.items()})
    b = {d: round(v["weights_of_the_shot"]["both_proven"], 4) for d, v in D.items() if "weights_of_the_shot" in v}
    say("Y4 weights of the shot: both answers proven at least 85 % at d = 13 and 95 % at d = 17", b.get(13, 0) >= .85 and b.get(17, 0) >= .95, b)
    against = any(R.get(d) and R[d][1] >= 1 for d in (17, 21)) or (9 in x and 17 in x and x[17] >= x[9])
    say("AGAINST: ratio at least 1 at d = 17 or 21 beyond noise, or no fall from 9 to 17 (HOLDS = the case against is met)", against, {d: [round(q, 3) for q in r[:3]] for d, r in R.items() if r})
    m = {d: v["weights_of_the_shot"]["against_released"] for d, v in D.items() if "weights_of_the_shot" in v}
    q = {d: round(v["guard and margin 3, weights of the shot"][0], 4) for d, v in m.items() if v["guard and margin 3, weights of the shot"]}
    lim = {9: (.80, .97), 13: (.65, .92), 17: (.40, .88)}
    say("R1 proof and margin 3 with the weights of the shot / released in 0.80-0.97, 0.65-0.92, 0.40-0.88 (d = 9, 13, 17)", all(lim[d][0] <= q[d] <= lim[d][1] for d in lim if d in q), q)
    w = {d: round(v["matching, weights of the shot"][0], 4) for d, v in m.items() if v["matching, weights of the shot"]}
    say("R2 matching with the weights of the shot alone / released below 1 at every distance", all(v < 1 for v in w.values()), w)
    json.dump(out, open(js, "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
