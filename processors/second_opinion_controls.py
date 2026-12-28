#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
second_opinion_controls.py -- is it the NETWORK that helps as a second opinion?  The same decoder as in second_opinion.py (matching with the weights of the
shot; where the second opinion differs, both answers have a proof and the two lightest explanations differ by at most the margin, the second opinion decides),
with second opinions that need no network: the library's matching of one kind of checks, the library's correlated matching, a coin, and always the other answer.
Same shots, same files, same margin (1) as the five tests of log entry 235; written before those runs were opened (log entry 236).

usage: python -I -X utf8 -B second_opinion_controls.py OUT.json MODE        MODE = known (13-cycle Willow shots) | gen (the other group's networks in their own setting) | new (the five sets)
"""
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import second_opinion as SO                                                   # noqa: E402  (our own program of entry 235, unchanged)

RES, MARGINS = SO.RES, (1.0, 3.0)
KEYS = ("a0_conditional", "both_conditional", "gap_conditional", "library_plain", "library_correlated")


def join(net, w, name, bad, ans="ans_released"):
    n = min(len(net["obs"]), len(w["obs"]))
    if (net["obs"][:n] != w["obs"][:n]).any():
        bad.append(name + ": other shots")
        return None
    return dict({k: w[k][:n] for k in KEYS}, obs=net["obs"][:n], network=net[ans][:n])


def sets(mode, bad):
    if mode == "known":
        for f in sorted(glob.glob(os.path.join(RES, "law-device-[ab]", "dev[ab]*_d*_13.npz"))):
            name = os.path.basename(f).split("_", 1)[1][:-4]
            if "model_rl" in f or "uniform" in f:
                continue
            w = SO.weights("law-device-w", name, ["devw"])
            yield "known", "d = %s" % name[1], join(SO.load(f), w, name, bad) if w else None
        return
    if mode == "gen":
        for f in sorted(glob.glob(os.path.join(RES, "law-gen-[ab]", "gen[ab]_d*_gen_*_part*.npz"))):
            z = SO.load(f)
            m = re.match(r"gen[ab]_d(\d+)T(\d+)p(\d+)_", os.path.basename(f))
            yield "gen", "d = %s, %s rounds, p = 0.%s" % m.groups(), dict({k: z[k] for k in KEYS}, obs=z["obs"], network=z["pub_network"])
        return
    for f in sorted(glob.glob(os.path.join(RES, "law-device-c", "devc*_d7_*.npz"))):
        name = os.path.basename(f).split("_", 1)[1][:-4]
        w = SO.weights("law-margin-dev", name, ["mdev7"])
        yield "C1", "%s cycles" % name.split("_")[-1], join(SO.load(f), w, name, bad) if w else None
    for f in sorted(x for k in ("", "2", "3") for x in glob.glob(os.path.join(RES, "law-syc-fast" + k, "syc[35]*_syc_*.npz"))):
        name = os.path.basename(f)[:-4].split("_syc_", 1)[1]
        w = SO.weights("law-margin-rec", "syc_" + name, ["msyc"])
        yield ("C2" if name.startswith("d5") else "extra: Sycamore 2022, d = 3, Fast"), "%s rounds" % name.split("_")[4], join(SO.load(f), w, name, bad) if w else None
    for d in (9, 13, 17, 21):
        dev = glob.glob(os.path.join(RES, "law-dist-[ab]", "dist%d_uniform_%d_X_%d_0006.npz" % (d, d, d)))
        if len(dev) != 1:
            continue
        z = SO.load(dev[0])
        n = len(z["obs"])
        for q in sorted(glob.glob(os.path.join(RES, "law-dist-[ab]", "distw%d_uniform_%d_X_%d_0006_slice*of*.npz" % (d, d, d)))):
            i, k = (int(t) for t in re.search(r"slice(\d+)of(\d+)", q).groups())
            c = SO.load(q)
            idx = np.arange(SO.WANTED[d] * i // k, SO.WANTED[d] * i // k + len(c["obs"]))
            keep = idx < n
            idx = idx[keep]
            if (c["obs"][keep] != z["obs"][idx]).any():
                bad.append("dist d = %d slice %d: other shots" % (d, i))
                continue
            yield "C3", "d = %d" % d, dict({x: c[x][keep] for x in KEYS}, obs=z["obs"][idx], network=z["ans_released"][idx])
    for f in sorted(glob.glob(os.path.join(RES, "law-device-acc", "devacc[357]_d*_13.npz"))):
        name = os.path.basename(f).split("_", 1)[1][:-4]
        w = SO.weights("law-device-w", name, ["devw"])
        yield {"7": "C4", "5": "C5"}.get(name[1], "extra: Willow, d = 3, 13 cycles, Accurate"), "13 cycles", join(SO.load(f), w, name, bad) if w else None


def main(argv):
    out, mode, bad, T, rng, missing = argv[0], argv[1], [], {}, np.random.default_rng(20261224), 0
    for s, g, a in sets(mode, bad):
        if a is None:
            missing += 1
            continue
        a = {k: (v.astype(float) if k == "gap_conditional" else v.astype(np.int64)) for k, v in a.items()}
        ob, a0 = a["obs"], a["a0_conditional"]
        second = {"network": a["network"], "library plain": a["library_plain"], "library correlated": a["library_correlated"], "coin": rng.integers(0, 2, len(ob)), "always the other": 1 - a0}
        for key in ((s, "all"), (s, g)):
            R = T.setdefault(key, {"shots": 0, "matching": 0, "alone": {}, "by": {}})
            R["shots"] += len(ob)
            R["matching"] += int((a0 != ob).sum())
            for k, v in second.items():
                R["alone"][k] = R["alone"].get(k, 0) + int((v != ob).sum())
                for m in MARGINS:
                    ch = (v != a0) & (a["both_conditional"] == 1) & (a["gap_conditional"] <= m)
                    u = R["by"].setdefault("%s | %g" % (k, m), [0, 0])
                    u[0] += int((ch & (a0 != ob)).sum())
                    u[1] += int((ch & (a0 == ob)).sum())
    print("CONTROLS: %s%s" % ("same shots in every pair of files" if not bad else "LOOK: %d, first %r" % (len(bad), bad[:5]), "; experiments without weights: %d" % missing if missing else ""))
    rec = {"controls": bad, "missing": missing, "sets": {}}
    for (s, g), R in sorted(T.items(), key=lambda x: (x[0][0], x[0][1] != "all", x[0][1])):
        q = rec["sets"].setdefault(s, {})[g] = {"shots": R["shots"], "matching": R["matching"], "alone": R["alone"], "second": {}}
        for k, (b, c) in R["by"].items():
            e = R["matching"]
            q["second"][k] = {"errors": e - b + c, "repaired": b, "spoiled": c, "ratio": (e - b + c) / max(e, 1), "p": SO.sign_test(b, c)}
        print("%-10s %-30s %8d shots, matching %6d | margin 1: %s" % (s, g, q["shots"], q["matching"], " | ".join("%s %d = %.3f (p %.2g)" % (k.split(" |")[0], x["errors"], x["ratio"], x["p"]) for k, x in q["second"].items() if k.endswith("| 1"))))
    json.dump(rec, open(out, "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
