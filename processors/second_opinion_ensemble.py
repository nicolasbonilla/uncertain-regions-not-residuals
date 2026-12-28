#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
second_opinion_ensemble.py -- do the released networks also improve the best decoder published with the processor data, the ensemble of matchings "harmony" (model rl)?
The deposit gives its answers and no confidence, so the doubt is that of our matching (weights of the shot): where both answers have a proof and the two lightest
explanations differ by at most the margin, the second opinion decides; elsewhere the ensemble.  Also the plain majority of ensemble, matching and network there.
And how far the second opinion (matching + network, margin 1) gets on the way from matching to the ensemble.

usage: python -I -X utf8 -B second_opinion_ensemble.py OUT.json [cycles]      without "cycles": the known 13-cycle shots (exploratory, log entry 241)
                                                                              with it: d = 7, 10, 30 and 50 cycles, Fast (guess written in log entry 241 before the weights were opened)
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import second_opinion as SO                                                   # noqa: E402  (our own program of entry 235, unchanged)

RES, MARGINS = SO.RES, (0.5, 1.0, 2.0, 3.0)


def one(ob, base, new):
    b, c, e = int(((base != ob) & (new == ob)).sum()), int(((base == ob) & (new != ob)).sum()), int((base != ob).sum())
    return {"before": e, "after": e - b + c, "ratio": (e - b + c) / max(e, 1), "repaired": b, "spoiled": c, "p": SO.sign_test(b, c)}


def main(argv):
    out, later, G, bad = argv[0], "cycles" in argv[1:], {}, []
    if later:
        files = [(f, "law-margin-dev", ["mdev7"], "Fast") for f in sorted(glob.glob(os.path.join(RES, "law-device-c", "devc*_d7_*.npz")))]
    else:
        files = [(f, "law-device-w", ["devw"], "Fast") for f in sorted(glob.glob(os.path.join(RES, "law-device-[ab]", "dev[ab]*_d*_13.npz"))) if "model_rl" not in f and "uniform" not in f]
        files += [(f, "law-device-w", ["devw"], "Accurate") for f in sorted(glob.glob(os.path.join(RES, "law-device-acc", "devacc[357]_d*_13.npz")))]
    for f, job, tags, net in files:
        name = os.path.basename(f).split("_", 1)[1][:-4]
        z, w = SO.load(f), SO.weights(job, name, tags)
        if w is None:
            bad.append(name + ": no weights")
            continue
        n = min(len(z["obs"]), len(w["obs"]))
        if (z["obs"][:n] != w["obs"][:n]).any():
            bad.append(name + ": other shots")
            continue
        G.setdefault((net, "d = %s, %s cycles" % (name[1], name.split("_")[-1])), []).append(
            [z["obs"][:n], z["ans_their_harmony_rl"][:n], w["a0_conditional"][:n], z["ans_released"][:n], (w["both_conditional"][:n] == 1) * 1, w["gap_conditional"][:n]])
        if later:
            G.setdefault((net, "d = 7, 10, 30 and 50 cycles"), []).append(G[(net, "d = 7, %s cycles" % name.split("_")[-1])][-1])
    print("CONTROLS: %s" % ("same shots in every pair of files" if not bad else "LOOK: %d, first %r" % (len(bad), bad[:4])))
    rec = {"controls": bad, "sets": {}}
    for (net, g), v in sorted(G.items()):
        ob, h, m, a, both, gap = [np.concatenate(x) for x in zip(*v)]
        ob, h, m, a, both = [x.astype(np.int64) for x in (ob, h, m, a, both)]
        q = {"shots": len(ob), "ensemble": int((h != ob).sum()), "matching": int((m != ob).sum()), "network": int((a != ob).sum()), "network over ensemble": {}, "majority": {}}
        for t in MARGINS:
            k = (both == 1) & (gap <= t)
            q["network over ensemble"]["%g" % t] = one(ob, h, np.where(k, a, h))
            q["majority"]["%g" % t] = one(ob, h, np.where(k, ((a + m + h) >= 2) * 1, h))
        s = np.where((both == 1) & (gap <= 1.0), a, m)
        q["second opinion"] = one(ob, m, s)
        q["part of the way"] = (q["matching"] - q["second opinion"]["after"]) / float(q["matching"] - q["ensemble"])
        rec["sets"].setdefault(net, {})[g] = q
        x, y = q["network over ensemble"]["1"], q["majority"]["1"]
        print("%-9s %-28s %7d shots | ensemble %6d, with the network at margin 1 %6d (%.3f, p %.1g), majority %6d (%.3f, p %.1g) | matching %6d, + network %6d: %.2f of the way to the ensemble" % (
            net, g, q["shots"], q["ensemble"], x["after"], x["ratio"], x["p"], y["after"], y["ratio"], y["p"], q["matching"], q["second opinion"]["after"], q["part of the way"]))
    json.dump(rec, open(out, "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
