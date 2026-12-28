"""Reads the run law-cert-low (log 252): the certificate at a share theta of D for the list of the released Fast network, at low noise.

usage: certlow_read.py OUT.json RESULTS_FOLDER

Written before the run was read.  For every setting (distance, noise; both bases and all source tags pooled):
  - errors of plain matching, the released pipeline, the list, and rule (G) at every share theta, on all the shots of the finished runs
    (the stored shots are all those on which any decoder was wrong: on the others the rule, which gives the answer of the list or of plain
    matching, is right);
  - exact paired two-sided test of rule (G) against plain matching (binomial on the shots where exactly one of the two is wrong);
  - acceptance, from the first two blocks of every case, where every shot was looked at.
Guesses of log 252: K6, KL1, KL2, KL3, and AGAINST.  "Low noise" there means 0.2 per cent and below."""
import glob
import json
import math
import os
import sys

import numpy as np

TOL = 1e-3


def binom_two_sided(a, b):
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2.0) for i in range(k + 1)]
    return min(1.0, 2.0 * sum(math.exp(x) for x in logs))


def rule(z, theta, D):
    """wrong answers of rule (G): the list where the other answer costs at least theta D, else plain matching"""
    lis, plain, obs = z["list"], z["plain"], z["obs"]
    c = z["cost_w_list"]
    other = c[np.arange(len(lis)), 1 - lis.astype(np.int64)]
    acc = other >= theta * D - TOL
    return acc, np.where(acc, lis, plain) != obs


def main():
    out, folder = sys.argv[1], sys.argv[2]
    js = [json.load(open(p, encoding="utf-8")) for p in glob.glob(os.path.join(folder, "**", "certlow_certified.json"), recursive=True)]
    if len(js) != 1:
        raise SystemExit("one result file expected, found %d" % len(js))
    js = js[0]
    root = os.path.dirname(glob.glob(os.path.join(folder, "**", "certlow_certified.json"), recursive=True)[0])
    thetas = js["fractions"]
    rows, acc = {}, {}
    for c in js["cases"]:
        z = np.load(os.path.join(root, "certlow_%s.npz" % c["name"]))
        key = (c["d"], c["p"])
        D = float(z["D"])
        if c.get("only_shots_with_a_wrong_decoder"):
            if c["control_released_differs"] or c["control_trust1_differs"]:
                raise SystemExit("a stored answer did not come back in %s" % c["name"])
            r = rows.setdefault(key, {"shots": 0, "plain": 0, "released": 0, "list": 0, "rule": {t: [0, 0, 0] for t in thetas}, "cases": 0, "second_construction": 0.0})
            r["shots"] += c["shots_of_the_run"]
            r["cases"] += 1
            r["second_construction"] = max(r["second_construction"], c["second_construction"]["largest_difference"])
            bad0 = z["plain"] != z["obs"]
            r["plain"] += int(bad0.sum())
            r["released"] += int((z["released"] != z["obs"]).sum())
            r["list"] += int((z["list"] != z["obs"]).sum())
            for i, t in enumerate(thetas):
                _a, bad = rule(z, t, D)
                if int(bad.sum()) != c["table"]["rules"][i]["G_errors"]:
                    raise SystemExit("the errors counted here are not those of the run in %s" % c["name"])
                x = r["rule"][t]
                x[0] += int(bad.sum())
                x[1] += int((bad & ~bad0).sum())
                x[2] += int((bad0 & ~bad).sum())
        else:
            a = acc.setdefault(key, {"shots": 0, "accepted": {t: 0 for t in thetas}})
            a["shots"] += len(z["obs"])
            for t in thetas:
                a["accepted"][t] += int(rule(z, t, D)[0].sum())
    res = {"settings": []}
    for key in sorted(rows, key=lambda k: (k[0], -k[1])):
        r, a = rows[key], acc.get(key)
        rec = {"d": key[0], "p": key[1], "shots": r["shots"], "cases": r["cases"], "plain": r["plain"], "released": r["released"], "list": r["list"],
               "second_construction": r["second_construction"], "rules": []}
        for t in thetas:
            e, worse, better = r["rule"][t]
            rec["rules"].append({"theta": t, "errors": e, "over_plain": e / r["plain"] if r["plain"] else None, "only_rule_wrong": worse, "only_plain_wrong": better,
                                 "p_two_sided": binom_two_sided(worse, better), "accepted": a["accepted"][t] / a["shots"] if a else None, "accepted_of": a["shots"] if a else 0})
        res["settings"].append(rec)
        print("d=%d p=%g: %d shots; plain %d, released %d, list %d" % (key[0], key[1], r["shots"], r["plain"], r["released"], r["list"]))
        for x in rec["rules"]:
            if x["theta"] in (0.0, 0.5, 0.75, 1.0):
                print("   theta %.2f: errors %d (%.3f of plain; %d only here, %d only plain, p = %.2g), accepted %s" % (
                    x["theta"], x["errors"], x["over_plain"] or float("nan"), x["only_rule_wrong"], x["only_plain_wrong"], x["p_two_sided"], "%.4f of %d" % (x["accepted"], x["accepted_of"]) if a else "-"))

    def get(d, p, t):
        for s in res["settings"]:
            if s["d"] == d and abs(s["p"] - p) < 1e-9:
                for x in s["rules"]:
                    if abs(x["theta"] - t) < 1e-9:
                        return x
        return None

    verdict = {}
    x = get(9, 0.001, 0.75)
    if x:
        verdict["K6"] = bool(not (x["p_two_sided"] < 0.05 and x["only_rule_wrong"] > x["only_plain_wrong"]) and x["accepted"] >= 0.95)
    x = get(9, 0.001, 0.5)
    if x:
        verdict["KL1"] = bool(0.85 <= x["over_plain"] <= 1.30)
    x = get(11, 0.0015, 0.75)
    if x:
        verdict["KL2"] = bool(x["over_plain"] <= 1.10 and x["accepted"] >= 0.97)
    x = get(9, 0.001, 1.0)
    if x:
        verdict["KL3"] = bool(x["accepted"] >= 0.97 and x["over_plain"] <= 1.05)
    bad = [(s["d"], s["p"]) for s in res["settings"] if s["p"] <= 0.002 + 1e-12 for x in s["rules"]
           if abs(x["theta"] - 0.75) < 1e-9 and x["p_two_sided"] < 0.05 and x["only_rule_wrong"] > x["only_plain_wrong"]]
    verdict["AGAINST_met"] = bad
    res["verdict"] = verdict
    print(verdict)
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
