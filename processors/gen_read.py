#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_read.py -- reads law-gen-a and law-gen-b (the networks memory_d5, _d7, _d9 of arXiv:2610.03869 in their own simulated setting) and
scores the guesses Q1 to Q7 of the log entry of 2026-12-24 01:37 UTC.  Written before the runs were opened.

usage:  python -I -X utf8 -B processors/gen_read.py OUT.json PUBLISHED.json FOLDER [FOLDER ...]
"""
import glob
import json
import os
import re
import sys

import numpy as np

MARGIN = 3.0
CELLS = [(5, 50, .003), (5, 50, .005), (7, 50, .003), (7, 50, .005), (7, 5, .005), (9, 50, .003), (9, 50, .004), (9, 50, .005), (9, 10, .005), (9, 5, .003), (9, 5, .004), (9, 5, .005)]
WANTED = {(5, 50, .003): 100000, (5, 50, .005): 20000, (7, 50, .003): 100000, (7, 50, .005): 20000, (7, 5, .005): 100000, (9, 50, .003): 100000, (9, 50, .004): 50000, (9, 50, .005): 20000,
          (9, 10, .005): 100000, (9, 5, .003): 400000, (9, 5, .004): 200000, (9, 5, .005): 200000}


def ratio(a, b):
    """errors a over errors b on the same shots, with the error of the shots that changed side"""
    x, y = int(a.sum()), int(b.sum())
    if not y:
        return [float("nan")] * 3                                           # no error to divide by
    s = np.sqrt(max(1, (a & ~b).sum() + (b & ~a).sum())) / y
    return [x / y, x / y - 1.96 * s, x / y + 1.96 * s]


def main():
    out, pub, folders = sys.argv[1], json.load(open(sys.argv[2], encoding="utf-8")), sys.argv[3:]
    table = {(r["d"], r["rounds"], r["p"], r["decoder"]): r for r in pub["rows"]}
    parts = {}
    for f in folders:
        for x in sorted(glob.glob(os.path.join(f, "*_gen_*.npz"))):
            m = re.match(r"gen[ab]_d(\d+)T(\d+)p(\d+)_gen_\1_\2_0\3_part(\d+)\.npz$", os.path.basename(x))
            if m:
                parts.setdefault((int(m[1]), int(m[2]), float("0." + m[3])), []).append(x)
    rec, lines = {}, []
    for c in CELLS:
        if c not in parts:
            print("MISSING", c)
            continue
        A = [np.load(x) for x in parts[c]]
        if any("pub_network" not in a.files for a in A):
            raise SystemExit("%r: a part without the answers of the network: stop" % (c,))
        z = {k: np.concatenate([a[k] for a in A]) for k in A[0].files if A[0][k].ndim == 1}
        ob, net, a0 = z["obs"], z["pub_network"], z["a0_conditional"]
        n = len(ob)
        free = (z["gap_conditional"] <= MARGIN) & z["both_conditional"]
        kept = (net == a0) | free
        g = np.where(kept, net, a0)
        kept0 = (net == a0) | z["both_conditional"]
        g0 = np.where(kept0, net, a0)
        e = {"network": net != ob, "matching": a0 != ob, "rule": g != ob, "proof_only": g0 != ob, "plain": z["library_plain"] != ob, "library_correlated": z["library_correlated"] != ob,
             "worst": (a0 != ob) | free, "best": (a0 != ob) & ~free}
        r = {"shots": n, "wanted": WANTED[c], "parts": len(A), "errors": {k: int(v.sum()) for k, v in e.items()}, "kept": float(kept.mean()), "repairs": int((e["network"] & ~e["rule"]).sum()), "spoils": int((~e["network"] & e["rule"]).sum()),
             "rule_over_network": ratio(e["rule"], e["network"]), "rule_over_matching": ratio(e["rule"], e["matching"]), "rule_over_plain": ratio(e["rule"], e["plain"]), "network_over_matching": ratio(e["network"], e["matching"]),
             "matching_over_plain": ratio(e["matching"], e["plain"]), "worst_over_matching": (e["worst"].sum() / max(1, e["matching"].sum())), "published": {}}
        for mine, theirs in (("network", "nn"), ("plain", "mwpm")):
            q = table[c + (theirs,)]
            f = r["errors"][mine] / n
            r["published"][mine] = [q["p_L"], f, float((f - q["p_L"]) / np.sqrt(q["std"] ** 2 + max(f, 1 / n) * (1 - f) / n))]
        rec["d=%d, %d rounds, p=%g" % c] = r
        lines.append((c, r))
        print("d=%d %3d rounds p=%.3f  %7d of %7d shots | network %d plain %d library correlated %d matching %d | rule %d (kept %.2f %%, repairs %d, spoils %d) proof only %d | best %d worst %d (%.2f x matching) | rule/network %s, rule/matching %s, network/matching %s, matching/plain %s | against the published table %.1f and %.1f sigma"
              % (c + (n, WANTED[c], r["errors"]["network"], r["errors"]["plain"], r["errors"]["library_correlated"], r["errors"]["matching"], r["errors"]["rule"], 100 * r["kept"], r["repairs"], r["spoils"], r["errors"]["proof_only"], r["errors"]["best"], r["errors"]["worst"], r["worst_over_matching"])
                 + tuple("%.3f [%.3f, %.3f]" % tuple(r[k]) for k in ("rule_over_network", "rule_over_matching", "network_over_matching", "matching_over_plain")) + (r["published"]["network"][2], r["published"]["plain"][2])))
    R = dict(lines)
    score = []

    def s(name, ok, numbers):
        score.append([name, None if ok is None else bool(ok), numbers])
        print("%-7s %s: %s" % ("-" if ok is None else ("HOLDS" if ok else "FAILS"), name, numbers))
    dev = {c: [round(r["published"][k][2], 1) for k in ("network", "plain")] for c, r in lines}
    s("Q1 control: network and plain matching within 4 standard errors of the published table", all(abs(x) <= 4 for v in dev.values() for x in v), dev)
    if not score[-1][1]:
        print("THE CONTROL FAILS: the rest is not read as a result about their networks")
    lim = {.003: (.50, .70), .005: (.65, .85)}
    for p in (.003, .005):
        v = {c: round(R[c]["matching_over_plain"][0], 3) for c in R if c[1] == 50 and c[2] == p}
        s("Q2 matching / plain at 50 rounds, p=%g, %.2f to %.2f" % ((p,) + lim[p]), all(lim[p][0] <= x <= lim[p][1] for x in v.values()), v)
    for d, lo, hi in ((5, .80, 1.00), (7, .80, 1.05), (9, .85, 1.30)):
        v = {c: round(R[c]["network_over_matching"][0], 3) for c in R if c[1] == 50 and c[0] == d}
        s("Q3 network / matching at 50 rounds, d=%d, %.2f to %.2f" % (d, lo, hi), all(lo <= x <= hi for x in v.values()), v)
    for d, lo, hi in ((5, .99, 1.03), (7, .97, 1.02), (9, .80, 1.00)):
        v = {c: round(R[c]["rule_over_network"][0], 4) for c in R if c[1] == 50 and c[0] == d}
        s("Q4 rule / network at 50 rounds, d=%d, %.2f to %.2f" % (d, lo, hi), all(lo <= x <= hi for x in v.values()), v)
    five = [c for c in R if c[0] == 9 and c[1] == 5]
    v = {c: [round(R[c]["rule_over_network"][0], 3), R[c]["errors"]["rule"], R[c]["errors"]["plain"]] for c in five}
    s("Q5 d=9, 5 rounds: rule / network 0.40 to 0.75", all(.40 <= x[0] <= .75 for x in v.values()), v)
    s("Q5 d=9, 5 rounds: under the rule fewer errors than plain matching at all three strengths", all(x[1] < x[2] for x in v.values()) and len(v) == 3, v)
    v = {c: round(r["worst_over_matching"], 2) for c, r in lines if r["errors"]["matching"] < .05 * r["shots"]}
    s("Q6 worst answerer / matching 2.3 to 4.2 where matching errs in less than 5 per cent", all(2.3 <= x <= 4.2 for x in v.values()), v)
    v = {c: [r["errors"]["rule"], r["errors"]["network"], r["errors"]["matching"]] for c, r in lines}
    k = sum(x[0] < x[1] and x[0] < x[2] for x in v.values())
    s("Q7 under the rule fewer errors than the network AND than matching in at least 7 of the 12 cells", k >= 7, [k, v])
    a = [c for c in R if c[0] in (5, 7) and c[1] == 50 and R[c]["rule_over_network"][0] > 1.03 and R[c]["rule_over_network"][1] > 1.0]
    b = [c for c in five if R[c]["errors"]["rule"] > R[c]["errors"]["plain"]]
    s("AGAINST (HOLDS = the case against is met): costs more than 3 per cent at d = 5 or 7 with 50 rounds, or worse than plain at two of three strengths at d = 9 with 5 rounds", bool(a) or len(b) >= 2, [a, b])
    json.dump({"cells": rec, "scores": [[n, ok, repr(v)] for n, ok, v in score]}, open(out, "w", encoding="utf-8"), indent=1, default=float)


if __name__ == "__main__":
    main()
