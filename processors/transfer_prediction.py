#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
transfer_prediction.py -- written BEFORE any path result of the QuantiSpect network is fetched.

From the exhaustive path records of three networks already tested (NVIDIA Fast, NVIDIA Accurate, the Colorado network
alone), on the same lists of fault sets that the QuantiSpect runs evaluate (every set of 1 to (d-1)/2 faults on
the diagonal path of round 1, T = d, basis X), this program writes the lists and the criteria of a prediction about a
fourth network trained by another group, and prints the SHA-256 of the file.

    python -I -B transfer_prediction.py write      (before the results)
    python -I -B transfer_prediction.py read       (after: needs the QuantiSpect records)
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cross_table as CT   # noqa: E402
import path_rates as PR    # noqa: E402

DS = (9, 11, 13, 15, 17)
OUT = os.path.join(HERE, "predictions_quantispect.json")
THREE = ("fast", "accurate", "colorado network alone")


def flags(d):
    dec, _lam = PR.decoders(d, 1)
    for n in THREE:
        assert n in dec and len(dec[n]) == 2 ** (d - 1) - 1, (d, n)
    return {n: dec[n] for n in THREE}


def write():
    body = {"written_before": "any path result of the QuantiSpect network was fetched or read",
            "network": "QuantiSpect RF13 v1.0.10 followed by PyMatching, our pipeline, double precision, T = d, p = 0.006, basis X, round 1",
            "sets": "every set of 1 to (d-1)/2 faults on the diagonal path (the lists strings_light_d{d}.txt)",
            "wrong": "the recorded answer of the pipeline differs from the class of the faults",
            "criteria": {
                "T1": "for each d in 13, 15, 17: O_d >= 1.5 * E_d, where A_d = sets on which BOTH NVIDIA networks are wrong, Q_d = sets on "
                      "which QuantiSpect is wrong, O_d = |A_d & Q_d| and E_d = sum over k of |A_d with k faults| * |Q_d with k faults| / C(d, k) "
                      "(the expectation if QuantiSpect's failures were spread at random among the sets of each size). Void at a distance "
                      "where E_d < 5.",
                "T2": "the smallest number of faults in a set on which QuantiSpect is wrong lies in the stated range at every d (range = "
                      "smallest to largest value of the three networks already tested)",
                "T3": "QuantiSpect is wrong on at least half of U_15 and on at least half of U_17, where U_d = sets on which all three "
                      "networks already tested are wrong",
                "met": "the prediction counts as met only if T1, T2 and T3 all hold; each is reported separately whatever comes out"},
            "distances": {}}
    for d in DS:
        f = flags(d)
        A = sorted(F for F in f["fast"] if f["fast"][F] and f["accurate"][F])
        U = sorted(F for F in A if f["colorado network alone"][F])
        kmin = {n: min([F.count("1") for F, w in f[n].items() if w] or [None]) for n in THREE}
        vals = [v for v in kmin.values() if v is not None]
        body["distances"][str(d)] = {
            "smallest_failing_of_the_three": kmin, "T2_range": [min(vals), max(vals)],
            "A_count": len(A), "A_by_faults": {str(k): sum(1 for F in A if F.count("1") == k) for k in range(1, (d - 1) // 2 + 1)},
            "U_count": len(U), "A": A, "U": U}
        print("d=%2d: both NVIDIA networks wrong on %5d sets; all three wrong on %5d; smallest failing %s; range for T2 %s"
              % (d, len(A), len(U), kmin, body["distances"][str(d)]["T2_range"]))
    txt = json.dumps(body, indent=1, sort_keys=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(txt)
    print("SHA-256 of predictions_quantispect.json:", hashlib.sha256(txt.encode("utf-8")).hexdigest())


def read():
    body = json.load(open(OUT, encoding="utf-8"))
    print("SHA-256 of the prediction file as it is now:", hashlib.sha256(open(OUT, "rb").read()).hexdigest())
    ok = {"T1": True, "T2": True, "T3": True}
    for d in DS:
        got = CT.nvidia("xqs", d, 1)
        if got is None or len(got[0]) != 2 ** (d - 1) - 1:
            print("d=%d: QuantiSpect list missing or incomplete (%s)" % (d, None if got is None else len(got[0])))
            ok = {k: None for k in ok}
            continue
        q = {F: bool(r["wrong"]) for F, r in got[0].items()}
        P = body["distances"][str(d)]
        A, U = set(P["A"]), set(P["U"])
        Q = set(F for F, w in q.items() if w)
        E = sum(sum(1 for F in A if F.count("1") == k) * sum(1 for F in Q if F.count("1") == k) / math.comb(d, k)
                for k in range(1, (d - 1) // 2 + 1))
        O = len(A & Q)
        kq = min([F.count("1") for F in Q] or [None])
        lo, hi = P["T2_range"]
        t2 = kq is not None and lo <= kq <= hi
        line = "d=%2d: QuantiSpect wrong on %5d sets, smallest %s (range %d-%d: %s); with both NVIDIA networks %d, expected by size %.1f, ratio %s" % (
            d, len(Q), kq, lo, hi, "holds" if t2 else "FAILS", O, E, ("%.2f" % (O / E)) if E > 0 else "-")
        if ok["T2"] is not None:
            ok["T2"] = ok["T2"] and t2
        if d in (13, 15, 17) and ok["T1"] is not None:
            if E >= 5:
                ok["T1"] = ok["T1"] and (O >= 1.5 * E)
            else:
                line += " (T1 void here: expectation below 5)"
        if d in (15, 17):
            share = len(U & Q) / len(U) if U else float("nan")
            line += "; of the %d sets where all three are wrong: %d (%.3f)" % (len(U), len(U & Q), share)
            if ok["T3"] is not None:
                ok["T3"] = ok["T3"] and (share >= 0.5)
        print(line)
    print("T1 %s, T2 %s, T3 %s" % (ok["T1"], ok["T2"], ok["T3"]))


if __name__ == "__main__":
    (write if (len(sys.argv) > 1 and sys.argv[1] == "write") else read)()
