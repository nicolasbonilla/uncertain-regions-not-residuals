#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
soft_commit.py -- EXPLORATORY.  What the path picture PREDICTS if the matcher took the pre-decoder's corrections as advice
instead of as facts.

Hard pipeline (what is released): the corrections P are applied and the matcher sees only the residual syndrome.  On the
path an explanation E of the original syndrome then costs w(E xor P): using a predicted edge is paid back (-w), not
using it costs w.  Advice with strength tau: the matcher sees the ORIGINAL syndrome and every predicted edge has its
weight multiplied by lam = 1 - tau:  tau = 0 ignores the network, tau = 1 makes predicted edges free, tau = 2 is the
hard pipeline (lam = -1).  In the path picture (faults F on the path, corrections P on the path, the two explanations
F and the rest of the path):
        cost(F)    = w(F \\ P) + lam w(F & P)
        cost(rest) = w(rest \\ P) + lam w(rest & P)        wrong iff cost(rest) < cost(F).
For tau = 2 this is the recorded count rule (checked below against the records).  For tau < 2 it is a PREDICTION about
a pipeline that has not been run; sets whose corrections leave the path are left out and counted.

    python -I -B soft_commit.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cross_table as CT  # noqa: E402

TAUS = (2.0, 1.5, 1.0, 0.5)


def main():
    out = []
    for model, tag in CT.MODELS:
        for d in (7, 9, 11, 13, 15, 17):
            got = CT.nvidia(tag, d, 1)
            if got is None:
                continue
            rows, heads, _ = got
            if len(rows) != 2 ** (d - 1) - 1:
                print("%s d=%d: %d of %d sets on record: left out" % (model, d, len(rows), 2 ** (d - 1) - 1))
                continue
            w = np.asarray(heads[0]["edge_weights"], dtype=np.float64)
            assert len(w) == d
            n_off = 0
            res = {tau: {} for tau in TAUS}          # tau -> {k: [wrong, tie]}
            excess = {}                               # k -> largest (b - a)
            mism = 0
            for F, r in rows.items():
                if not r.get("path_only", False) or r.get("off_path"):
                    n_off += 1
                    continue
                f = np.frombuffer(F.encode(), np.uint8) == 49
                R = np.frombuffer(r["R"].encode(), np.uint8) == 49
                P = f ^ R
                k = int(f.sum())
                a, b = int((f & P).sum()), int((~f & P).sum())
                excess[k] = max(excess.get(k, -99), b - a)
                for tau in TAUS:
                    lam = 1.0 - tau
                    cF = w[f & ~P].sum() + lam * w[f & P].sum()
                    cR = w[~f & ~P].sum() + lam * w[~f & P].sum()
                    slot = res[tau].setdefault(k, [0, 0, 0])
                    slot[2] += 1
                    if cR < cF - 1e-9:
                        slot[0] += 1
                    elif abs(cR - cF) <= 1e-9:
                        slot[1] += 1
                    if tau == 2.0 and (cR < cF - 1e-9) != bool(r["wrong"]):
                        mism += 1
            line = {"model": model, "d": d, "sets": len(rows), "left_out_off_path": n_off,
                    "hard_rule_disagrees_with_record": mism, "largest_excess_by_faults": excess, "by_tau": {}}
            txt = []
            for tau in TAUS:
                ks = sorted(k for k, v in res[tau].items() if v[0])
                kmin = ks[0] if ks else None
                line["by_tau"][str(tau)] = {"smallest_failing": kmin,
                                            "wrong_by_faults": {str(k): v[0] for k, v in sorted(res[tau].items())},
                                            "ties_by_faults": {str(k): v[1] for k, v in sorted(res[tau].items()) if v[1]}}
                txt.append("tau=%.1f: smallest failing %s (wrong %d)" % (tau, kmin, sum(v[0] for v in res[tau].values())))
            print("%-8s d=%2d: sets %5d, off the path %4d, hard rule against record %d | %s | largest b-a by faults %s"
                  % (model, d, len(rows), n_off, mism, "; ".join(txt), {k: v for k, v in sorted(excess.items())}))
            out.append(line)
    json.dump({"note": "path-picture prediction; tau = 2 is the recorded pipeline", "rows": out},
              open(os.path.join(HERE, "soft_commit_results.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
