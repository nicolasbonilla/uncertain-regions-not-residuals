#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
repair.py -- how few decisions of a trained path-edge table must change for the ratio to drop to a target?

Abstract chain only (one straight path, bulk).  Given the table f0 read from a network (window a = r, b = r + 1) and
a target num/den, find the table f closest to f0 (fewest entries changed) such that no periodic pattern leaves more
than num/den string edges per fault.  One mixed-integer programme: binary f, integer-scaled potentials pi with

    den * R_e - num * F_e + pi(src e) - pi(dst e) <= 0      on every transition e.

The entries that the network's own level of isolated-run correction fixes (H_t) are kept.  The table returned is
then measured by the exact routine (optimal_rule.Chain.rho); 'fewest' rests on the solver.

    python repair.py fast|accurate t num/den [num/den ...] [--seconds S]
"""
import glob
import json
import os
import sys
import time
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import law_r as L  # noqa: E402
import tradeoff as T  # noqa: E402
from analyse import load, accurate_paths, PILOT, RES  # noqa: E402


def table_of(model):
    if model == "fast":
        rows = load([os.path.join(PILOT, nm) for nm in ("a1_records.jsonl", "a2_records.jsonl", "a3_records.jsonl")])[1]
        r = 4
    else:
        rows = load(accurate_paths())[1]
        r = 6
    t = L.Tables(rows, r, log=lambda *_a: None)
    f0 = np.zeros(1 << t.ne, dtype=np.int64)
    for key, val in t.cbulk.items():
        f0[int(key, 2)] = val
    return r, f0


def closest(ch, f0, target, seconds):
    from scipy.optimize import LinearConstraint, Bounds, milp
    from scipy.sparse import coo_matrix
    n = ch.n_state
    nE = 2 * n
    e = np.arange(nE)
    Fc = ch.Fc.astype(np.float64)
    num, den = target.numerator, target.denominator
    rows = np.concatenate([e, e, e])
    cols = np.concatenate([ch.sig, n + ch.src, n + ch.dst])
    vals = np.concatenate([den * (1.0 - 2.0 * Fc), np.ones(nE), -np.ones(nE)])
    A = coo_matrix((vals, (rows, cols)), shape=(nE, 2 * n)).tocsr()
    rhs = (num - den) * Fc
    lb = np.concatenate([np.zeros(n), np.full(n, -4.0 * n * den)])
    ub = np.concatenate([np.ones(n), np.full(n, 4.0 * n * den)])
    for k, v in ch.fixed.items():
        lb[k] = ub[k] = v
    lb[n] = ub[n] = 0.0
    c = np.concatenate([1.0 - 2.0 * f0, np.zeros(n)])            # changes = sum f0 + c . f
    r = milp(c, constraints=LinearConstraint(A, -np.inf, rhs), integrality=np.concatenate([np.ones(n), np.zeros(n)]),
             bounds=Bounds(lb, ub), options={"time_limit": float(seconds), "mip_rel_gap": 0.0})
    return r


def main(argv):
    seconds = 600.0
    if "--seconds" in argv:
        i = argv.index("--seconds")
        seconds = float(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    model, t = argv[0], int(argv[1])
    r, f0 = table_of(model)
    ch = T.chain_t(r, r + 1, t)
    W = ch.W
    kept = sum(1 for k, v in ch.fixed.items() if int(f0[k]) == v)
    print("%s: window a=%d b=%d (W=%d); the table corrects %d of %d windows; entries fixed by H_%d: %d, all as in the table: %s"
          % (model, r, r + 1, W, int(f0.sum()), ch.n_state, t, len(ch.fixed), kept == len(ch.fixed)), flush=True)
    if kept != len(ch.fixed):
        raise SystemExit("the table does not obey H_%d" % t)
    frac0, F0, R0 = ch.rho(f0)
    print("  the table itself: exact ratio %s (pattern %s)" % (frac0, F0), flush=True)
    path = os.path.join(HERE, "repair_results.json")
    old = json.load(open(path, encoding="utf-8")) if os.path.isfile(path) else {}
    for txt in argv[2:]:
        target = Fraction(txt)
        t0 = time.time()
        res = closest(ch, f0, target, seconds)
        rec = {"model": model, "t": t, "target": str(target), "solver_status": int(res.status), "solver_message": str(res.message),
               "seconds": time.time() - t0}
        if res.x is not None:
            f = np.rint(res.x[:ch.n_state]).astype(np.int64)
            frac, F, R = ch.rho(f)
            if frac > target:
                raise AssertionError("the table returned has ratio %s above the target %s" % (frac, target))
            diff = np.flatnonzero(f != f0)
            rec.update({"changed": int(len(diff)), "switched_off": [format(int(w), "0%db" % W) for w in diff if f0[w] == 1],
                        "switched_on": [format(int(w), "0%db" % W) for w in diff if f0[w] == 0],
                        "ratio_exact": str(frac), "corrects": int(f.sum()),
                        "solver_lower_bound_on_changes": float(getattr(res, "mip_dual_bound", float("nan"))) + float(f0.sum()),
                        "proved_fewest": bool(res.status == 0)})
            print("  target %-5s: %3d entries changed (%d decisions removed, %d added); exact ratio of the new table %s; "
                  "it corrects %d windows; fewest proved by the solver: %s; %.0f s"
                  % (target, len(diff), len(rec["switched_off"]), len(rec["switched_on"]), frac, int(f.sum()),
                     rec["proved_fewest"], rec["seconds"]), flush=True)
        else:
            print("  target %-5s: no table returned (status %d, %s); %.0f s" % (target, res.status, res.message, rec["seconds"]), flush=True)
        old["%s;%d;%s" % (model, t, target)] = rec
        json.dump(old, open(path, "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
