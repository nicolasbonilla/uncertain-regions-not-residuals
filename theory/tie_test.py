#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tie_test.py -- (A) the price of cleaning, checked window by window; (B) are the ties where the excess of the trained
tables is?  Line model, equal weights, no network.

A window of W detectors shows N = W + 1 edges; its events have two explanations, complements of each other.

    python tie_test.py theorem W [W ...]      exact rho of three rules of level k, for every k < N/2:
           one-sided  decided edge at the end of its window; crowded windows (more than k faults in the lighter
                      explanation): do nothing                                   expected N/(N - k)
           shift      decided edge in the middle; crowded windows: the string left copies the fault at the END of the
                      window                                                     expected N/(N - k)
           centred    decided edge in the middle; crowded windows: do nothing    expected 1 + k/ceil(W/2)
    python tie_test.py tables fast|copy1|copy2|accurate        the trained table with its tied windows changed
    python tie_test.py best fast|copy1|copy2|accurate SECONDS  best choice on the ties, everything else as trained
"""
import json
import os
import sys
import time
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import optimal_rule as O  # noqa: E402
import cleaning_price as C  # noqa: E402

OUTDIR = os.path.join(HERE, "tie_test_out")


def save(name, val):
    os.makedirs(OUTDIR, exist_ok=True)
    json.dump(val, open(os.path.join(OUTDIR, name + ".json"), "w", encoding="utf-8"), indent=1)


def abstain(ch, k):
    """Follow the lighter explanation if it has at most k faults; otherwise do nothing."""
    w1, w0 = C.explanations(ch)
    return np.where((w1 < w0) & (w1 <= k), 1, 0).astype(np.int64)


def shift(ch, k):
    """String left: 0 if the window holds at most k faults, 1 if at least N - k, else the fault at the window's end."""
    N = ch.W + 1
    f = np.full(ch.n_state, -1, dtype=np.int64)
    for x in range(1 << N):
        n = bin(x).count("1")
        left = 0 if n <= k else (1 if n >= N - k else x & 1)
        c = int(ch.Fc[x]) ^ left
        s = int(ch.sig[x])
        assert f[s] in (-1, c), "the two explanations ask for different decisions"
        f[s] = c
    return f


def theorem(Ws):
    bad = 0
    for W in Ws:
        N = W + 1
        a = (W - 1) // 2 if W % 2 else W // 2
        one, mid = O.Chain(0, W), O.Chain(a, W - a)
        rows = []
        for k in range(1, N):
            if 2 * k >= N:
                break
            want = Fraction(N, N - k)
            cen = 1 + Fraction(k, (W + 1) // 2)
            r1, p1, _ = one.rho(abstain(one, k))
            fs = shift(mid, k)
            r2, p2, _ = mid.rho(fs)
            r3, p3, _ = mid.rho(abstain(mid, k))
            lv = C.level_of(mid, fs)[0]
            ok = r1 == want and r2 == want and r3 == cen and lv >= k
            bad += int(not ok)
            rows.append({"k": k, "bound": str(want), "one_sided": str(r1), "shift_centred": str(r2), "level_of_shift": lv,
                         "do_nothing_centred": str(r3), "formula_centred": str(cen), "as_expected": bool(ok)})
            print("W = %2d k = %d: bound %-6s one-sided %-6s shift (centred) %-6s | do nothing (centred) %-6s formula %-6s  %s"
                  % (W, k, want, r1, r2, r3, cen, "ok" if ok else "DIFFERENT"), flush=True)
        save("theorem_W%d" % W, rows)
    return bad


def table(name):
    import repair as RP
    r, f = RP.table_of("accurate" if name == "accurate" else "fast")
    if name in ("copy1", "copy2"):
        fn = {"copy1": "qad_read_results.json", "copy2": "qadb_read_results.json"}[name]
        s = json.load(open(os.path.join(os.path.dirname(HERE), "processors", fn), encoding="utf-8"))["tables"]["edge_table"]
        f = np.array([int(c) for c in s], dtype=np.int64)
    return O.Chain(r, r + 1), f


def end_copy(ch):
    """Decision that makes the string left equal to the fault at the window's newest (or oldest) edge."""
    new = np.zeros(ch.n_state, dtype=np.int64)
    old = np.zeros(ch.n_state, dtype=np.int64)
    for x in range(2 << ch.W):
        s = int(ch.sig[x])
        new[s] = int(ch.Fc[x]) ^ (x & 1)
        old[s] = int(ch.Fc[x]) ^ ((x >> ch.W) & 1)
    return new, old


def tables(name):
    ch, f = table(name)
    w1, w0 = C.explanations(ch)
    tie = w1 == w0
    rule = (w1 < w0).astype(np.int64)
    N = ch.W + 1
    absent = (~tie) & (f == 0) & (rule == 1)
    false = (~tie) & (f == 1) & (rule == 0)
    low = np.minimum(w1, w0)
    rho0, pat0, _ = ch.rho(f)
    ws = ch.windows_of(pat0)
    rec = {"table": name, "windows": ch.n_state, "ties": int(tie.sum()), "ties_corrected_by_table": int(f[tie].sum()),
           "decided": int((~tie).sum()), "abstentions": int(absent.sum()), "false_corrections": int(false.sum()),
           "abstentions_by_faults_of_lighter": {int(k): int((absent & (low == k)).sum()) for k in range(N // 2 + 1)},
           "false_by_faults_of_lighter": {int(k): int((false & (low == k)).sum()) for k in range(N // 2 + 1)},
           "rho": str(rho0), "worst_pattern": pat0,
           "worst_pattern_windows": {"tied": int(sum(tie[w] for w in ws)), "abstention": int(sum(absent[w] for w in ws)),
                                     "false_correction": int(sum(false[w] for w in ws)),
                                     "as_the_rule": int(sum((not tie[w]) and f[w] == rule[w] for w in ws))},
           "floor": str(Fraction(2 * N, N + 2) if ch.W % 2 else Fraction(2 * N, N + 1))}
    new, old = end_copy(ch)
    variants = {"ties none corrected": np.where(tie, 0, f), "ties all corrected": np.where(tie, 1, f),
                "ties copy newest edge": np.where(tie, new, f), "ties copy oldest edge": np.where(tie, old, f),
                "false corrections removed, ties as trained": np.where(false, 0, f),
                "false corrections removed, ties none corrected": np.where(false | tie, 0, f),
                "false corrections removed, ties all corrected": np.where(tie, 1, np.where(false, 0, f)),
                "decided windows by the rule, ties as trained": np.where(tie, f, rule),
                "rule, ties none corrected": np.where(tie, 0, rule), "rule, ties all corrected": np.where(tie, 1, rule)}
    rec["variants"] = {}
    for nm, g in variants.items():
        frac, pat, _ = ch.rho(g.astype(np.int64))
        rec["variants"][nm] = {"rho": str(frac), "worst_pattern": pat, "entries_changed": int((g != f).sum())}
    save("tables_" + name, rec)
    print(json.dumps(rec, indent=1), flush=True)
    return 0


def best(name, seconds, drop_false=False):
    ch, f = table(name)
    w1, w0 = C.explanations(ch)
    tie = w1 == w0
    rule = (w1 < w0).astype(np.int64)
    base = np.where((~tie) & (f == 1) & (rule == 0), 0, f) if drop_false else f
    ch.fixed = {s: int(base[s]) for s in range(ch.n_state) if not tie[s]}
    ch.free = [s for s in range(ch.n_state) if tie[s]]
    t0 = time.time()
    res = ch.optimum(log=lambda *_a: None, max_iter=100000, max_seconds=seconds)
    res.pop("patterns", None)
    ones = np.zeros(ch.n_state, dtype=np.int64)
    for w in res["rule_ones"]:
        ones[int(w, 2)] = 1
    res["entries_changed_against_table"] = int((ones != f).sum())
    save("best_%s%s" % (name, "_nofalse" if drop_false else ""), res)
    print("%s%s: best choice on the %d ties, everything else as trained: rho between %s (%.6f) and %s; met %s; rounds %d; %.0f s; worst pattern %s"
          % (name, " (false corrections removed)" if drop_false else "", int(tie.sum()), res["lower_bound_fraction"],
             res["lower_bound_float"], res["upper_bound"], res["met"], res["rounds"], time.time() - t0,
             res["worst_pattern_of_rule"]["faults"]), flush=True)
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "theorem":
        sys.exit(1 if theorem([int(x) for x in a[1:]]) else 0)
    if a and a[0] == "tables":
        sys.exit(tables(a[1]))
    if a and a[0] == "best":
        sys.exit(best(a[1], float(a[2]), "nofalse" in a[3:]))
    print(__doc__)
    sys.exit(2)
