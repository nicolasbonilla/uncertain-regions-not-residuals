#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cleaning_price.py -- how little can a committing local rule lose in the worst case if it must clean up every
configuration of up to k faults?  Line model, unit weights (no network, no circuit).  Exploratory.

A window of W detectors shows W + 1 edges; its events have two explanations, complementary to each other.
LEVEL of a rule f: the largest k such that on every window whose lighter explanation has at most k faults (and is
strictly lighter) f does what that explanation says: f = 1 exactly when it contains the centre edge.
A rule of level k leaves string only where a window holds more than k faults.

    rho*_k(a, b) = least rho over all rules of level >= k        (entries fixed by the level, the others free)

Averages under independent faults of probability q per edge, exact:
    lam(f, q)   = P(R_n = 1)              string left per edge          (2^(W+1) edge patterns of one window)
    delta(f, q) = P(R_n != R_(n+1))       residual events per detector  (2^(W+2) patterns of two windows)
both stored as counts by number of faults, so that  lam = sum_j c_j q^j (1 - q)^(W+1-j).

    python cleaning_price.py levels a b [--seconds S]     rho*_k for every level of the window (a, b)
    python cleaning_price.py explicit a b                 exact rho, lam, delta of the explicit rules (no programme)
    python cleaning_price.py tables                       the trained tables: level, rho, lam, delta
    python cleaning_price.py wrap                         the trained tables with a veto on windows of more than k faults
    python cleaning_price.py vetoes                       average cost of the fewest vetoes of veto_fast.json
"""
import json
import math
import os
import sys
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import optimal_rule as O  # noqa: E402

OUT = os.path.join(HERE, "cleaning_price_results.json")
NOISE = (0.006, 0.003, 0.001)


def explanations(ch):
    """Number of faults of the explanation that contains the centre edge, and of the other, for every window."""
    W = ch.W
    with_c = np.full(ch.n_state, -1)
    without_c = np.full(ch.n_state, -1)
    for x in range(2 << W):
        s = int(ch.sig[x])
        n = bin(x).count("1")
        if ch.Fc[x]:
            with_c[s] = n
        else:
            without_c[s] = n
    assert (with_c >= 0).all() and (without_c >= 0).all() and ((with_c + without_c) == W + 1).all()
    return with_c, without_c


def level_fixed(ch, k):
    with_c, without_c = explanations(ch)
    fixed = {}
    for s in range(ch.n_state):
        lo = min(with_c[s], without_c[s])
        if with_c[s] != without_c[s] and lo <= k:
            fixed[s] = int(with_c[s] < without_c[s])
    return fixed


def top_level(ch):
    return (ch.W + 1) // 2 - 1 if ch.W % 2 else ch.W // 2


def level_of(ch, f):
    """Largest k with f equal to the lighter explanation on every window of at most k faults; and the first breach."""
    with_c, without_c = explanations(ch)
    best, breach = -1, None
    for k in range(0, top_level(ch) + 1):
        bad = [s for s in range(ch.n_state)
               if with_c[s] != without_c[s] and min(with_c[s], without_c[s]) == k and int(f[s]) != int(with_c[s] < without_c[s])]
        if bad:
            breach = {"faults": k, "windows_breaking": len(bad), "example": format(bad[0], "0%db" % ch.W),
                      "of": int(sum(1 for s in range(ch.n_state)
                                    if with_c[s] != without_c[s] and min(with_c[s], without_c[s]) == k))}
            break
        best = k
    return best, breach


def explicit_rule(ch, k, ties=0):
    """Level-k rule with every free entry zero (ties: value on the ties, used only at the top level)."""
    with_c, without_c = explanations(ch)
    f = np.zeros(ch.n_state, dtype=np.int64)
    for s, v in level_fixed(ch, k).items():
        f[s] = v
    if ties and k >= top_level(ch):
        f[with_c == without_c] = 1
    return f


def string_counts(ch, f):
    W = ch.W
    x = np.arange(2 << W)
    R = ch.Fc ^ f[ch.sig]
    pc = np.array([bin(int(v)).count("1") for v in x])
    return [int(R[pc == j].sum()) for j in range(W + 2)]


def event_counts(ch, f):
    W = ch.W
    y = np.arange(4 << W)
    x1, x2 = y >> 1, y & ((2 << W) - 1)
    R1 = ch.Fc[x1] ^ f[ch.sig[x1]]
    R2 = ch.Fc[x2] ^ f[ch.sig[x2]]
    pc = np.array([bin(int(v)).count("1") for v in y])
    ev = R1 ^ R2
    return [int(ev[pc == j].sum()) for j in range(W + 3)]


def poly(counts, q):
    n = len(counts) - 1
    return float(sum(c * q ** j * (1 - q) ** (n - j) for j, c in enumerate(counts)))


def noise_q():
    lv = json.load(open(os.path.join(HERE, "path_weights_by_noise.json"), encoding="utf-8"))["levels"]
    out = {}
    for p in NOISE:
        w = [x["interior"] for x in lv if abs(x["p"] - p) < 1e-12][0]
        out[p] = 1.0 / (1.0 + math.exp(w))
    return out


def describe(ch, f, qs):
    frac, F, R = ch.rho(f)
    sc, ec = string_counts(ch, f), event_counts(ch, f)
    lead = next((j for j, c in enumerate(sc) if c), None)
    lev, breach = level_of(ch, f)
    return {"rho": str(frac), "worst_pattern": F, "level": lev, "first_breach": breach,
            "corrects_on": int(f.sum()),
            "string_counts": sc, "event_counts": ec,
            "string_leading_order": lead, "string_leading_count": (sc[lead] if lead is not None else 0),
            "string_left": {str(p): poly(sc, q) for p, q in qs.items()},
            "string_left_over_q": {str(p): poly(sc, q) / q for p, q in qs.items()},
            "events_left": {str(p): poly(ec, q) for p, q in qs.items()},
            "events_left_over_raw": {str(p): poly(ec, q) / (2 * q * (1 - q)) for p, q in qs.items()}}


def save(key, val):
    old = json.load(open(OUT, encoding="utf-8")) if os.path.isfile(OUT) else {}
    old[key] = val
    json.dump(old, open(OUT, "w", encoding="utf-8"), indent=1)


def cmd_levels(argv):
    seconds = float(argv[argv.index("--seconds") + 1]) if "--seconds" in argv else 300.0
    a, b = int(argv[0]), int(argv[1])
    qs = noise_q()
    for k in range(top_level(O.Chain(a, b)), 0, -1):
        ch = O.Chain(a, b)
        ch.fixed = level_fixed(ch, k)
        ch.free = [s for s in range(ch.n_state) if s not in ch.fixed]
        res = ch.optimum(log=(lambda x: print(x, flush=True)) if os.environ.get("LAW_VERBOSE") else (lambda *_a: None),
                         max_iter=3000, max_seconds=seconds)
        f = np.zeros(ch.n_state, dtype=np.int64)
        for w in res["rule_ones"]:
            f[int(w, 2)] = 1
        res["rule_found"] = describe(ch, f, qs)
        res["explicit_rule_free_entries_zero"] = describe(ch, explicit_rule(ch, k), qs)
        res.pop("patterns", None)
        res["level"] = k
        res["fixed_entries"] = len(ch.fixed)
        save("levels;%d,%d;%d" % (a, b, k), res)
        print("window (%d, %d) W = %d, level %d: %d fixed, %d free; lower bound %s, best rule %s, met %s, rounds %d, %.0f s; "
              "rule found: level %d, string ~ %d q^%d; explicit rule: rho %s"
              % (a, b, ch.W, k, len(ch.fixed), len(ch.free), res["lower_bound_fraction"], res["upper_bound"], res["met"],
                 res["rounds"], res["seconds"], res["rule_found"]["level"], res["rule_found"]["string_leading_count"],
                 res["rule_found"]["string_leading_order"], res["explicit_rule_free_entries_zero"]["rho"]), flush=True)
    return 0


def cmd_explicit(argv):
    a, b = int(argv[0]), int(argv[1])
    qs = noise_q()
    ch = O.Chain(a, b)
    top = top_level(ch)
    for k in range(0, top + 1):
        d = describe(ch, explicit_rule(ch, k), qs)
        save("explicit;%d,%d;%d" % (a, b, k), d)
        print("window (%d, %d) level %d, free entries zero: rho %s (worst %s); string ~ %d q^%d; string/q %s; events/raw %s"
              % (a, b, k, d["rho"], d["worst_pattern"], d["string_leading_count"], d["string_leading_order"],
                 " ".join("%.3e" % d["string_left_over_q"][str(p)] for p in NOISE),
                 " ".join("%.3e" % d["events_left_over_raw"][str(p)] for p in NOISE)), flush=True)
    if ch.W % 2:
        d = describe(ch, explicit_rule(ch, top, ties=1), qs)
        save("explicit;%d,%d;top_ties_corrected" % (a, b), d)
        print("window (%d, %d) top level, ties corrected: rho %s (worst %s); string ~ %d q^%d; string/q %s; events/raw %s"
              % (a, b, d["rho"], d["worst_pattern"], d["string_leading_count"], d["string_leading_order"],
                 " ".join("%.3e" % d["string_left_over_q"][str(p)] for p in NOISE),
                 " ".join("%.3e" % d["events_left_over_raw"][str(p)] for p in NOISE)), flush=True)
    return 0


def cmd_tables(_argv):
    import repair as RP
    qs = noise_q()
    print("q per edge:", {p: round(q, 6) for p, q in qs.items()}, flush=True)
    r, f_fast = RP.table_of("fast")
    ch = O.Chain(r, r + 1)
    tabs = {"fast_released": f_fast}
    S3 = os.path.join(os.path.dirname(HERE), "processors")
    for nm, fn in (("fast_other_copy_1", "qad_read_results.json"), ("fast_other_copy_2", "qadb_read_results.json")):
        s = json.load(open(os.path.join(S3, fn), encoding="utf-8"))["tables"]["edge_table"]
        f = np.array([int(c) for c in s], dtype=np.int64)
        print("%s differs from the released table in %d entries" % (nm, int((f != f_fast).sum())), flush=True)
        tabs[nm] = f
    for nm, f in tabs.items():
        d = describe(ch, f, qs)
        save("table;" + nm, d)
        print("%s: rho %s; level %d (first breach %s); corrects on %d windows; string ~ %d q^%d; string/q %s; events/raw %s"
              % (nm, d["rho"], d["level"], d["first_breach"], d["corrects_on"], d["string_leading_count"],
                 d["string_leading_order"], " ".join("%.3e" % d["string_left_over_q"][str(p)] for p in NOISE),
                 " ".join("%.3e" % d["events_left_over_raw"][str(p)] for p in NOISE)), flush=True)
    r, f_acc = RP.table_of("accurate")
    ch = O.Chain(r, r + 1)
    d = describe(ch, f_acc, qs)
    save("table;accurate_released", d)
    print("accurate_released: rho %s; level %d (first breach %s); corrects on %d windows; string ~ %d q^%d; string/q %s; events/raw %s"
          % (d["rho"], d["level"], d["first_breach"], d["corrects_on"], d["string_leading_count"], d["string_leading_order"],
             " ".join("%.3e" % d["string_left_over_q"][str(p)] for p in NOISE),
             " ".join("%.3e" % d["events_left_over_raw"][str(p)] for p in NOISE)), flush=True)
    return 0


def cmd_wrap(_argv):
    """The trained table with a veto: its corrections are kept only on windows whose lighter explanation has at
    most k faults (no correction is added)."""
    import repair as RP
    qs = noise_q()
    for model in ("fast", "accurate"):
        r, f0 = RP.table_of(model)
        ch = O.Chain(r, r + 1)
        with_c, without_c = explanations(ch)
        lo = np.minimum(with_c, without_c)
        for k in range(1, top_level(ch) + 2):
            g = np.where(lo <= k, f0, 0).astype(np.int64)
            d = describe(ch, g, qs)
            d["vetoed_corrections"] = int(f0.sum() - g.sum())
            save("wrap;%s;%d" % (model, k), d)
            print("%s with a veto above %d faults: %d corrections vetoed; rho %s (worst %s); level %d; string ~ %d q^%d; string/q %s; events/raw %s"
                  % (model, k, d["vetoed_corrections"], d["rho"], d["worst_pattern"], d["level"], d["string_leading_count"],
                     d["string_leading_order"], " ".join("%.3e" % d["string_left_over_q"][str(p)] for p in NOISE),
                     " ".join("%.3e" % d["events_left_over_raw"][str(p)] for p in NOISE)), flush=True)
    return 0


def cmd_vetoes(_argv):
    """Average cost of the fewest vetoes found earlier for the released Fast table (veto_fast.json)."""
    import repair as RP
    qs = noise_q()
    r, f0 = RP.table_of("fast")
    ch = O.Chain(r, r + 1)
    vt = json.load(open(os.path.join(HERE, "veto_fast.json"), encoding="utf-8"))
    for key, val in vt.items():
        if "vetoes" not in val:
            continue
        g = f0.copy()
        for w in val["vetoes"]:
            assert g[int(w, 2)] == 1, "a veto on a window the table does not correct"
            g[int(w, 2)] = 0
        d = describe(ch, g, qs)
        assert d["rho"] == val["ratio"], (d["rho"], val["ratio"])
        d["vetoed_corrections"] = len(val["vetoes"])
        save("fewest_vetoes;fast;" + key, d)
        print("fast with the %d fewest vetoes: rho %s; level %d; string ~ %d q^%d; string/q %s; events/raw %s"
              % (len(val["vetoes"]), d["rho"], d["level"], d["string_leading_count"], d["string_leading_order"],
                 " ".join("%.3e" % d["string_left_over_q"][str(p)] for p in NOISE),
                 " ".join("%.3e" % d["events_left_over_raw"][str(p)] for p in NOISE)), flush=True)
    return 0


if __name__ == "__main__":
    cmds = {"levels": cmd_levels, "explicit": cmd_explicit, "tables": cmd_tables, "wrap": cmd_wrap, "vetoes": cmd_vetoes}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        print(__doc__)
        sys.exit(2)
    sys.exit(cmds[sys.argv[1]](sys.argv[2:]))
