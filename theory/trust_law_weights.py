#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
trust_law_weights.py -- the trust law with the REAL weights of the path's edges (no network pass in this file).

trust_law.py gives the law for EQUAL weights: the advice pipeline is wrong iff  tau*|R| + (2 - tau)*|F| > d.
In the matcher's graph the two end edges of the path are lighter than the others (and the last but one differs in the
fifth digit), so the exact rule on the path is

        (2 - tau) * w(F)  +  tau * w(R)   >   w(path)                    (F = faults, R = string left)

which is the rule of trust_law.rule, the one the sealed per-set predictions used.  With equal weights the left side
moves in steps (1 for tau = 1, 1/2 for tau = 3/2 and 1/2, 1/3 for tau = 4/3 and 2/3, 2 for tau = 2); where a step
lands on the threshold or just below it, the end edges decide.  So the least number of faults in the real graph can be
smaller than the equal-weight value.  This program computes it exactly:

  * four sweeps along the path, one per class of the FIRST edge (fault or not, string or not); integer string counts;
  * at each distance the closing reads the class of the LAST TWO edges from the state and the bottom corner;
  * the weights enter only in the final comparison, so any weights (any noise level) can be asked afterwards.

A cost gap of TOL or less is called a near tie and is not counted as a failure (the rule of the sealed predictions).

    python trust_law_weights.py law fast|accurate [d_max]     table for odd d; check against trust_law_results.json
    python trust_law_weights.py noise fast|accurate [d_max]   the same law with the weights of other noise levels
                                                              (theory/path_weights_by_noise.json)
"""
from __future__ import annotations

import json
import os
import sys
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import trust_law as T  # noqa: E402

TOL = 1e-3
TAUS = T.TAUS


def top_parts(t, w):
    """(F_0, R_0, R after the corner, string edges so far, faults) of one top window; None if not valid."""
    r, nb, te = t.r, t.nb, t.te
    f = [(w >> (nb + te - i)) & 1 for i in range(nb + 1 + te)]
    tt = t.top["".join(str(f[i] ^ f[i + 1]) for i in range(nb + te))]
    if not tt[r + 2 + te]:
        assert t._top_entry(w, False) is None
        return None
    R0 = f[0] ^ tt[0]
    R = R0
    cnt = R
    for k in range(r + 1 + te):
        R ^= f[k] ^ f[k + 1] ^ tt[1 + k]
        cnt += R
    assert t._top_entry(w, False) == (R, cnt, sum(f)), "top_parts differs from law_r.Tables._top_entry"
    return f[0], R0, R, cnt, sum(f)


class ClassSweep(T.Sweep):
    """the sweep of trust_law.py restricted to the fault strings with a given (F_0, R_0)."""

    def __init__(self, t, d_max, F0, R0):
        T.Sweep.__init__(self, t, d_max)
        NS, K = self.NS, self.K
        mc = np.full((NS, 2, K + 1), -1, dtype=np.int16)
        for w in range(1 << (t.nb + 1 + t.te)):
            e = top_parts(t, w)
            if e is None or e[0] != F0 or e[1] != R0:
                continue
            _f0, _r0, R, cnt, cost = e
            if cost <= K:
                st = w & (NS - 1)
                if cnt > mc[st, R, cost]:
                    mc[st, R, cost] = cnt
        self.mc = mc


def bottom_classes(t):
    """per (state, string bit): string edges added by the bottom corner (-1 = not valid) and the class
    8 F_{d-2} + 4 R_{d-2} + 2 F_{d-1} + R_{d-1} of the last two edges."""
    NS = 1 << t.nb
    add = np.full((NS, 2), -1, dtype=np.int16)
    cls = np.full((NS, 2), -1, dtype=np.int16)
    for st in range(NS):
        fl = t._bottom_entry(st, False)
        if fl is None:
            continue
        assert len(fl) >= 2
        for Rb in (0, 1):
            R, a, seq = Rb, 0, []
            for x in fl:
                R ^= x
                a += R
                seq.append(R)
            add[st, Rb] = a
            cls[st, Rb] = 8 * ((st >> 1) & 1) + 4 * seq[-2] + 2 * (st & 1) + seq[-1]
    return add, cls


def longest_by_class(sweeps, add, groups, K):
    """L[c, g, k] = longest string with k faults, first-edge class c (2 F_0 + R_0), last-two-edges class g; -1 = none."""
    out = np.full((4, 16, K + 1), -1, dtype=np.int32)
    flat_add = add.reshape(-1)
    for c, sw in enumerate(sweeps):
        mc = sw.mc.reshape(-1, K + 1)
        for g, idx in enumerate(groups):
            if len(idx) == 0:
                continue
            sub = mc[idx]
            tot = np.where(sub >= 0, sub.astype(np.int32) + flat_add[idx][:, None].astype(np.int32), -1)
            out[c, g] = tot.max(axis=0)
    return out


def gaps(Lc, d, tau, w0, d0, dm2, dm1):
    """largest cost gap  (2 - tau) w(F) + tau w(R) - w(path)  for each number of faults k (-inf where no set)."""
    tau = float(tau)
    K = Lc.shape[2] - 1
    W = w0 * d - d0 - dm2 - dm1
    best = np.full(K + 1, -np.inf)
    ks = np.arange(K + 1, dtype=np.float64)
    for c in range(4):
        F0, R0 = c >> 1, c & 1
        for g in range(16):
            Fm2, Rm2, Fm1, Rm1 = (g >> 3) & 1, (g >> 2) & 1, (g >> 1) & 1, g & 1
            Lg = Lc[c, g]
            ok = Lg >= 0
            if not ok.any():
                continue
            wF = w0 * ks - d0 * F0 - dm2 * Fm2 - dm1 * Fm1
            wR = w0 * Lg - d0 * R0 - dm2 * Rm2 - dm1 * Rm1
            val = (2.0 - tau) * wF + tau * wR - W
            best = np.where(ok, np.maximum(best, val), best)
    return best


def least(best, d):
    """(smallest k <= (d-1)/2 with gap > TOL, list of smaller k whose largest gap is a near tie)."""
    ties = []
    for k in range(0, (d - 1) // 2 + 1):
        if best[k] > TOL:
            return k, ties
        if best[k] >= -TOL:
            ties.append(k)
    return None, ties


def cmd_law(model, d_max):
    t = T.tables(model)
    d0 = 4 * t.r + 3 + t.te
    wref = T.path_weights(max(d0, 17))
    w0 = float(wref[1])
    del0, delm2, delm1 = w0 - float(wref[0]), w0 - float(wref[-2]), w0 - float(wref[-1])
    print("%s: interior weight %.9f; first edge lighter by %.6f, last but one by %.6f, last by %.6f (run graph, p = 0.006)"
          % (model, w0, del0, delm2, delm1), flush=True)
    sweeps = [ClassSweep(t, d_max, c >> 1, c & 1) for c in range(4)]
    ref = T.Sweep(t, d_max)
    add, cls = bottom_classes(t)
    assert (add == ref.add).all(), "bottom corner differs from trust_law.Sweep"
    flat_cls = cls.reshape(-1)
    groups = [np.flatnonzero(flat_cls == g) for g in range(16)]
    K = ref.K
    old = json.load(open(os.path.join(HERE, "trust_law_results.json"), encoding="utf-8")).get(model, {}).get("by_d", {})
    out = {"model": model, "reach": t.r, "tolerance": TOL, "interior_weight": w0, "lighter_by": [del0, delm2, delm1],
           "taus": [str(x) for x in TAUS], "by_d": {}}
    bad_equal, bad_longest, lower, total = 0, 0, {}, 0
    for d in range(d0 if d0 % 2 else d0 + 1, d_max + 1, 2):
        for sw in sweeps:
            sw.advance_to(d)
        ref.advance_to(d)
        Lc = longest_by_class(sweeps, add, groups, K)
        # check 1: the classes together give the longest strings of trust_law.py
        if not (Lc.max(axis=(0, 1)) == ref.longest()).all():
            bad_longest += 1
        row = {}
        for tau in TAUS:
            eq_best = gaps(Lc, d, tau, 1.0, 0.0, 0.0, 0.0)                     # equal weights, strict
            k_eq = next((k for k in range((d - 1) // 2 + 1) if eq_best[k] > 1e-9), None)
            eq_ties = [k for k in range((d - 1) // 2 + 1) if abs(eq_best[k]) <= 1e-9 and (k_eq is None or k < k_eq)]
            # check 2: equal weights must give the law of trust_law.py
            if str(d) in old and old[str(d)].get(str(tau)) != k_eq:
                bad_equal += 1
            k_real, ties = least(gaps(Lc, d, tau, w0, del0, delm2, delm1), d)
            row[str(tau)] = {"equal_weights": k_eq, "equal_weights_exact_ties_below": eq_ties,
                             "real_weights": k_real, "real_weights_near_ties_below": ties}
            total += 1
            if k_real is not None and k_eq is not None and k_real != k_eq:
                lower.setdefault(str(tau), []).append((d, k_eq, k_real))
        out["by_d"][str(d)] = row
        if d in (25, 33, 41, 61, 101, 201):
            print("d=%3d  " % d + "  ".join("tau=%s: %s (equal %s)" % (k, v["real_weights"], v["equal_weights"]) for k, v in row.items()),
                  flush=True)
    print("checks: distances where the classes do not rebuild the longest strings: %d; (d, tau) where equal weights differ "
          "from trust_law_results.json: %d" % (bad_longest, bad_equal))
    ds = sorted(int(x) for x in out["by_d"])
    for tau in TAUS:
        lst = lower.get(str(tau), [])
        diffs = sorted(set(a - b for (_d, a, b) in lst))
        nt = sum(1 for d in ds if out["by_d"][str(d)][str(tau)]["real_weights_near_ties_below"])
        print("   tau=%s: real weights differ from equal weights at %d of %d distances (equal minus real: %s); "
              "distances with a near tie below the least number: %d"
              % (tau, len(lst), len(ds), diffs or "-", nt))
    # periodicity of the real-weight law
    per = {}
    top = ds[-1]
    for tau in TAUS:
        vals = {d: out["by_d"][str(d)][str(tau)]["real_weights"] for d in ds}
        best = None
        if all(v is not None for v in vals.values()):
            for period in range(2, 80, 2):
                start, inc = None, None
                for d in reversed(ds):
                    if d + period > top:
                        continue
                    step_ = vals[d + period] - vals[d]
                    if inc is None:
                        inc = step_
                    if step_ != inc:
                        break
                    start = d
                if start is None or top - start < 3 * period + 20:
                    continue
                if best is None or start < best[2]:
                    best = (period, inc, start)
        per[str(tau)] = best
        print("   tau=%s: " % tau + ("f(d + %s) = f(d) + %s for every odd d from %s to %d" % (best + (top,)) if best
                                     else "no period found up to %d" % top))
    out["periodicity_real_weights"] = per
    out["checks"] = {"longest_strings_rebuilt_wrong_at": bad_longest, "equal_weights_differ_from_trust_law_results": bad_equal}
    path = os.path.join(HERE, "trust_law_weights_results.json")
    prev = json.load(open(path, encoding="utf-8")) if os.path.isfile(path) else {}
    prev[model] = out
    json.dump(prev, open(path, "w", encoding="utf-8"), indent=1)
    return 1 if (bad_longest or bad_equal) else 0


def cmd_noise(model, d_max):
    """the least number at each noise level of path_weights_by_noise.json (the matcher's graph changes with the noise
    level; the tables of the network do not), compared with the first level of the file."""
    levels = json.load(open(os.path.join(HERE, "path_weights_by_noise.json"), encoding="utf-8"))["levels"]
    t = T.tables(model)
    d0 = 4 * t.r + 3 + t.te
    sweeps = [ClassSweep(t, d_max, c >> 1, c & 1) for c in range(4)]
    add, cls = bottom_classes(t)
    flat_cls = cls.reshape(-1)
    groups = [np.flatnonzero(flat_cls == g) for g in range(16)]
    K = sweeps[0].K
    table = {str(lv["p"]): {} for lv in levels}
    ties = {str(lv["p"]): 0 for lv in levels}
    ds = []
    for d in range(d0 if d0 % 2 else d0 + 1, d_max + 1, 2):
        for sw in sweeps:
            sw.advance_to(d)
        Lc = longest_by_class(sweeps, add, groups, K)
        ds.append(d)
        for lv in levels:
            w0 = lv["interior"]
            row = {}
            for tau in TAUS:
                k, tt = least(gaps(Lc, d, tau, w0, w0 - lv["first"], w0 - lv["last_but_one"], w0 - lv["last"]), d)
                row[str(tau)] = k
                ties[str(lv["p"])] += int(bool(tt))
            table[str(lv["p"])][str(d)] = row
    ref = str(levels[0]["p"])
    out = {"model": model, "reference_noise": levels[0]["p"], "tolerance": TOL, "by_noise": table, "differences_from_reference": {}}
    for lv in levels:
        key = str(lv["p"])
        diff = {}
        for tau in TAUS:
            lst = [(d, table[ref][str(d)][str(tau)], table[key][str(d)][str(tau)]) for d in ds
                   if table[ref][str(d)][str(tau)] != table[key][str(d)][str(tau)]]
            diff[str(tau)] = lst
        out["differences_from_reference"][key] = diff
        print("%s, p = %s (end edges lighter by %.4f of the interior weight): (d, tau) with a near tie below the least number: %d; "
              "least number different from p = %s: %s"
              % (model, key, (lv["interior"] - lv["first"]) / lv["interior"], ties[key], ref,
                 "  ".join("tau=%s: %d of %d" % (k, len(v), len(ds)) for k, v in diff.items())), flush=True)
        for k, v in diff.items():
            if v:
                print("      tau=%s: first cases (d, at reference, here): %s" % (k, v[:6]))
    path = os.path.join(HERE, "trust_law_weights_results.json")
    prev = json.load(open(path, encoding="utf-8")) if os.path.isfile(path) else {}
    prev.setdefault(model, {})["other_noise_levels"] = out
    json.dump(prev, open(path, "w", encoding="utf-8"), indent=1)
    return 0


def main(argv):
    if argv and argv[0] == "law":
        return cmd_law(argv[1], int(argv[2]) if len(argv) > 2 else 101)
    if argv and argv[0] == "noise":
        return cmd_noise(argv[1], int(argv[2]) if len(argv) > 2 else 101)
    raise SystemExit("unknown command")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
