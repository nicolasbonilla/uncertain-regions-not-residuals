#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
optimal_rule.py -- how much distance must ANY local pre-decoder lose?  (abstract chain; no network, no circuit)

Model.  Faults F on the edges n of a line; detector k sits between edges k and k+1, event s_k = F_k xor F_{k+1}.
A local rule with FINAL decisions corrects edge n when f(s[n-a .. n+b-1]) = 1 (a detectors on one side of the edge,
b on the other, W = a + b bits).  String left: R_n = F_n xor c_n.  Amplification of a rule:

    rho(f) = sup over periodic fault patterns of  |R| / |F|          (exact: largest cycle ratio of a shift graph)

so that pre-decoder + matching fails on a straight path of length d with about d / (2 rho) faults.

Requirements on f (nothing else is assumed):
  H0  f = 0 on the empty window;
  H1  an isolated single fault is corrected and nothing else is touched: a window that shows only the events of ONE
      fault gives 1 when that fault is the centre edge and 0 otherwise.

    python optimal_rule.py a b [a b ...]        rho*(a, b) = min over all such rules, by bounds that meet
    python optimal_rule.py check                the same by plain enumeration of every rule, small windows

Lower bound: an integer programme over the free entries of f against a list of patterns (each pattern is one linear
inequality in the entries).  Upper bound: the exact rho of the rule the programme returns; its worst pattern joins
the list.  The loop stops when both meet.
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import time
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


class Chain(object):
    def __init__(self, a, b):
        self.a, self.b, self.W = a, b, a + b
        W = self.W
        self.n_state = 1 << W
        w = np.arange(2 << W)                                  # F[n-a .. n+b], oldest first
        self.sig = (w >> 1) ^ (w & (self.n_state - 1))         # s[n-a .. n+b-1], oldest first
        self.src, self.dst = w >> 1, w & (self.n_state - 1)
        self.Fc = (w >> b) & 1                                 # F_n
        order = np.argsort(self.dst, kind="stable")
        self.e_a, self.e_b = order[0::2], order[1::2]
        # entries fixed by H0 and H1
        fixed = {0: 0}
        bit = lambda i: 1 << (W - 1 - i)                       # window index i (0 = oldest)
        for i in range(W - 1):
            fixed[bit(i) | bit(i + 1)] = int(i == a - 1)
        fixed[bit(0)] = 0                                      # a fault just outside the window on the old side
        fixed[bit(W - 1)] = 0                                  # ... and on the new side
        if W == 1:
            raise ValueError("window too small")
        self.fixed = fixed
        self.free = [x for x in range(self.n_state) if x not in fixed]

    def rule(self, free_values):
        f = np.zeros(self.n_state, dtype=np.int64)
        for k, v in self.fixed.items():
            f[k] = v
        f[self.free] = np.asarray(free_values, dtype=np.int64)
        return f

    # ------------------------------------------------------------------
    def _pred_cycle(self, pred):
        color = np.zeros(self.n_state, dtype=np.int8)
        src = self.src
        for start in range(self.n_state):
            if color[start] or pred[start] < 0:
                continue
            path, x = [], start
            while color[x] == 0 and pred[x] >= 0:
                color[x] = 1
                path.append(x)
                x = int(src[pred[x]])
            if color[x] == 1:
                cyc, y = [], x
                while True:
                    e = int(pred[y])
                    cyc.append(e)
                    y = int(src[e])
                    if y == x:
                        break
                cyc.reverse()
                return cyc
            for p in path:
                color[p] = 2
        return None

    def _positive_cycle(self, gain):
        n = self.n_state
        dist = np.zeros(n)
        pred = np.full(n, -1, dtype=np.int64)
        sa, sb = self.src[self.e_a], self.src[self.e_b]
        ga, gb = gain[self.e_a], gain[self.e_b]
        for it in range(n + 1):
            ca, cb = dist[sa] + ga, dist[sb] + gb
            tb = cb > ca
            cand = np.where(tb, cb, ca)
            upd = cand > dist + 1e-12
            if not upd.any():
                return None
            dist = np.where(upd, cand, dist)
            pred = np.where(upd, np.where(tb, self.e_b, self.e_a), pred)
            if it % 16 == 15 or it == n:
                cyc = self._pred_cycle(pred)
                if cyc is not None and float(gain[cyc].sum()) > 1e-9:
                    return cyc
        raise AssertionError("updates after n rounds but no positive cycle among the predecessors")

    def rho(self, f):
        """Exact largest |R| / |F| of the rule f (array over windows).  Returns (Fraction, fault pattern, string)."""
        Rn = self.Fc ^ f[self.sig]
        lo, hi, best = 0.5, float(self.n_state + 1), None
        for _ in range(200):
            if hi - lo < 1e-11:
                break
            mid = 0.5 * (lo + hi)
            cyc = self._positive_cycle(Rn - mid * self.Fc)
            if cyc is None:
                hi = mid
            else:
                best = cyc
                lo = max(mid, Rn[cyc].sum() / float(self.Fc[cyc].sum()) - 1e-13)
        frac = Fraction(int(Rn[best].sum()), int(self.Fc[best].sum()))
        assert self._positive_cycle(Rn - (float(frac) + 1e-9) * self.Fc) is None, "a better cycle exists"
        return frac, "".join(str(int(self.Fc[e])) for e in best), "".join(str(int(Rn[e])) for e in best)

    # ------------------------------------------------------------------
    def windows_of(self, F):
        """Windows (as numbers) at every position of the periodic fault pattern F (string of 0/1)."""
        T, a, b = len(F), self.a, self.b
        bits = [int(ch) for ch in F]
        s = [bits[k] ^ bits[(k + 1) % T] for k in range(T)]
        out = []
        for n in range(T):
            x = 0
            for j in range(-a, b):
                x = (x << 1) | s[(n + j) % T]
            out.append(x)
        return out

    def ratio(self, f, F):
        ws = self.windows_of(F)
        R = [int(ch) ^ int(f[w]) for ch, w in zip(F, ws)]
        return Fraction(sum(R), sum(int(ch) for ch in F)), "".join(str(x) for x in R)

    def optimum(self, log=print, max_iter=400, max_seconds=None):
        """rho*(a, b) by lower and upper bounds that meet.  Returns a dict with the rule and the patterns used."""
        from scipy.optimize import LinearConstraint, Bounds, milp
        from scipy.sparse import lil_matrix
        nv = self.n_state + 1                                    # entries of f, then lambda
        lb = np.zeros(nv)
        ub = np.ones(nv)
        for k, v in self.fixed.items():
            lb[k] = ub[k] = v
        lb[-1], ub[-1] = 1.0, float(self.n_state + 1)
        integrality = np.ones(nv)
        integrality[-1] = 0
        patterns = []
        seen = set()

        def canon(F):
            return min(F[i:] + F[:i] for i in range(len(F)))

        def add(F):
            F = canon(F)
            if F in seen or "1" not in F:
                return
            seen.add(F)
            patterns.append(F)

        W = self.W
        for L in range(1, 2 * W + 2):
            add("1" * L + "0")
            add("0" * L + "1")
        best_upper, best_rule, best_pat = None, None, None
        t0 = time.time()
        for it in range(max_iter):
            A = lil_matrix((len(patterns), nv))
            rhs = np.zeros(len(patterns))
            for i, F in enumerate(patterns):
                nf = F.count("1")
                for ch, w in zip(F, self.windows_of(F)):
                    A[i, w] += (-1.0 if ch == "1" else 1.0)
                A[i, nv - 1] = -float(nf)
                rhs[i] = -float(nf)
            con = LinearConstraint(A.tocsr(), -np.inf, rhs)
            c = np.zeros(nv)
            c[-1] = 1.0
            r1 = milp(c, constraints=con, integrality=integrality, bounds=Bounds(lb, ub))
            if not r1.success:
                raise RuntimeError("integer programme failed: %s" % r1.message)
            lam = float(r1.x[-1])
            ub2 = ub.copy()
            ub2[-1] = lam + 1e-7
            c2 = np.ones(nv)
            c2[-1] = 0.0
            r2 = milp(c2, constraints=con, integrality=integrality, bounds=Bounds(lb, ub2))
            x = r2.x if r2.success else r1.x
            f = np.rint(x[:-1]).astype(np.int64)
            frac, F, R = self.rho(f)
            if best_upper is None or frac < best_upper:
                best_upper, best_rule, best_pat = frac, f.copy(), (F, R)
            log("  round %3d: %d patterns; lower bound %.6f; rule found has rho = %s = %.6f (worst pattern period %d); best rule so far %s; %.0f s"
                % (it + 1, len(patterns), lam, frac, float(frac), len(F), best_upper, time.time() - t0))
            if float(best_upper) <= lam + 1e-7:
                break
            if max_seconds is not None and time.time() - t0 > max_seconds:
                log("  time limit reached: bounds have not met")
                break
            add(F)
            add("".join("1" if ch == "0" else "0" for ch in F))
        low = Fraction(lam).limit_denominator(4 * self.n_state)
        return {"a": self.a, "b": self.b, "W": self.W, "free_entries": len(self.free), "rounds": it + 1,
                "lower_bound_float": lam, "lower_bound_fraction": str(low), "upper_bound": str(best_upper),
                "met": bool(float(best_upper) <= lam + 1e-7),
                "rule_ones": [format(int(w), "0%db" % self.W) for w in np.flatnonzero(best_rule)],
                "worst_pattern_of_rule": {"faults": best_pat[0], "string": best_pat[1]},
                "patterns": patterns, "trivial_bound": str(Fraction(self.W + 1, self.W)), "seconds": time.time() - t0}


def check(log=print):
    """Plain enumeration of every rule for the windows where that is possible, against optimum()."""
    bad = 0
    for (a, b) in ((1, 1), (1, 2), (2, 1), (2, 2)):
        ch = Chain(a, b)
        best, count, arg = None, 0, None
        for vals in itertools.product((0, 1), repeat=len(ch.free)):
            frac, F, R = ch.rho(ch.rule(vals))
            if best is None or frac < best:
                best, count, arg = frac, 1, (vals, F, R)
            elif frac == best:
                count += 1
        opt = ch.optimum(log=lambda *_a: None)
        ok = opt["met"] and Fraction(opt["upper_bound"]) == best
        bad += int(not ok)
        log("a=%d b=%d: %d rules enumerated; smallest rho = %s, reached by %d rules (worst pattern of one of them: faults %s, string %s); "
            "bounds method gives %s in %d rounds: %s" % (a, b, 2 ** len(ch.free), best, count, arg[1], arg[2], opt["upper_bound"],
                                                         opt["rounds"], "SAME" if ok else "DIFFERENT"))
    return bad


def main(argv):
    if argv and argv[0] == "check":
        return 1 if check() else 0
    out = {}
    pairs = [(int(argv[i]), int(argv[i + 1])) for i in range(0, len(argv), 2)]
    for (a, b) in pairs:
        ch = Chain(a, b)
        print("window a=%d b=%d (W=%d): %d free entries" % (a, b, ch.W, len(ch.free)), flush=True)
        res = ch.optimum(log=lambda t: print(t, flush=True))
        out["%d,%d" % (a, b)] = res
        print("  RESULT a=%d b=%d: lower bound %s, best rule %s, met %s; bound from single-fault look-alikes (W+1)/W = %s; "
              "rule corrects %d of %d windows" % (a, b, res["lower_bound_fraction"], res["upper_bound"], res["met"],
                                                  res["trivial_bound"], len(res["rule_ones"]), ch.n_state), flush=True)
        path = os.path.join(HERE, "optimal_rule_results.json")
        old = json.load(open(path, encoding="utf-8")) if os.path.isfile(path) else {}
        old.update(out)
        json.dump(old, open(path, "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
