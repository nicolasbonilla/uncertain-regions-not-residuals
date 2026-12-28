#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
law.py -- from the finite tables to every distance (no network pass in this file).

Objects (syndrome picture, see scan.py):
  s_k = F_k xor F_{k+1}                  event of path detector k (k = 0..d-2) made by the faults F on the path
  delta_k = residual_k xor s_k           the pre-decoder's change of detector k
  R_0 = F_0 xor pre_L,  R_{k+1} = R_k xor residual_k        the string left (exact when the residual is on the path)

Three finite tables, each a function of a fixed number of syndrome bits (locality of the network, hypothesis H1):
  BULK   delta_k                      from s[k-4 .. k+5]      for 5 <= k <= d-7             (1024 entries)
  TOP    pre_L, delta_0..delta_4, ok  from s[0 .. 9]                                        (1024 entries)
  BOTTOM delta_{d-6}..delta_{d-2}, ok from s[d-10 .. d-2]                                   ( 512 entries)
'ok' = no residual event off the path next to that corner.  The lemma of the audit then gives: the pipeline is wrong
exactly when the string weighs more than half the path; with the matcher's weights at p = 0.006 (bulk edge 3.8710,
end edges 2.9860) that is: the string has at least (d + 1) / 2 edges (checked for every d by count_rule_holds).

min_failing(d) is an exact dynamic programme over all 2^d subsets of the path (state: last ten fault bits, the
current bit of the string, the number of string edges so far).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

import scan as S

BIG = 10 ** 6


def _bits(s):
    return [int(ch) for ch in s]


def attribution(off, d):
    """'top', 'bottom' or 'bulk' for one residual event off the path (kind, round, x, y)."""
    _kind, _rnd, x, y = off
    if min(x, y) <= 10:
        return "top"
    if max(x, y) >= 2 * d - 10:
        return "bottom"
    return "bulk"


class Tables(object):
    def __init__(self, rows, log=print):
        bulk, top, bot, cb = {}, {}, {}, {}
        top_off, bot_off = {}, {}                              # residual events off the path, per corner entry
        clash = {"bulk": 0, "top": 0, "bottom": 0, "c": 0, "c_vs_delta": 0}
        self.bulk_anomalies = 0
        for o in rows:
            d = o["d"]
            s, res = _bits(o["s"]), _bits(o["res"])
            where = [attribution(e, d) for e in o["off_path"]]
            self.bulk_anomalies += sum(1 for w in where if w == "bulk")
            lo, hi = S.bulk_range(d)
            for k in range(lo, hi + 1):
                key = o["s"][k - 4:k + 6]
                val = res[k] ^ s[k]
                if bulk.setdefault(key, val) != val:
                    clash["bulk"] += 1
            cc = _bits(o["c"])
            for n in range(5, d - 5):                          # path edge n, corrected or not: from s[n-4 .. n+4]
                key = o["s"][n - 4:n + 5]
                if cb.setdefault(key, cc[n]) != cc[n]:
                    clash["c"] += 1
            for k in range(5, d - 6):
                if (cc[k] ^ cc[k + 1]) != (res[k] ^ s[k]):
                    clash["c_vs_delta"] += 1
            if d >= 19:
                key = o["s"][0:10]
                val = (o["pre_L"],) + tuple(res[k] ^ s[k] for k in range(5)) + (int("top" not in where),)
                if top.setdefault(key, val) != val:
                    clash["top"] += 1
                ev = tuple(sorted(tuple(e) for e, w in zip(o["off_path"], where) if w == "top"))
                if top_off.setdefault(key, ev) != ev:
                    clash["top"] += 1
                key = o["s"][d - 10:d - 1]
                val = tuple(res[k] ^ s[k] for k in range(d - 6, d - 1)) + (int("bottom" not in where),)
                if bot.setdefault(key, val) != val:
                    clash["bottom"] += 1
                ev = tuple(sorted((e[0], e[1], e[2] - 2 * d, e[3] - 2 * d) for e, w in zip(o["off_path"], where) if w == "bottom"))
                if bot_off.setdefault(key, ev) != ev:
                    clash["bottom"] += 1
        self.bulk, self.top, self.bot, self.clash, self.cbulk = bulk, top, bot, clash, cb
        self.top_off, self.bot_off = top_off, bot_off
        log("path-edge table (edge n corrected, from s[n-4 .. n+4]): %d of 512 entries; contradictions %d; "
            "bulk detectors where delta_k differs from c_k xor c_{k+1}: %d" % (len(cb), clash["c"], clash["c_vs_delta"]))
        self.complete = (len(bulk) == 1024, len(top) == 1024, len(bot) == 512)
        log("tables: bulk %d of 1024, top %d of 1024, bottom %d of 512; contradictions bulk %d, top %d, bottom %d; "
            "residual events off the path away from both corners: %d"
            % (len(bulk), len(top), len(bot), clash["bulk"], clash["top"], clash["bottom"], self.bulk_anomalies))
        # arrays for the dynamic programme: index = the bits read as a binary number, oldest bit first
        self.D11 = np.full(2048, -1, dtype=np.int8)        # delta_k from the eleven fault bits F[k-4 .. k+6]
        self.S11 = np.zeros(2048, dtype=np.int8)           # s_k = F_k xor F_{k+1}
        for w in range(2048):
            f = [(w >> (10 - i)) & 1 for i in range(11)]
            sig = "".join(str(f[i] ^ f[i + 1]) for i in range(10))
            self.S11[w] = f[4] ^ f[5]
            if sig in bulk:
                self.D11[w] = bulk[sig]

    # ------------------------------------------------------------------
    def predict(self, F, weights=None):
        """Residual on the path, validity and string of a fault string F (list of 0/1), from the tables alone."""
        d = len(F)
        s = S.syndrome_of(F)
        ss = "".join(str(v) for v in s)
        t = self.top.get(ss[0:10])
        b = self.bot.get(ss[d - 10:d - 1])
        if t is None or b is None:
            return None
        delta = [0] * (d - 1)
        for k in range(5):
            delta[k] = t[1 + k]
        lo, hi = S.bulk_range(d)
        for k in range(lo, hi + 1):
            v = self.bulk.get(ss[k - 4:k + 6])
            if v is None:
                return None
            delta[k] = v
        for i, k in enumerate(range(d - 6, d - 1)):
            delta[k] = b[i]
        res = [s[k] ^ delta[k] for k in range(d - 1)]
        R = [int(F[0]) ^ t[0]]
        for k in range(d - 1):
            R.append(R[-1] ^ res[k])
        ok = bool(t[6] and b[5])
        out = {"res": "".join(str(v) for v in res), "path_only": ok, "R": "".join(str(v) for v in R), "n_R": sum(R),
               "pre_L": t[0],
               "off_path": [list(e) for e in self.top_off.get(ss[0:10], ())]
                           + [[e[0], e[1], e[2] + 2 * d, e[3] + 2 * d] for e in self.bot_off.get(ss[d - 10:d - 1], ())]}
        if weights is not None:
            wR = sum(w for w, r in zip(weights, R) if r)
            out["wrong"] = bool(wR > 0.5 * sum(weights)) if ok else None
        else:
            out["wrong"] = bool(sum(R) >= (d + 1) // 2) if ok else None
        return out

    # ------------------------------------------------------------------
    def min_failing(self, d, max_sets=20, interior_only=False):
        """Exact minimum number of faults on the path (all 2^d subsets with residual on the path) for which the
        string has at least (d + 1) / 2 edges; also, for each number of faults, the longest string reachable.
        interior_only: faults only on edges 11 .. d-11 (nothing of either corner table is used but its zero entry)."""
        need = (d + 1) // 2
        C = need + 1                                           # counts 0..need (need = 'need or more')
        # ---- top: all F[0..10]
        dp = np.full((1024, 2, C), BIG, dtype=np.int32)
        for w in range(2048):
            f = [(w >> (10 - i)) & 1 for i in range(11)]
            if interior_only and any(f):
                continue
            sig = "".join(str(f[i] ^ f[i + 1]) for i in range(10))
            t = (0, 0, 0, 0, 0, 0, 1) if interior_only else self.top[sig]         # quiet corner: no event within its reach
            if not t[6]:
                continue
            R = f[0] ^ t[0]
            cnt = R
            for k in range(5):
                R ^= f[k] ^ f[k + 1] ^ t[1 + k]
                cnt += R
            st = w & 1023                                      # F[1..10]
            c = min(cnt, need)
            cost = sum(f)
            if cost < dp[st, R, c]:
                dp[st, R, c] = cost
        layers = [dp]
        s_idx = np.arange(1024)
        # ---- bulk: read F_m for m = 11 .. d-1, which fixes detector k = m - 6
        for m in range(11, d):
            new = np.full((1024, 2, C), BIG, dtype=np.int32)
            allowed = (0,) if (interior_only and m > d - 11) else (0, 1)
            for b in allowed:
                w11 = (s_idx << 1) | b
                flip = (self.S11[w11] ^ self.D11[w11]).astype(np.int64)
                if (self.D11[w11] < 0).any():
                    raise AssertionError("the bulk table is incomplete")
                ns = w11 & 1023
                for Rb in (0, 1):
                    Rn = Rb ^ flip                             # per state
                    cur = dp[:, Rb, :] + b                     # (1024, C)
                    for rn in (0, 1):
                        sel = np.flatnonzero(Rn == rn)
                        if len(sel) == 0:
                            continue
                        src = cur[sel]
                        if rn:
                            sh = np.full_like(src, BIG)
                            sh[:, 1:] = src[:, :-1]
                            sh[:, need] = np.minimum(sh[:, need], src[:, need])
                            src = sh
                        np.minimum.at(new, (ns[sel], rn), src)
            dp = new
            if max_sets:
                layers.append(dp)
        # ---- bottom: detectors d-6 .. d-2 from the last ten fault bits
        best = np.full(C, BIG, dtype=np.int64)                 # by final count
        ends = {}
        for st in range(1024):
            f = [(st >> (9 - i)) & 1 for i in range(10)]       # F[d-10 .. d-1]
            if interior_only and any(f):
                continue
            sig = "".join(str(f[i] ^ f[i + 1]) for i in range(9))
            bt = (0, 0, 0, 0, 0, 1) if interior_only else self.bot[sig]
            if not bt[5]:
                continue
            for Rb in (0, 1):
                R = Rb
                add = 0
                for i in range(5):                             # detector k = d-6+i joins F[k], F[k+1] = f[4+i], f[5+i]
                    R ^= f[4 + i] ^ f[5 + i] ^ bt[i]
                    add += R
                col = dp[st, Rb, :]
                for c in np.flatnonzero(col < BIG):
                    cc = min(int(c) + add, need)
                    if col[c] < best[cc]:
                        best[cc] = col[c]
                    ends.setdefault(cc, []).append((int(col[c]), st, Rb, int(c)))
        w_star = int(best[need]) if best[need] < BIG else None
        # longest string for each number of faults
        longest = {}
        for cc in range(C):
            if best[cc] < BIG:
                for nf in range(int(best[cc]), d + 1):
                    longest[nf] = max(longest.get(nf, -1), cc)
        out = {"d": d, "need": need, "w_min": w_star, "interior_only": interior_only,
               "longest_string_by_faults": {int(k): int(v) for k, v in sorted(longest.items()) if k <= (w_star or d) + 1}}
        if w_star is not None and max_sets:
            out["sets"] = self._backtrack(d, layers, ends, need, need, w_star, max_sets, interior_only=interior_only)
            if w_star >= 1:
                c_prev = longest.get(w_star - 1, None)
                if c_prev is not None and c_prev >= 1:
                    out["near_misses"] = {"faults": w_star - 1, "string": int(c_prev),
                                          "sets": self._backtrack(d, layers, ends, c_prev, need, w_star - 1, max_sets,
                                                                  at_most=True, interior_only=interior_only)}
        return out

    def _backtrack(self, d, layers, ends, count, need, cost, max_sets, at_most=False, interior_only=False):
        """Fault strings with the given final count and cost (up to max_sets), rebuilt from the kept layers."""
        found = []
        seen = set()
        starts = [e for e in ends.get(count, []) if (e[0] <= cost if at_most else e[0] == cost)]
        starts.sort()
        for (v, st, Rb, c) in starts:
            stack = [(len(layers) - 1, st, Rb, c, v, [])]
            while stack and len(found) < max_sets:
                li, s, R, cc, val, tail = stack.pop()
                if li == 0:
                    for w in range(2048):
                        if (w & 1023) != s:
                            continue
                        f = [(w >> (10 - i)) & 1 for i in range(11)]
                        sig = "".join(str(f[i] ^ f[i + 1]) for i in range(10))
                        t = (0, 0, 0, 0, 0, 0, 1) if interior_only else self.top[sig]
                        if not t[6] or sum(f) != val:
                            continue
                        Rr = f[0] ^ t[0]
                        cnt = Rr
                        for k in range(5):
                            Rr ^= f[k] ^ f[k + 1] ^ t[1 + k]
                            cnt += Rr
                        if Rr == R and min(cnt, need) == cc:
                            full = f + tail
                            key = "".join(str(x) for x in full)
                            if key not in seen:
                                seen.add(key)
                                found.append(key)
                    continue
                b = s & 1
                prev = layers[li - 1]
                for hi in (0, 1):
                    ps = (s >> 1) | (hi << 9)
                    w11 = (ps << 1) | b
                    flip = int(self.S11[w11] ^ self.D11[w11])
                    pR = R ^ flip
                    cands = [cc - R] if cc < need else ([need - R, need] if R else [need])
                    for pc in sorted(set(cands)):
                        if 0 <= pc <= need and prev[ps, pR, pc] + b == val:
                            stack.append((li - 1, ps, pR, pc, val - b, [b] + tail))
            if len(found) >= max_sets:
                break
        return found


def count_rule_holds(d, weights):
    """True when 'string heavier than half the path' is the same as 'string of at least (d+1)/2 edges'."""
    e0, w, e1 = weights[0], weights[1], weights[-1]
    half = 0.5 * (e0 + e1 + w * (d - 2))
    for r in range(d - 1):
        for a in (0, 1):
            for b in (0, 1):
                if (w * r + e0 * a + e1 * b > half) != (r + a + b >= (d + 1) // 2):
                    return False
    return True


def check_against_records(tables, rows, log=print):
    """Every stored evaluation against the tables: residual on the path, validity, pipeline outcome."""
    n = bad_res = bad_ok = bad_wrong = n_valid = 0
    for o in rows:
        pr = tables.predict(_bits(o["F"]))
        if pr is None:
            continue
        n += 1
        bad_res += int(pr["res"] != o["res"])
        bad_ok += int(pr["path_only"] != o["path_only"])
        if o["path_only"] and pr["path_only"]:
            n_valid += 1
            bad_wrong += int(pr["wrong"] != o["wrong"])
    log("tables against %d stored evaluations: residual differs in %d; 'residual on the path' differs in %d; "
        "pipeline outcome differs in %d of %d with residual on the path" % (n, bad_res, bad_ok, bad_wrong, n_valid))
    return bad_res + bad_ok + bad_wrong


def max_ratio(tables, max_period=14):
    """(string edges) / (faults) for every fault pattern of period up to max_period, in the bulk, best first.
    For a periodic pattern far from both corners the string is F xor c, c_n = 1 when the pre-decoder corrects path
    edge n (table cbulk, read from the network's own decisions)."""
    rows = []
    for L in range(1, max_period + 1):
        for w in range(1, 1 << L):
            f = [(w >> i) & 1 for i in range(L)]
            if L > 1 and any(f[i:] + f[:i] < f for i in range(1, L)):
                continue                                         # one representative per rotation
            if any(L % q == 0 and f == f[:q] * (L // q) for q in range(1, L)):
                continue                                         # not a repetition of a shorter pattern
            sig = [f[i] ^ f[(i + 1) % L] for i in range(L)]
            c = [tables.cbulk["".join(str(sig[(n - 4 + j) % L]) for j in range(9))] for n in range(L)]
            R = [f[n] ^ c[n] for n in range(L)]
            rows.append((sum(R) / float(sum(f)), L, "".join(str(x) for x in f), "".join(str(x) for x in c),
                         "".join(str(x) for x in R), sum(R), sum(f)))
    rows.sort(key=lambda r: (-r[0], r[1]))
    return rows


def max_cycle_ratio(tables):
    """Exact largest (string edges) / (faults) over ALL periodic fault patterns in the bulk (any period).
    Graph: state = nine consecutive fault bits; reading one more bit fixes ten bits F[n-4 .. n+5], hence
    s[n-4 .. n+4], hence whether edge n is corrected, hence R_n = F_n xor c_n.  A periodic pattern is a cycle; its
    ratio is sum(R) / sum(F).  Found by bisection on lam with a positive-cycle test for the gain R - lam * F
    (Bellman-Ford), then read off as a fraction from a cycle that attains it.
    Returns (numerator, denominator, fault pattern of one period, string of one period)."""
    from fractions import Fraction
    n_state = 512
    src = np.repeat(np.arange(n_state), 2)
    bit = np.tile(np.array([0, 1]), n_state)
    w10 = (src << 1) | bit                                   # F[n-4 .. n+5], oldest first
    dst = w10 & 511
    Fc = (w10 >> 5) & 1                                      # F_n
    cc = np.zeros(1024, dtype=np.int64)
    for w in range(1024):
        f = [(w >> (9 - i)) & 1 for i in range(10)]
        cc[w] = tables.cbulk["".join(str(f[i] ^ f[i + 1]) for i in range(9))]
    Rn = Fc ^ cc

    def positive_cycle(lam):
        gain = Rn - lam * Fc
        dist = np.zeros(n_state)
        pred = np.full(n_state, -1, dtype=np.int64)
        last = -1
        for _ in range(n_state + 1):
            cand = dist[src] + gain
            new = dist.copy()
            order = np.argsort(cand)                          # the largest candidate of each destination wins
            new_best = np.full(n_state, -np.inf)
            new_best[dst[order]] = cand[order]
            arg = np.full(n_state, -1, dtype=np.int64)
            arg[dst[order]] = order
            upd = new_best > dist + 1e-12
            if not upd.any():
                return None
            new[upd] = new_best[upd]
            pred[upd] = arg[upd]
            dist = new
            last = int(np.flatnonzero(upd)[0])
        x = last
        for _ in range(n_state):
            x = int(src[pred[x]])
        cyc = []
        y = x
        while True:
            e = int(pred[y])
            cyc.append(e)
            y = int(src[e])
            if y == x:
                break
        cyc.reverse()
        return cyc

    lo, hi = 1.0, 4.0
    best = None
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        cyc = positive_cycle(mid)
        if cyc is None:
            hi = mid
        else:
            lo = mid
            best = cyc
    if best is None:
        return None
    num, den = int(Rn[best].sum()), int(Fc[best].sum())
    frac = Fraction(num, den)
    # the fraction must be the supremum: no cycle strictly better
    assert positive_cycle(float(frac) + 1e-9) is None, "a better cycle exists"
    return frac.numerator, frac.denominator, "".join(str(int(Fc[e])) for e in best), "".join(str(int(Rn[e])) for e in best)
