#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
law_r.py -- the pilot's law.py for a pre-decoder of any reach r (no network pass in this file).

r = number of cells the network sees on each side of a cell: 4 for the Fast model (receptive field 9), 6 for the
Accurate model (receptive field 13).  With r = 4 every table and every number of this file must be the same as the
pilot's law.py (test_law_r.py checks it).

Syndrome picture (faults F on the diagonal path, detector k = 0..d-2, s_k = F_k xor F_{k+1}):
  delta_k = residual_k xor s_k                               the pre-decoder's change of detector k
  R_0 = F_0 xor pre_L,  R_{k+1} = R_k xor residual_k        the string left (exact when the residual is on the path)

Finite tables (hypothesis H1, locality):
  BULK   delta_k                           from s[k-r .. k+r+1]      r+1 <= k <= d-r-3      (2^(2r+2) entries)
  EDGE   c_n (path edge n corrected)       from s[n-r .. n+r]        r+1 <= n <= d-r-2      (2^(2r+1) entries)
  TOP    pre_L, delta_0..delta_r, ok       from s[0 .. 2r+1]                                (2^(2r+2) entries)
  BOTTOM delta_{d-r-2}..delta_{d-2}, ok    from s[d-2r-2 .. d-2]                            (2^(2r+1) entries)
'ok' = no residual event off the path next to that corner.  No cell belongs to both corners when d >= 4r+3.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np

BIG = 10 ** 6


def _bits(s):
    return [int(ch) for ch in s]


def syndrome_of(F):
    return [int(F[k]) ^ int(F[k + 1]) for k in range(len(F) - 1)]


def attribution(off, d, r, te=0):
    """'top', 'bottom' or 'bulk' for one residual event off the path (kind, round, x, y)."""
    _kind, _rnd, x, y = off
    if min(x, y) <= 2 * r + 2 + 2 * te:
        return "top"
    if max(x, y) >= 2 * d - (2 * r + 2):
        return "bottom"
    return "bulk"


class Tables(object):
    def __init__(self, rows, r, log=print, exact_c=False, top_extra=0):
        """exact_c: read the path-edge table from the exact string (c = F xor R) of the strings whose residual lies
        on the path, instead of the recorded corrections on the path's data qubits (which exist for basis X only)."""
        self.r = r = int(r)
        self.te = te = int(top_extra)                          # the top corner reaches te detectors further (basis Z: 1)
        nb, ne = 2 * r + 2, 2 * r + 1                          # bits of a bulk window, of an edge window
        self.nb, self.ne = nb, ne
        bulk, top, bot, cb = {}, {}, {}, {}
        top_off, bot_off = {}, {}
        clash = {"bulk": 0, "top": 0, "bottom": 0, "c": 0, "c_vs_delta": 0}
        reads = {"bulk": 0, "top": 0, "bottom": 0}
        self.bulk_anomalies = 0
        for o in rows:
            d = o["d"]
            if d < 4 * r + 3 + te:
                continue
            s, res = _bits(o["s"]), _bits(o["res"])
            where = [attribution(e, d, r, te) for e in o["off_path"]]
            self.bulk_anomalies += sum(1 for w in where if w == "bulk")
            for k in range(r + 1 + te, d - r - 2):             # bulk detectors r+1+te .. d-r-3
                key = o["s"][k - r:k + r + 2]
                val = res[k] ^ s[k]
                reads["bulk"] += 1
                if bulk.setdefault(key, val) != val:
                    clash["bulk"] += 1
            if exact_c:
                cc = [int(a) ^ int(b) for a, b in zip(o["F"], o["R"])] if o["path_only"] else None
            else:
                cc = _bits(o["c"])
            if cc is not None:
                for n in range(r + 1 + te, d - r - 1):         # path edges r+1+te .. d-r-2
                    key = o["s"][n - r:n + r + 1]
                    if cb.setdefault(key, cc[n]) != cc[n]:
                        clash["c"] += 1
                for k in range(r + 1 + te, d - r - 2):
                    if (cc[k] ^ cc[k + 1]) != (res[k] ^ s[k]):
                        clash["c_vs_delta"] += 1
            key = o["s"][0:nb + te]
            val = (o["pre_L"],) + tuple(res[k] ^ s[k] for k in range(r + 1 + te)) + (int("top" not in where),)
            reads["top"] += 1
            if top.setdefault(key, val) != val:
                clash["top"] += 1
            ev = tuple(sorted(tuple(e) for e, w in zip(o["off_path"], where) if w == "top"))
            if top_off.setdefault(key, ev) != ev:
                clash["top"] += 1
            key = o["s"][d - nb:d - 1]
            val = tuple(res[k] ^ s[k] for k in range(d - r - 2, d - 1)) + (int("bottom" not in where),)
            reads["bottom"] += 1
            if bot.setdefault(key, val) != val:
                clash["bottom"] += 1
            ev = tuple(sorted((e[0], e[1], e[2] - 2 * d, e[3] - 2 * d) for e, w in zip(o["off_path"], where) if w == "bottom"))
            if bot_off.setdefault(key, ev) != ev:
                clash["bottom"] += 1
        self.bulk, self.top, self.bot, self.clash, self.cbulk = bulk, top, bot, clash, cb
        self.top_off, self.bot_off, self.reads = top_off, bot_off, reads
        self.sizes = {"bulk": 1 << nb, "c": 1 << ne, "top": 1 << (nb + te), "bottom": 1 << ne}
        self.complete = (len(bulk) == 1 << nb, len(top) == 1 << (nb + te), len(bot) == 1 << ne)
        log("reach r = %d.  path-edge table: %d of %d entries, contradictions %d; bulk detectors where delta_k differs "
            "from c_k xor c_{k+1}: %d" % (r, len(cb), 1 << ne, clash["c"], clash["c_vs_delta"]))
        log("tables: bulk %d of %d (%d readings), top %d of %d (%d readings), bottom %d of %d (%d readings); "
            "contradictions bulk %d, top %d, bottom %d; residual events off the path away from both corners: %d"
            % (len(bulk), 1 << nb, reads["bulk"], len(top), 1 << (nb + te), reads["top"], len(bot), 1 << ne, reads["bottom"],
               clash["bulk"], clash["top"], clash["bottom"], self.bulk_anomalies))
        # arrays for the dynamic programme: index = the 2r+3 fault bits F[k-r .. k+r+2] read as a number, oldest first
        nw = 1 << (nb + 1)
        w = np.arange(nw)
        sig = (w >> 1) ^ (w & ((1 << nb) - 1))                 # s bits of the window, oldest first, as a number
        self.S = (((w >> (nb - r)) ^ (w >> (nb - r - 1))) & 1).astype(np.int8)     # s_k = F_k xor F_{k+1}
        self.D = np.full(nw, -1, dtype=np.int8)
        if bulk:
            arr = np.full(1 << nb, -1, dtype=np.int8)
            for key, val in bulk.items():
                arr[int(key, 2)] = val
            self.D = arr[sig]

    # ------------------------------------------------------------------
    def predict(self, F, weights=None):
        """Residual on the path, validity and string of a fault string F (list of 0/1), from the tables alone."""
        r, nb, te = self.r, self.nb, self.te
        d = len(F)
        s = syndrome_of(F)
        ss = "".join(str(v) for v in s)
        t = self.top.get(ss[0:nb + te])
        b = self.bot.get(ss[d - nb:d - 1])
        if t is None or b is None:
            return None
        delta = [0] * (d - 1)
        for k in range(r + 1 + te):
            delta[k] = t[1 + k]
        for k in range(r + 1 + te, d - r - 2):
            v = self.bulk.get(ss[k - r:k + r + 2])
            if v is None:
                return None
            delta[k] = v
        for i, k in enumerate(range(d - r - 2, d - 1)):
            delta[k] = b[i]
        res = [s[k] ^ delta[k] for k in range(d - 1)]
        R = [int(F[0]) ^ t[0]]
        for k in range(d - 1):
            R.append(R[-1] ^ res[k])
        ok = bool(t[r + 2 + te] and b[r + 1])
        out = {"res": "".join(str(v) for v in res), "path_only": ok, "R": "".join(str(v) for v in R), "n_R": sum(R),
               "pre_L": t[0],
               "off_path": [list(e) for e in self.top_off.get(ss[0:nb + te], ())]
                           + [[e[0], e[1], e[2] + 2 * d, e[3] + 2 * d] for e in self.bot_off.get(ss[d - nb:d - 1], ())]}
        if weights is not None:
            wR = sum(w for w, x in zip(weights, R) if x)
            out["wrong"] = bool(wR > 0.5 * sum(weights)) if ok else None
        else:
            out["wrong"] = bool(sum(R) >= (d + 1) // 2) if ok else None
        return out

    # ------------------------------------------------------------------
    def _top_entry(self, w, interior_only):
        """(R after the top corner, string edges so far) for the 2r+3 fault bits w = F[0 .. 2r+2]; None if not valid."""
        r, nb, te = self.r, self.nb, self.te
        f = [(w >> (nb + te - i)) & 1 for i in range(nb + 1 + te)]
        if interior_only:
            if any(f):
                return None
            t = (0,) * (r + 2 + te) + (1,)                     # quiet corner
        else:
            t = self.top["".join(str(f[i] ^ f[i + 1]) for i in range(nb + te))]
        if not t[r + 2 + te]:
            return None
        R = f[0] ^ t[0]
        cnt = R
        for k in range(r + 1 + te):
            R ^= f[k] ^ f[k + 1] ^ t[1 + k]
            cnt += R
        return R, cnt, sum(f)

    def _bottom_entry(self, st, interior_only):
        """per starting string bit: (R flips list) for the last 2r+2 fault bits st = F[d-2r-2 .. d-1]; None if not valid."""
        r, nb = self.r, self.nb
        f = [(st >> (nb - 1 - i)) & 1 for i in range(nb)]
        if interior_only:
            if any(f):
                return None
            bt = (0,) * (r + 1) + (1,)
        else:
            bt = self.bot["".join(str(f[i] ^ f[i + 1]) for i in range(nb - 1))]
        if not bt[r + 1]:
            return None
        return [f[r + i] ^ f[r + 1 + i] ^ bt[i] for i in range(r + 1)]

    def min_failing(self, d, max_sets=20, interior_only=False):
        """Exact minimum number of faults on the path (all 2^d subsets whose residual stays on the path) for which the
        string has at least (d + 1) / 2 edges; and, for each number of faults, the longest string reachable.
        interior_only: faults only on edges 2r+3 .. d-(2r+3)."""
        r, nb, te = self.r, self.nb, self.te
        if d < 4 * r + 3 + te:
            raise ValueError("d = %d is below 4r + 3 + %d" % (d, te))
        if (self.D < 0).any():
            raise AssertionError("the bulk table is incomplete")
        need = (d + 1) // 2
        C = need + 1                                           # counts 0..need (need = 'need or more')
        NS, L = 1 << nb, 1 << (nb - 1)
        dp = np.full((NS, 2, C), BIG, dtype=np.int32)
        for w in range(1 << (nb + 1 + te)):
            e = self._top_entry(w, interior_only)
            if e is None:
                continue
            R, cnt, cost = e
            st, c = w & (NS - 1), min(cnt, need)
            if cost < dp[st, R, c]:
                dp[st, R, c] = cost
        layers = [dp] if max_sets else None
        low = np.arange(L)
        for m in range(nb + 1 + te, d):                        # read F_m; fixes detector k = m - r - 2
            dp4 = dp.reshape(2, L, 2, C)
            new4 = np.full((L, 2, 2, C), BIG, dtype=np.int32)
            allowed = (0,) if (interior_only and m > d - (nb + 1)) else (0, 1)
            for b in allowed:
                for hi in (0, 1):
                    w = (((hi * L) + low) << 1) | b
                    flip = (self.S[w] ^ self.D[w]).astype(np.int64)
                    for Rb in (0, 1):
                        src = dp4[hi, :, Rb, :] + b
                        rn = (Rb ^ flip)[:, None]
                        sh = np.full_like(src, BIG)
                        sh[:, 1:] = src[:, :-1]
                        sh[:, need] = np.minimum(sh[:, need], src[:, need])
                        np.minimum(new4[:, b, 0, :], np.where(rn == 0, src, BIG), out=new4[:, b, 0, :])
                        np.minimum(new4[:, b, 1, :], np.where(rn == 1, sh, BIG), out=new4[:, b, 1, :])
            dp = np.minimum(new4.reshape(NS, 2, C), BIG)
            if max_sets:
                layers.append(dp)
        # ---- bottom corner
        best = np.full(C, BIG, dtype=np.int64)
        tail = {}
        idx0 = np.arange(C)
        for st in range(NS):
            fl = self._bottom_entry(st, interior_only)
            if fl is None:
                continue
            for Rb in (0, 1):
                R, add = Rb, 0
                for x in fl:
                    R ^= x
                    add += R
                tail[(st, Rb)] = add
                np.minimum.at(best, np.minimum(idx0 + add, need), dp[st, Rb, :])
        w_star = int(best[need]) if best[need] < BIG else None
        longest = {}
        for cc in range(C):
            if best[cc] < BIG:
                for nf in range(int(best[cc]), d + 1):
                    longest[nf] = max(longest.get(nf, -1), cc)
        out = {"d": d, "r": r, "need": need, "w_min": w_star, "interior_only": interior_only,
               "longest_string_by_faults": {int(k): int(v) for k, v in sorted(longest.items()) if k <= (w_star or d) + 1}}
        if w_star is not None and max_sets:
            out["sets"] = self._backtrack(d, layers, tail, need, need, w_star, max_sets, False, interior_only)
            c_prev = longest.get(w_star - 1, None)
            if c_prev is not None and c_prev >= 1:
                out["near_misses"] = {"faults": w_star - 1, "string": int(c_prev),
                                      "sets": self._backtrack(d, layers, tail, c_prev, need, w_star - 1, max_sets, True,
                                                              interior_only)}
        return out

    def _backtrack(self, d, layers, tail, count, need, cost, max_sets, at_most, interior_only):
        """Fault strings with the given final count and cost (up to max_sets), rebuilt from the kept layers."""
        nb = self.nb
        NS = 1 << nb
        last = layers[-1]
        starts = []
        for (st, Rb), add in tail.items():
            col = last[st, Rb, :]
            for c in np.flatnonzero(col <= cost if at_most else col == cost):
                if min(int(c) + add, need) == count:
                    starts.append((int(col[c]), st, Rb, int(c)))
        starts.sort()
        found, seen = [], set()
        for (v, st, Rb, c) in starts:
            stack = [(len(layers) - 1, st, Rb, c, v, [])]
            while stack and len(found) < max_sets:
                li, s, R, cc, val, tl = stack.pop()
                if li == 0:
                    te = self.te
                    for hi in range(1 << (1 + te)):
                        w = (hi << nb) | s
                        e = self._top_entry(w, interior_only)
                        if e is None or e[2] != val or e[0] != R or min(e[1], need) != cc:
                            continue
                        full = [(w >> (nb + te - i)) & 1 for i in range(nb + 1 + te)] + tl
                        key = "".join(str(x) for x in full)
                        if key not in seen:
                            seen.add(key)
                            found.append(key)
                    continue
                b = s & 1
                prev = layers[li - 1]
                for hi in (0, 1):
                    ps = (s >> 1) | (hi << (nb - 1))
                    w = (ps << 1) | b
                    pR = R ^ int(self.S[w] ^ self.D[w])
                    cands = [cc - R] if cc < need else ([need - R, need] if R else [need])
                    for pc in sorted(set(cands)):
                        if 0 <= pc <= need and prev[ps, pR, pc] + b == val:
                            stack.append((li - 1, ps, pR, pc, val - b, [b] + tl))
            if len(found) >= max_sets:
                break
        return found

    # ------------------------------------------------------------------
    def edge_table_from_bulk(self):
        """c(w) for every (2r+1)-bit window from the bulk table alone: delta_k = c_k xor c_{k+1} and c = 0 on the
        empty window, summed towards the old side and towards the new side.  Returns (table or None, windows where
        the two sums differ).  The two sums agree exactly when the corrections on the path have no net boundary."""
        if len(self.bulk) != 1 << self.nb:
            return None, None
        ne = self.ne
        out, differ = {}, 0
        for w in range(1 << ne):
            bits = format(w, "0%db" % ne)
            left = 0
            for j in range(ne):                                  # windows sliding off to the new side: s[n+j-r .. n+j+r+1]
                left ^= self.bulk[(bits[j:] + "0" * (j + 1))]
            right = 0
            for j in range(ne):                                  # windows sliding off to the old side
                right ^= self.bulk[("0" * (j + 1) + bits[:ne - j])]
            out[bits] = right
            differ += int(left != right)
        return out, differ

    def edge_arrays(self):
        """Edges of the pattern graph: state = 2r+1 consecutive fault bits; one more bit fixes F[n-r .. n+r+1], hence
        s[n-r .. n+r], hence c_n and R_n = F_n xor c_n.  Returns src, dst, F_n, R_n (one entry per edge)."""
        r, ne = self.r, self.ne
        n_state = 1 << ne
        if len(self.cbulk) != n_state:
            raise AssertionError("the path-edge table is incomplete")
        w = np.arange(2 * n_state)                               # F[n-r .. n+r+1], oldest first
        sig = (w >> 1) ^ (w & (n_state - 1))
        carr = np.zeros(n_state, dtype=np.int64)
        for key, val in self.cbulk.items():
            carr[int(key, 2)] = val
        Fc = (w >> (r + 1)) & 1
        return w >> 1, w & (n_state - 1), Fc, Fc ^ carr[sig]

    def max_cycle_ratio(self, log=None):
        """Exact largest (string edges) / (faults) over ALL periodic fault patterns in the bulk (any period): the
        largest ratio of a cycle of the pattern graph.  Bisection on lam with a positive-cycle test for the gain
        R - lam * F, then the fraction is read off a cycle that attains it and checked to be the supremum.
        Returns (numerator, denominator, fault pattern of one period, string of one period)."""
        src, dst, Fc, Rn = self.edge_arrays()
        n_state = 1 << self.ne
        order_dst = np.argsort(dst, kind="stable")              # the two edges into each state are adjacent
        e_a, e_b = order_dst[0::2], order_dst[1::2]
        assert (dst[e_a] == np.arange(n_state)).all() and (dst[e_b] == np.arange(n_state)).all()

        def positive_cycle(lam):
            gain = Rn - lam * Fc
            dist = np.zeros(n_state)
            pred = np.full(n_state, -1, dtype=np.int64)
            upd = None
            for it in range(n_state + 1):
                ca, cb = dist[src[e_a]] + gain[e_a], dist[src[e_b]] + gain[e_b]
                take_b = cb > ca
                cand = np.where(take_b, cb, ca)
                arg = np.where(take_b, e_b, e_a)
                upd = cand > dist + 1e-12
                if not upd.any():
                    return None
                dist = np.where(upd, cand, dist)
                pred = np.where(upd, arg, pred)
                if it % 64 == 63:                               # a cycle among the predecessors is a positive cycle
                    cyc = self._pred_cycle(pred, src, n_state)
                    if cyc is not None and float(gain[cyc].sum()) > 1e-9:
                        return cyc
            cyc = self._pred_cycle(pred, src, n_state)
            if cyc is None:
                raise AssertionError("updates after n rounds but no cycle among the predecessors")
            return cyc

        lo, hi, best = 1.0, 4.0, None
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            cyc = positive_cycle(mid)
            if cyc is None:
                hi = mid
            else:
                lo, best = mid, cyc
                ratio = Rn[cyc].sum() / float(Fc[cyc].sum())
                lo = max(lo, ratio - 1e-12)
                if log:
                    log("  cycle of period %d with ratio %d/%d" % (len(cyc), Rn[cyc].sum(), Fc[cyc].sum()))
        if best is None:
            return None
        frac = Fraction(int(Rn[best].sum()), int(Fc[best].sum()))
        assert positive_cycle(float(frac) + 1e-9) is None, "a better cycle exists"
        return frac.numerator, frac.denominator, "".join(str(int(Fc[e])) for e in best), "".join(str(int(Rn[e])) for e in best)

    @staticmethod
    def _pred_cycle(pred, src, n_state):
        """One cycle of the predecessor graph (list of edges in order), or None."""
        color = np.zeros(n_state, dtype=np.int8)
        for start in range(n_state):
            if color[start] or pred[start] < 0:
                continue
            path, x = [], start
            while color[x] == 0 and pred[x] >= 0:
                color[x] = 1
                path.append(x)
                x = int(src[pred[x]])
            if color[x] == 1 and x in path:
                cyc, y = [], x
                while True:
                    e = int(pred[y])
                    cyc.append(e)
                    y = int(src[e])
                    if y == x:
                        break
                cyc.reverse()
                for p in path:
                    color[p] = 2
                return cyc
            for p in path:
                color[p] = 2
        return None


def count_rule_holds(d, weights):
    """True when 'string heavier than half the path' is the same as 'string of at least (d+1)/2 edges', for EVERY
    subset of the path (subsets are grouped by how many edges of each distinct weight they hold)."""
    import itertools
    from collections import Counter
    classes = sorted(Counter(round(float(w), 9) for w in weights).items())
    half, need = 0.5 * float(sum(float(w) for w in weights)), (d + 1) // 2
    for counts in itertools.product(*[range(c + 1) for _w, c in classes]):
        heavy = sum(w * k for (w, _c), k in zip(classes, counts)) > half
        if heavy != (sum(counts) >= need):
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
