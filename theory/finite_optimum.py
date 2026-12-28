#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
finite_optimum.py -- how much of the loss at practical distances is forced by the field of view of a committing local
rule?  Line model, equal weights, no network.

A path of d edges 0 .. d-1 with detectors 0 .. d-2 (detector k between edges k and k+1).  The decision c_n on edge n
sees the detectors n-a .. n+b-1 that exist (Fast a = 4, b = 5; Accurate a = 6, b = 7).  Tables: one per CLASS (number of
detectors missing on the old side, number missing on the new side), the same for every edge of the class.
String left R = F xor c.  Commit, then match, is wrong on F (at most (d-1)/2 faults) exactly when |R| >= (d+1)/2.

    m(rule, d) = fewest faults with |R| >= (d + 1)/2              exact, dynamic programme over the last W faults

    python finite_optimum.py explicit a b k D1 D2 ...      m of explicit rules of level k
    python finite_optimum.py network fast|accurate D ...   m of the released table, equal weights (control: law_r.py)
    python finite_optimum.py best a b k D [--seconds S] [--cut strict|free|network:fast|network:accurate] [--start T]
                                                           largest m over ALL rules of level k (integer programme)
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
BIG = 10 ** 6
OUTDIR = os.path.join(HERE, "finite_optimum_out")


class Path(object):
    """Geometry of a path of d edges seen by a rule with a detectors on the old side and b on the new side."""

    def __init__(self, a, b, d):
        self.a, self.b, self.d, self.W = a, b, d, a + b
        self.cls = []
        for n in range(d):
            lo, hi = max(0, n - a), min(d - 2, n + b - 1)
            self.cls.append((lo - (n - a), (n + b - 1) - hi))
        self.classes = sorted(set(self.cls))
        self.bits = {c: self.W - c[0] - c[1] for c in self.classes}
        self.offset, tot = {}, 0
        for c in self.classes:
            self.offset[c] = tot
            tot += 1 << self.bits[c]
        self.size = tot
        # index arrays: x = the W + 1 fault bits F[n-a .. n+b], oldest first (bits outside the path are 0)
        W = self.W
        x = np.arange(2 << W)
        self.sig = (x >> 1) ^ (x & ((1 << W) - 1))                    # events n-a .. n+b-1, oldest first
        self.Fc = (x >> b) & 1
        self.idx = {}
        for c in self.classes:
            L, R = c
            v = (self.sig >> R) & ((1 << self.bits[c]) - 1)           # drop the R newest events and the L oldest
            self.idx[c] = self.offset[c] + v

    def explanations(self, c):
        """for every visible window of class c: faults of the explanation with the decided edge, and of the other."""
        L, R = c
        M = self.bits[c] + 1                                           # visible edges
        pos = (self.b - R)                                             # decided edge: bits newer than it that are visible
        w1 = np.full(1 << self.bits[c], -1)
        w0 = np.full(1 << self.bits[c], -1)
        for y in range(1 << M):
            s = (y >> 1) ^ (y & ((1 << (M - 1)) - 1))
            n = bin(y).count("1")
            if (y >> pos) & 1:
                w1[s] = n
            else:
                w0[s] = n
        assert (w1 >= 0).all() and (w0 >= 0).all() and ((w1 + w0) == M).all()
        return w1, w0

    # ------------------------------------------------------------------
    def windows_of(self, F):
        """entry numbers (one per edge) read by the fault string F (list of 0/1)."""
        a, b, d = self.a, self.b, self.d
        out = []
        for n in range(d):
            x = 0
            for j in range(n - a, n + b + 1):
                x = (x << 1) | (F[j] if 0 <= j < d else 0)
            out.append(int(self.idx[self.cls[n]][x]))
        return out

    def left(self, f, F):
        return [int(F[n]) ^ int(f[w]) for n, w in enumerate(self.windows_of(F))]

    def fewest(self, f, limit=None, many=0):
        """Fewest faults with |R| >= (d+1)/2 and one such set (and up to 'many' more sets below 'limit' faults)."""
        a, b, d, W = self.a, self.b, self.d, self.W
        need = (d + 1) // 2
        NS = 1 << W                                                    # state = the last W fault bits
        C = need + 1
        dp = np.full((NS, C), BIG, dtype=np.int32)
        dp[0, 0] = 0
        back = []
        low = NS >> 1
        for m in range(d + b):                                         # read F_m (0 beyond the path), decide edge m - b
            n = m - b
            new = np.full((NS, C), BIG, dtype=np.int32)
            par = np.zeros((NS, C), dtype=np.int64)                    # packed parent: state * C + count
            for bit in ((0, 1) if m < d else (0,)):
                for hi in (0, 1):
                    st = hi * low + np.arange(low)                     # old state (W bits)
                    x = (st << 1) | bit                                # W + 1 bits
                    dst = x & (NS - 1)
                    src = dp[st] + bit
                    if n >= 0:
                        r = self.Fc[x] ^ f[self.idx[self.cls[n]][x]]
                    else:
                        r = np.zeros(low, dtype=np.int64)
                    one = r == 1
                    sh = np.full_like(src, BIG)
                    p = np.tile(np.arange(C), (low, 1))
                    q = p.copy()
                    sh[~one] = src[~one]
                    if one.any():
                        s1 = src[one]
                        t = np.full_like(s1, BIG)
                        t[:, 1:] = s1[:, :-1]
                        t[:, need] = np.minimum(s1[:, need - 1], s1[:, need])
                        sh[one] = t
                        qq = np.tile(np.arange(C) - 1, (int(one.sum()), 1))
                        qq[:, need] = np.where(s1[:, need] <= s1[:, need - 1], need, need - 1)
                        qq[:, 0] = 0
                        q[one] = qq
                    better = sh < new[dst]
                    new[dst] = np.where(better, sh, new[dst])
                    par[dst] = np.where(better, st[:, None] * C + q, par[dst])
            dp = new
            back.append(par)
        ends = dp[:, need]
        best = int(ends.min())
        if best >= BIG:
            return None, []
        order = np.argsort(ends, kind="stable")
        sets = []
        for e in order[: max(1, many)]:
            if ends[e] >= BIG or (limit is not None and ends[e] >= limit and sets):
                break
            F, st, c = [0] * (d + b), int(e), need
            for m in range(d + b - 1, -1, -1):
                F[m] = st & 1
                pst, pc = divmod(int(back[m][st, c]), C)
                st, c = pst, pc
            sets.append(F[:d])
        return best, sets

    # ------------------------------------------------------------------
    def level_entries(self, k, cut_from=None):
        """entries fixed by 'cleans level k'; cut_from = a rule (array): on cut windows only where that rule does so."""
        fixed = {}
        for c in self.classes:
            w1, w0 = self.explanations(c)
            for s in range(1 << self.bits[c]):
                if w1[s] != w0[s] and min(w1[s], w0[s]) <= k:
                    v = int(w1[s] < w0[s])
                    e = self.offset[c] + s
                    if c != (0, 0) and cut_from is not None and int(cut_from[e]) != v:
                        continue                                   # cut_from = -1 everywhere: no requirement on cut windows
                    fixed[e] = v
        return fixed

    def explicit(self, k, crowded="nothing", margin=None):
        """level-k rule; crowded windows: 'nothing' or 'shift' (string left = fault at the window's newest edge, full
        windows only).  margin: cut windows are decided only if the heavier explanation has at least that many faults."""
        f = np.zeros(self.size, dtype=np.int64)
        for c in self.classes:
            w1, w0 = self.explanations(c)
            for s in range(1 << self.bits[c]):
                lo, hi = min(w1[s], w0[s]), max(w1[s], w0[s])
                if lo != hi and lo <= k and (margin is None or hi >= margin):
                    f[self.offset[c] + s] = int(w1[s] < w0[s])
        if crowded == "shift" and (0, 0) in self.classes:
            c = (0, 0)
            N = self.W + 1
            for x in range(1 << N):
                n = bin(x).count("1")
                if k < n < N - k:
                    f[self.idx[c][x]] = int(self.Fc[x]) ^ (x & 1)
        return f


def network_rule(P, model):
    """The released network's decisions on every class of windows, from the stored tables (needs d >= 4r + 3)."""
    import repair as RP
    import law_r as L
    from analyse import load, accurate_paths, PILOT
    if model == "fast":
        rows, r = load([os.path.join(PILOT, nm) for nm in ("a1_records.jsonl", "a2_records.jsonl", "a3_records.jsonl")])[1], 4
    else:
        rows, r = load(accurate_paths())[1], 6
    t = L.Tables(rows, r, log=lambda *_a: None)
    assert (P.a, P.b) == (r, r + 1)
    f = np.full(P.size, -1, dtype=np.int64)
    clash = 0

    def put(c, s, v):
        e = P.offset[c] + s
        if f[e] not in (-1, v):
            return 1
        f[e] = v
        return 0
    if (0, 0) in P.classes:
        for key, v in t.cbulk.items():
            clash += put((0, 0), int(key, 2), int(v))
    nb = t.nb
    offpath = {"top": 0, "bottom": 0}
    for key, val in t.top.items():                                     # key = s[0 .. 2r+1]; val = pre_L, delta_0.., ok
        if not val[-1]:
            offpath["top"] += 1
        c = val[0]
        cs = [c]
        for k in range(r + 1):
            c ^= val[1 + k]
            cs.append(c)
        for n in range(0, r):                                          # edge n sees s[0 .. n+r]
            clash += put((r - n, 0), int(key[0:n + r + 1], 2), cs[n]) if (r - n, 0) in P.classes else 0
    for key, val in t.bot.items():                                     # key = s[d-2r-2 .. d-2]; val = delta_{d-r-2} .., ok
        if not val[-1]:
            offpath["bottom"] += 1
        full = t.cbulk[key]                                            # decision on edge d-r-2, whose window is this key
        c = int(full)
        cs = []
        for i in range(r + 1):
            c ^= val[i]
            cs.append(c)                                               # edges d-r-1 .. d-1
        for i in range(r + 1):
            miss = i + 1
            if (0, miss) in P.classes:
                clash += put((0, miss), int(key[i + 1:], 2), cs[i])
    return f, clash, offpath, t


def main(argv):
    os.makedirs(OUTDIR, exist_ok=True)
    cmd = argv[0]
    if cmd == "explicit":
        a, b, k = int(argv[1]), int(argv[2]), int(argv[3])
        rec = {}
        for d in [int(x) for x in argv[4:]]:
            P = Path(a, b, d)
            N = P.W + 1
            out = {"plain matching": (d + 1) // 2}
            for nm, kw in (("do nothing", {}), ("shift", {"crowded": "shift"}), ("do nothing, careful at the ends", {"margin": N - k}),
                           ("shift, careful at the ends", {"crowded": "shift", "margin": N - k})):
                out[nm] = P.fewest(P.explicit(k, **kw))[0]
            rec[d] = out
            print("a=%d b=%d level %d d=%3d: " % (a, b, k, d) + "; ".join("%s %s" % kv for kv in out.items()), flush=True)
        json.dump(rec, open(os.path.join(OUTDIR, "explicit_%d_%d_k%d.json" % (a, b, k)), "w"), indent=1)
        return 0
    if cmd == "network":
        model = argv[1]
        r = 4 if model == "fast" else 6
        rec = {}
        for d in [int(x) for x in argv[2:]]:
            P = Path(r, r + 1, d)
            f, clash, off, t = network_rule(P, model)
            assert (f >= 0).all(), "entries missing: %d" % int((f < 0).sum())
            m = P.fewest(f)[0]
            ctrl = t.min_failing(d, max_sets=0)["w_min"] if d >= 4 * r + 3 else None
            follow = {}
            for c in P.classes:
                w1, w0 = P.explanations(c)
                g = f[P.offset[c]:P.offset[c] + (1 << P.bits[c])]
                row = []
                for j in range((P.bits[c] + 1) // 2 + 1):
                    sel = (w1 != w0) & (np.minimum(w1, w0) == j)
                    if sel.any():
                        row.append("%d:%d/%d" % (j, int((g[sel] == (w1 < w0)[sel]).sum()), int(sel.sum())))
                follow["%d,%d" % c] = " ".join(row)
            rec[d] = {"m": m, "law_r": ctrl, "clashes": clash, "follows_lighter": follow, "corner_keys_off_path": off}
            print("%s d=%3d: fewest faults %s (law_r.py: %s); plain matching %d; contradictions between tables %d; corner keys with events off the path %s"
                  % (model, d, m, ctrl, (d + 1) // 2, clash, off), flush=True)
        for c, s in follow.items():
            print("   class (missing old, missing new) = (%s): follows the lighter explanation, by its faults: %s" % (c, s), flush=True)
        json.dump(rec, open(os.path.join(OUTDIR, "network_%s.json" % model), "w"), indent=1)
        return 0
    if cmd == "best":
        return best(argv[1:])
    raise SystemExit(__doc__)


def best(argv):
    from scipy.optimize import LinearConstraint, Bounds, milp
    from scipy.sparse import csr_matrix
    opt = {"--seconds": "60", "--cut": "strict", "--start": None, "--many": "40"}
    for key in list(opt):
        if key in argv:
            i = argv.index(key)
            opt[key] = argv[i + 1]
            argv = argv[:i] + argv[i + 2:]
    a, b, k, d = [int(x) for x in argv]
    seconds, many = float(opt["--seconds"]), int(opt["--many"])
    P = Path(a, b, d)
    full = (d + 1) // 2
    cut_from = None
    if opt["--cut"].startswith("network:"):
        cut_from = network_rule(P, opt["--cut"].split(":")[1])[0]
        assert (cut_from >= 0).all()
    if opt["--cut"] == "free":
        cut_from = np.full(P.size, -1, dtype=np.int64)
    fixed = P.level_entries(k, cut_from)
    lb, ub = np.zeros(P.size), np.ones(P.size)
    for e, v in fixed.items():
        lb[e] = ub[e] = v
    half = (d - 1) // 2
    pool, seen = [], set()

    def add(F):
        key = "".join(map(str, F))
        if key in seen:
            return False
        seen.add(key)
        pool.append(F)
        return True
    t0 = time.time()
    best_m, best_f = -1, None
    for nm, marg in (("nothing", None), ("shift", None), ("nothing", P.W + 1 - k), ("shift", P.W + 1 - k)):
        f = P.explicit(k, crowded=nm, margin=marg)
        for e, v in fixed.items():
            f[e] = v
        m, sets = P.fewest(f, limit=full, many=many)
        if m is None or m > best_m:
            best_m, best_f = (full if m is None else m), f.copy()
        for F in sets:
            add(F)
    proved = None                                                     # smallest target shown impossible
    target = int(opt["--start"]) if opt["--start"] else full
    rounds, log = 0, []
    while best_m < target and time.time() - t0 < seconds:
        use = [F for F in pool if sum(F) < target]
        row, col, val, rhs = [], [], [], []
        for i, F in enumerate(use):
            nf = sum(F)
            for ch, w in zip(F, P.windows_of(F)):
                row.append(i)
                col.append(w)
                val.append(-1.0 if ch else 1.0)
            rhs.append(half - nf)
        A = csr_matrix((val, (row, col)), shape=(max(1, len(use)), P.size))
        c = np.ones(P.size)
        r = milp(c, constraints=LinearConstraint(A, -np.inf, rhs if rhs else [0.0]), integrality=np.ones(P.size), bounds=Bounds(lb, ub),
                 options={"time_limit": max(1.0, seconds - (time.time() - t0)), "mip_rel_gap": 1.0})
        rounds += 1
        if r.status == 2:
            proved = target
            log.append("target %d: no rule (%d sets, round %d, %.0f s)" % (target, len(use), rounds, time.time() - t0))
            target -= 1
            continue
        if r.x is None:
            log.append("target %d: solver stopped (status %d) after %d rounds" % (target, r.status, rounds))
            break
        f = np.rint(r.x).astype(np.int64)
        m, sets = P.fewest(f, limit=target, many=many)
        if m is None:
            m = full
        if m > best_m:
            best_m, best_f = m, f.copy()
        if m >= target:
            break
        new = sum(add(F) for F in sets)
        assert new, "the programme returned a rule that a set already in the pool defeats"
    rec = {"a": a, "b": b, "level": k, "d": d, "cut": opt["--cut"], "plain_matching": full, "best_rule_found": int(min(best_m, full)),
           "impossible_from": proved, "met": bool(best_m >= full or (proved is not None and best_m == proved - 1)),
           "rounds": rounds, "sets_used": len(pool), "seconds": time.time() - t0, "log": log,
           "rule_ones": [int(e) for e in np.flatnonzero(best_f)], "fixed_entries": len(fixed), "entries": P.size}
    json.dump(rec, open(os.path.join(OUTDIR, "best_%d_%d_k%d_d%d_%s.json" % (a, b, k, d, opt["--cut"].replace(":", "_"))), "w"), indent=1)
    print("a=%d b=%d level %d d=%d cut=%s: plain matching %d; best rule found %d; proved impossible from %s; met %s; %d rounds, %d sets, %.0f s"
          % (a, b, k, d, opt["--cut"], full, rec["best_rule_found"], proved, rec["met"], rounds, len(pool), rec["seconds"]), flush=True)
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    sys.exit(main(sys.argv[1:]))
