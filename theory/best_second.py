#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
best_second.py -- what NO second decoder can recover after a released network has committed its corrections.

Two fault sets F and G on the path are TWINS when, after the network's own corrections, they leave the same syndrome and
need opposite answers.  On the path the strings left are then complementary: R(F) xor R(G) = the whole path.  Any second
decoder, even one that knows the network by heart, is wrong on F or on G.  This program finds, exactly:

  m*(d)   the least m such that two twins have at most m faults each (dynamic programme over pairs of windows),
  rho*    the same for long paths: 1 / (least mean number of faults of F plus G per edge).

Matching alone after the network fails from m(d) (law_r.py, finite_optimum.py); plain matching from (d + 1)/2.

    python best_second.py fast D...            m*(d) and two twins
    python best_second.py fast ratio           rho*
    python best_second.py level a b k D...     the same for the readable rule of level k (control against the theorem)
"""
from __future__ import annotations

import json
import os
import sys
import time
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import finite_optimum as FO  # noqa: E402

BIG = 100


def twins(P, f, cap=None):
    """least max(|F|, |G|) over twins, with one pair"""
    b, d, W = P.b, P.d, P.W
    NS, low = 1 << W, 1 << (W - 1)
    M = cap if cap is not None else (d + 1) // 2
    D = np.full((NS, NS, M + 1), BIG, dtype=np.int8)
    D[0, 0, 0] = 0
    hist = [D]
    l = np.arange(low)
    for m in range(d + b):
        n = m - b
        new = np.full((NS, NS, M + 1), BIG, dtype=np.int8)
        r = P.Fc ^ f[P.idx[P.cls[n]]] if n >= 0 else None
        for x in ((0, 1) if m < d else (0,)):
            for y in ((0, 1) if m < d else (0,)):
                for hF in (0, 1):
                    for hG in (0, 1):
                        old = D[hF * low:(hF + 1) * low, hG * low:(hG + 1) * low]
                        if x:
                            c = np.full_like(old, BIG)
                            c[:, :, 1:] = old[:, :, :-1]
                        else:
                            c = old.copy()
                        if y:
                            c = np.where(c < BIG, c + 1, BIG).astype(np.int8)
                        c[c > M] = BIG
                        if n >= 0:
                            rF = r[((hF * low + l) << 1) | x]
                            rG = r[((hG * low + l) << 1) | y]
                            c[(rF[:, None] ^ rG[None, :]) == 0] = BIG
                        t = new[x::2, y::2]
                        np.minimum(t, c, out=t)
        D = new
        hist.append(D)
    val = np.maximum(np.arange(M + 1)[None, None, :], D)
    val[D >= BIG] = BIG
    best = int(val.min())
    if best >= BIG:
        return None, None
    sF, sG, cF = (int(v) for v in np.argwhere(val == best)[0])
    cG = int(D[sF, sG, cF])
    F, G = [], []
    for m in range(d + b - 1, -1, -1):
        n = m - b
        x, y = sF & 1, sG & 1
        r = P.Fc ^ f[P.idx[P.cls[n]]] if n >= 0 else None
        found = False
        for hF in (0, 1):
            for hG in (0, 1):
                oF, oG = hF * low + (sF >> 1), hG * low + (sG >> 1)
                pF, pG = cF - x, cG - y
                if pF < 0 or pG < 0 or int(hist[m][oF, oG, pF]) != pG:
                    continue
                if n >= 0 and (int(r[(oF << 1) | x]) ^ int(r[(oG << 1) | y])) == 0:
                    continue
                F.append(x)
                G.append(y)
                sF, sG, cF, cG = oF, oG, pF, pG
                found = True
                break
            if found:
                break
        assert found, "back tracking failed"
    F, G = F[::-1][:d], G[::-1][:d]
    RF, RG = P.left(f, F), P.left(f, G)
    assert all(u ^ v for u, v in zip(RF, RG)) and max(sum(F), sum(G)) == best
    return best, {"F": "".join(map(str, F)), "G": "".join(map(str, G)), "left_F": "".join(map(str, RF))}


def ratio(a, b, table, steps=1500):
    """least mean of (F_n + G_n) per edge over cycles of pairs of windows with complementary strings left; exact"""
    W = a + b
    NS, low = 1 << W, 1 << (W - 1)
    x10 = np.arange(2 << W)
    sig = (x10 >> 1) ^ (x10 & (NS - 1))
    r = ((x10 >> b) & 1) ^ table[sig]
    l = np.arange(low)
    masks = {}
    for x in (0, 1):
        for y in (0, 1):
            for hF in (0, 1):
                for hG in (0, 1):
                    masks[x, y, hF, hG] = (r[((hF * low + l) << 1) | x][:, None] ^ r[((hG * low + l) << 1) | y][None, :]) == 1

    def step(V, big, w):
        new = np.full((NS, NS), big, dtype=np.int64)
        for (x, y, hF, hG), ok in masks.items():
            c = np.where(ok, V[hF * low:(hF + 1) * low, hG * low:(hG + 1) * low] + w[x + y], big)
            t = new[x::2, y::2]
            np.minimum(t, c, out=t)
        return new

    big = 10 ** 9
    V = np.zeros((NS, NS), dtype=np.int64)
    vals = [0]
    for _ in range(steps):
        V = np.minimum(step(V, big, (0, 1, 2)), big)
        vals.append(int(V.min()))
    # guess the ratio from the growth, then prove it: no cycle below (potentials exist) and growth attains it
    best = None
    for q in range(1, 120):
        p = vals[-1] - vals[-1 - q * (steps // (2 * q))]
        fr = Fraction(p, q * (steps // (2 * q)))
        if fr.denominator <= 60 and (best is None or fr < best):
            best = fr
    mu = best
    p, q = mu.numerator, mu.denominator
    w = tuple(q * c - p for c in (0, 1, 2))
    pot = np.zeros((NS, NS), dtype=np.int64)
    for it in range(4000):
        nxt = np.minimum(pot, step(pot, big, w))
        if np.array_equal(nxt, pot):
            return mu, True, vals, it
        pot = nxt
    return mu, False, vals, it


def main():
    out_path = os.path.join(HERE, "best_second_results.json")
    res = json.load(open(out_path, encoding="utf-8")) if os.path.isfile(out_path) else {}
    if sys.argv[1] == "level":
        a, b, k = (int(v) for v in sys.argv[2:5])
        name, dists = "level_%d_%d_%d" % (a, b, k), sys.argv[5:]
        model = None
    else:
        model, name, dists = sys.argv[1], sys.argv[1], sys.argv[2:]
        r0 = {"fast": 4, "accurate": 6}[model]
        a, b = r0, r0 + 1
    mine = {}
    for q in dists:
        t0 = time.time()
        if q == "ratio":
            if model:
                import repair as RP
                table = RP.table_of(model)[1]
            else:
                table = FO.Path(a, b, 4 * max(a, b) + 9)
                table = table.explicit(k, "nothing", a + b + 1 - k)[table.offset[(0, 0)]:][: 1 << (a + b)]
            mu, proved, vals, it = ratio(a, b, table)
            mine["ratio"] = {"mean_faults_of_the_pair_per_edge": str(mu), "rho_star": str(1 / mu), "proved_no_lighter_cycle": proved}
            print("%s: least mean of |F| + |G| per edge %s, so rho* = %s = %.4f (no lighter cycle: %s; %d steps); %.0f s"
                  % (name, mu, 1 / mu, float(1 / mu), proved, it, time.time() - t0), flush=True)
            continue
        d = int(q)
        P = FO.Path(a, b, d)
        f = FO.network_rule(P, model)[0] if model else P.explicit(k, "nothing", a + b + 1 - k)
        if isinstance(f, tuple):
            f = f[0]
        m, pair = twins(P, f)
        w, _s = P.fewest(f)
        mine[str(d)] = {"plain": (d + 1) // 2, "with_matching": w, "best_second_decoder": m, "twins": pair}
        print("%s d=%d: plain matching %d; network then matching %d; network then ANY decoder %s; twins %s | %s; %.0f s"
              % (name, d, (d + 1) // 2, w, m, pair and pair["F"], pair and pair["G"], time.time() - t0), flush=True)
    res = json.load(open(out_path, encoding="utf-8")) if os.path.isfile(out_path) else {}
    res.setdefault(name, {}).update(mine)
    json.dump(res, open(out_path, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
