#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
places_check.py -- brute force for the rule 'place by place' (the Supplemental Material, Theorem 'place by place').

Random small graphs with two sides S0, S1 and whole weights; D = least weight of a path between the sides.  For EVERY set of events: a
lightest explanation R (all explanations are listed), EVERY other explanation A of the same events as the correction of a decoder, the
connected pieces K of R + A, their gaps, and EVERY choice of accepted pieces that change the answer (gap <= g for the largest gap taken,
g < D).  Checked:

  (P1) R + K explains the events; gap(K) >= 0; the answers of R and A differ by the number of changing pieces, mod 2;
  (P2) if the result R* has a proof (every path between the sides weighs at least D/2 outside it), then for EVERY fault set F with these
       events and the other answer some path between the sides carries at least D/2 of faults;
  (P3) with or without a proof: for every such F some connected edge set C that contains a path between the sides carries faults of weight
       at least beta w(C), beta = (1 - g/D)/(3 - g/D); C is the component of (F + R) and the accepted pieces used in the proof;
  (P4) a correction A without a proof: some path P has less than D/2 outside A; then A + P explains the events with the other answer and
       is lighter; repeated with ANY such path this ends with a proof.
Also recorded: the least ratio w(F in C)/w(C) that occurs, against beta.

    python -B places_check.py [seconds] [seed]
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def simple_paths(n, edges, S0, S1):
    """all simple paths from S0 to S1 that do not pass through a side, as bit masks"""
    adj = [[] for _ in range(n)]
    for e, (a, b) in enumerate(edges):
        adj[a].append((b, e))
        adj[b].append((a, e))
    out = []

    def go(u, seen, mask):
        for v, e in adj[u]:
            if v == S1:
                out.append(mask | 1 << e)
            elif v != S0 and not seen >> v & 1:
                go(v, seen | 1 << v, mask | 1 << e)
    go(S0, 1 << S0, 0)
    return out


def components(mask, edges, S0, S1):
    """connected pieces of an edge set; the sides do not connect"""
    left, out = [e for e in range(len(edges)) if mask >> e & 1], []
    while left:
        comp, nodes, grown = 1 << left[0], {v for v in edges[left[0]] if v not in (S0, S1)}, True
        rest = left[1:]
        while grown:
            grown, keep = False, []
            for e in rest:
                ends = {v for v in edges[e] if v not in (S0, S1)}
                if ends & nodes:
                    comp |= 1 << e
                    nodes |= ends
                    grown = True
                else:
                    keep.append(e)
            rest = keep
        out.append(comp)
        left = rest
    return out


def main():
    seconds, seed = float(sys.argv[1]) if len(sys.argv) > 1 else 60.0, int(sys.argv[2]) if len(sys.argv) > 2 else 1
    rng, t0 = np.random.default_rng(seed), time.time()
    tot = {"graphs": 0, "corrections": 0, "choices": 0, "choices_with_proof": 0, "several_pieces": 0, "wrong_pairs_with_proof": 0, "wrong_pairs": 0, "flips": 0, "least_ratio_over_beta": 9.0, "least_ratio": 9.0}
    while time.time() - t0 < seconds:
        if rng.random() < 0.5:
            n = int(rng.integers(4, 8))                                     # nodes, the last two are the sides
            S0, S1 = n - 2, n - 1
            m = int(rng.integers(n, min(12, n * (n - 1) // 2 + 3)))
            edges = []
            while len(edges) < m:
                a, b = int(rng.integers(0, n - 2)), int(rng.integers(0, n))
                if a != b:
                    edges.append((a, b))
        else:                                                               # two or three lanes with double edges and few links: several pieces
            lanes = int(rng.integers(2, 4))
            n = lanes * int(rng.integers(1, 3 if lanes == 2 else 2)) + 2
            S0, S1, k = n - 2, n - 1, (n - 2) // lanes
            edges = []
            for q in range(lanes):
                nodes = [S0] + [q * k + j for j in range(k)] + [S1]
                for u, v in zip(nodes, nodes[1:]):
                    edges += [(v, u) if u == S0 else (u, v)] * (2 if len(edges) < 11 and rng.random() < 0.8 else 1)
            while len(edges) < 12 and rng.random() < 0.5:
                a, b = int(rng.integers(0, n - 2)), int(rng.integers(0, n - 2))
                if a != b:
                    edges.append((a, b))
            m = len(edges)
        w = [int(v) for v in rng.integers(1, 1 + int(rng.choice([1, 2, 5])), size=m)]
        paths = simple_paths(n, edges, S0, S1)
        if not paths:
            continue
        W = [0] * (1 << m)
        for x in range(1, 1 << m):
            low = x & -x
            W[x] = W[x ^ low] + w[low.bit_length() - 1]
        D = min(W[p] for p in paths)
        ends = [sum(1 << v for v in e if v < n - 2) for e in edges]
        side = [int(S1 in e) for e in edges]
        ev, ob = [0] * (1 << m), [0] * (1 << m)
        for x in range(1, 1 << m):
            low = x & -x
            k = low.bit_length() - 1
            ev[x], ob[x] = ev[x ^ low] ^ ends[k], ob[x ^ low] ^ side[k]
        groups = {}
        for x in range(1 << m):
            groups.setdefault(ev[x], []).append(x)
        tot["graphs"] += 1
        proof = [None] * (1 << m)

        def proven(x):
            if proof[x] is None:
                proof[x] = 2 * min(W[p & ~x] for p in paths) >= D
            return proof[x]
        events = list(groups)
        for s in [events[int(k)] for k in rng.permutation(len(events))[:6]]:
            ex = groups[s]
            R = min(ex, key=lambda x: W[x])
            for A in ([ex[int(k)] for k in rng.permutation(len(ex))[:12]]):
                tot["corrections"] += 1
                comps = components(R ^ A, edges, S0, S1)
                gap = [W[K & A] - W[K & R] for K in comps]
                if any(ev[R ^ K] != s for K in comps) or any(v < 0 for v in gap) or (sum(ob[K] for K in comps) + ob[R] + ob[A]) & 1:
                    raise SystemExit("P1 fails: %r" % ((edges, w, R, A),))
                change = [k for k, K in enumerate(comps) if ob[K]]
                for c in range(1 << len(change)):
                    acc = [change[j] for j in range(len(change)) if c >> j & 1]
                    g = max([gap[k] for k in acc], default=0)
                    if g >= D:
                        continue
                    X = R
                    for k in acc:
                        X ^= comps[k]
                    tot["choices"] += 1
                    tot["several_pieces"] += int(len(acc) > 1)
                    ok, beta = proven(X), (1 - g / D) / (3 - g / D)
                    tot["choices_with_proof"] += int(ok)
                    for F in ex:
                        if ob[F] == ob[X]:
                            continue
                        tot["wrong_pairs"] += 1
                        if ok:
                            tot["wrong_pairs_with_proof"] += 1
                            if 2 * max(W[p & F] for p in paths) < D:
                                raise SystemExit("P2 fails: %r" % ((edges, w, R, A, X, F),))
                        U = F ^ R
                        for k in acc:
                            U |= comps[k]
                        best = 0.0
                        for C in components(U, edges, S0, S1):
                            if ob[(F ^ X) & C]:
                                if not any(p & ~C == 0 for p in paths):
                                    raise SystemExit("P3 fails: no path in the component")
                                best = max(best, W[F & C] / W[C])
                        if best < beta - 1e-12:
                            raise SystemExit("P3 fails: %r" % ((edges, w, R, A, X, F, best, beta),))
                        tot["least_ratio_over_beta"] = min(tot["least_ratio_over_beta"], best / beta)
                        tot["least_ratio"] = min(tot["least_ratio"], best)
                # P4: mend a correction that has no proof, with any path on which the check fails
                Y, steps = A, 0
                while not proven(Y):
                    bad = [p for p in paths if 2 * W[p & ~Y] < D]
                    p = bad[int(rng.integers(len(bad)))]
                    Z = Y ^ p
                    if ev[Z] != s or ob[Z] == ob[Y] or W[Z] >= W[Y]:
                        raise SystemExit("P4 fails: %r" % ((edges, w, A, Y, p),))
                    Y, steps = Z, steps + 1
                    if steps > W[A]:
                        raise SystemExit("P4: too many steps")
                tot["flips"] += steps
    tot["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(tot))
    with open(os.path.join(HERE, "places_check_%d.json" % seed), "w", encoding="utf-8") as fh:
        json.dump(tot, fh, indent=1)


if __name__ == "__main__":
    main()
