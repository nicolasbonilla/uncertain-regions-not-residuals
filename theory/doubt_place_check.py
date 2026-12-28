#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
doubt_place_check.py -- brute force for 'a doubt has a place' (Supplemental Material).

Random small graphs with two sides S0, S1 and whole weights; D = least weight of a path between the sides; the edges at S1 fall into classes
('rounds').  For a lightest explanation R of a set of events, delta_t = least value of w(P - R) - w(P and R) over the paths P between the sides
that end in class t; for any explanation A, rho_t = least weight outside A of such a path.  For sets of events drawn at random, with all their
explanations listed:

  (D1) delta_t >= 0, and the least delta_t is the difference between the weights of the lightest explanations with the two answers;
  (D2) delta_t = least w(X) - w(R) over the explanations X that differ from R at S1 in an odd number of edges of class t and in no other edge at S1;
  (D3) a set without events that changes the answer contains a path between the sides; for EVERY fault set F with these events and every path P in
       F + R that ends in class t the faults on P weigh at least (w(P) + delta_t)/2;
  (D4) for EVERY explanation A and EVERY F with the same events, every path P in F + A that ends in class t carries faults of weight rho_t(A) or more;
  (D5) for a path P that attains delta_t and EVERY F: with U the union of P and the connected pieces of F + R that meet (P and R) - F, U is connected
       and the faults in U weigh at least (w(U) - delta_t)/3;
  (D6) what the matching with one free number per class finds (odd in class t, even in every other class) is never larger than delta_t.

    python -I -X utf8 -B doubt_place_check.py [seconds] [seed]
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from places_check import components, simple_paths  # noqa: E402


def graph(rng):
    n = int(rng.integers(4, 8))
    S0, S1 = n - 2, n - 1
    m = int(rng.integers(n, min(12, n * (n - 1) // 2 + 3)))
    edges = []
    while len(edges) < m:
        a, b = int(rng.integers(0, n - 2)), int(rng.integers(0, n + 1))
        b = min(b, S1)                                                               # a few more edges at S1
        if a != b:
            edges.append((a, b))
    return n, edges, S0, S1


def main():
    seconds, seed = float(sys.argv[1]) if len(sys.argv) > 1 else 60.0, int(sys.argv[2]) if len(sys.argv) > 2 else 1
    rng, t0 = np.random.default_rng(seed), time.time()
    tot = {"graphs": 0, "events": 0, "classes": 0, "paths_in_F_plus_R": 0, "pairs_A_F": 0, "paths_in_F_plus_A": 0, "sets_U": 0, "least_share_over_bound": 9.0, "D6_smaller": 0, "fail": 0}
    while time.time() - t0 < seconds:
        n, edges, S0, S1 = graph(rng)
        m = len(edges)
        paths = simple_paths(n, edges, S0, S1)
        at = [e for e in range(m) if S1 in edges[e]]
        if not paths or len(at) < 2:
            continue
        w = [int(v) for v in rng.integers(1, 1 + int(rng.choice([1, 2, 5])), size=m)]
        k = int(rng.integers(1, min(4, len(at)) + 1))
        cl = {e: int(rng.integers(0, k)) for e in at}
        mask = [sum(1 << e for e in at if cl[e] == t) for t in range(k)]
        side = sum(1 << e for e in at)
        W = [0] * (1 << m)
        ev = [0] * (1 << m)
        ends = [sum(1 << v for v in e if v < n - 2) for e in edges]
        for x in range(1, 1 << m):
            low = x & -x
            i = low.bit_length() - 1
            W[x], ev[x] = W[x ^ low] + w[i], ev[x ^ low] ^ ends[i]
        D = min(W[p] for p in paths)
        of = [[p for p in paths if p & mask[t]] for t in range(k)]
        groups = {}
        for x in range(1 << m):
            groups.setdefault(ev[x], []).append(x)
        inside = {}

        def paths_in(x):
            if x not in inside:
                inside[x] = [p for p in paths if p & ~x == 0]
            return inside[x]
        cls = {p: next(t for t in range(k) if p & mask[t]) for p in paths}
        tot["graphs"] += 1
        events = list(groups)
        par = lambda x: bin(x & side).count("1") & 1                                 # noqa: E731
        for s in [events[int(i)] for i in rng.permutation(len(events))[:5]]:
            ex = groups[s]
            lo = min(W[x] for x in ex)
            for R in [x for x in ex if W[x] == lo][:3]:
                tot["events"] += 1
                other = [W[x] for x in ex if par(x) != par(R)]
                delta = [min((W[p & ~R] - W[p & R] for p in of[t]), default=None) for t in range(k)]
                have = [q for q in delta if q is not None]
                if not have or min(have) < 0 or min(have) != min(other) - lo:
                    tot["fail"] += 1
                    print("D1", edges, w, cl, s, R)
                for t in range(k):
                    if delta[t] is None:
                        continue
                    tot["classes"] += 1
                    a = [W[x] - lo for x in ex if (x ^ R) & side & ~mask[t] == 0 and bin((x ^ R) & mask[t]).count("1") & 1]
                    b = [W[x] - lo for x in ex if all((bin((x ^ R) & mask[u]).count("1") & 1) == (u == t) for u in range(k))]
                    if min(a) != delta[t]:
                        tot["fail"] += 1
                        print("D2", edges, w, cl, s, R, t)
                    if min(b) > delta[t]:
                        tot["fail"] += 1
                        print("D6", edges, w, cl, s, R, t)
                    tot["D6_smaller"] += min(b) < delta[t]
                for F in ex:
                    X = F ^ R
                    P = paths_in(X)
                    if par(X) and not P:
                        tot["fail"] += 1
                        print("D3 no path", edges, w, s, R, F)
                    for p in P:
                        tot["paths_in_F_plus_R"] += 1
                        if 2 * W[p & F] < W[p] + delta[cls[p]]:
                            tot["fail"] += 1
                            print("D3", edges, w, cl, s, R, F, p)
                    for t in range(k):
                        if delta[t] is None:
                            continue
                        p = next(p for p in of[t] if W[p & ~R] - W[p & R] == delta[t])
                        U = p
                        for C in components(X, edges, S0, S1):
                            if C & p & R & ~F:
                                U |= C
                        tot["sets_U"] += 1
                        if len(components(U, edges, S0, S1)) != 1 or 3 * W[U & F] < W[U] - delta[t]:
                            tot["fail"] += 1
                            print("D5", edges, w, cl, s, R, F, t)
                        if W[U] > delta[t]:
                            tot["least_share_over_bound"] = min(tot["least_share_over_bound"], 3.0 * W[U & F] / (W[U] - delta[t]))
            A_list = [ex[int(i)] for i in rng.permutation(len(ex))[:24]]
            for A in A_list:
                rho = [min((W[p & ~A] for p in of[t]), default=None) for t in range(k)]
                for F in ex:
                    tot["pairs_A_F"] += 1
                    for p in paths_in(F ^ A):
                        tot["paths_in_F_plus_A"] += 1
                        if W[p & F] < rho[cls[p]]:
                            tot["fail"] += 1
                            print("D4", edges, w, cl, s, A, F, p)
        if tot["fail"] > 5:
            break
    tot["seed"], tot["seconds"] = seed, round(time.time() - t0, 1)
    print(json.dumps(tot))
    json.dump(tot, open(os.path.join(HERE, "doubt_place_check_%d.json" % seed), "w"), indent=1)
    return 1 if tot["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())
