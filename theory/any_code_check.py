#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
any_code_check.py -- brute force for the statements about the promise in codes that have no decoding graph.

Random small codes: mechanisms that trigger one to four detectors and may flip the observable, whole-number weights.  A logical set triggers
nothing and flips the observable; D is the least weight of one.  Two mechanisms are neighbours if they share a detector.  For ALL fault sets F
and ALL explanations of their events:

  (0) every logical set has a connected part that is a logical set;
  (i) a lightest explanation has a proof (every logical set weighs at least D/2 outside it); if an explanation R with a proof has the wrong
      answer, a connected logical set inside F + R holds faults of weight at least D/2;
  (ii) if the lightest explanation with the answer v weighs at most g more than the one with the other answer and v is wrong, some connected
      logical set P holds faults of weight at least (w(P) - g)/2;  g = the least value that lets v pass;
  (iii) place by place: R lightest, A any explanation, any choice of the pieces of R + A that change the answer and have g_i <= g < D;
      if the result is wrong, a connected set C that holds a logical set has faults of weight at least beta w(C), beta = (1-c)/(3-c), c = g/D.

usage: python -I -X utf8 -B any_code_check.py SEED CODES OUT.json
"""
import itertools
import json
import sys
import time

import numpy as np


def bits(x):
    while x:
        b = x & -x
        yield b.bit_length() - 1
        x ^= b


def parts(S, near):
    """connected parts of the set S (bit mask); near[i]: mechanisms that share a detector with i"""
    out = []
    while S:
        c = S & -S
        while True:
            n = c
            for i in bits(c):
                n |= near[i] & S
            if n == c:
                break
            c = n
        out.append(c)
        S &= ~c
    return out


def main():
    seed, codes, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    rng = np.random.default_rng(seed)
    n = {"codes": 0, "with_triples": 0, "proof_wrong": 0, "margin_wrong": 0, "place_choices": 0, "place_wrong": 0, "lightest": 0}
    least_beta, t0 = 9.0, time.time()
    while n["codes"] < codes:
        m, r = int(rng.integers(6, 10)), int(rng.integers(2, 5))
        syn = []
        for _ in range(m):
            k = int(rng.choice([1, 2, 3, 4], p=[.25, .3, .3, .15]))
            syn.append(sum(1 << int(x) for x in rng.choice(r, size=min(k, r), replace=False)))
        ob, w = [int(x) for x in rng.integers(0, 2, m)], [int(x) for x in rng.integers(1, 6, m)]
        N = 1 << m
        s, o, W = [0] * N, [0] * N, [0] * N
        for x in range(1, N):
            b = (x & -x).bit_length() - 1
            y = x & (x - 1)
            s[x], o[x], W[x] = s[y] ^ syn[b], o[y] ^ ob[b], W[y] + w[b]
        logical = [x for x in range(N) if s[x] == 0 and o[x] == 1]
        if not logical:
            continue
        D = min(W[x] for x in logical)
        near = [sum(1 << j for j in range(m) if syn[i] & syn[j]) for i in range(m)]
        n["codes"] += 1
        n["with_triples"] += any(bin(x).count("1") > 2 for x in syn)
        for x in logical:                                                  # (0)
            if not any(o[c] for c in parts(x, near)) or any(s[c] for c in parts(x, near)):
                raise SystemExit("(0) broken: stop")
        proof = [all(2 * W[P & ~x] >= D for P in logical) for x in range(N)]
        by = {}
        for x in range(N):
            by.setdefault(s[x], []).append(x)
        for ev, sets in by.items():
            best = min(W[x] for x in sets)
            light = [x for x in sets if W[x] == best]
            side = [min((W[x] for x in sets if o[x] == v), default=None) for v in (0, 1)]
            if None in side:
                raise SystemExit("events with one answer only although a logical set exists: stop")
            for R in light:
                n["lightest"] += 1
                if not proof[R]:
                    raise SystemExit("(i) a lightest explanation without a proof: stop")
            for R in sets:                                                 # (i)
                if proof[R]:
                    for F in sets:
                        if o[F] != o[R]:
                            n["proof_wrong"] += 1
                            if not any(o[P] and 2 * W[P & F] >= D for P in parts(F ^ R, near)):
                                raise SystemExit("(i) broken: stop")
            for v in (0, 1):                                               # (ii)
                g = max(0, side[v] - side[1 - v])
                for R in [x for x in sets if o[x] == v and W[x] == side[v]]:
                    for F in sets:
                        if o[F] != v:
                            n["margin_wrong"] += 1
                            if not any(o[P] and 2 * W[P & F] >= W[P] - g for P in parts(F ^ R, near)):
                                raise SystemExit("(ii) broken: stop")
            R = light[int(rng.integers(len(light)))]                       # (iii)
            for A in sets:
                K = [(c, W[c & A] - W[c & R]) for c in parts(R ^ A, near) if o[c]]
                if any(x < 0 for _c, x in K):
                    raise SystemExit("a piece with a negative price: stop")
                K = [q for q in K if q[1] < D]
                for k in range(len(K) + 1):
                    for T in itertools.combinations(K, k):
                        n["place_choices"] += 1
                        g = max([x for _c, x in T], default=0)
                        beta = (D - g) / (3 * D - g)
                        Rs, U = R, 0
                        for c, _x in T:
                            Rs ^= c
                            U |= c
                        for F in sets:
                            if o[F] != o[Rs]:
                                n["place_wrong"] += 1
                                q = [W[C & F] / W[C] for C in parts(U | (F ^ R), near) if o[(F ^ Rs) & C]]
                                if not q or max(q) < beta - 1e-12:
                                    raise SystemExit("(iii) broken: stop")
                                least_beta = min(least_beta, max(q) / beta)
    n["least_ratio_to_beta"] = least_beta
    n["seed"], n["seconds"] = seed, round(time.time() - t0, 1)
    json.dump(n, open(out, "w"), indent=1)
    print(json.dumps(n))


if __name__ == "__main__":
    main()
