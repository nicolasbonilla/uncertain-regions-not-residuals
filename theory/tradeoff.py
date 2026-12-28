#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tradeoff.py -- the same question as optimal_rule.py with a stronger requirement H_t: the rule must fully correct
every isolated run of up to t faults (and touch nothing else); t = 1 is H1.  t <= min(a, b).

    python tradeoff.py t a b [a b ...]
"""
import json
import os
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import optimal_rule as O  # noqa: E402


def chain_t(a, b, t):
    if t > min(a, b):
        raise ValueError("t must be at most min(a, b)")
    ch = O.Chain(a, b)
    W = ch.W
    bit = lambda i: 1 << (W - 1 - i)
    fixed = {0: 0}
    for j in range(1, t + 1):
        for i in range(W - j):                                   # both ends of the run visible: detectors i, i + j
            fixed[bit(i) | bit(i + j)] = int(i <= a - 1 and i + j >= a)
    for i in list(range(t)) + list(range(W - t, W)):             # one end visible, the other may be just outside
        fixed[bit(i)] = 0
    ch.fixed = fixed
    ch.free = [x for x in range(ch.n_state) if x not in fixed]
    return ch


def main(argv):
    t = int(argv[0])
    pairs = [(int(argv[i]), int(argv[i + 1])) for i in range(1, len(argv), 2)]
    path = os.path.join(HERE, "tradeoff_results.json")
    for (a, b) in pairs:
        ch = chain_t(a, b, t)
        res = ch.optimum(log=(lambda x: print(x, flush=True)) if os.environ.get("LAW_VERBOSE") else (lambda *_a: None), max_iter=3000,
                         max_seconds=float(os.environ.get("LAW_MAX_SECONDS", "1e9")))
        W = ch.W
        print("t=%d a=%d b=%d W=%2d: lower bound %s, best rule %s, met %s, rounds %d, %.0f s | (W+t)/W = %s; worst pattern of the rule: %s"
              % (t, a, b, W, res["lower_bound_fraction"], res["upper_bound"], res["met"], res["rounds"], res["seconds"],
                 Fraction(W + t, W), res["worst_pattern_of_rule"]["faults"]), flush=True)
        old = json.load(open(path, encoding="utf-8")) if os.path.isfile(path) else {}
        old["%d;%d,%d" % (t, a, b)] = res
        json.dump(old, open(path, "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
