#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
certify_ratio.py -- a certificate in integers that the largest string/faults ratio of a table is exactly num/den.

For the pattern graph of a path-edge table (state = W consecutive fault bits, one transition per further bit, with
F_e = the fault bit of the edge decided and R_e = F_e xor table[window]):

  upper side   integers pi(state) with   den * R_e - num * F_e + pi(src e) - pi(dst e) <= 0   on EVERY transition.
               Summed round any periodic pattern the potentials cancel, so den * |R| <= num * |F|: no periodic
               pattern, of any period, does better than num/den.  On a finite stretch the same sum gives
               |R| <= (num/den) |F| + (max pi - min pi) / den.
  lower side   one periodic pattern whose replay through the table gives exactly den * |R| = num * |F|.

Both are checked here in integer arithmetic only, and the potentials are written to a file so that the check can
be repeated without any of our other programs.

    python certify_ratio.py fast | accurate | both
"""
import glob
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import law_r as L  # noqa: E402
from analyse import load, accurate_paths, PILOT, RES  # noqa: E402


def potentials(src, dst, gain, n_state):
    """Longest-walk potentials in integers; fails if a positive cycle exists."""
    order = np.argsort(dst, kind="stable")
    e_a, e_b = order[0::2], order[1::2]
    assert (dst[e_a] == np.arange(n_state)).all() and (dst[e_b] == np.arange(n_state)).all()
    pi = np.zeros(n_state, dtype=np.int64)
    for it in range(n_state + 2):
        cand = np.maximum(pi[src[e_a]] + gain[e_a], pi[src[e_b]] + gain[e_b])
        new = np.maximum(pi, cand)
        if (new == pi).all():
            return pi, it
        pi = new
    raise AssertionError("the potentials do not settle: a pattern above the claimed ratio exists")


def certify(name, table):
    src, dst, Fc, Rn = table.edge_arrays()
    n_state = 1 << table.ne
    num, den, pat, string = table.max_cycle_ratio()
    gain = (den * Rn - num * Fc).astype(np.int64)
    pi, rounds = potentials(src, dst, gain, n_state)
    slack = gain + pi[src] - pi[dst]
    upper_ok = bool((slack <= 0).all())
    # lower side: replay the pattern through the table, from the fault bits alone
    r, T = table.r, len(pat)
    bits = [int(ch) for ch in pat]
    s = [bits[k] ^ bits[(k + 1) % T] for k in range(T)]              # s_k between edges k and k+1
    R = 0
    for n in range(T):
        key = "".join(str(s[(n + j) % T]) for j in range(-r, r + 1))  # s[n-r .. n+r]: the detectors round edge n
        R += bits[n] ^ table.cbulk[key]
    lower_ok = bool(den * R == num * sum(bits))
    out = {"model": name, "reach": r, "window_bits": table.ne, "states": n_state, "transitions": int(len(src)),
           "ratio": "%d/%d" % (num, den), "upper_side_holds_on_every_transition": upper_ok,
           "transitions_with_equality": int((slack == 0).sum()), "bellman_ford_rounds": rounds,
           "potential_range": [int(pi.min()), int(pi.max())],
           "finite_stretch_constant": "%d/%d" % (int(pi.max() - pi.min()), den),
           "witness_pattern": {"faults": pat, "string_edges": R, "faults_count": sum(bits)}, "lower_side_holds": lower_ok,
           "potentials_sha256": hashlib.sha256(pi.astype("<i8").tobytes()).hexdigest(),
           "potentials": [int(x) for x in pi]}
    print("%s (reach %d, %d states, %d transitions): ratio %d/%d; upper side on every transition: %s (equality on %d); "
          "potentials between %d and %d after %d rounds; witness pattern %s leaves %d string edges from %d faults: %s"
          % (name, r, n_state, len(src), num, den, upper_ok, out["transitions_with_equality"], pi.min(), pi.max(), rounds,
             pat, R, sum(bits), lower_ok), flush=True)
    return out


def main(argv):
    which = argv[0] if argv else "both"
    out = {}
    if which in ("fast", "both"):
        rows = load([os.path.join(PILOT, nm) for nm in ("a1_records.jsonl", "a2_records.jsonl", "a3_records.jsonl")])[1]
        out["fast"] = certify("fast", L.Tables(rows, 4, log=lambda *_a: None))
    if which in ("accurate", "both"):
        rows = load(accurate_paths())[1]
        out["accurate"] = certify("accurate", L.Tables(rows, 6, log=lambda *_a: None))
    path = os.path.join(HERE, "ratio_certificates.json")
    old = json.load(open(path, encoding="utf-8")) if os.path.isfile(path) else {}
    old.update(out)
    json.dump(old, open(path, "w", encoding="utf-8"))
    return 0 if all(o["upper_side_holds_on_every_transition"] and o["lower_side_holds"] for o in out.values()) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
