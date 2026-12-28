#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pairs_weighted.py -- the census of all pairs (runs/pairs_census.py), read again with every pair weighted
by its probability.  EXPLORATORY, written 2026-12-23 after the flat counts were read (log 16:24 and 17:02 UTC); plan and
guesses in the log entry 'PLAN: THE CENSUS OF PAIRS WEIGHTED BY PROBABILITY', written before this program was run.

    python -I -X utf8 -B pairs_weighted.py RESULT_FOLDER [RESULT_FOLDER ...]      (all parts of ONE model at ONE distance)

No network pass: the list of mechanisms is rebuilt here from the same circuit (our own copy of the audit's public code
in runs) exactly as the census program builds it, and must give the numbers stored in the file's header.

What is computed.  With independent mechanisms of probability p_a, the probability that EXACTLY the two mechanisms a, b
fire is  P0 * o_a * o_b,  P0 = prod (1 - p_c),  o = p / (1 - p).  For a trust level tau:
    two_fault_failure(tau) = P0 * sum over the pairs of mechanisms that the decoder gets wrong at tau of o_a o_b ,
the part of the logical failure probability that comes from shots with exactly two mechanisms.  It is NOT the logical
error rate (at this noise most shots have more mechanisms); it replaces the flat count of pairs by their probability.
Ties are reported apart (a tie is decided by the implementation; half of its probability is a fair reading).
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "runs"))       # our own code (with -I the folder is not on the path)

import common as K                                                              # noqa: E402
from common import C                                                            # noqa: E402


def main(argv):
    files = []
    for a in argv:
        files += sorted(glob.glob(os.path.join(a, "*_census.json"))) if os.path.isdir(a) else [a]
    if not files:
        print(__doc__)
        return 2
    head, rows, counts = None, [], None
    for f in files:
        raw = open(f, "rb").read()
        b = json.loads(raw.decode("utf-8"))
        h = b["header"]
        print("file %s (SHA-256 %s...), slice %r, final %s" % (os.path.basename(f), hashlib.sha256(raw).hexdigest()[:16], h["slice"], h["final"]))
        if not h["final"] or not h["complete"]:
            print("-> a part is not complete: STOP")
            return 1
        if head is None:
            head = h
            counts = {k: [0, 0] for k in h["taus"]}
            ties = {k: [0, 0] for k in h["taus"]}
        elif any(head[k] != h[k] for k in ("model", "d", "T", "basis", "p", "taus", "mechanisms", "distinct_symptoms")) \
                or float(head.get("decision_threshold", 0.0)) != float(h.get("decision_threshold", 0.0)):
            print("-> the parts are not of the same census: STOP")
            return 1
        if b["counts"].get("rows_dropped"):
            print("-> rows were dropped in the run: the stored rows are not every failing pair: STOP")
            return 1
        for k in h["taus"]:
            counts[k][0] += b["counts"]["pairs"]["wrong"][k][0]
            counts[k][1] += b["counts"]["pairs"]["wrong"][k][1]
            ties[k][0] += b["counts"]["pairs"]["tie"][k][0]
            ties[k][1] += b["counts"]["pairs"]["tie"][k][1]
        rows += [r for r in b["interesting"] if r["what"] == "pairs"]
    d, T, basis, p = int(head["d"]), int(head["T"]), str(head["basis"]), float(head["p"])
    keys = list(head["taus"])
    thr = float(head.get("decision_threshold", 0.0))
    print("model %s, d = %d, rounds %d, basis %s, weights and probabilities of p = %g; decisions at logit >= %g%s"
          % (head["model"], d, T, basis, p, thr, "" if thr == 0.0 else " (NOT the released rule: 'trust 2' is the pipeline with this threshold)"))

    # the list of mechanisms, exactly as the census program builds it
    w = K.World(d, basis, p, T)
    dem_raw = w.circuit.detector_error_model(decompose_errors=False, approximate_disjoint_errors=True)
    mech = C.mechanisms_from_dem(dem_raw)
    cls_of, reps = {}, []
    for i, key in enumerate(mech.keys()):
        if key not in cls_of:
            cls_of[key] = len(reps)
            reps.append([i])
        else:
            reps[cls_of[key]].append(i)
    n_cls = len(reps)
    if mech.n != int(head["mechanisms"]) or n_cls != int(head["distinct_symptoms"]):
        print("-> the list rebuilt here (%d mechanisms, %d symptoms) is not the one of the file (%s, %s): STOP"
              % (mech.n, n_cls, head["mechanisms"], head["distinct_symptoms"]))
        return 1
    prob = np.asarray(mech.prob, dtype=np.float64)
    odds = prob / (1.0 - prob)
    P0 = float(np.prod(1.0 - prob))
    O = np.array([odds[r].sum() for r in reps])                                  # odds of a class of equal symptoms
    mult = np.array([len(r) for r in reps])
    total_pairs_mass = P0 * (odds.sum() ** 2 - (odds ** 2).sum()) / 2.0          # exactly two mechanisms, any pair
    print("mechanisms %d (as in the file), distinct symptoms %d; mean number of mechanisms per shot %.3f; "
          "P(no mechanism) = %.4g; P(exactly one) = %.4g; P(exactly two) = %.4g"
          % (mech.n, n_cls, prob.sum(), P0, P0 * odds.sum(), total_pairs_mass))
    print("probabilities of single mechanisms: least %.3g, median %.3g, largest %.3g" % (prob.min(), float(np.median(prob)), prob.max()))

    # consistency: the stored rows must give the flat counts of the runs
    flat = {k: [0, 0] for k in keys}
    flat_t = {k: [0, 0] for k in keys}
    mass = {k: 0.0 for k in keys}
    mass_t = {k: 0.0 for k in keys}
    seen = set()
    for r in rows:
        i, j = int(r["i"]), int(r["j"])
        if (i, j) in seen:
            print("-> a pair is stored twice: STOP")
            return 1
        seen.add((i, j))
        if int(r["mult"]) != int(mult[i] * mult[j]):
            print("-> the multiplicity of a stored pair is not the one rebuilt here: STOP")
            return 1
        pm = P0 * O[i] * O[j]
        for q, k in enumerate(keys):
            s = r["state"][q]
            if s == "w":
                flat[k][0] += 1
                flat[k][1] += int(r["mult"])
                mass[k] += pm
            elif s == "t":
                flat_t[k][0] += 1
                flat_t[k][1] += int(r["mult"])
                mass_t[k] += pm
    bad = [k for k in keys if flat[k] != counts[k] or flat_t[k] != ties[k]]
    if bad:
        print("-> the stored rows do not give the flat counts of the runs at %r: STOP" % (bad,))
        return 1
    print("-> the %d stored rows give the flat counts of the runs at every level (wrong and tied)" % len(rows))

    k_plain, k_hard = keys[-1], keys[0]
    print("\nPAIRS WEIGHTED BY PROBABILITY (noise p = %g; 'share' = of the probability of exactly two mechanisms)" % p)
    print("%-8s %10s %8s %14s %12s %12s %12s %14s" % ("trust", "wrong", "ties", "probability", "share", "to plain", "to released", "ties (prob.)"))
    out = {}
    for k in keys:
        rp = mass[k] / mass[k_plain] if mass[k_plain] > 0 else float("nan")
        rh = mass[k] / mass[k_hard] if mass[k_hard] > 0 else float("nan")
        print("%-8s %10d %8d %14.4g %12.4g %12.3f %12.3f %14.4g" % (
            k, flat[k][1], flat_t[k][1], mass[k], mass[k] / total_pairs_mass, rp, rh, mass_t[k]))
        out[k] = {"wrong_pairs": flat[k][1], "tied_pairs": flat_t[k][1], "probability_wrong": mass[k], "probability_tied": mass_t[k],
                  "share_of_exactly_two": mass[k] / total_pairs_mass, "ratio_to_plain": rp, "ratio_to_released": rh}
    print("flat counts for comparison, ratio to plain matching: " + ", ".join(
        "%s %.3f" % (k, flat[k][1] / float(flat[k_plain][1])) if flat[k_plain][1] else "%s -" % k for k in keys))
    # which pairs carry the probability: mean probability of a failing pair, per level
    print("mean probability of one failing pair, relative to the mean over all pairs of mechanisms: " + ", ".join(
        "%s %.2f" % (k, (mass[k] / flat[k][1]) / (total_pairs_mass / (mech.n * (mech.n - 1) / 2.0))) if flat[k][1] else "%s -" % k for k in keys))
    res = {"files": [os.path.basename(f) for f in files], "model": head["model"], "d": d, "T": T, "basis": basis, "p": p, "decision_threshold": thr,
           "mechanisms": int(mech.n), "P0": P0, "probability_of_exactly_two_mechanisms": total_pairs_mass, "levels": out}
    name = os.path.join(HERE, "pairs_weighted_%s_d%d%s.json" % (head["model"], d, "" if thr == 0.0 else ("_thr%g" % thr).replace("-", "m").replace(".", "p")))
    json.dump(res, open(name, "w", encoding="utf-8"), indent=1)
    print("\nwritten: %s" % os.path.basename(name))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
