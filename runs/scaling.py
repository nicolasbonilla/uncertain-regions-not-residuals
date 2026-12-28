#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scaling.py -- how the proof between neighbours behaves with distance and noise (no network): simulated rotated memory experiments of d
rounds with uniform circuit noise p, per shot, for the rule in weights and for the rule in numbers of faults:

    R   a lightest explanation of the events: it always has a proof (the job stops if one has none);
    r   rounds: least r for which the two sweeps of r rounds between neighbours find the numbers;
    F   the lightest explanation with the other answer: if it has a proof too, both answers can be proven and the shot is beyond what
        the code can promise in the worst case; how often this happens is the base rate of 'both answers proven'.
Also with whole-number weights of one byte per check.  Stored per shot: least weight outside R and outside F (one path), difference of
the two weights, rounds, error of the matching.

Task fields: cases (list of [d, p, shots]), basis, batch, seed, workers, tag, limit_s.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

import certified as CT
import device_proof as DP
import weighted_guard as WG


def rule(g, W, ev, obs):
    R = W.lightest(ev)
    a = g.answer(R)
    F = W.forced(ev, 1 - a)
    if not g.explains(R, ev).all() or not g.explains(F, ev).all() or (g.answer(F) == a).any():
        raise SystemExit("an explanation is wrong: stop")
    x, y = W.outside(R), W.outside(F)
    if (2 * x < W.D - WG.TOL).any():
        raise SystemExit("a lightest explanation without a proof: the statement or the program is wrong: stop")
    r = W.rounds(R)
    if (r == 99).any():
        raise SystemExit("the longest sweeps do not find a proof that exists: stop")
    return {"wrong": (a != obs), "outside": x.astype(np.float32), "outside_other": y.astype(np.float32), "gap": ((F.astype(np.int8) - R.astype(np.int8)) @ W.w).astype(np.float32), "rounds": r.astype(np.int8)}


def table(a, D):
    both = 2 * a["outside_other"].astype(float) >= D - 1e-3 * 1.0
    v, c = np.unique(a["rounds"], return_counts=True)
    n = len(both)
    return {"D": D, "errors": int(a["wrong"].sum()), "both_answers_proven": int(both.sum()), "errors_where_both_proven": int((both & a["wrong"]).sum()),
            "rounds": {str(int(x)): int(y) for x, y in zip(v, c)}, "rounds_all_but": {str(q): int(np.sort(a["rounds"])[min(n - 1, int(np.ceil(n * (1 - q))))]) for q in (1e-1, 1e-2, 1e-3)}}


def one(case, task, out_dir, limit, log=print):
    d, p, shots = int(case[0]), float(case[1]), int(case[2])
    t0, basis, batch = time.time(), task.get("basis", "X"), int(task.get("batch", 200))
    if t0 - CT._t0() > limit:
        return None
    seed = int(task["seed"]) + 1000 * d + int(round(p * 1e5))
    ex = DP.Standard("uniform:%d:%s:%d:%g" % (d, basis, d, p), shots, seed, log)
    g = ex.g
    rules = {"weights": WG.Weighted(g), "one_byte": WG.Weighted(g, WG.whole(g, 8)), "faults": WG.Weighted(g, np.ones(g.m))}
    parts = {k: [] for k in rules}
    done = 0
    for s in range(0, shots, batch):
        if time.time() - CT._t0() > limit or time.time() - t0 > float(task.get("case_limit_s", 1e12)):
            log("d = %d, p = %g cut by the clock after %d of %d shots" % (d, p, s, shots))
            break
        ev, obs = ex.dets[s:s + batch][:, g.dets], ex.obs[s:s + batch]
        for k, W in rules.items():
            parts[k].append(rule(g, W, ev, obs))
        done += len(ev)
    if not done:
        return None
    a = {k: {q: np.concatenate([x[q] for x in v]) for q in v[0]} for k, v in parts.items()}
    rec = {"d": d, "p": p, "basis": basis, "rounds_of_the_experiment": d, "seed": seed, "shots": done, "checks": g.n, "edges": g.m, "seconds": time.time() - t0, "rules": {k: table(v, rules[k].D) for k, v in a.items()}}
    np.savez_compressed(os.path.join(out_dir, "%s_d%d_p%s.npz" % (task["tag"], d, ("%g" % p).replace("0.", ""))), **{"%s_%s" % (k, q): x for k, v in a.items() for q, x in v.items()})
    log("d = %d, p = %g: %d shots, %.0f s; " % (d, p, done, rec["seconds"]) + "; ".join("%s: errors %d, both answers proven %d (%.3f %%), rounds for all but 1e-2, 1e-3: %d, %d"
        % (k, v["errors"], v["both_answers_proven"], 100.0 * v["both_answers_proven"] / done, v["rounds_all_but"]["0.01"], v["rounds_all_but"]["0.001"]) for k, v in rec["rules"].items()))
    return rec


def _child(a):
    case, task, out_dir, limit = a
    lines = []
    try:
        rec = one(case, task, out_dir, limit, log=lambda x: lines.append(str(x)))
    except BaseException as exc:                                            # told to the parent, which stops the job
        return case, None, lines, repr(exc)
    return case, rec, lines, None


def run(job, task, out_dir, log=print):
    import multiprocessing as mp
    limit = min(float(job.get("limit_s", 3e4)), float(task.get("limit_s", 3e4)))
    out = {"tag": task["tag"], "cases": [], "not_done": []}
    CT._t0()
    with mp.get_context(task.get("start", "fork")).Pool(int(task.get("workers", 4)), maxtasksperchild=1) as pool:
        for case, rec, lines, bad in pool.imap_unordered(_child, [(c, task, out_dir, limit) for c in task["cases"]], chunksize=1):
            for x in lines:
                log(x)
            if bad:
                raise SystemExit("%r: %s" % (case, bad))
            (out["cases"] if rec is not None else out["not_done"]).append(rec if rec is not None else case)
            with open(os.path.join(out_dir, "%s_scaling.json" % task["tag"]), "w", encoding="utf-8") as fh:
                json.dump(out, fh, indent=1)
    return out
