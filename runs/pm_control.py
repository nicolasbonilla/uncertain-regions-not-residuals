#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pm_control.py -- PLAIN MATCHING ALONE under the sampling protocol of a published fit of the "effective distance"
(no network in this file).

Protocol reproduced (arXiv:2607.18204, Sec. IV): circuit-level noise with one parameter p, T = d rounds, uncorrelated
PyMatching, N shots per basis and per noise level, distances 5 to 23, p from 0.1 % to 0.8 %.  Here the same grid is
sampled in several independent REPLICAS of N shots each, so that the fit can be repeated at the published sample size
(spread between replicas) and on the pooled counts.

Task fields: ds, ps, bases, shots (per replica), replicas, seed0, workers, tag.
Output: <tag>_counts.json with one row per (d, basis, p): failures per replica.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import time

import numpy as np

import circuit as C
import pipeline as P


def cell_seed(seed0, d, basis, p):
    return int(seed0) + 100000 * int(d) + 10000 * (0 if basis == "X" else 1) + int(round(p * 1e5))


def _cell(arg):
    d, basis, p, shots, replicas, seed0, chunk = arg
    t0 = time.time()
    circ = C.build_circuit(d, d, basis, p=p)
    matcher, _dem = P.build_matcher(circ)
    nd = circ.num_detectors
    seed = cell_seed(seed0, d, basis, p)
    sampler = circ.compile_detector_sampler(seed=seed)
    # self-check of the bit-packed route against the audit's routine on a few shots
    dets, obs = sampler.sample(256, separate_observables=True, bit_packed=True)
    pred = np.asarray(matcher.decode_batch(dets, bit_packed_shots=True, bit_packed_predictions=True), dtype=np.uint8)
    dense = np.unpackbits(dets, axis=1, bitorder="little")[:, :nd]
    ref = P.pm_decode(matcher, dense)
    check_bad = int(((pred[:, 0] & 1) != ref).sum())
    fails = []
    for _r in range(replicas):
        f, done = 0, 0
        while done < shots:
            n = min(chunk, shots - done)
            dets, obs = sampler.sample(n, separate_observables=True, bit_packed=True)
            pred = np.asarray(matcher.decode_batch(dets, bit_packed_shots=True, bit_packed_predictions=True), dtype=np.uint8)
            f += int(((pred[:, 0] ^ np.asarray(obs, dtype=np.uint8)[:, 0]) & 1).sum())
            done += n
        fails.append(f)
    return {"d": d, "T": d, "basis": basis, "p": p, "shots_per_replica": shots, "failures": fails, "seed": seed,
            "detectors": int(nd), "self_check_differences_in_256": check_bad, "seconds": time.time() - t0}


def run(job, task, out_dir, log=print):
    import kjob as KJ
    limit = float(job.get("limit_s", 3e4))
    shots, replicas = int(task.get("shots", 50000)), int(task.get("replicas", 20))
    cells = [(int(d), b, float(p), shots, replicas, int(task.get("seed0", 20261223)), int(task.get("chunk", 5000)))
             for d in task["ds"] for p in task["ps"] for b in task.get("bases", ("X", "Z"))]
    cells.sort(key=lambda c: (c[0], -c[2]))                      # small distances first; inside a distance the costly noise first
    path = os.path.join(out_dir, "%s_counts.json" % task["tag"])
    rows, bad = [], 0
    workers = int(task.get("workers", 4))
    log("%s: %d cells, %d replicas of %d shots each, %d workers" % (task["tag"], len(cells), replicas, shots, workers))
    with mp.Pool(workers) as pool:
        pending = [pool.apply_async(_cell, (c,)) for c in cells]
        for c, h in zip(cells, pending):
            left = limit - (time.time() - KJ.T0)
            try:
                row = h.get(timeout=max(left, 1.0))
            except mp.TimeoutError:
                log("time limit reached: %d of %d cells done" % (len(rows), len(cells)))
                pool.terminate()
                break
            rows.append(row)
            bad += row["self_check_differences_in_256"]
            json.dump({"tag": task["tag"], "protocol": {"shots_per_replica": shots, "replicas": replicas, "rounds": "T = d",
                                                       "decoder": "uncorrelated PyMatching", "seed0": int(task.get("seed0", 20261223))},
                       "rows": rows}, open(path, "w", encoding="utf-8"))
            log("d=%d %s p=%.4f: failures per replica %s ... total %d of %d (%.0f s)"
                % (row["d"], row["basis"], row["p"], row["failures"][:4], sum(row["failures"]), shots * replicas, row["seconds"]))
    if bad:
        raise SystemExit("the bit-packed decoding differs from the audit's routine on %d shots: stop" % bad)
    return {"tag": task["tag"], "cells_done": len(rows), "cells_asked": len(cells), "self_check_differences": bad}
