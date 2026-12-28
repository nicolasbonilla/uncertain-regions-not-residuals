#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
time_signs.py -- what the two signs of doubt cost if they are calculated by compiled searches on tables of distances (doubts.py), and whether they are the same.

One processor core, runs of the real processor, the released network Fast.  Measured per run, behind the network, in units of one correlated matching of all events:
  left    plain matching of what is left, as pairs of events (only runs in which something is left);
  delta   the first sign, all rounds at once; where the sweep does not end, one matching for the run, and if this finds a doubt, all rounds that the sums do not clear count as in doubt;
  whole   the whole correction as a list of edges;
  room    the second sign: a shortest way over the groups of corrections, and round by round where it is below half of the weighted distance;
  again   the strong matching of the runs with a round in doubt: all events of the marked rounds, elsewhere the leftovers; as edges;
  check   the last check in numbers of faults on the final correction of every run.
The bookkeeping between these steps (taking corrections back, lists of events) is done in Python here and is not counted.
Controls on the same runs: the programs that decoded the runs of the tables (reopen_device.py) mark the same rounds.
    LAW_DEVICE_DIR=... LAW_WEIGHTS_DIR=... python -B time_signs.py OUT.json RUNS SOURCE [SOURCE ...]
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.environ.get("LAW_CODE_DIR", os.path.join(HERE, "..", "runs"))]
import numba as nb
import pymatching

import common as K
from common import E

import certified as CT
import device_proof as DP
import doubts as DB
import reopen as RO
import reopen_device as RD


def clocks(fs, rounds=9, least=0.1):
    """seconds of one call of every function; they take turns, so that all see the same load of the computer; the best of all turns"""
    n, best = {}, {}
    for k, f in fs.items():
        f()
        t = time.perf_counter()
        f()
        n[k], best[k] = max(1, int(least / max(1e-7, time.perf_counter() - t))), np.inf
    for _ in range(rounds):
        for k, f in fs.items():
            t = time.perf_counter()
            for _ in range(n[k]):
                f()
            best[k] = min(best[k], (time.perf_counter() - t) / n[k])
    return best


def pairs(match, ev, runs):
    """a lightest explanation of the events of every run as pairs -> offsets, first events, second events (-1: a side)"""
    off, out = np.zeros(len(ev) + 1, dtype=np.int64), []
    for i in runs:
        x = match.decode_to_matched_dets_array(ev[i])
        out.append(x)
        off[i + 1] = len(x)
    p = np.concatenate(out).astype(np.int64) if out else np.zeros((0, 2), dtype=np.int64)
    u, v = np.where(p[:, 0] < 0, p[:, 1], p[:, 0]), np.where(p[:, 0] < 0, p[:, 0], p[:, 1])
    return np.cumsum(off), u.copy(), v.copy()


def lists(R):
    i, e = np.nonzero(R)
    return np.searchsorted(i, np.arange(len(R) + 1)).astype(np.int64), e.astype(np.int64)


def one(spec, n, net, G=10.0, z0=4, block=100):
    """G = 10 in the units of the weights as in the main table, or None: half of the weighted distance"""
    import stim
    if spec.startswith("sim:"):                                                      # circuit noise as in the training of the networks: sim:d:rounds:basis:p
        _s, d, T, sb, p = spec.split(":")
        d, T, p = int(d), int(T), float(p)
        w = K.World(d, sb, p, T)
        lat = RO.Lattice(d, T, sb)
        lat.mapped = np.ones(lat.nd, dtype=np.uint8)
        dem = str(w.circuit.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True).flattened())
        dets = np.asarray(w.circuit.compile_detector_sampler(seed=20261227).sample(n), dtype=np.uint8)
    else:
        ex = DP.Experiment(spec, lambda *a: None)
        ex.onto_standard(lambda *a: None)
        d, T, sb, n = ex.d, ex.layers, ex.sym["standard_basis"], min(n, len(ex.obs))
        dem = RD.renumber(ex.priors["rl"], ex.m, ex.n_std)
        lat = RD.Lattice(ex, dem)
        dets = ex.standard(ex.dets[:n])
    cm = pymatching.Matching.from_detector_error_model(stim.DetectorErrorModel(dem), enable_correlations=True)
    prove = RO.Prover(lat, dem, cm)
    g = prove.g if spec.startswith("sim:") else lat.g
    doubt, room = RO.Doubt(g), RD.Room(g)
    if G is None:
        G = room.D / 2
    layer = lat.kind_layer[g.dets] % (T + 1)
    places, by_round = RD.Places(g, layer), [np.flatnonzero(layer == t) for t in range(T + 1)]
    t0 = time.perf_counter()
    sg = DB.Signs(g.a, g.b, g.w, g.n, layer, T + 1)
    t_tables = time.perf_counter() - t0
    fwd = CT._forward({"torch": False}, net, d, lambda *a: None)[0]
    dec = np.concatenate([np.asarray(fwd(E.encode(dets[i:i + block], d, T, sb))[0]).astype(np.uint8) for i in range(0, n, block)])
    s = RO.Shots(lat, dets, dec)
    e = prove.edge[s.c]

    def edges(kept):
        q = kept & (e >= 0)
        return (np.bincount(s.b[q] * g.m + e[q], minlength=n * g.m).reshape(n, g.m) & 1).astype(np.uint8)

    left, flips, kept = RD.give_back(s, np.zeros((n, T + 1), dtype=bool))
    ev, L = np.ascontiguousarray(left[:, g.dets]).astype(np.uint8), edges(kept)
    A, half = L ^ g.correction(ev).astype(np.uint8), room.D / 2 - 1e-3
    # ---- the slow programs
    gap = np.abs(doubt(left, g.answer(g.correction(ev))))
    low, delta = np.flatnonzero(gap < G + 0.5), np.full((n, T + 1), np.inf)
    if len(low):
        delta[low] = places(ev[low], T + 1)
    r = room(A)
    r = np.stack([r[:, v].min(axis=1) if len(v) else np.full(n, np.inf) for v in by_round], axis=1)
    hot = (delta < G) | (r < half)
    # ---- the fast ones
    some = np.flatnonzero(ev.any(axis=1))
    k = g.match.num_detectors
    f_left = lambda: pairs(g.match, ev[:, :k], some)                                                                # noqa: E731
    off, pu, pv = f_left()
    f_delta = lambda: sg.deltas(off, pu, pv, G, each=False)                                                         # noqa: E731
    x, hard = f_delta()
    loff, ledge = lists(L)
    f_whole = lambda: sg.whole(off, pu, pv, loff, ledge)                                                            # noqa: E731
    aoff, aedge = f_whole()

    def f_room():
        w = np.flatnonzero(sg.narrow(aoff, aedge, half))
        return w, sg.rooms(aoff, aedge, half, w)
    w, y = f_room()
    fast = x < G
    fast[w] |= y < half
    B = np.zeros((n, g.m), dtype=np.uint8)
    B[np.repeat(np.arange(n), np.diff(aoff)), aedge] = 1
    both = np.isfinite(x) & np.isfinite(delta)
    control = {"rounds marked by the slow programs": int(hot.sum()), "by the fast ones": int(fast.sum()), "marked by one only": int((hot != fast).sum()), "missed by the fast ones": int((hot & ~fast).sum()), "runs with other marks": int((hot != fast).any(axis=1).sum()), "runs with another correction": int((A != B).any(axis=1).sum()),
               "runs whose sweep did not end": int(hard.sum()), "matchings for them": int(sg.matchings), "runs that had to be looked at": int(sg.looked), "largest |difference| of delta below the threshold": float(np.abs(x - delta)[both & (delta < G)].max()) if (both & (delta < G)).any() else 0.0,
               "rounds with delta below that of the slow program": int((x[both] < delta[both] - 0.01).sum()), "above it": int((x[both] > delta[both] + 0.01).sum()), "rounds compared": int(both.sum())}
    # ---- runs in doubt: the strong matching again, and the last check of every run
    near = np.zeros_like(hot)
    for t in range(T + 1):
        near[:, max(0, t - z0):t + z0 + 1] |= fast[:, t:t + 1]
    todo = np.flatnonzero(fast.any(axis=1))
    again, _fl, kept2 = RD.give_back(s, near)
    again, L2 = np.ascontiguousarray(again[:, :cm.num_detectors]).astype(np.uint8), edges(kept2)
    f_again = lambda: [cm.decode_to_edges_array(again[i], enable_correlations=True) for i in todo]                  # noqa: E731
    F = B.copy()
    for i, q in zip(todo, f_again()):
        F[i] = L2[i]
        for u, v in np.asarray(q):
            u, v = (int(u), int(v)) if u >= 0 else (int(v), int(u))
            if g.pos[u] >= 0:
                c = prove.find(u, v)
                if c >= 0:
                    F[i, c] ^= 1
    foff, fedge = lists(F)
    f_check = lambda: sg.narrow(foff, fedge, d / 2 - 1e-3, faults=True)                                             # noqa: E731
    count = RD.Room(g)
    count.w = np.ones(g.m, dtype=np.float32)
    slow_check = (count(F) < d / 2 - 1e-3).any(axis=1)
    control["last check: runs that differ"] = int((slow_check != f_check()).sum())
    allev = np.ascontiguousarray((dets * lat.mapped)[:, :cm.num_detectors]).astype(np.uint8)
    sec = clocks({"strong": lambda: cm.decode_batch(allev, enable_correlations=True), "left": f_left, "delta": f_delta, "whole": f_whole, "room": f_room, "again": f_again, "check": f_check})
    sec = {k: v / n for k, v in sec.items()}
    u = {k: v / sec["strong"] for k, v in sec.items()}
    return {"source": spec, "runs": n, "d": d, "layers": T + 1, "checks": int(g.n), "edges": int(g.m), "events per run": float(allev.sum() / n), "leftovers per run": float(ev.sum() / n), "runs with leftovers": len(some) / n,
            "runs in which delta was needed": sg.looked / n, "runs in doubt": len(todo) / n, "control": control, "seconds for the tables": t_tables, "seconds per run": sec, "in units of the strong matching": u,
            "signs": u["delta"] + u["whole"] + u["room"], "everything behind the network": sum(v for k, v in u.items() if k != "strong")}


def main(dest, runs, specs):
    CT._t0()
    net, out = K.load_net("fast"), []
    for spec in specs:                                                               # SOURCE or SOURCE*RUNS
        spec, _x, k = spec.partition("*")
        sim = spec.startswith("sim:")
        x = one(spec, int(k or runs), net, None if sim else 10.0, block=20 if sim else 100)
        out.append(x)
        print(spec, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items() if k not in ("source", "control", "seconds per run", "in units of the strong matching")})
        print("  control:", x["control"])
        print("  microseconds:", {k: round(1e6 * v, 1) for k, v in x["seconds per run"].items()})
        print("  in units of one correlated matching:", {k: round(v, 3) for k, v in x["in units of the strong matching"].items()}, flush=True)
        with open(dest, "w", encoding="utf-8", newline="\n") as fh:
            json.dump({"versions": {"pymatching": pymatching.__version__, "numba": nb.__version__, "numpy": np.__version__}, "runs": out}, fh, indent=1)


def run(job, task, out_dir, log=print):
    """the same in the cloud: a second machine (kind "time_signs" of kjob.py)"""
    import platform
    log("machine: %s, %s" % (platform.processor() or platform.machine(), next((x.split(":")[1].strip() for x in open("/proc/cpuinfo") if x.startswith("model name")), "?") if os.path.exists("/proc/cpuinfo") else "?"))
    main(os.path.join(out_dir, "%s_time_signs.json" % task["tag"]), int(task.get("runs", 300)), task["sources"])
    return {"tag": task["tag"], "sources": len(task["sources"])}


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3:])
