#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
two_programs.py -- the rule written twice: the program that decoded the runs of the tables (reopen.py, reopen_device.py) and the reference program of the repository (folder doubts/), on the same
simulated runs with the same released network.  Compared run by run: what the network leaves, the rounds in doubt, the answer after step 3, the outcome of the last check, the events that the strong
decoder sees.  The two programs number the edges differently, so among several lightest explanations of the same leftovers they may take another one; these runs are counted (the signs refer to the
explanation in use).  The reference program gets the weights of the older one, which counts every piece of a mechanism as an edge of its own, as matching programs do; by itself it counts a mechanism once.
    LAW_WEIGHTS_DIR=... python -B two_programs.py OUT.json D NOISE RUNS [D NOISE RUNS ...]
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..")
sys.path[:0] = [os.environ.get("LAW_CODE_DIR", os.path.join(HERE, "..", "runs"))]
import pymatching
import stim

import common as K
from common import E

import certified as CT
import reopen as RO
import reopen_device as RD


def old(world, dets, d, T, basis, fwd, z0, block=20):
    n = len(dets)
    dem = str(world.circuit.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True).flattened())
    lat = RO.Lattice(d, T, basis)
    lat.mapped = np.ones(lat.nd, dtype=np.uint8)
    cm = pymatching.Matching.from_detector_error_model(stim.DetectorErrorModel(dem), enable_correlations=True)
    prove = RO.Prover(lat, dem, cm)
    g = prove.g
    room, layer = RD.Room(g), lat.kind_layer[g.dets] % (T + 1)
    G, places = room.D / 2, RD.Places(g, layer)
    dec = np.concatenate([np.asarray(fwd(E.encode(dets[i:i + block], d, T, basis))[0]).astype(np.uint8) for i in range(0, n, block)])
    s = RO.Shots(lat, dets, dec)
    edge = prove.edge[s.c]

    def edges(kept):
        q = kept & (edge >= 0)
        return (np.bincount(s.b[q] * g.m + edge[q], minlength=n * g.m).reshape(n, g.m) & 1).astype(np.uint8)
    left, flips, kept = RD.give_back(s, np.zeros((n, T + 1), dtype=bool))
    R = g.correction(left[:, g.dets]).astype(np.uint8)
    A, answer = edges(kept) ^ R, flips ^ g.answer(R)
    ends = [(int(g.dets[a]), int(g.dets[b]) if b < g.n else -int(b - g.n) - 1) for a, b in zip(g.a, g.b)]
    path = [frozenset(ends[e] for e in np.flatnonzero(x)) for x in R]
    delta, r = places(left[:, g.dets], T + 1), room(A)
    r = np.stack([r[:, layer == t].min(axis=1) if (layer == t).any() else np.full(n, np.inf) for t in range(T + 1)], axis=1)
    hot = (delta < G) | (r < room.D / 2 - 1e-3)
    near = np.zeros_like(hot)
    for t in range(T + 1):
        near[:, max(0, t - z0):t + z0 + 1] |= hot[:, t:t + 1]
    given, flips2, kept2 = RD.give_back(s, near)
    L2, seen = edges(kept2), np.zeros(n, dtype=int)
    for i in np.flatnonzero(hot.any(axis=1)):
        answer[i] = flips2[i] ^ cm.decode_batch(given[i:i + 1, :cm.num_detectors], enable_correlations=True)[0, 0]
        A[i], seen[i] = L2[i], given[i].sum()
        for u, v in np.asarray(cm.decode_to_edges_array(given[i, :cm.num_detectors], enable_correlations=True)):
            u, v = (int(u), int(v)) if u >= 0 else (int(v), int(u))
            if g.pos[u] >= 0:
                A[i, prove.find(u, v)] ^= 1
    count = RD.Room(g)
    count.w = np.ones(g.m, dtype=np.float32)
    return {"doubt": hot, "answer": answer, "failed": (count(A) < d / 2 - 1e-3).any(axis=1), "seen": seen, "delta": delta, "left": left, "path": path, "weight": g.cost(R), "weights": dict(zip(ends, g.w.tolist()))}


def new(circuit, dem, layer, dets, stage, z0, weights=None):
    from doubts import Pair
    from doubts.graph import Graph
    g = Graph(dem)
    if weights:
        g.w = np.array([weights[(int(g.detectors[a]), int(g.detectors[b]) if b < g.n else -int(b - g.n) - 1)] for a, b in zip(g.u, g.v)])
    pair = Pair(dem, stage, layer, z=z0, graph=g)
    r = pair(dets, "doubts, before the last check")
    g = pair.graph
    A = pair.edges_of(r.corrections)
    R = np.zeros_like(A)
    off, pu, pv = pair.explain(r.left)
    aoff, aedge = pair.signs.whole(off, pu, pv, np.zeros(len(dets) + 1, dtype=np.int64), np.zeros(0, dtype=np.int64))
    R[np.repeat(np.arange(len(dets)), np.diff(aoff)), aedge] = 1
    ends = [(int(g.detectors[a]), int(g.detectors[b]) if b < g.n else -int(b - g.n) - 1) for a, b in zip(g.u, g.v)]
    path = [frozenset(ends[e] for e in np.flatnonzero(x)) for x in R]
    return {"doubt": r.doubt, "answer": r.answer, "failed": np.isin(np.arange(len(dets)), r.failed_check), "seen": r.seen, "delta": r.delta, "left": r.left, "path": path, "weight": R @ g.w}


def main(dest, todo):
    CT._t0()
    out, net = [], K.load_net("fast")
    sys.path[:0] = [REPO, os.path.join(REPO, "released_network")]
    from stage import Released, experiment
    for d, p, n in todo:
        d, p, n = int(d), float(p), int(n)
        for basis in "XZ":
            w = K.World(d, basis, p, d)
            dets = np.asarray(w.circuit.compile_detector_sampler(seed=1000 * d + n).sample(n), dtype=np.uint8)
            a = old(w, dets, d, d, basis, CT._forward({"torch": False}, net, d, lambda *x: None)[0], 4)
            circuit, dem, layer = experiment(d, d, basis, p)
            assert str(circuit) == str(w.circuit)
            b = new(circuit, dem, layer, dets, Released(K.weight_path("fast"), d, d, basis), 4, a["weights"])
            asked, other = a["doubt"].any(axis=1) | b["doubt"].any(axis=1), np.array([x != y for x, y in zip(a["path"], b["path"])])
            m, same = (a["doubt"] != b["doubt"]).any(axis=1), np.abs(a["weight"] - b["weight"]) < 1e-3
            x = {"d": d, "p": p, "basis": basis, "runs": n, "other leftovers": int((a["left"] != b["left"]).any(axis=1).sum()), "another explanation of the leftovers": int(other.sum()), "of another weight": int((~same).sum()),
                 "with the same explanation: rounds missed": int((a["doubt"] & ~b["doubt"])[~other].sum()), "marked more": int((~a["doubt"] & b["doubt"])[~other].sum()), "another answer": int((a["answer"] != b["answer"])[~other].sum()), "another outcome": int((a["failed"] != b["failed"])[~other].sum()),
                 "rounds in doubt": int(a["doubt"].sum()), "in the other program": int(b["doubt"].sum()), "in one only": int((a["doubt"] != b["doubt"]).sum()), "missed by the new one": int((a["doubt"] & ~b["doubt"]).sum()),
                 "runs with other marks": int(m.sum()), "runs asked": int(asked.sum()), "other answer": int((a["answer"] != b["answer"]).sum()), "other outcome of the last check": int((a["failed"] != b["failed"]).sum()),
                 "failed": int(a["failed"].sum()), "events seen": [int(a["seen"].sum()), int(b["seen"].sum())], "of all": int(dets.sum())}
            out.append(x)
            print(x, flush=True)
            json.dump(out, open(dest, "w", encoding="utf-8", newline="\n"), indent=1)


if __name__ == "__main__":
    q = sys.argv[2:]
    main(sys.argv[1], [q[i:i + 3] for i in range(0, len(q), 3)])
