#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
one_run.py -- one recorded run of the processor, for the first figure: its events, what the network leaves, and the two signs of doubt round by round.

The run is the FIRST of the record d7_at_q6_7, basis X, 50 cycles, in which the strong matching errs on the leftovers and is right on the rounds around a
doubt and on all events (read from the stored answers of law-redev-b).  Everything is computed with the unchanged program of the cloud runs
(runs/reopen_device.py) and compared with what is stored for the same run.
    LAW_DEVICE_DIR=... LAW_WEIGHTS_DIR=... python -X utf8 -B processors/one_run.py OUT.json [index]
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "runs"))
import pymatching  # noqa: E402
import stim  # noqa: E402
import reopen_device as RD  # noqa: E402
from reopen_device import CT, DP, E, K, RO  # noqa: E402

SPEC, G, W = "d7_at_q6_7:X:50", 10.0, 4


def main(out, pick=None):
    f = [x for x in glob.glob(os.path.join(HERE, "..", "runs", "output", "law-redev-*", "*.npz")) if x.endswith("d7_at_q6_7_X_50.npz")]
    assert len(f) == 1, f
    z = np.load(f[0], allow_pickle=False)
    names, levels = [str(x) for x in z["names"]], [str(x) for x in z["levels"]]
    ok = np.unpackbits(z["ans"], axis=0, count=len(names)) == z["obs"][None]
    c, s, g = (names.index(k) for k in ("commit", "strong", "safe10_4"))
    found = np.flatnonzero(~ok[c] & ok[g] & ok[s])
    j = int(found[0]) if pick is None else pick
    ex = DP.Experiment(SPEC)
    ex.onto_standard()
    d, T, sb = ex.d, ex.layers, ex.sym["standard_basis"]
    dem = RD.renumber(ex.priors["rl"], ex.m, ex.n_std)
    lat = RD.Lattice(ex, dem)
    cm = pymatching.Matching.from_detector_error_model(stim.DetectorErrorModel(dem), enable_correlations=True)
    strong = lambda x: np.asarray(cm.decode_batch(np.ascontiguousarray(x[:, :cm.num_detectors]), enable_correlations=True), dtype=np.uint8)[:, 0]      # noqa: E731
    fwd = CT._forward({"torch": False, "batch": 1}, K.load_net("fast"), d, print)[0]
    dets = ex.standard(ex.dets[j:j + 1])
    dec = np.asarray(fwd(E.encode(dets, d, T, sb))[0]).astype(np.uint8)
    sh = RO.Shots(lat, dets, dec)
    layer = lat.kind_layer[lat.g.dets] % (T + 1)
    prove = RO.Prover(lat, dem, cm)

    def whole(kept, left):
        e = prove.edge[sh.c]
        k = kept & (e >= 0)
        x = np.bincount(sh.b[k] * lat.g.m + e[k], minlength=lat.g.m).reshape(1, lat.g.m)
        return ((x + lat.g.correction(left[:, lat.g.dets])) & 1).astype(np.uint8)

    first, commit = sh.first * lat.mapped, sh.base[1].copy()
    a_commit = int((strong(first) ^ commit)[0])
    none = np.zeros((1, T + 1), dtype=bool)
    left, flips, kept = RD.give_back(sh, none)
    delta = RD.Places(lat.g, layer)(left[:, lat.g.dets], T + 1)
    room = RD.Room(lat.g)
    free = room(whole(kept, left))
    free = np.stack([free[:, layer == t].min(axis=1) if (layer == t).any() else np.full(1, np.inf) for t in range(T + 1)], axis=1)
    hot = (delta < G) | (free < room.D / 2 - 1e-3)
    w = hot.copy()
    for k in range(1, W + 1):
        w[:, k:] |= hot[:, :-k]
        w[:, :-k] |= hot[:, k:]
    back, flips, _k = RD.give_back(sh, w)
    back = back * lat.mapped
    a_safe = int((strong(back) ^ flips)[0])
    rec = {"spec": SPEC, "index": j, "candidates": len(found), "of": int(ok.shape[1]), "truth": int(ex.obs[j]), "answer": {"leftovers": a_commit, "doubts": a_safe, "all": int(strong(dets)[0])}, "D": float(room.D), "G": G, "W": W,
           "layers": T + 1, "delta": [None if not np.isfinite(x) else round(float(x), 3) for x in delta[0]], "room": [round(float(x), 3) if np.isfinite(x) else None for x in free[0]], "doubt": hot[0].astype(int).tolist(), "window": w[0].astype(int).tolist(),
           "events": np.flatnonzero(dets[0]).tolist(), "left": np.flatnonzero(first[0]).tolist(), "handed": np.flatnonzero(back[0]).tolist(),
           "layer_of": (lat.kind_layer % (T + 1)).tolist(), "own": np.isin(np.arange(lat.nd), lat.g.dets).astype(int).tolist()}
    L = {k: int(z["left"][levels.index(k)][j]) for k in ("commit", "safe10_4")}
    same = {"events": len(rec["events"]) == int(z["events"][j]), "left": len(rec["left"]) == L["commit"], "handed": len(rec["handed"]) == L["safe10_4"],
            "answers": [a_commit, a_safe, rec["answer"]["all"]] == [int(x) for x in np.unpackbits(z["ans"], axis=0, count=len(names))[[c, g, s], j]],
            "margin": abs(min(x for x in rec["delta"] if x is not None) - float(z["margin"][levels.index("commit")][j])) < 0.02}
    rec["same_as_stored"] = same
    json.dump(rec, open(out, "w", encoding="utf-8"))
    print({k: v for k, v in rec.items() if k in ("index", "candidates", "of", "truth", "answer", "D", "same_as_stored")}, "stored", L, "here", len(rec["events"]), len(rec["left"]), len(rec["handed"]))
    print("delta", [x for x in rec["delta"]], "\nroom", rec["room"], "\nwindow", "".join(map(str, rec["window"])))


main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
