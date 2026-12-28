#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
local_check.py -- the last check made round by round: where the final correction leaves no room for d/2 faults, only the zone there grows (the Supplemental Material, Theorem thm:complete).

Runs of the real processor, the same files, runs and order as reopen_device.py, one released network, correlated matching as the strong decoder.
  1  the network commits, plain matching explains what is left;
  2  rounds with delta < G or room < D/2 (weights of the device) are marked, with z0 rounds on each side; without a mark no call;
  3  corrections that touch a marked round are taken back, the strong matching explains what is then left;
  4  the final correction is checked in numbers of faults: for every round the least number of edges outside the correction on a path between the sides through that round.  Rounds
     with fewer than d/2 are marked too, with z0 rounds on each side, or with twice the zone that they already had, and step 3 is repeated for this run.  It ends when every round
     has room, or when the zones cover the run: then the answer is the one of the strong matching for all events.
A zone may also have a largest half-width (task key caps, in rounds; 0 = none).  A round without room whose zone has reached it stays as the strong matching has decided it there.
Without a largest half-width the check ends with a proof or with the strong matching for all events; what the step of the whole run (reopen_device.py, proof_final) gives follows from the
stored numbers too.  Per run are stored: the answer before the check, whether there was a doubt, whether the first check passed, the events of the first call; and for each largest
half-width the final answer, the number of calls, the widest zone, whether the whole run was given, whether every round has room at the end, the events of the last call (which contain those
of the earlier ones) and the sum over all calls.  Plan and expectations: log entry 436 (written before this program was run on more than 500 runs for a trial).
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pymatching

import common as K
from common import E, P

import certified as CT
import device_proof as DP
import reopen as RO
import reopen_device as RD


def one(spec, task, net, out_dir, limit, log):
    import stim
    if time.time() - CT._t0() > limit:
        log("time limit reached before %s" % spec)
        return None
    t_case, shots, G, z0, B = time.time(), int(task.get("shots", 50000)), float(task.get("g", 10)), int(task.get("zone", 4)), int(task.get("block", 1000))
    caps = [int(c) for c in task.get("caps", [8, 16, 0])]
    ex = DP.Experiment(spec, log)
    ex.onto_standard(log)
    d, T, sb, n = ex.d, ex.layers, ex.sym["standard_basis"], min(shots, len(ex.obs))
    dem = RD.renumber(ex.priors["rl"], ex.m, ex.n_std)
    lat = RD.Lattice(ex, dem)
    g = lat.g
    cm = pymatching.Matching.from_detector_error_model(stim.DetectorErrorModel(dem), enable_correlations=True)
    strong = lambda x: np.asarray(cm.decode_batch(np.ascontiguousarray(x[:, :cm.num_detectors]), enable_correlations=True), dtype=np.uint8)[:, 0]      # noqa: E731
    plain = lambda x: g.answer(g.correction(x[:, g.dets]))                                                                                                # noqa: E731
    prove, doubt = RO.Prover(lat, dem, cm), RO.Doubt(g)
    fwd, _exact, _info = CT._forward(task, net, d, log)
    room, count = RD.Room(g), RD.Room(g)
    count.w = np.ones(g.m, dtype=np.float32)                                         # the last check counts faults, not weights
    layer = lat.kind_layer[g.dets] % (T + 1)
    places, by_round = RD.Places(g, layer), [np.flatnonzero(layer == t) for t in range(T + 1)]
    half, keep, cut, away = room.D / 2 - 1e-3, [], 0, np.abs(np.arange(T + 1)[:, None] - np.arange(T + 1)[None])

    def rounds(x):
        return np.stack([x[:, v].min(axis=1) if len(v) else np.full(len(x), np.inf) for v in by_round], axis=1)

    for s0 in range(0, n, B):
        if time.time() - CT._t0() > limit:
            log("%s cut by the clock after %d of %d shots" % (spec, s0, n))
            cut = 1
            break
        dets, obs = ex.standard(ex.dets[s0:s0 + B][:n - s0]), ex.obs[s0:s0 + B][:n - s0]
        m = len(obs)
        dec = np.asarray(fwd(E.encode(dets, d, T, sb))[0]).astype(np.uint8)
        s = RO.Shots(lat, dets, dec)
        if s0 % (20 * B) == 0:                                                       # control: the events left are those of the audit's own post-processing
            if ((s.first ^ P.postprocess(dets, dec, d, T, sb)[1])[:, lat.mapped]).any():
                raise SystemExit("what is left is not what the audit's post-processing leaves: stop")
        e = prove.edge[s.c]

        def edges(kept):
            """what is kept of the network, as edges of the device"""
            q = kept & (e >= 0)
            return (np.bincount(s.b[q] * g.m + e[q], minlength=m * g.m).reshape(m, g.m) & 1).astype(np.uint8)

        left, flips, kept = RD.give_back(s, np.zeros((m, T + 1), dtype=bool))
        low = np.flatnonzero(np.abs(doubt(left, plain(left))) < G + 0.5)
        delta = np.full((m, T + 1), np.inf)
        delta[low] = places(left[low][:, g.dets], T + 1)
        R = edges(kept) ^ g.correction(left[:, g.dets]).astype(np.uint8)
        hot = (delta < G) | (rounds(room(R)) < half)
        zone = np.where(hot, z0, -1)                                                 # half-width of the zone of every marked round

        def call(todo, zone, st):
            """the strong matching for the runs `todo` with these zones; changes st and R"""
            near = (away[None] <= zone[todo][:, :, None]).any(axis=1)                # rounds inside some zone
            full = near.all(axis=1)
            Z = np.zeros((m, T + 1), dtype=bool)
            Z[todo] = near
            left, flips, kept = RD.give_back(s, Z)
            left = left * lat.mapped
            left[todo[full]] = (dets * lat.mapped)[todo[full]]                       # everything: the strong matching on all events
            a = strong(left[todo])
            st["ans"][todo] = np.where(full, a, a ^ flips[todo])
            st["calls"][todo] += 1
            st["last"][todo] = left[todo].sum(axis=1)
            st["total"][todo] += st["last"][todo]
            st["whole"][todo[full]] = True
            E1 = edges(kept)
            for i in todo:
                r = E1[i]
                if left[i].any():
                    for u, v in np.asarray(cm.decode_to_edges_array(left[i][:cm.num_detectors], enable_correlations=True)):
                        u, v = (int(u), int(v)) if u >= 0 else (int(v), int(u))
                        if g.pos[u] < 0:
                            continue
                        x = prove.find(u, v)
                        if x < 0:
                            lost[i] = True
                        else:
                            r[x] ^= 1
                R[i] = r

        def check(look, st):
            """-> which rounds of the runs `look` have no room for d/2 faults, and whether the correction could be checked"""
            bad = rounds(count(R[look])) < d / 2 - 1e-3
            good = g.explains(R[look], dets[look][:, g.dets]) & (g.answer(R[look]) == st["ans"][look])
            bad[~good] = True
            return bad

        lost, every = np.zeros(m, dtype=bool), np.arange(m)
        st = {"ans": flips ^ plain(left), "calls": np.zeros(m, dtype=np.int16), "last": np.zeros(m, dtype=np.int64), "total": np.zeros(m, dtype=np.int64), "whole": np.zeros(m, dtype=bool)}
        todo = np.flatnonzero(hot.any(axis=1))
        if len(todo):
            call(todo, zone, st)
        bad1, R1 = check(every, st), R.copy()
        row = {"obs": obs.astype(np.uint8), "events": (dets * lat.mapped).sum(axis=1).astype(np.int32), "strong": strong(dets * lat.mapped), "before": st["ans"].copy(), "doubt": hot.any(axis=1),
               "marks": hot.sum(axis=1).astype(np.int16), "first": ~bad1.any(axis=1), "whole1": st["whole"].copy(), "left1": st["last"].astype(np.int32)}
        for cap in caps:
            now, z, R[:] = {k: v.copy() for k, v in st.items()}, zone.copy(), R1
            top = cap if cap else 2 * (T + 1)
            bad, look = bad1.copy(), every
            while True:
                grow = bad & (z[look] < top) & ~now["whole"][look][:, None]          # rounds without room whose zone can still grow
                some = grow.any(axis=1)
                if not some.any():
                    break
                look, grow = look[some], grow[some]
                z[look] = np.where(grow, np.minimum(np.where(z[look] < 0, z0, 2 * z[look]), top), z[look])
                call(look, z, now)
                bad = check(look, now)
            ok = np.zeros(m, dtype=bool)
            for q in range(0, m, 500):
                ok[q:q + 500] = ~check(every[q:q + 500], now).any(axis=1)
            for k, v in (("after", now["ans"]), ("calls", now["calls"]), ("last", now["last"].astype(np.int32)), ("total", now["total"].astype(np.int32)), ("whole", now["whole"]), ("room", ok), ("widest", z.max(axis=1).astype(np.int16))):
                row["%s_%d" % (k, cap)] = v
        row["lost"] = lost
        keep.append(row)
    if not keep:
        return None
    a = {k: np.concatenate([q[k] for q in keep]) for k in keep[0]}
    name = "%s_%s" % (task["tag"], spec.replace(":", "_").replace(".", ""))
    np.savez_compressed(os.path.join(out_dir, name + ".npz"), **a)
    ev, hand = a["events"].sum(), np.where(a["first"] | a["whole1"], a["left1"], a["events"])
    err = {k: int((a[k] != a["obs"]).sum()) for k in ["strong", "before"] + ["after_%d" % c for c in caps]}
    err["whole run"] = int((np.where(a["first"] | a["whole1"], a["before"], a["strong"]) != a["obs"]).sum())
    share = {"before": float(a["left1"].sum() / ev), "whole run": float(hand.sum() / ev)}
    share.update({"after_%d" % c: float(a["last_%d" % c].sum() / ev) for c in caps})
    share.update({"sum of all calls_%d" % c: float(a["total_%d" % c].sum() / ev) for c in caps})
    rec = {"source": spec, "name": name, "d": d, "T": ex.T, "basis": ex.basis, "D": float(room.D), "shots": len(a["obs"]), "cut": cut, "seconds": time.time() - t_case, "errors": err, "share": share,
           "runs in doubt": float(a["doubt"].mean()), "first check passed": float(a["first"].mean()), "whole runs": {str(c): float(a["whole_%d" % c].mean()) for c in caps},
           "room at the end": {str(c): float(a["room_%d" % c].mean()) for c in caps}, "corrections not found": int(a["lost"].sum())}
    log("%s: %r" % (name, {k: v for k, v in rec.items() if k not in ("source", "name", "basis")}))
    return rec


def run(job, task, out_dir, log=print):
    model = task.get("model", job["model"])
    net, limit = K.load_net(model), min(float(job.get("limit_s", 3e4)), float(task.get("limit_s", 3e4)))
    CT._t0()
    out = {"tag": task["tag"], "model": model, "net_sha256": getattr(net, "sha256", None), "versions": {"pymatching": pymatching.__version__, "numpy": np.__version__}, "experiments": [], "not_done": []}
    for spec in task["sources"]:
        rec = one(spec, task, net, out_dir, limit, log)
        (out["experiments"] if rec is not None else out["not_done"]).append(rec if rec is not None else spec)
        with open(os.path.join(out_dir, "%s_local_check.json" % task["tag"]), "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
    return {"tag": task["tag"], "experiments": len(out["experiments"]), "not_done": out["not_done"]}


if __name__ == "__main__":
    import sys
    # python local_check.py OUTDIR MODEL SHOTS SOURCE [SOURCE ...]        (a small trial on this computer; LAW_DEVICE_DIR = folder of the packed files)
    os.makedirs(sys.argv[1], exist_ok=True)
    print(run({"model": sys.argv[2], "limit_s": 3e4}, {"tag": "try", "sources": sys.argv[4:], "shots": int(sys.argv[3]), "block": 100, "torch": False}, sys.argv[1]))
