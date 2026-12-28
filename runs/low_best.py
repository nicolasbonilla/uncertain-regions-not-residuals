#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
low_best.py -- the best use of a released network at low noise, on the SAME shots as the finished low-noise runs
(trust_sampled.py; their seeds, blocks and rows come in a file made by processors/cert_rows_build.py).

STEP 1, every shot of the run, sampled again:
    plain matching (control: it must be wrong exactly on the stored shots);
    the correlated matching of the library (both kinds of checks, its own rule);
    matching with the weights of the shot (conditional.py: 0.9 and 0.1 fixed before; exact, fastgap.py): answer and gap.
STEP 2, only on the candidates = stored shots, shots on which one of the three above is wrong, shots with a gap <= G:
    the network again (control: the released pipeline must be wrong exactly where it was stored);
    the network as ADVICE on top of the weights of the shot: listed edges cost (1 - tau) times their weight, tau = 1/4, 1/2, 1;
    the same on the plain weights (control against the stored answers);
    the GUARD of the released pipeline: proofs and margin (conditional.shots_of) where its answer is not the lightest one's;
    COMMIT, PROVE, FALL BACK: does the pipeline's OWN correction (network + matching of what is left) have a proof, in number of faults, in
    the plain weights and in the weights of the shot, and is anything left at all.  Accepted: its answer; not accepted: the answer of a
    matching of the ORIGINAL events.
Every shot of the first `all_blocks` blocks is a candidate too: shares of accepted shots.
A shot that is no candidate has the right answer in step 1 with a gap above G: advice can change it only if the listed edges on one
path weigh more than G / tau; the candidates are stored with their gaps, so that this can be judged (no change in the last bins).

Task: file, all_blocks, cases (names) or all, gap (one number per noise level, {"0.001": 15}), workers, batch, blocks (at most, for tests), limit_s, tag.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import threading
import time
import traceback

import numpy as np
import pymatching

import common as K
from common import E, P

TAUS = (0.25, 0.5, 1.0)
G_ = {}


def _setup(d, T, basis, p):
    import conditional as CO
    import fastgap as FG
    import proofgraph as PG
    import stim
    import weighted_guard as WG
    w = K.World(d, basis, p, T)
    dem = str(w.circuit.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True).flattened())
    g = PG.Graph.from_dem(dem)
    C = CO.Conditional(g, dem)
    q = FG.Fast(C)
    cm = pymatching.Matching.from_detector_error_model(stim.DetectorErrorModel(dem), enable_correlations=True)
    G_.update(key=(d, T, basis, p), w=w, g=g, C=C, q=q, cm=cm, W=WG.Weighted(g), U=WG.Weighted(g, np.ones(g.m)), nd=g.nd)
    x = np.zeros((2, g.nd), dtype=np.uint8)                                 # compiled here, before the workers start
    q.costs(x[:, g.dets], C.other_kind(x))
    q.costs(x[:, g.dets], W=np.tile(g.w, (2, 1)))
    return G_


def _init(d, T, basis, p):
    if G_.get("key") != (d, T, basis, p):
        _setup(d, T, basis, p)


def _open(packed):
    return np.unpackbits(packed, axis=1, count=G_["nd"])


def _block(a):
    """step 1 on one block"""
    blk, packed, obs, stored, gmax = a
    g, C = G_["g"], G_["C"]
    dets = _open(packed)
    t = [time.perf_counter()]
    plain = (np.asarray(P.pm_decode(G_["w"].matcher, dets)).astype(np.uint8) ^ obs).astype(np.uint8)
    t.append(time.perf_counter())
    cm = G_["cm"]
    corr = (np.asarray(cm.decode_batch(np.ascontiguousarray(dets[:, :cm.num_detectors]), enable_correlations=True), dtype=np.uint8)[:, 0] ^ obs).astype(np.uint8)
    t.append(time.perf_counter())
    c, D, by = G_["q"].costs(dets[:, g.dets], C.other_kind(dets))
    t.append(time.perf_counter())
    a0, gap = (c[1] < c[0]).astype(np.uint8), np.abs(c[1] - c[0])
    bad = a0 ^ obs
    take = np.union1d(np.flatnonzero(plain | corr | bad | (gap <= gmax)), stored).astype(np.int64)
    h = np.histogram(np.minimum(gap, 99.5), bins=np.arange(0, 101))[0]
    return {"blk": blk, "plain_wrong": np.flatnonzero(plain), "take": take, "packed": packed[take], "obs": obs[take], "plain": plain[take], "corr": corr[take],
            "a0": a0[take], "gap": gap[take].astype(np.float32), "D": D[take].astype(np.float32), "n": [int(plain.sum()), int(corr.sum()), int(bad.sum())], "hist": h, "by": by,
            "sec": [t[1] - t[0], t[2] - t[1], t[3] - t[2]]}


def _advice(a):
    """the network's list as advice: answers for every tau, on the weights of the shot and on the plain ones"""
    k, packed, listed = a
    g, C = G_["g"], G_["C"]
    dets, R = _open(packed), np.unpackbits(listed, axis=1, count=g.m).astype(np.float64)
    ev, out = dets[:, g.dets], {}
    for name, w in (("shot", C.weights(dets)), ("plain", np.tile(g.w, (len(dets), 1)))):
        for tau in TAUS:
            c, _D, _k = G_["q"].costs(ev, W=w * (1.0 - tau * R))
            out["%s_%g" % (name, tau)] = (c[1] < c[0]).astype(np.uint8)
            out["gap_%s_%g" % (name, tau)] = np.abs(c[1] - c[0]).astype(np.float32)
    return k, out


def _proofs(a):
    import conditional as CO
    k, packed, whole = a
    dets, R, C = _open(packed), np.unpackbits(whole, axis=1, count=G_["g"].m), G_["C"]
    if not G_["g"].explains(R, dets[:, G_["g"].dets]).all():
        raise SystemExit("the correction of the pipeline does not explain the events: stop")
    o = CO.shots_of(C, G_["W"], dets)
    o["own_faults"], o["own_plain"] = G_["U"].proven(R), G_["W"].proven(R)
    o["own_shot"] = 2 * C.flood(R, C.weights(dets)) >= o["D_conditional"] - 1e-4
    o["own_answer"] = G_["g"].answer(R)
    return k, o


def _call(a):
    """a stop inside a worker is told to the parent (a SystemExit in a worker would leave the pool waiting for ever)"""
    name, x = a
    try:
        return True, globals()[name](x)
    except BaseException as exc:
        return False, "%s: %r\n%s" % (name, exc, traceback.format_exc())


def _bounded(pool, name, items, ahead):
    """imap_unordered that never holds more than `ahead` items at once"""
    room, stop = threading.Semaphore(ahead), threading.Event()

    def feed():
        for x in items:
            room.acquire()
            if stop.is_set():
                return
            yield name, x
    try:
        for good, r in pool.imap_unordered(_call, feed(), chunksize=1):
            room.release()
            if not good:
                raise SystemExit(r)
            yield r
    finally:
        stop.set()
        room.release()


def run(job, task, out_dir, log=print):
    import certified as CT
    import conditional as CO
    import device_proof as DP
    import fastgap as FG
    tag, here = task["tag"], os.path.dirname(os.path.abspath(__file__))
    limit = min(float(job.get("limit_s", 3e4)), float(task.get("limit_s", 3e4)))
    path = task["file"] if os.path.isabs(task["file"]) else os.path.join(here, task["file"])
    src, net = json.load(open(path, encoding="utf-8")), K.load_net(task.get("model", job["model"]))
    workers, ctx = int(task.get("workers", 4)), mp.get_context(task.get("start", "fork"))
    out = {"tag": tag, "net_sha256": getattr(net, "sha256", None), "taus": list(TAUS), "constants": [CO.SURE, CO.MISS, CO.FLOOR, CO.TOP], "margin": CO.MARGIN, "cases": [],
           "versions": {"pymatching": pymatching.__version__, "numpy": np.__version__}}
    for c in src["cases"]:
        name = "%s_p%s_%s" % (c["tag"], ("%g" % c["p"]).replace("0.", ""), c["basis"].lower())
        if task.get("cases") and name not in task["cases"]:
            continue
        if time.time() - CT._t0() > limit:
            log("time limit reached before %s" % name)
            break
        t0 = time.time()
        d, T, basis, p, B = int(c["d"]), int(c["T"]), c["basis"], float(c["p"]), int(c["block"])
        gmax, n_all = float(task["gap"]["%g" % p]), int(task.get("all_blocks", 1))
        _setup(d, T, basis, p)
        w, g, C = G_["w"], G_["g"], G_["C"]
        names = c["decoders"]
        ip, ih = names.index("plain"), names.index("hard")
        by = {}
        for blk, idx, mask in c["rows"]:
            by.setdefault(int(blk), {})[int(idx)] = int(mask)
        n_blocks = min(int(c["blocks"]), int(task.get("blocks", 1 << 60)))
        sampler = w.circuit.compile_detector_sampler(seed=int(c["seed"]))
        state = {"cut": False, "sampled": 0}
        x, _o = w.circuit.compile_detector_sampler(seed=991).sample(300, separate_observables=True)
        far = FG.compare(C, np.asarray(x, dtype=np.uint8))
        log("%s: fast costs against the matching program on %d shots: largest difference %.2e, other class %d" % ((name,) + far))
        if far[2] or far[1] > 1e-2:
            raise SystemExit("the fast costs are not the ones of the matching program: stop")

        def blocks():
            for blk in range(n_blocks):
                if time.time() - CT._t0() > limit:
                    state["cut"] = True
                    return
                dets, obs = sampler.sample(B, separate_observables=True)
                state["sampled"] += 1
                yield blk, np.packbits(np.asarray(dets, dtype=np.uint8), axis=1), np.asarray(obs, dtype=np.uint8).reshape(B, -1)[:, 0], np.array(sorted(by.get(blk, {})), dtype=np.int64), (np.inf if blk < n_all else gmax)
        got, tot, hist, sec, slow = [], np.zeros(3, np.int64), np.zeros(100, np.int64), np.zeros(3), 0
        with ctx.Pool(workers, initializer=_init, initargs=(d, T, basis, p)) as pool:
            for r in _bounded(pool, "_block", blocks(), 4 * workers):
                want = sorted(i for i, m in by.get(r["blk"], {}).items() if (m >> ip) & 1)
                if want != [int(i) for i in r["plain_wrong"]]:              # control 1, on every shot
                    raise SystemExit("%s: plain matching is not wrong exactly on the stored shots of block %d: the shots were not reproduced: stop" % (name, r["blk"]))
                got.append(r)
                tot += r["n"]
                hist += r["hist"]
                sec += r["sec"]
                slow += r["by"]
                if len(got) % 200 == 0:
                    log("%s: %d of %d blocks, %.0f s; errors plain / correlated / weights of the shot %r" % (name, len(got), n_blocks, time.time() - t0, tot.tolist()))
            got.sort(key=lambda r: r["blk"])
            n, t1 = len(got) * B, time.time()
            if not got:
                break
            a = {k: np.concatenate([r[k] for r in got]) for k in ("packed", "obs", "plain", "corr", "a0", "gap", "D")}
            a["blk"], a["idx"] = np.concatenate([np.full(len(r["take"]), r["blk"]) for r in got]).astype(np.int32), np.concatenate([r["take"] for r in got]).astype(np.int32)
            a["mask"] = np.array([by.get(int(b), {}).get(int(i), 0) for b, i in zip(a["blk"], a["idx"])], dtype=np.int32)
            m = len(a["obs"])
            log("%s: step 1: %d shots, %.0f s (%.0f us per shot and worker; %d by the matching program); errors plain %d, correlated %d, weights of the shot %d; candidates %d"
                % (name, n, t1 - t0, 1e6 * sec.sum() / n, slow, tot[0], tot[1], tot[2], m))
            # step 2: the network on the candidates
            ex = DP.Standard("uniform:%d:%s:%d:%g" % (d, basis, T, p), 4, 1, lambda *_a: None)
            if (ex.g.a != g.a).any() or (ex.g.b != g.b).any():
                raise SystemExit("two graphs for one experiment: stop")
            lst = DP.ListOf(ex, lambda *_a: None)
            fwd, _exact, finfo = CT._forward(task, net, d, log)
            step, rel, own, whole, left, strange, done = int(task.get("batch", 256)), [], [], [], [], [], 0
            for s in range(0, m, step):
                if time.time() - CT._t0() > limit + float(task.get("grace_s", 3000)):
                    raise SystemExit("%s: no time for the network on all the candidates: stop" % name)
                dets = _open(a["packed"][s:s + step])
                dec = fwd(E.encode(dets, d, T, basis))[0]
                pre, res = P.postprocess(dets, dec, d, T, basis)
                rel.append((pre ^ P.pm_decode(w.matcher, res)).astype(np.uint8))
                _L, R, lf, st, _r = lst.lists(dets, dec)
                own.append(np.packbits(R, axis=1))
                whole.append(np.packbits(R ^ g.correction(lf), axis=1))
                left.append(lf.sum(axis=1).astype(np.int16))
                strange.append(st)
                done += len(dets)
            a["released"], a["no_edge"], own, whole, a["left"] = np.concatenate(rel) ^ a["obs"], np.concatenate(strange), np.concatenate(own), np.concatenate(whole), np.concatenate(left)
            dr = int((a["released"] != ((a["mask"] >> ih) & 1)).sum())      # control 2
            t2 = time.time()
            log("%s: the network on %d candidates, %.0f s; released pipeline differs from the stored answer on %d" % (name, m, t2 - t1, dr))
            if dr:
                raise SystemExit("an answer stored by the run did not come back: stop")
            parts = [None] * len(range(0, m, 200))
            for k, o in _bounded(pool, "_advice", ((k, a["packed"][s:s + 200], own[s:s + 200]) for k, s in enumerate(range(0, m, 200))), 4 * workers):
                parts[k] = o
            for k in parts[0]:
                a["adv_" + k] = np.concatenate([o[k] for o in parts])
            dc = {}
            for tau in TAUS:                                                # control 3: advice on the plain weights, on the stored shots
                key = "tau=%.4f" % tau
                if key in names:
                    st = a["mask"] > 0
                    x = (a["adv_plain_%g" % tau] ^ a["obs"])[st] != ((a["mask"][st] >> names.index(key)) & 1)
                    dc[key] = [int(x.sum()), int((x & (a["adv_gap_plain_%g" % tau][st] > 1e-2)).sum()), int(st.sum())]
            t3 = time.time()
            # step 3: proofs where the released answer is not the lightest one's, on every stored shot and on every small gap
            need = np.flatnonzero((a["blk"] < n_all) | (a["mask"] > 0) | (a["released"] ^ a["obs"] != a["a0"]) | (a["corr"] > 0) | (a["gap"] <= CO.MARGIN))
            parts = [None] * len(range(0, len(need), 50))
            for k, o in _bounded(pool, "_proofs", ((k, a["packed"][need[s:s + 50]], whole[need[s:s + 50]]) for k, s in enumerate(range(0, len(need), 50))), 4 * workers):
                parts[k] = o
            pr = {k: np.concatenate([o[k] for o in parts]) for k in parts[0]} if parts else {}
            pr["at"] = need.astype(np.int64)
        if len(need) and ((pr["own_answer"] != (a["released"] ^ a["obs"])[need]) & ~a["no_edge"][need]).any():
            log("%s: the edges of the pipeline and its answer differ on %d shots (ties of the matching of what is left)" % (name, int(((pr["own_answer"] != (a["released"] ^ a["obs"])[need]) & ~a["no_edge"][need]).sum())))
        if len(need) and ((np.abs(pr["gap_conditional"] - a["gap"][need]) > 1e-2) | ((pr["a0_conditional"] != a["a0"][need]) & (a["gap"][need] > 1e-2))).any():
            raise SystemExit("the two programs do not agree on a gap: stop")
        rec = {"name": name, "d": d, "T": T, "basis": basis, "p": p, "seed": int(c["seed"]), "source_tag": c["tag"], "shots": n, "shots_of_the_run": int(c["shots"]), "cut": state["cut"] or n < int(c["shots"]),
               "stored_failures": c["failures"], "errors": {"plain": int(tot[0]), "library_correlated": int(tot[1]), "weights_of_the_shot": int(tot[2])},
               "candidates": m, "gap_of_the_candidates": gmax, "all_blocks": n_all, "control_released_differs": dr, "control_advice_on_plain_weights": dc, "shots_with_proofs": len(need),
               "gap_histogram": hist.tolist(), "fast_against_matching": list(far), "seconds": {"step1": t1 - t0, "network": t2 - t1, "advice": t3 - t2, "proofs": time.time() - t3},
               "us_per_shot": {"plain": 1e6 * sec[0] / n, "library_correlated": 1e6 * sec[1] / n, "weights_of_the_shot": 1e6 * sec[2] / n}, "forward": finfo}
        out["cases"].append(rec)
        a.pop("packed")
        np.savez_compressed(os.path.join(out_dir, "%s_%s.npz" % (tag, name)), **a, **{"proof_" + k: v for k, v in pr.items()})
        with open(os.path.join(out_dir, "%s_low_best.json" % tag), "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
        log("%s: DONE, %d shots, %.0f s; advice on plain weights differs from the stored answers (all, not a tie, of) %r" % (name, n, time.time() - t0, dc))
    return {"tag": tag, "cases": len(out["cases"])}
