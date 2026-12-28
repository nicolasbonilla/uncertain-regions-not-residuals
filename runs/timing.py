#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
timing.py -- does it cost time to hand over the LIST of the network's corrections together with what is left?

The released pipeline applies the corrections of the network, throws the list away and matches what is left.  The theorem
of the half code (log, 2026-12-23 18:25 UTC) says that this loses information that no later decoder recovers.  If the
second decoder also receives the list, it can work on the SAME remaining events with the listed edges free (trust 1) or
cheap (trust between 1 and 2), and nothing is lost.  Question: what does that cost in decoding time and in data sent?

Every variant decodes the SAME sampled shots with the SAME program (Fusion Blossom, serial, exact minimum-weight matching;
it accepts erased edges and changed weights shot by shot), one thread, one shot per call, times taken around the call:
    raw            the original events, no network
    left           what the network leaves (the second stage of the released pipeline)
    left_list      the same events, the edges corrected by the network free (erasures): trust 1
    left_near      the same, only the listed edges with an end within `near` cells of a remaining event
    left_list_43   the same events, the listed edges at a third of their weight: trust 4/3
    raw_advice_12  the original events, the listed edges at half their weight: trust 1/2
Besides, the stock PyMatching in batch: raw events, remaining events, and the fixed graph that gives trust 1.
CONTROL: the answers of Fusion Blossom against PyMatching (raw, left) and against the fixed graphs (trust 1, 4/3, 1/2);
they may differ only where two answers cost nearly the same.  Counted, never hidden.

Task fields: d, T, basis, p, shots, seed, repeats, near, batch, torch, tag, scale, engine ("fusion_blossom").
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

import common as K
from common import E, M, P

import pairs_census as PC

VARIANTS = ("raw", "left", "left_list", "left_near", "left_list_43", "raw_advice_12")


def even(w, scale):
    return 2 * int(round(float(w) * scale))


def stats(a):
    a = np.asarray(a, dtype=np.float64) / 1000.0
    return {"mean_us": float(a.mean()), "median_us": float(np.median(a)), "p90_us": float(np.quantile(a, 0.9)), "p99_us": float(np.quantile(a, 0.99)), "max_us": float(a.max())}


def run(job, task, out_dir, log=print):
    d, T = int(task["d"]), int(task.get("T") or task["d"])
    basis, p = str(task.get("basis", "X")).upper(), float(task["p"])
    n, reps, near = int(task["shots"]), int(task.get("repeats", 3)), int(task.get("near", 4))
    scale = float(task.get("scale", 500.0))
    tag = task["tag"]
    t0 = time.time()
    net = K.load_net(task.get("model", job["model"]))
    w = K.World(d, basis, p, T)
    fx = PC.Fixed(w, [4.0 / 3.0, 1.0, 0.5], log=log)
    adv, g = fx.adv, fx.adv.g
    nd = adv.nd
    fwd, info = None, {"pass": "numpy float64"}
    if task.get("torch", True):
        import kjob
        fwd, dev, name = kjob.torch_forward_factory(net)
        info = {"pass": "torch float64", "device": dev, "device_name": name}
    forward = fwd or M.forward
    dets, obs = w.circuit.compile_detector_sampler(seed=int(task["seed"])).sample(n, separate_observables=True)
    dets = np.asarray(dets, dtype=np.uint8)
    obs = np.asarray(obs, dtype=np.uint8).reshape(n, -1)[:, 0]
    batch = int(task.get("batch") or M.auto_batch(T, d, 128))
    pre = np.zeros(n, dtype=np.uint8)
    res = np.zeros_like(dets)
    P_sub = np.zeros((n, fx.K), dtype=np.uint8)
    flips = np.zeros_like(dets)
    flag = np.zeros(n, dtype=np.uint8)
    n_other = np.zeros(n, dtype=np.int64)
    for s in range(0, n, batch):
        x = E.encode(dets[s:s + batch], d, T, basis)
        lg = forward(net, x)
        if s == 0 and fwd is not None:
            ref = M.forward(net, x[:3])
            gap, bad = float(np.abs(ref - lg[:3]).max()), int((P.threshold(ref) != P.threshold(lg[:3])).sum())
            log("%s: numpy pass against the torch pass on 3 shots: max |logit difference| %.3g, decisions that differ %d" % (tag, gap, bad))
            if bad or gap > 1e-9:
                raise SystemExit("the torch pass does not reproduce the numpy pass: stop")
        dec = P.threshold(lg)
        a, b = P.postprocess(dets[s:s + batch], dec, d, T, basis)
        pre[s:s + batch], res[s:s + batch] = a, b
        q = fx.proposals(dec.reshape(len(dec), -1))
        P_sub[s:s + batch], flips[s:s + batch], flag[s:s + batch], n_other[s:s + batch] = q
    base = adv.base_events(dets)
    x0 = base ^ flips
    log("%s: %d shots through the network in %.0f s" % (tag, n, time.time() - t0))

    # what is left must be the original events with the ends of the listed edges flipped
    u, v = np.asarray(g.u, dtype=np.int64), np.asarray(g.v, dtype=np.int64)
    par = np.asarray(g.par, dtype=np.int64)
    lists = [fx.sub[np.flatnonzero(P_sub[r])] for r in range(n)]
    for r in range(n):
        y = x0[r].copy()
        for e in lists[r]:
            y[u[e]] ^= 1
            if v[e] >= 0:
                y[v[e]] ^= 1
        if not np.array_equal(y, res[r]) or (int(par[lists[r]].sum()) + int(flag[r])) % 2 != int(pre[r]):
            raise SystemExit("the list of edges does not turn the original events into what is left: stop (shot %d)" % r)

    # reference answers with the stock matcher
    lay = w.layout
    S = np.ascontiguousarray(fx._events(x0, P_sub)[:, :fx.n_free])
    want, pm_time = {}, {}

    def timed(name, f):
        best = None
        for _ in range(max(3, reps)):
            a = time.perf_counter()
            out = f()
            b = time.perf_counter() - a
            best = b if best is None else min(best, b)
        pm_time[name] = 1e6 * best / n
        return np.asarray(out).reshape(n, -1)[:, 0].astype(np.uint8) & 1
    want["raw"] = timed("raw", lambda: w.matcher.decode_batch(dets))
    want["left"] = timed("left", lambda: w.matcher.decode_batch(res)) ^ pre
    want["left_list"] = timed("trust_1_fixed_graph", lambda: fx.free[PC.tau_key(1.0)].decode_batch(S)) ^ flag
    want["left_list_43"] = timed("trust_43_fixed_graph", lambda: fx.free[PC.tau_key(4.0 / 3.0)].decode_batch(S)) ^ flag
    want["raw_advice_12"] = timed("trust_12_fixed_graph", lambda: fx.free[PC.tau_key(0.5)].decode_batch(S)) ^ flag
    log("%s: PyMatching in batch, microseconds per shot: %s" % (tag, ", ".join("%s %.2f" % kv for kv in pm_time.items())))

    # the same graph for the other program: one boundary node per boundary edge, even whole weights
    import fusion_blossom as fb
    edges, virtual = [], []
    for e in range(g.n_edges):
        if v[e] >= 0:
            edges.append((int(u[e]), int(v[e]), even(g.w[e], scale)))
        else:
            virtual.append(nd + len(virtual))
            edges.append((int(u[e]), virtual[-1], even(g.w[e], scale)))
    solver = fb.SolverSerial(fb.SolverInitializer(nd + len(virtual), edges, virtual))
    third = [even(g.w[e] / 3.0, scale) for e in range(g.n_edges)]
    half = [even(g.w[e] / 2.0, scale) for e in range(g.n_edges)]
    cell = np.stack([np.asarray(lay["x"]) // 2, np.asarray(lay["y"]) // 2, np.asarray(lay["round"])], axis=1).astype(np.int64)

    def near_list(r):
        ev = np.flatnonzero(res[r])
        L = lists[r]
        if not len(ev) or not len(L):
            return L[:0]
        c = cell[ev]
        du = np.abs(cell[u[L]][:, None, :] - c[None, :, :]).max(axis=2).min(axis=1)
        vv = np.where(v[L] >= 0, v[L], u[L])
        dv = np.abs(cell[vv][:, None, :] - c[None, :, :]).max(axis=2).min(axis=1)
        return L[np.minimum(du, dv) <= near]
    nears = [near_list(r) for r in range(n)]
    ev_raw = [np.flatnonzero(dets[r]).tolist() for r in range(n)]
    ev_left = [np.flatnonzero(res[r]).tolist() for r in range(n)]
    ev_x0 = [np.flatnonzero(x0[r]).tolist() for r in range(n)]
    pat = {
        "raw": [fb.SyndromePattern(defect_vertices=ev_raw[r]) for r in range(n)],
        "left": [fb.SyndromePattern(defect_vertices=ev_left[r]) for r in range(n)],
        "left_list": [fb.SyndromePattern(defect_vertices=ev_left[r], erasures=lists[r].tolist()) for r in range(n)],
        "left_near": [fb.SyndromePattern(defect_vertices=ev_left[r], erasures=nears[r].tolist()) for r in range(n)],
        "left_list_43": [fb.SyndromePattern(defect_vertices=ev_left[r], dynamic_weights=[(int(e), third[e]) for e in lists[r]]) for r in range(n)],
        "raw_advice_12": [fb.SyndromePattern(defect_vertices=ev_x0[r], dynamic_weights=[(int(e), half[e]) for e in lists[r]]) for r in range(n)],
    }
    add = {"raw": np.zeros(n, dtype=np.uint8), "left": pre, "left_list": pre, "left_near": pre, "left_list_43": pre, "raw_advice_12": flag}
    empty = fb.SyndromePattern(defect_vertices=[])
    clock = time.perf_counter_ns
    big = np.iinfo(np.int64).max
    solve = {k: np.full(n, big, dtype=np.int64) for k in VARIANTS}
    whole = {k: np.full(n, big, dtype=np.int64) for k in VARIANTS}
    ans = {k: np.zeros(n, dtype=np.uint8) for k in VARIANTS}
    rng = np.random.default_rng(int(task["seed"]) + 1)
    par_l = [int(a) for a in par]
    t1 = time.time()
    for rep in range(reps):
        for k in rng.permutation(VARIANTS):
            k = str(k)
            q, sv, wh, an, ad = pat[k], solve[k], whole[k], ans[k], add[k]
            for r in range(n):
                a = clock()
                solver.solve(q[r])
                b = clock()
                sub = solver.subgraph()
                solver.clear()
                c = clock()
                if b - a < sv[r]:
                    sv[r] = b - a
                if c - a < wh[r]:
                    wh[r] = c - a
                if rep == 0:
                    f = 0
                    for e in sub:
                        f ^= par_l[e]
                    an[r] = f ^ int(ad[r])
    base_ns = []
    for _ in range(2000):
        a = clock()
        solver.solve(empty)
        solver.subgraph()
        solver.clear()
        base_ns.append(clock() - a)
    log("%s: %d timed calls in %.0f s; a call with no events takes %.2f microseconds (median)" % (tag, reps * n * len(VARIANTS), time.time() - t1, np.median(base_ns) / 1000.0))
    out = {"tag": tag, "model": task.get("model", job["model"]), "d": d, "T": T, "basis": basis, "p": p, "shots": n, "seed": int(task["seed"]), "repeats": reps, "near": near,
           "forward": info, "versions": {"fusion_blossom": getattr(fb, "__version__", None), "numpy": np.__version__},
           "events_per_shot": {"raw": float(dets.sum() / n), "left": float(res.sum() / n), "listed_edges": float(np.mean([len(a) for a in lists])),
                               "listed_edges_near_a_left_event": float(np.mean([len(a) for a in nears])), "shots_with_nothing_left": int((res.sum(axis=1) == 0).sum()),
                               "shots_with_decisions_that_are_no_edge": int((n_other > 0).sum())},
           "call_with_no_events_us": float(np.median(base_ns) / 1000.0), "pymatching_batch_us_per_shot": pm_time, "variants": {}}
    for k in VARIANTS:
        err = int((ans[k] != obs).sum())
        out["variants"][k] = {"solve": stats(solve[k]), "solve_and_answer": stats(whole[k]), "logical_errors": err,
                              "answers_that_differ_from_the_reference": None if k not in want else int((ans[k] != want[k]).sum()),
                              "logical_errors_of_the_reference": None if k not in want else int((want[k] != obs).sum())}
        log("%s %-14s solve %8.2f us (median %8.2f), with the answer %8.2f; errors %d (reference %s, answers that differ %s)"
            % (tag, k, out["variants"][k]["solve"]["mean_us"], out["variants"][k]["solve"]["median_us"], out["variants"][k]["solve_and_answer"]["mean_us"], err,
               out["variants"][k]["logical_errors_of_the_reference"], out["variants"][k]["answers_that_differ_from_the_reference"]))
    np.savez_compressed(os.path.join(out_dir, "%s_times.npz" % tag), obs=obs, raw_events=dets.sum(axis=1).astype(np.int32), left_events=res.sum(axis=1).astype(np.int32),
                        listed=np.array([len(a) for a in lists], dtype=np.int32), near=np.array([len(a) for a in nears], dtype=np.int32),
                        **{"solve_" + k: solve[k] for k in VARIANTS}, **{"whole_" + k: whole[k] for k in VARIANTS},
                        **{"answer_" + k: ans[k] for k in VARIANTS}, **{"reference_" + k: want[k] for k in want})
    out["seconds"] = time.time() - t0
    with open(os.path.join(out_dir, "%s_timing.json" % tag), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    log("%s: done in %.0f s" % (tag, out["seconds"]))
    return out
