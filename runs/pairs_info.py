#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pairs_info.py -- EVERY event of at most two fault mechanisms of a small memory experiment through a released pre-decoder,
keeping what the pre-decoder hands to the next decoder: the residual syndrome, its own flip of the observable, and the
answer that the next decoder would have to give.

Why.  A decoder that comes after the network sees the residual syndrome only.  Two events that leave the same residual and
need different answers cannot both be decoded, whatever that decoder is.  With the residual of every event of up to two
faults, the least failure probability of ANY second decoder is an exact sum to leading order in the noise; the difference
with the best decoder of the raw syndrome is information that the network destroyed by committing.
The list of mechanisms, their order and the network pass are those of pairs_census.py (setting of arXiv:2612.11630, Table 6).

Stored (npz): for the empty event, every single symptom class and every pair of classes, in this order (pairs as
numpy.triu_indices(n, 1)): number of the residual, answer needed from the next decoder, released pipeline wrong, plain
matching wrong, network flip, number of 'yes' decisions, smallest |logit|; and the table of residuals (packed bits).

Task fields: as pairs_census.py (d, T, basis, p, expect_mechanisms, precision, batch, torch, tag, count for local tests).
"""
from __future__ import annotations

import os
import time

import numpy as np

import common as K
from common import C, E, M, P

import pairs_census as PC


def classes(mech):
    cls_of, reps = {}, []
    for i, key in enumerate(mech.keys()):
        if key not in cls_of:
            cls_of[key] = len(reps)
            reps.append([i])
        else:
            reps[cls_of[key]].append(i)
    return reps


def run(job, task, out_dir, log=print):
    d, T = int(task["d"]), int(task.get("T") or task["d"])
    basis, p = str(task.get("basis", "Z")).upper(), float(task["p"])
    model = task.get("model", job["model"])
    t_start = time.time()
    net = K.load_net(model)
    w = K.World(d, basis, p, T)
    mech = C.mechanisms_from_dem(w.circuit.detector_error_model(decompose_errors=False, approximate_disjoint_errors=True))
    if task.get("expect_mechanisms") is not None and mech.n != int(task["expect_mechanisms"]):
        raise SystemExit("the list has %d mechanisms, the published one has %d: stop" % (mech.n, int(task["expect_mechanisms"])))
    reps = classes(mech)
    n_cls = len(reps)
    first = [r[0] for r in reps]
    H = mech.dense_dets(first).astype(np.uint8)
    L = mech.dense_obs(first).astype(np.uint8)[:, 0]
    nd = H.shape[1]
    fwd, finfo = PC._forward_factory(net, task, log)
    if task.get("torch", True):
        x8 = E.encode(H[:8], d, T, basis)
        lg8 = M.forward(net, x8)
        dec8, mn8 = fwd(x8)
        bad = int((dec8 != P.threshold(lg8)).sum())
        gap = float(np.abs(mn8 - np.abs(lg8.reshape(len(lg8), -1)).min(axis=1)).max())
        log("pass of the run against the numpy pass on 8 shots: decisions that differ %d, largest difference of the smallest |logit| %.3g" % (bad, gap))
        if bad or gap > 1e-9:
            raise SystemExit("the pass of the run does not reproduce the numpy pass: stop")
    iu, ju = np.triu_indices(n_cls, k=1)
    if task.get("count") is not None:
        pick = np.linspace(0, len(iu) - 1, int(task["count"])).astype(np.int64)
        iu, ju = iu[pick], ju[pick]
    I = np.concatenate([[-1], np.arange(n_cls), iu]).astype(np.int64)
    J = np.concatenate([[-1], np.full(n_cls, -1), ju]).astype(np.int64)
    n = len(I)
    log("%s: %d mechanisms, %d symptom classes, %d events of at most two faults" % (task["tag"], mech.n, n_cls, n))
    rid = np.zeros(n, dtype=np.int32)
    need = np.zeros(n, dtype=np.uint8)
    wrong = np.zeros(n, dtype=np.uint8)
    plain_wrong = np.zeros(n, dtype=np.uint8)
    pre_all = np.zeros(n, dtype=np.uint8)
    on = np.zeros(n, dtype=np.uint16)
    small = np.zeros(n, dtype=np.float32)
    store = {}
    batch = int(task.get("batch", 4096))
    limit = float(job.get("limit_s", 3e4))
    out = os.path.join(out_dir, "%s_events.npz" % task["tag"])
    done, k_chunk = 0, 0

    def dump(final):
        nb = (nd + 7) // 8
        keys = np.frombuffer(b"".join(store.keys()), dtype=np.uint8).reshape(-1, nb)     # insertion order = number
        tmp = out[:-4] + "_tmp.npz"
        np.savez_compressed(tmp, rid=rid[:done], need=need[:done], released_wrong=wrong[:done], plain_wrong=plain_wrong[:done],
                            pre_L=pre_all[:done], decisions_on=on[:done], min_abs_logit=small[:done], residuals=keys,
                            detectors=np.array([nd]), classes=np.array([n_cls]), mechanisms=np.array([mech.n]), final=np.array([int(final)]),
                            first=I[:done].astype(np.int32), second=J[:done].astype(np.int32))
        os.replace(tmp, out)

    for s in range(0, n, batch):
        if time.time() - t_start > limit:
            log("%s: time limit reached at event %d of %d" % (task["tag"], s, n))
            break
        e = min(n, s + batch)
        a, b = I[s:e], J[s:e]
        dets = np.zeros((e - s, nd), dtype=np.uint8)
        obs = np.zeros(e - s, dtype=np.uint8)
        for q in (a, b):
            ok = q >= 0
            dets[ok] ^= H[q[ok]]
            obs[ok] ^= L[q[ok]]
        dec, mn = fwd(E.encode(dets, d, T, basis))
        pre_L, res = P.postprocess(dets, dec, d, T, basis)
        hard = pre_L ^ P.pm_decode(w.matcher, res)
        kb = np.ascontiguousarray(np.packbits(res, axis=1))
        v = kb.view(np.dtype((np.void, kb.shape[1]))).ravel()
        uniq, inv = np.unique(v, return_inverse=True)
        ids = np.array([store.setdefault(u.tobytes(), len(store)) for u in uniq], dtype=np.int32)
        rid[s:e] = ids[np.ravel(inv)]
        need[s:e] = obs ^ pre_L
        wrong[s:e] = hard != obs
        plain_wrong[s:e] = np.asarray(P.pm_decode(w.matcher, dets)) != obs
        pre_all[s:e] = pre_L
        on[s:e] = dec.reshape(e - s, -1).sum(axis=1)
        small[s:e] = mn
        done = e
        k_chunk += 1
        if k_chunk % 40 == 1:
            log("%s: %d of %d events, %d different residuals, %.0f s" % (task["tag"], done, n, len(store), time.time() - t_start))
        if k_chunk % 120 == 0:
            dump(False)
    dump(done == n)
    log("%s: done %d of %d events in %.0f s; %d different residuals; released pipeline wrong on %d of the events (classes of symptoms), plain matching on %d"
        % (task["tag"], done, n, time.time() - t_start, len(store), int(wrong[:done].sum()), int(plain_wrong[:done].sum())))
    return {"tag": task["tag"], "model": model, "d": d, "T": T, "basis": basis, "p": p, "events": int(n), "done": int(done),
            "residuals": len(store), "released_wrong_classes": int(wrong[:done].sum()), "plain_wrong_classes": int(plain_wrong[:done].sum()),
            "forward": finfo, "seconds": time.time() - t_start}
