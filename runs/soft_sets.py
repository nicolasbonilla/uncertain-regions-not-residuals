#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
soft_sets.py -- fault sets given by their EVENTS, anywhere in the volume and in either basis, through the released
pipeline, plain matching, the advice pipeline at each trust level, the graded variants and the guard (soft_path.py).

Made for the certified failing sets of the preceding audit: p6_certified_sets.json in this folder is a compact copy of
its public files (processors/p6_sets_build.py; plan and predictions in the log of 2026-12-23).  For every set the
events are the audit's stored syndrome and the truth is its stored logical flip; both are checked here against the
members (mechanism indices of the detector error model, which do not depend on the noise level).

What is stored per set is enough to redo every matcher-side computation elsewhere without the network: the proposed
edges as (detector, detector or -1, observable) triples and the decisions that are no edge as (detectors, observable).

Task (kjob.py):  soft_sets  {"sets": "p6_certified_sets.json", "p": 0.006, "tag": ..., "taus": [...], "graded": [...],
                             "guard_taus": [...], "only": [[d, "X"], ...] (optional), "torch": true}
"""
from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np

import common as K
from common import E, M, P

import soft_path as SP


def run_sets(job, task, out_dir, log=print):
    path = os.path.join(job["code"], task["sets"])
    raw = open(path, "rb").read()
    sha = hashlib.sha256(raw).hexdigest()
    spec = json.loads(raw.decode("utf-8"))
    log("sets file %s SHA-256 %s" % (task["sets"], sha))
    model = task.get("model", job["model"])
    p = float(task.get("p", 0.006))
    taus = [float(x) for x in task.get("taus", SP.TAUS)]
    guard_taus = [float(x) for x in task.get("guard_taus", [])]
    graded = SP.graded_list(task.get("graded"))
    only = [(int(a), str(b)) for a, b in task["only"]] if task.get("only") else None
    net = K.load_net(model)
    fwd, info = SP._forward(job, {k: v for k, v in task.items() if k != "strings"}, net, log)
    out = os.path.join(out_dir, "%s_records.jsonl" % task["tag"])
    limit = float(job.get("limit_s", 3e4))
    summary = {"tag": task["tag"], "model": model, "p": p, "sets_sha256": sha, "pass": info, "cases": []}
    for case in spec["cases"]:
        if case["model"] != model:
            continue
        d, T, basis = int(case["d"]), int(case["T"]), str(case["basis"])
        if only is not None and (d, basis) not in only:
            continue
        if time.time() - SP.K_T0() > limit:
            log("time limit reached before the case d=%d basis %s" % (d, basis))
            break
        t0 = time.time()
        sets = case["sets"]
        w = K.World(d, basis, p, T=T, with_matcher=True)
        adv = SP.Advice(w, log=log)
        g = adv.g
        guard_info = SP.guard_setup(adv, log=log) if guard_taus else None
        m_soft = adv.fresh()
        m_gr = adv.fresh() if graded else None
        nd = int(w.mechs.num_detectors)
        N = len(sets)
        dets = np.zeros((N, nd), dtype=np.uint8)
        obs = np.zeros(N, dtype=np.uint8)
        bad_members = 0
        for r, s in enumerate(sets):
            dets[r, np.asarray(s["syndrome"], dtype=np.int64)] = 1
            obs[r] = int(s["logical_flip"])
            dd, oo = w.symptom(s["members"])
            if not np.array_equal(dd, dets[r]) or int(oo) != int(obs[r]):
                bad_members += 1
        if bad_members:
            raise SystemExit("d=%d basis %s: the stored events of %d sets are not those of their members: stop" % (d, basis, bad_members))
        head = {"header": True, "tag": task["tag"], "model": model, "d": d, "T": T, "basis": basis, "p": p, "n": N,
                "taus": [SP.tau_key(t) for t in taus], "graded": [k for _b, _a, k in graded],
                "guard_taus": [SP.tau_key(x) for x in guard_taus], "guard": guard_info, "advice_map": adv.info,
                "pass": info, "sets_sha256": sha, "edges_of_the_graph": int(g.n_edges), "detectors": nd,
                "members_reproduce_the_stored_events": True}
        batch = int(task.get("batch") or M.auto_batch(T, d, 128))
        control_bad = wrong_hard = wrong_plain = done = 0
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(head) + "\n")
            for s0 in range(0, N, batch):
                if time.time() - SP.K_T0() > limit:
                    log("time limit reached after %d of %d sets of d=%d basis %s" % (done, N, d, basis))
                    break
                e0 = min(N, s0 + batch)
                dd = dets[s0:e0]
                x = E.encode(dd, d, T, basis)
                lg = fwd(net, x)
                if s0 == 0 and task.get("torch") and "fallback" not in info:   # the faster pass against the audit's pass
                    ref = M.forward(net, x[:4])
                    gap = float(np.abs(ref - lg[:4]).max())
                    differ = int((P.threshold(ref) != P.threshold(lg[:4])).sum())
                    log("d=%d basis %s: numpy pass against the torch pass on %d sets: max |logit difference| %.3g, decisions that differ %d"
                        % (d, basis, len(ref), gap, differ))
                    if differ or gap > 1e-9:
                        raise SystemExit("the torch pass does not reproduce the numpy pass: stop")
                dec = P.threshold(lg)
                pre_L, res = P.postprocess(dd, dec, d, T, basis)
                hard = (pre_L ^ P.pm_decode(w.matcher, res)).astype(np.uint8)
                plain = np.asarray(P.pm_decode(w.matcher, dd)).astype(np.uint8)
                base = adv.base_events(dd)
                flat = dec.reshape(e0 - s0, -1)
                lgf = lg.reshape(e0 - s0, -1)
                for r in range(e0 - s0):
                    s = sets[s0 + r]
                    odd, flips, flag, n_other = adv.split(flat[r])
                    on = np.flatnonzero(flat[r])
                    others = [[[int(k) for k in adv.vox_other[int(v)][0]], int(adv.vox_other[int(v)][1])]
                              for v in on if int(v) in adv.vox_other]
                    rec = {"label": s["label"], "family": s["family"], "n_faults": int(s["n_faults"]), "place": s["place"],
                           "obs": int(obs[s0 + r]), "hard": int(hard[r]), "wrong_hard": bool(int(hard[r]) != int(obs[s0 + r])),
                           "plain": int(plain[r]), "wrong_plain": bool(int(plain[r]) != int(obs[s0 + r])),
                           "frame": int(pre_L[r]), "residual": [int(k) for k in np.flatnonzero(res[r])],
                           "events": int(dd[r].sum()), "base_differs_from_events": bool(not np.array_equal(base[r], dd[r])),
                           "edges": [[int(g.u[int(e)]), int(g.v[int(e)]), int(g.par[int(e)])] for e in odd],
                           "other": others, "decisions_on": int(len(on)),
                           "w_edges": round(float(adv.wts[odd].sum()), 6) if len(odd) else 0.0,
                           "margin": float(np.abs(lgf[r]).min()), "soft": {}}
                    for tau in taus:
                        rec["soft"][SP.tau_key(tau)] = int(adv.decode(m_soft, base[r], odd, flips, flag, tau))
                    if 2.0 in taus and rec["soft"][SP.tau_key(2.0)] != rec["hard"]:
                        control_bad += 1
                    if graded:
                        wnet = adv.net_weights(lgf[r])
                        rec["graded"] = {k: int(adv.decode_graded(m_gr, base[r], wnet, b, a, flips, flag)) for b, a, k in graded}
                    if guard_taus:
                        rec["guard"] = {SP.tau_key(x): round(SP.guard_distance(adv, odd, x), 6) for x in guard_taus}
                    wrong_hard += int(rec["wrong_hard"])
                    wrong_plain += int(rec["wrong_plain"])
                    fh.write(json.dumps(rec) + "\n")
                fh.flush()
                done = e0
        row = {"d": d, "T": T, "basis": basis, "sets": N, "done": done, "released_wrong": wrong_hard, "plain_wrong": wrong_plain,
               "control_tau2_against_released_disagreements": control_bad, "D": None if guard_info is None else guard_info["D"],
               "seconds": time.time() - t0}
        summary["cases"].append(row)
        log("%s p=%g d=%d basis %s: %d of %d sets; released pipeline wrong on %d, plain matching wrong on %d; tau = 2 against "
            "the released pipeline: %d disagreements; %.0f s" % (task["tag"], p, d, basis, done, N, wrong_hard, wrong_plain,
                                                               control_bad, time.time() - t0))
    return summary
