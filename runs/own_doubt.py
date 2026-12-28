#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
own_doubt.py -- how sure a released network says it is, on the runs of a real processor on which a doubt was given a place (reopen_device.py).

The control for the rule of a doubt.  A network gives every correction a number; its distance from the threshold says how sure the network is.  For every run this program stores
what can be read from these numbers alone, without a graph and without a matching: the smallest distance; the sum over the decisions of ln(1 + exp(-distance)), which is minus the
logarithm of the probability that every decision is right, if the decisions were independent and the numbers calibrated; and the expected number of wrong decisions
1 / (1 + exp(distance)), in total and round by round.  "own": the decisions that act on the graph of the observable; "all": every decision.
Same files, same runs in the same order, same network and same arithmetic as reopen_device.py.  Rule and test: log entry 435 (written before this program was run).
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

import common as K
from common import E, P

import certified as CT
import device_proof as DP


def one(spec, task, net, out_dir, limit, log):
    if time.time() - CT._t0() > limit:
        log("time limit reached before %s" % spec)
        return None
    t0, shots, B = time.time(), int(task.get("shots", 50000)), int(task.get("block", 1000))
    ex = DP.Experiment(spec, log)
    ex.onto_standard(log)
    d, T, sb, n = ex.d, ex.layers, ex.sym["standard_basis"], min(shots, len(ex.obs))
    fwd, _exact, _info = CT._forward(task, net, d, log)
    use = E.decision_voxel_mask(d, T, sb)
    own = use.copy()
    own[[1, 3] if sb == "X" else [0, 2]] = False
    keep, cut = [], 0
    for s0 in range(0, n, B):
        if time.time() - CT._t0() > limit:
            log("%s cut by the clock after %d of %d shots" % (spec, s0, n))
            cut = 1
            break
        dets, obs = ex.standard(ex.dets[s0:s0 + B][:n - s0]), ex.obs[s0:s0 + B][:n - s0]
        dec = np.asarray(fwd(E.encode(dets, d, T, sb))[0]).astype(np.uint8)
        a = np.abs(np.asarray(fwd.last)).astype(np.float64).reshape(len(obs), 4, T, d, d)
        left = P.postprocess(dets, dec, d, T, sb)[1].sum(axis=1)
        r = {"obs": obs.astype(np.uint8), "events": dets.sum(axis=1).astype(np.int16), "left_both": left.astype(np.int16)}
        lost, wrong = np.log1p(np.exp(-a)), 1.0 / (1.0 + np.exp(a))
        for name, m in (("own", own), ("all", use)):
            r["least_" + name] = np.where(m, a, np.inf).reshape(len(obs), -1).min(axis=1).astype(np.float32)
            r["lost_" + name] = (lost * m).reshape(len(obs), -1).sum(axis=1).astype(np.float32)
            r["wrong_" + name] = (wrong * m).reshape(len(obs), -1).sum(axis=1).astype(np.float32)
            r["on_" + name] = (dec.reshape(a.shape) * m).reshape(len(obs), -1).sum(axis=1).astype(np.int16)
        r["by_round"] = (wrong * own).sum(axis=(1, 3, 4)).astype(np.float16)
        keep.append(r)
    if not keep:
        return None
    z = {k: np.concatenate([r[k] for r in keep]) for k in keep[0]}
    name = "%s_%s" % (task["tag"], spec.replace(":", "_"))
    np.savez_compressed(os.path.join(out_dir, name + ".npz"), **z)
    rec = {"name": name, "source": spec, "d": d, "T": ex.T, "basis": ex.basis, "shots": len(z["obs"]), "cut": cut, "seconds": time.time() - t0, "expected_wrong_per_shot": float(z["wrong_own"].mean())}
    log("%s: %d shots in %.0f s; expected wrong decisions per shot %.3f (own)" % (name, rec["shots"], rec["seconds"], rec["expected_wrong_per_shot"]))
    return rec


def run(job, task, out_dir, log=print):
    model = task.get("model", job["model"])
    net, limit = K.load_net(model), min(float(job.get("limit_s", 3e4)), float(task.get("limit_s", 3e4)))
    CT._t0()
    out = {"tag": task["tag"], "model": model, "net_sha256": getattr(net, "sha256", None), "experiments": [], "not_done": []}
    for spec in task["sources"]:
        rec = one(spec, task, net, out_dir, limit, log)
        (out["experiments"] if rec is not None else out["not_done"]).append(rec if rec is not None else spec)
        with open(os.path.join(out_dir, "%s_own_doubt.json" % task["tag"]), "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
    return {"tag": task["tag"], "experiments": len(out["experiments"]), "not_done": out["not_done"]}


if __name__ == "__main__":
    import sys
    # python own_doubt.py OUTDIR MODEL SHOTS SOURCE [SOURCE ...]        (a small trial on this computer; LAW_DEVICE_DIR = folder of the packed files)
    os.makedirs(sys.argv[1], exist_ok=True)
    print(run({"model": sys.argv[2], "limit_s": 3e4}, {"tag": "try", "sources": sys.argv[4:], "shots": int(sys.argv[3]), "block": 100, "torch": False}, sys.argv[1]))
