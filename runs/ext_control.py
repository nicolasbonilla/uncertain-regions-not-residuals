#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ext_control.py -- sampled control for a checkpoint of another group that is stored in NVIDIA's format.

Before any path result of such a checkpoint is read, the way it is loaded and run here must reproduce a number its
authors published.  This task samples the memory experiment at THEIR noise parameters and size and decodes the same
shots twice: plain matching alone, and the pre-decoder followed by matching (the released use).  It only writes the
counts; the comparison with the published values (copied into the job before the run) is made by the reader.

No file of the other group is executed: the weights are read by st_reader.py (header and raw numbers only) and run
by the study's own network program (model.py), as for the two released models.

Task fields: d, T, bases, shots (per basis), seed, noise (the 25 parameters) or p, torch (use the faster pass after
its check against the numpy pass on the first shots), published (free dictionary, copied to the output).
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

import common as K
from common import C, E, M, P


def _t0():
    import kjob as KJ
    return KJ.T0


def run(job, task, out_dir, log=print):
    model = task.get("model", job["model"])
    net = K.load_net(model)
    d, T = int(task["d"]), int(task.get("T") or task["d"])
    shots = int(task["shots"])
    noise = {k: float(v) for k, v in task["noise"].items()} if task.get("noise") else None
    if noise is not None:
        C.check_noise(noise)
    fwd, info = M.forward, {"pass": "numpy"}
    if task.get("torch"):
        import kjob as KJ
        fwd, dev, name = KJ.torch_forward_factory(net)
        info = {"pass": "torch float64", "device": dev, "device_name": name}
    limit = float(job.get("limit_s", 3e4))
    out_path = os.path.join(out_dir, "%s_control.json" % task["tag"])
    rows = []
    for bi, basis in enumerate(task.get("bases", ("X", "Z"))):
        t0 = time.time()
        circ = C.build_circuit(d, T, basis, p=(None if noise is not None else float(task["p"])), noise=noise)
        matcher, _dem = P.build_matcher(circ)
        seed = int(task.get("seed", 20261223)) + bi
        sampler = circ.compile_detector_sampler(seed=seed)
        batch = int(task.get("batch") or M.auto_batch(T, d, 128))
        fail_plain = fail_pipe = both = done = 0
        events = residual = 0
        first = None
        while done < shots:
            if time.time() - _t0() > limit:
                log("%s: time limit reached in basis %s after %d shots" % (task["tag"], basis, done))
                break
            n = min(batch, shots - done)
            dets, obs = sampler.sample(n, separate_observables=True)
            dets = np.ascontiguousarray(np.asarray(dets, dtype=np.uint8))
            obs = np.asarray(obs, dtype=np.uint8).reshape(n, -1)[:, 0]
            wrong_plain = P.pm_decode(matcher, dets) ^ obs
            x = E.encode(dets, d, T, basis)
            lg = fwd(net, x)
            if done == 0 and task.get("torch"):                    # the faster pass against the study's own pass
                k = min(4, n)
                ref = M.forward(net, x[:k])
                gap = float(np.abs(ref - lg[:k]).max())
                differ = int((P.threshold(ref) != P.threshold(lg[:k])).sum())
                first = {"shots": k, "max_abs_logit_difference": gap, "decisions_that_differ": differ}
                log("%s basis %s: numpy pass against the torch pass on %d shots: max |logit difference| %.3g, "
                    "decisions that differ %d" % (task["tag"], basis, k, gap, differ))
                if differ or gap > 1e-9:
                    raise SystemExit("the torch pass does not reproduce the numpy pass: stop")
            dec = P.threshold(lg)
            pre_L, res = P.postprocess(dets, dec, d, T, basis)
            wrong_pipe = (pre_L ^ P.pm_decode(matcher, res)) ^ obs
            fail_plain += int(wrong_plain.sum())
            fail_pipe += int(wrong_pipe.sum())
            both += int((wrong_plain & wrong_pipe).sum())
            events += int(dets.sum())
            residual += int(res.sum())
            done += n
            if (done // batch) % 200 == 0:
                log("%s basis %s: %d of %d shots, %.0f s; failures plain %d, pipeline %d"
                    % (task["tag"], basis, done, shots, time.time() - t0, fail_plain, fail_pipe))
        rows.append({"basis": basis, "seed": seed, "shots_asked": shots, "shots_done": done, "detectors": int(circ.num_detectors),
                     "failures_plain": fail_plain, "failures_pipeline": fail_pipe, "failures_both": both,
                     "mean_events": events / max(done, 1), "mean_residual_events": residual / max(done, 1),
                     "passes_equal_on_first_shots": first, "seconds": time.time() - t0})
        log("%s basis %s: %d shots; failures plain %d, pipeline %d, both %d; mean events %.2f, left by the network %.2f"
            % (task["tag"], basis, done, fail_plain, fail_pipe, both, events / max(done, 1), residual / max(done, 1)))
        json.dump({"tag": task["tag"], "model": model, "d": d, "T": T, "noise": noise, "p": task.get("p"), "pass": info,
                   "published": task.get("published"), "rows": rows}, open(out_path, "w", encoding="utf-8"), indent=1)
    return {"tag": task["tag"], "model": model, "d": d, "T": T, "rows": rows, "pass": info}
