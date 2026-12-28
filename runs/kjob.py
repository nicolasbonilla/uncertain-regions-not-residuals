#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
kjob.py -- carries out one run: a dict {"name", "model", "limit_s", "tasks": [{"kind", ...}, ...]} as in jobs.json.  Every kind of task is one program of this folder.
"""
from __future__ import annotations

import json
import os
import sys
import time

T0 = time.time()


def say(text):
    print("[kjob +%7.1fs] %s" % (time.time() - T0, text), flush=True)


def read_strings(path, first=0, count=None):
    rows = [ln.strip() for ln in open(path, encoding="utf-8") if ln.strip()]
    rows = rows[first:] if count is None else rows[first:first + count]
    return [[int(ch) for ch in r] for r in rows]


def torch_forward_factory(net):
    import numpy as np
    import torch
    import torch.nn.functional as F
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Ws = [torch.tensor(l.W, dtype=torch.float64, device=dev) for l in net.layers]
    bs = [torch.tensor(l.b, dtype=torch.float64, device=dev) for l in net.layers]
    last = len(Ws) - 1

    def fwd(_net, x):
        with torch.no_grad():
            a = torch.tensor(np.asarray(x), dtype=torch.float64, device=dev)
            z = None
            for li in range(len(Ws)):
                z = F.conv3d(a, Ws[li], bs[li], padding=1)
                if li < last:
                    a = F.gelu(z, approximate="tanh")
            out = z.cpu().numpy()
        if not np.isfinite(out).all():
            raise FloatingPointError("non-finite logit")
        return np.ascontiguousarray(out)

    return fwd, str(dev), (torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu")


def equal_passes(job, task, fwd, n=8):
    """numpy pass against the GPU pass on the first n strings of the task: decisions and logits."""
    import numpy as np
    import common as K
    import probe as PR
    from common import E, M, P
    d, T = task["d"], task.get("T") or task["d"]
    strings = read_strings(os.path.join(job["code"], task["strings"]), task.get("first", 0), n)
    dg = PR.Diag(d, T=T, with_matcher=False)
    dets, _obs = dg.events([[i for i in range(d) if F[i]] for F in strings])
    net = K.load_net(job["model"])
    worst, differ = 0.0, 0
    for r in range(len(strings)):
        x = E.encode(dets[r:r + 1], d, T, "X")
        a = M.forward(net, x)
        b = fwd(net, x)
        worst = max(worst, float(np.abs(a - b).max()))
        differ += int((P.threshold(a) != P.threshold(b)).sum())
    return {"strings": len(strings), "max_abs_logit_difference": worst, "decisions_that_differ": differ}


def run_scan(job, task, out_dir):
    import common as K
    import scan as S
    d, T = task["d"], task.get("T") or task["d"]
    strings = read_strings(os.path.join(job["code"], task["strings"]), task.get("first", 0), task.get("count"))
    out = os.path.join(out_dir, "%s_records.jsonl" % task["tag"])
    model = task.get("model", job["model"])                      # a task may name its own model (population scans)
    if model == "quantispect":                                   # another group's pre-decoder (qs_path.py)
        import qs_path as QS
        net, fwd, fwd32, qinfo = QS.net_and_forward()
        info = {"pass": "torch float64, the authors' class", "model": model, "files": qinfo}
        some = strings[::max(1, len(strings) // 128)][:128]
        info["single_vs_double"] = QS.precision_check(d, T, some, fwd, fwd32, rnd=task.get("round", 1),
                                                      basis=task.get("basis", "X"))
        say("%s: single against double precision on %d strings: %r" % (task["tag"], len(some), info["single_vs_double"]))
    else:
        net = K.load_net(model)
        fwd, info = None, {"pass": "numpy", "model": model}
    if task.get("torch") and model != "quantispect":
        fwd, dev, name = torch_forward_factory(net)
        info = {"pass": "torch float64", "device": dev, "device_name": name}
        chk = equal_passes(job, task, fwd)
        info["equal_passes"] = chk
        say("numpy pass against %s on %d strings: max |logit difference| %.3g, decisions that differ %d"
            % (name, chk["strings"], chk["max_abs_logit_difference"], chk["decisions_that_differ"]))
        if chk["decisions_that_differ"] or chk["max_abs_logit_difference"] > 1e-9:
            raise SystemExit("the GPU pass does not reproduce the numpy pass: stop")
    done = 0
    step = int(task.get("step", 1024))
    limit = float(job.get("limit_s", 3e4))
    while done < len(strings):
        if time.time() - T0 > limit:
            say("time limit reached after %d of %d strings of %s" % (done, len(strings), task["tag"]))
            break
        part = strings[done:done + step]
        S.evaluate(d, part, out, net=net, tag=task["tag"], T=T, model=model, forward=fwd,
                   batch=task.get("batch"), log=lambda *_a: None, rnd=task.get("round", 1), basis=task.get("basis", "X"))
        done += len(part)
        say("%s: %d of %d strings" % (task["tag"], done, len(strings)))
    info.update({"tag": task["tag"], "strings_done": done, "strings_asked": len(strings), "d": d, "T": T,
                 "basis": task.get("basis", "X")})
    return info


_W = {}


def _cert_init(code, model, d, T):
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    import common as K
    import probe as PR
    import certify_interval as ci
    net = K.load_net(model)
    ci.register(model, net)
    backend, _failures = ci.load_rigorous_backend()
    _W.update({"net": net, "ci": ci, "backend": backend, "dg": PR.Diag(d, T=T), "model": model, "d": d, "T": T})


def _cert_one(arg):
    i, F = arg
    w = _W
    d, T, dg = w["d"], w["T"], w["dg"]
    sets = [[n for n in range(d) if F[n]]]
    rec = dg.run(w["net"], sets)[0]
    t = time.time()
    holds, n_unc, ratio, det = w["ci"].certify_dets(w["model"], dg.last["dets"][0], d, T, "X", rigorous=w["backend"])
    sig = [F[k] ^ F[k + 1] for k in range(d - 1)]
    return {"i": i, "d": d, "T": T, "tag": "certify", "F": "".join(str(v) for v in F), "s": "".join(str(v) for v in sig),
            "res": "".join(str(v) for v in rec["res_path"]), "c": "".join(str(v) for v in rec["c_path"]),
            "pre_L": rec["pre_L"], "obs": rec["obs"], "path_only": rec["path_only"], "off_path": rec["off_path"],
            "z_not_on_path": rec["z_not_on_path"], "n_x": rec["n_x"], "n_sx": rec["n_sx"], "n_sz": rec["n_sz"],
            "R": "".join("1" if n in set(rec["R"]) else "0" for n in range(d)),
            "wrong": rec["wrong"], "lemma_wrong": rec["lemma_wrong"], "wR": rec["wR"], "half_wP": rec["half_wP"],
            "margin": rec["margin"],
            "certified": bool(holds), "n_uncertain": int(n_unc), "min_margin_over_radius": float(ratio),
            "n_decision_voxels": int(det["n_decision_voxels"]), "min_abs_centre": float(det["min_abs_centre"]),
            "max_radius": float(det["max_radius"]), "f64_logits_inside": det["f64_logits_inside"],
            "n_contradicting": int(det["n_contradicting"]), "backend": w["backend"].name, "seconds": time.time() - t}


def _cert_shard(code, model, d, T, items, path):
    """One worker: certify the shots of its share one by one; every finished shot is written and synced at once, and a
    restart skips the shots already in the file."""
    if code not in sys.path:
        sys.path.insert(0, code)
    _cert_init(code, model, d, T)
    done = set()
    if os.path.isfile(path):
        for line in open(path, encoding="utf-8"):
            if line.strip():
                done.add(json.loads(line)["i"])
    with open(path, "a", encoding="utf-8") as fh:
        for i, F in items:
            if i in done:
                continue
            fh.write(json.dumps(_cert_one((i, F))) + "\n")
            fh.flush()
            os.fsync(fh.fileno())


def _lines(path):
    if not os.path.isfile(path):
        return 0
    with open(path, encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def run_certify(job, task, out_dir):
    """Independent worker processes, one share of the shots each.  A worker that dies is started again and goes on
    where its file ends; a shot on which a worker stalls twice is recorded as skipped (never silently dropped)."""
    import multiprocessing as mp
    ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")
    d, T = task["d"], task.get("T") or task["d"]
    first = task.get("first", 0)
    strings = read_strings(os.path.join(job["code"], task["strings"]), first, task.get("count"))
    items = [(first + i, F) for i, F in enumerate(strings)]
    if task.get("only") is not None:
        keep = set(task["only"])
        items = [(i, F) for (i, F) in items if i in keep]
    workers = max(1, min(int(task.get("workers", 3)), len(items)))
    shares = [items[k::workers] for k in range(workers)]
    paths = [os.path.join(out_dir, "%s_part%d.jsonl" % (task["tag"], k)) for k in range(workers)]
    limit, stall = float(job.get("limit_s", 3e4)), float(task.get("stall_s", 1800))
    procs, starts = [None] * workers, [0] * workers
    seen, seen_t, stalled_on = [0] * workers, [time.time()] * workers, [None] * workers
    last_say = 0.0
    while True:
        counts = [_lines(pth) for pth in paths]
        open_shares = [k for k in range(workers) if counts[k] < len(shares[k])]
        if not open_shares:
            break
        if time.time() - T0 > limit:
            say("time limit reached in %s: %d of %d shots" % (task["tag"], sum(counts), len(items)))
            break
        for k in open_shares:
            p = procs[k]
            if p is not None and p.is_alive():
                if counts[k] > seen[k]:
                    seen[k], seen_t[k] = counts[k], time.time()
                elif time.time() - seen_t[k] > stall:
                    idx = shares[k][counts[k]][0]
                    say("worker %d stalled on shot %d: stopped" % (k, idx))
                    p.terminate()
                    p.join(30)
                    if stalled_on[k] == idx:                                 # second stall on the same shot
                        with open(paths[k], "a", encoding="utf-8") as fh:
                            fh.write(json.dumps({"i": idx, "d": d, "T": T, "skipped": True, "certified": False}) + "\n")
                    stalled_on[k] = idx
                    procs[k] = None
            if procs[k] is None or not procs[k].is_alive():
                if starts[k] >= 12:
                    continue
                procs[k] = ctx.Process(target=_cert_shard, args=(job["code"], job["model"], d, T, shares[k], paths[k]))
                procs[k].start()
                starts[k] += 1
                seen[k], seen_t[k] = _lines(paths[k]), time.time()
                if starts[k] > 1:
                    say("worker %d started again (start number %d) at %d of %d" % (k, starts[k], seen[k], len(shares[k])))
        if all(starts[k] >= 12 and not (procs[k] is not None and procs[k].is_alive()) for k in open_shares):
            say("every open worker used up its starts: stop")
            break
        if time.time() - last_say > 600:
            last_say = time.time()
            say("%s: %d of %d shots" % (task["tag"], sum(counts), len(items)))
        time.sleep(15)
    for p in procs:
        if p is not None and p.is_alive():
            p.terminate()
            p.join(30)
    rows = []
    for pth in paths:
        if os.path.isfile(pth):
            rows += [json.loads(line) for line in open(pth, encoding="utf-8") if line.strip()]
            os.remove(pth)
    rows.sort(key=lambda r: r["i"])
    with open(os.path.join(out_dir, "%s_certified.jsonl" % task["tag"]), "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"header": True, "tag": task["tag"], "model": job["model"], "d": d, "T": T, "n": len(items),
                             "first": first}) + "\n")
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    ok = sum(1 for r in rows if r.get("certified") and r.get("n_uncertain") == 0)
    say("%s: %d of %d shots written, certified with 0 uncertain %d, skipped %d, worker starts %r"
        % (task["tag"], len(rows), len(items), ok, sum(1 for r in rows if r.get("skipped")), starts))
    return {"tag": task["tag"], "shots_done": len(rows), "shots_asked": len(items), "certified": ok,
            "skipped": sum(1 for r in rows if r.get("skipped")), "worker_starts": starts, "d": d, "T": T}


def run_check_T(job, task, out_dir):
    import common as K
    import probe as PR
    d = task["d"]
    strings = read_strings(os.path.join(job["code"], task["strings"]), task.get("first", 0), task.get("count", 12))
    sets = [[n for n in range(d) if F[n]] for F in strings]
    net = K.load_net(job["model"])
    fwd = torch_forward_factory(net)[0] if task.get("torch") else None
    res = {}
    for T in (task["T"], task["T_ref"]):
        dg = PR.Diag(d, T=T, basis=task.get("basis", "X"))
        if fwd is not None:
            dg.forward = fwd
        recs = dg.run(net, sets, batch=task.get("batch"))
        res[T] = [("".join(str(v) for v in r["res_path"]), r["pre_L"], r["path_only"], r["wrong"]) for r in recs]
    same = sum(1 for a, b in zip(res[task["T"]], res[task["T_ref"]]) if a == b)
    say("check_T d=%d: T=%d against T=%d, same residual, flag and outcome on %d of %d strings"
        % (d, task["T"], task["T_ref"], same, len(strings)))
    return {"tag": task.get("tag", "check_T"), "d": d, "T": task["T"], "T_ref": task["T_ref"], "strings": len(strings), "same": same,
            "basis": task.get("basis", "X")}


def run_confirm(job, task, out_dir):
    """Predictions written and hashed beforehand (file in the code folder) against the real pipeline at T = d; for the
    predicted smallest failing sets also the audit's exact-weight proof (both logical classes).  The file holds either
    one case (the job's model, basis X) or a list "cases", each with its own model and basis."""
    import hashlib
    import exact_matching as EM
    import common as K
    import probe as PR
    import law_r as L
    path = os.path.join(job["code"], task["predictions"])
    pred = json.load(open(path, encoding="utf-8"))
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    say("predictions file SHA-256 %s" % sha)
    exact_max, exact_limit = int(task.get("exact_max_events", 20)), int(task.get("exact_limit", 6))
    tag = task.get("tag", "confirm")
    out = os.path.join(out_dir, "%s_records.jsonl" % tag)
    single = "cases" not in pred
    cases = [pred] if single else pred["cases"]
    summary = {"tag": tag, "predictions_sha256": sha, "distances": {}} if single else {"tag": tag, "predictions_sha256": sha, "cases": []}
    for ci, case in enumerate(cases):
        if task.get("cases") is not None and ci not in task["cases"]:
            continue
        if time.time() - T0 > float(job.get("limit_s", 3e4)):
            say("time limit reached before case %d" % ci)
            break
        model, basis = case.get("model", job["model"]), case.get("basis", "X")
        net = K.load_net(model)
        block = summary if single else {"model": model, "basis": basis, "distances": {}}
        for dkey in sorted(case["distances"], key=int):
            d = int(dkey)
            if task.get("only") and d not in task["only"]:
                continue
            items = case["distances"][dkey]["items"]
            dg = PR.Diag(d, check_min_path=True, basis=basis)
            rule = L.count_rule_holds(d, [float(x) for x in dg.edge_w])
            say("%s, basis %s, d=%d: world built; lightest logical path is the line: %s (w_min %.4f); count rule = weight rule: %s"
                % (model, basis, d, dg.min_path["lightest_path_is_the_diagonal"], dg.min_path["w_min"], rule))
            recs = dg.run(net, [[n for n in range(d) if it["F"][n] == "1"] for it in items], batch=task.get("batch"))
            tally, rows, oracle, n_exact = {}, [], None, 0
            for i, (it, r) in enumerate(zip(items, recs)):
                res = "".join(str(v) for v in r["res_path"])
                ok_res = res == it["pred_res"]
                ok_path = r["path_only"] == it["pred_path_only"]
                ok_wrong = (it["pred_wrong"] is None) or (r["wrong"] == it["pred_wrong"])
                row = {"model": model, "basis": basis, "d": d, "kind": it["kind"], "F": it["F"], "faults": it["faults"], "res": res,
                       "path_only": r["path_only"], "string": len(r["R"]), "wrong": r["wrong"], "lemma_wrong": r["lemma_wrong"],
                       "pred_wrong": it["pred_wrong"], "ok_res": ok_res, "ok_path": ok_path, "ok_wrong": ok_wrong,
                       "off_path": r["off_path"]}
                if it["kind"].startswith("smallest failing") and r["wrong"] and n_exact < exact_limit:
                    n_events = int(dg.last["dets"][i].sum())
                    if max(n_events, int(dg.last["residual"][i].sum())) <= exact_max:
                        if oracle is None:
                            oracle = EM.MatchingOracle(matcher=dg.w.matcher, dem=dg.w.dem, num_detectors=dg.w.mechs.num_detectors,
                                                       name="d%d_%s" % (d, basis), max_events=exact_max)
                        v = EM.r44_verdict(oracle, dg.last["dets"][i], int(dg.last["obs"][i]), int(dg.last["pre_L"][i]),
                                           dg.last["residual"][i])
                        row["exact"] = {k: v.get(k) for k in ("holds", "decided", "W_s_right", "W_s_wrong", "W_sp_right", "W_sp_wrong")}
                        n_exact += 1
                rows.append(row)
                t = tally.setdefault(it["kind"], {"n": 0, "residual_as_predicted": 0, "on_path_as_predicted": 0,
                                                   "outcome_as_predicted": 0, "wrong": 0, "exact_proof_holds": 0, "exact_proof_asked": 0})
                t["n"] += 1
                t["residual_as_predicted"] += int(ok_res)
                t["on_path_as_predicted"] += int(ok_path)
                t["outcome_as_predicted"] += int(ok_wrong)
                t["wrong"] += int(bool(r["wrong"]))
                if "exact" in row:
                    t["exact_proof_asked"] += 1
                    t["exact_proof_holds"] += int(bool(row["exact"]["holds"]))
            with open(out, "a", encoding="utf-8") as fh:
                for row in rows:
                    fh.write(json.dumps(row) + "\n")
            block["distances"][dkey] = {"T": dg.T, "min_path": dg.min_path, "count_rule": rule, "tally": tally,
                                        "w_min_path_predicted": case["distances"][dkey]["w_min_path"],
                                        "w_min_interior_predicted": case["distances"][dkey]["w_min_interior"]}
            say("%s, basis %s, d=%d: %d strings evaluated" % (model, basis, d, len(items)))
        if not single:
            summary["cases"].append(block)
        json.dump(summary, open(os.path.join(out_dir, "%s_result.json" % tag), "w", encoding="utf-8"), indent=1)
    return summary


def run_other(job, task, out_dir):
    """The path test on a decoder of another group (other_path.py); its files come from a folder of their own."""
    import other_path as OP
    return OP.run(job, task, out_dir)


def run_gnn(job, task, out_dir):
    """The path test on the graph-network decoder of another group (gnn_path.py); files from a folder of their own."""
    import gnn_path as GP
    return GP.run(job, task, out_dir)


def run_qs_control(job, task, out_dir):
    """QuantiSpect (qs_path.py): logical error rates on sampled shots against the authors' published table."""
    import qs_path as QS
    return QS.run_control(job, task, out_dir)


def run_qs_locality(job, task, out_dir):
    """QuantiSpect (qs_path.py): how much the logits around one fault change with the size of the volume."""
    import qs_path as QS
    return QS.run_locality(job, task, out_dir)


def run_soft_path(job, task, out_dir):
    """The released networks used as advice to the matcher (soft_path.py): lists of path sets."""
    import soft_path as SP
    return SP.run_lists(job, task, out_dir, log=say)


def run_soft_sampled(job, task, out_dir):
    """The same on sampled shots, every decoder on the same shots (soft_path.py)."""
    import soft_path as SP
    return SP.run_sampled(job, task, out_dir, log=say)


def run_soft_sets(job, task, out_dir):
    """Fault sets given by their events, any place and basis (soft_sets.py): the audit's certified failing sets."""
    import soft_sets as SS
    return SS.run_sets(job, task, out_dir, log=say)


def run_ext_control(job, task, out_dir):
    """Sampled control of another group's checkpoint in NVIDIA's format at its authors' setting (ext_control.py)."""
    import ext_control as EC
    return EC.run(job, task, out_dir, log=say)


def run_pairs_census(job, task, out_dir):
    """Every pair of fault mechanisms at a small distance, at every trust level (pairs_census.py)."""
    import pairs_census as PC
    return PC.run(job, task, out_dir, log=say)


def run_pairs_info(job, task, out_dir):
    """Every event of at most two mechanisms with the residual it leaves and the answer it needs (pairs_info.py)."""
    import pairs_info as PI
    return PI.run(job, task, out_dir, log=say)


def run_halves(job, task, out_dir):
    """The two halves of random shortest logical fault paths through the released pipeline (halves.py)."""
    import halves as HV
    return HV.run(dict(job, t0=T0), task, out_dir, log=say)


def run_timing(job, task, out_dir):
    """Decoding time with and without the list of the network's corrections (timing.py)."""
    import timing as TM
    return TM.run(job, task, out_dir, log=say)


def run_certified(job, task, out_dir):
    """The list handed over with a certificate: acceptance and errors (certified.py)."""
    import certified as CF
    return CF.run(job, task, out_dir, log=say)


def run_localproof(job, task, out_dir):
    """A proof of the answer that is checked between neighbours: how often it exists, how local it is (localproof.py)."""
    import localproof as LP
    return LP.run(job, task, out_dir, log=say)


def run_device(job, task, out_dir):
    """The data of a real processor: a released pre-decoder on them, and the proof between neighbours (device_proof.py)."""
    import device_proof as DP
    return DP.run(job, task, out_dir, log=say)


def run_conditional(job, task, out_dir):
    """The guarded decoder with weights that depend on the shot through the other kind of checks (conditional.py)."""
    import conditional as CO
    return CO.run(job, task, out_dir, log=say)


def run_trust_sampled(job, task, out_dir):
    """Many sampled shots at low noise, every decoder on the same shots (trust_sampled.py)."""
    import trust_sampled as TS
    return TS.run(job, task, out_dir, log=say)


def run_weights_compare(job, task, out_dir):
    """Number-by-number comparison of checkpoints of one architecture (weights_compare.py; no network pass)."""
    import weights_compare as WC
    return WC.run(job, task, out_dir, log=say)


def run_pm_control(job, task, out_dir):
    """Plain matching alone under the sampling protocol of a published fit (pm_control.py; no network)."""
    import pm_control as PC
    return PC.run(job, task, out_dir, log=say)


def run_frame(job, task, out_dir):
    """The data of a real processor with and without the final measurement of the data qubits (frame.py)."""
    import frame as FR
    return FR.run(job, task, out_dir, log=say)


def run_scaling(job, task, out_dir):
    """How the proof between neighbours behaves with distance and noise, no network (scaling.py)."""
    import scaling as SC
    return SC.run(job, task, out_dir, log=say)


def run_trained(job, task, out_dir):
    """Networks another group trained on the data of real processors, run with their program (gnnrnn_run.py)."""
    import gnnrnn_run as GR
    return GR.run(job, task, out_dir, log=say)


def run_trained_sim(job, task, out_dir):
    """Networks another group trained on simulated circuits, in their own setting, run with their program (generated.py)."""
    import generated as GN
    return GN.run(job, task, out_dir, log=say)


def run_low_best(job, task, out_dir):
    """The best use of a released network at low noise, on the shots of the finished low-noise runs (low_best.py)."""
    import low_best as LB
    return LB.run(job, task, out_dir, log=say)


def run_places(job, task, out_dir):
    """Place by place: where a released network and the lightest explanation differ, and which one is taken there (places.py)."""
    import places as PL
    return PL.run(job, task, out_dir, log=say)


def run_colour(job, task, out_dir):
    """The check and the margin in a colour code on hardware, every published shot (colour_run.py, frontier.py)."""
    import colour_run as CR
    return CR.run(job, task, out_dir, log=say)


def run_ensemble(job, task, out_dir):
    """An ensemble of matchings of our own, whose confidence is known: what is one pass of a network worth in matchings? (ensemble.py)"""
    import ensemble as EN
    return EN.run(job, task, out_dir, log=say)


def run_reopen(job, task, out_dir):
    """A released pre-decoder does the work; what it corrected near the events it leaves is taken back (reopen.py)"""
    import reopen as RO
    return RO.run(job, task, out_dir, log=say)


def run_reopen_device(job, task, out_dir):
    """The same rules, and windows around a doubt, on the public data of a real processor (reopen_device.py)"""
    import reopen_device as RD
    return RD.run(job, task, out_dir, log=say)


def run_local_check(job, task, out_dir):
    """The last check of the rule made round by round: only the zone grows where the final correction leaves no room (local_check.py)"""
    import local_check as LC
    return LC.run(job, task, out_dir, say)


def run_own_doubt(job, task, out_dir):
    """How sure a released network says it is, on the runs of the real processor on which a doubt was given a place (own_doubt.py)"""
    import own_doubt as OD
    return OD.run(job, task, out_dir, log=say)


def run_time_signs(job, task, out_dir):
    """What the two signs of doubt cost if they are calculated by searches on tables of distances, on this machine (time_signs.py, doubts.py)"""
    import time_signs as TM
    return TM.run(job, task, out_dir, log=say)


def run_reopen_win(job, task, out_dir):
    """Windows around a doubt in simulated noise, distances 9 to 21, with the time of every part (reopen_win.py)"""
    import reopen_win as RW
    return RW.run(job, task, out_dir, log=say)


def run_margin(job, task, out_dir):
    """The worst decoder behind the check with a margin, sampled on the circuits whose bound is computed (margin_sample.py)."""
    import margin_sample as MS
    return MS.run(job, task, out_dir, log=say)


def main(job):
    out_dir = job["out"]
    os.makedirs(out_dir, exist_ok=True)
    import numpy
    import stim
    import pymatching
    versions = {"python": sys.version.split()[0], "numpy": numpy.__version__, "stim": stim.__version__,
                "pymatching": pymatching.__version__}
    say("versions %r" % (versions,))
    summary = {"job": job["name"], "model": job["model"], "versions": versions, "tasks": []}
    status = "DONE"
    try:
        for task in job["tasks"]:
            fn = {"check_T": run_check_T, "scan": run_scan, "confirm": run_confirm, "certify": run_certify, "other_path": run_other, "gnn_path": run_gnn, "qs_control": run_qs_control, "qs_locality": run_qs_locality, "soft_path": run_soft_path, "soft_sampled": run_soft_sampled, "pm_control": run_pm_control, "ext_control": run_ext_control, "weights_compare": run_weights_compare, "pairs_census": run_pairs_census, "trust_sampled": run_trust_sampled, "soft_sets": run_soft_sets, "halves": run_halves, "pairs_info": run_pairs_info, "timing": run_timing, "certified": run_certified, "localproof": run_localproof, "device": run_device, "conditional": run_conditional, "frame": run_frame, "scaling": run_scaling, "trained": run_trained, "trained_sim": run_trained_sim, "low_best": run_low_best, "places": run_places, "colour": run_colour, "ensemble": run_ensemble, "margin": run_margin, "reopen": run_reopen, "reopen_device": run_reopen_device, "reopen_win": run_reopen_win, "own_doubt": run_own_doubt, "time_signs": run_time_signs, "local_check": run_local_check}[task["kind"]]
            summary["tasks"].append(fn(job, task, out_dir))
            json.dump(summary, open(os.path.join(out_dir, "SUMMARY.json"), "w", encoding="utf-8"), indent=1)
    except BaseException as exc:                                    # recorded, then raised
        status = "STOP %r" % (exc,)
        raise
    finally:
        summary["seconds"] = time.time() - T0
        json.dump(summary, open(os.path.join(out_dir, "SUMMARY.json"), "w", encoding="utf-8"), indent=1)
        open(os.path.join(out_dir, "STATUS.txt"), "w").write(status + "\n")
    return 0
