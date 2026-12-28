#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
other_path.py -- the path test on a decoder of another group.  First case: CoDecoder (Guang, Xiong, Gao and Chen,
arXiv:2610.28748; code and weights under Apache-2.0 at github.com/a85tract/CoDecoder), whose surface-code circuits
are the ones of NVIDIA's pre-decoders (X-basis memory, d rounds, p = 0.006).

What is measured, on the authors' own circuit files and with the authors' own network code and weights (the plan was written down before the run):

  * the lightest logical paths of the matching graph (exact search; each path edge is one mechanism of the
    undecomposed detector error model, so a set of path edges is a set of single faults);
  * for every set F of at most (d - 1)/2 edges of a path: the network's logit c, its answer (c > 0), whether the
    published rule routes the shot to the fallback (|c| < tau), and the answers of plain and correlated PyMatching.
    A set and its complement on the path have the same syndrome and opposite logical classes, so these 2^(d-1) sets
    cover every subset of the path;
  * a control on freshly sampled shots: the failure counts, to be compared with the published rates.

The authors' files are used unchanged: a copy taken at one commit, each file checked against the SHA-256 listed in
codecoder_files.json before use.

    python other_path.py local ROOT d1,d2 [paths]     graph part and PyMatching only (no network), from a local copy
    python other_path.py read JOB [JOB ...]           read the runs' records (../runs/output/JOB/)
"""
from __future__ import annotations

import glob
import hashlib
import heapq
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T0 = time.time()
ARCHIVE = "codecoder_surface_v2.tar"
SEED = 20261231

# published failures (their surface table): d -> (shots, network alone, plain PM, correlated PM, composition)
PUBLISHED = {7: (2000000, 36156, 60016, 35135, 31629), 9: (1000000, 10417, 27481, 12967, 10417),
             11: (1000000, 6887, 24365, 9252, 6887), 13: (1000000, 5318, 21086, 6344, 5318),
             15: (1000000, 4030, 18259, 4396, 3012), 17: (1000000, 3296, 15726, 2973, 2180)}
PAPER_NETWORK = {7: "d7_b1w64_sv2", 9: "d9_b3_sv2s1", 11: "d11_b5_sv2", 13: "d13_b5_sv2", 15: "d15_b5_sv2", 17: "d17_b5_sv2"}


def say(text):
    print("[%7.0f s] %s" % (time.time() - T0, text), flush=True)


# ------------------------------------------------------------------------------------------------ files
def unpack(search_root, dst):
    """The authors' files from the archive found under search_root, unpacked into dst and checked one by one."""
    import tarfile
    spec = json.load(open(os.path.join(HERE, "codecoder_files.json"), encoding="utf-8"))
    tar, laid_out = None, None
    for folder, _dirs, files in os.walk(search_root):
        if ARCHIVE in files:
            tar = os.path.join(folder, ARCHIVE)
        if os.path.isfile(os.path.join(folder, "surface_v2", "convlines", "decoder.py")):
            laid_out = folder                                  # the host has already unpacked the archive
    if tar is not None:
        with tarfile.open(tar) as tf:
            names = [m.name for m in tf.getmembers() if m.isfile()]
            if sorted(names) != sorted(spec["files"]):
                raise SystemExit("the archive does not hold exactly the listed files")
            tf.extractall(dst)
    elif laid_out is not None:
        dst = laid_out                                         # read in place; every file is checked below
    else:
        raise SystemExit("%s is not among the inputs, packed or unpacked" % ARCHIVE)
    for rel, sha in sorted(spec["files"].items()):
        got = hashlib.sha256(open(os.path.join(dst, *rel.split("/")), "rb").read()).hexdigest()
        if got != sha:
            raise SystemExit("%s: SHA-256 %s is not the expected %s" % (rel, got, sha))
    return os.path.join(dst, "surface_v2"), spec


# ------------------------------------------------------------------------------------------------ graph
def lightest(edges, nd, banned=frozenset()):
    """The lightest closed walk through the boundary with odd observable parity.  edges: (u, v, weight, observable)
    with v = nd for the boundary.  Returns (weight, edge indices in order, number of lightest walks) or None."""
    adj = {}
    for i, (u, v, w, o) in enumerate(edges):
        if i in banned:
            continue
        adj.setdefault(u, []).append((v, w, o, i))
        adj.setdefault(v, []).append((u, w, o, i))
    B = nd
    dist, cnt, prev, done = {(B, 0): 0.0}, {(B, 0): 1}, {}, set()
    pq = [(0.0, B, 0)]
    while pq:
        dd, x, par = heapq.heappop(pq)
        if (x, par) in done:
            continue
        done.add((x, par))
        if x == B and par == 1:
            break
        if x == B and dd > 0:
            continue
        for (y, w, o, i) in adj.get(x, []):
            st, nw = (y, par ^ o), dd + w
            if st not in dist or nw < dist[st] - 1e-9:
                dist[st], cnt[st], prev[st] = nw, cnt[(x, par)], ((x, par), i)
                heapq.heappush(pq, (nw, y, par ^ o))
            elif abs(nw - dist[st]) <= 1e-9 and st not in done:
                cnt[st] += cnt[(x, par)]
    if (B, 1) not in dist:
        return None
    path, st = [], (B, 1)
    while st != (B, 0):
        st, i = prev[st]
        path.append(i)
    return dist[(B, 1)], path[::-1], cnt[(B, 1)]


def paths_of(c, m, k):
    """The k successive lightest logical paths with no common edge, each as a list of edge records."""
    nd = m.num_detectors
    edges = []
    for (u, v, a) in m.edges():
        edges.append((u, nd if v is None else v, float(a["weight"]), 1 if (0 in a["fault_ids"]) else 0))
    und = c.detector_error_model(decompose_errors=False, approximate_disjoint_errors=True).flattened()
    direct = {}
    for ins in und:
        if ins.type == "error":
            t = ins.targets_copy()
            dets = frozenset(x.val for x in t if x.is_relative_detector_id())
            obs = sum(1 for x in t if x.is_logical_observable_id()) % 2
            direct.setdefault(dets, []).append((obs, float(ins.args_copy()[0])))
    out, banned = [], set()
    for _ in range(k):
        r = lightest(edges, nd, frozenset(banned))
        if r is None:
            break
        w, path, n = r
        rec = []
        for i in path:
            u, v, wt, o = edges[i]
            dets = [u] if v == nd else ([v] if u == nd else [u, v])
            ps = [p for (oo, p) in direct.get(frozenset(dets), []) if oo == o]
            rec.append({"detectors": dets, "weight": wt, "observable": o, "single_mechanism": bool(ps),
                        "probability": max(ps) if ps else None})
        out.append({"weight": w, "edges": rec, "lightest_walks_with_this_weight": n})
        banned |= set(path)
    return out


# ------------------------------------------------------------------------------------------------ fault sets
def light_masks(d):
    """All subsets of d path edges with at most (d - 1)/2 edges, as integers in increasing order."""
    x = np.arange(1 << d, dtype=np.uint32)
    pc = np.zeros(len(x), np.uint8)
    for j in range(d):
        pc += ((x >> j) & 1).astype(np.uint8)
    keep = pc <= (d - 1) // 2
    return x[keep], pc[keep]


def syndromes(masks, path, nd):
    det = np.zeros((len(masks), nd), np.uint8)
    for j, e in enumerate(path["edges"]):
        on = ((masks >> j) & 1).astype(bool)
        for u in e["detectors"]:
            det[on, u] ^= 1
    return det


def truth_of(masks, path):
    t = np.zeros(len(masks), np.uint8)
    for j, e in enumerate(path["edges"]):
        if e["observable"]:
            t ^= ((masks >> j) & 1).astype(np.uint8)
    return t


def by_weight(flag, pc, d):
    return [int(flag[pc == w].sum()) for w in range((d - 1) // 2 + 1)]


def w_min(flag, pc):
    return int(pc[flag].min()) if flag.any() else None


# ------------------------------------------------------------------------------------------------ one distance
class OwnCircuits(object):
    """The three calls of the authors' circuits.py, written again here, so that a check on this computer reads their
    circuit file as data and never runs a downloaded program.  Same settings: decompose_errors=True,
    approximate_disjoint_errors=True, PyMatching from the detector error model, correlations on request."""

    def __init__(self, root):
        self.root = root
        self.sha = json.load(open(os.path.join(HERE, "codecoder_files.json"), encoding="utf-8"))["files"]

    def circuit(self, d):
        import stim
        rel = "surface_v2/circuits/d%d_legacy.stim" % d
        raw = open(os.path.join(self.root, "circuits", "d%d_legacy.stim" % d), "rb").read()
        assert hashlib.sha256(raw).hexdigest() == self.sha[rel], "%s: not the listed file" % rel
        return stim.Circuit(raw.decode())

    def matcher(self, d, correlated=False):
        import pymatching
        dm = self.circuit(d).detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)
        if correlated:
            return pymatching.Matching.from_detector_error_model(dm, enable_correlations=True)
        return pymatching.Matching.from_detector_error_model(dm)

    @staticmethod
    def pm_decode(m, det, correlated=False):
        if len(det) == 0:
            return np.zeros(0, np.uint8)
        out = m.decode_batch(det, enable_correlations=True) if correlated else m.decode_batch(det)
        return np.asarray(out, dtype=np.uint8).reshape(len(det), -1)[:, 0]


def run_distance(root, d, networks, n_paths, control_shots, out_dir, tag, with_net=True, chunk=2048):
    if with_net:                                               # in the isolated run only: the authors' own code
        if root not in sys.path:
            sys.path.append(root)
        from convlines import circuits
    else:
        circuits = OwnCircuits(root)
    c = circuits.circuit(d)                                    # the authors' file, checked against its hash
    m = circuits.matcher(d)
    mc = circuits.matcher(d, correlated=True)
    nd = m.num_detectors
    paths = paths_of(c, m, n_paths)
    masks, pc = light_masks(d)
    models = {}
    if with_net:
        import torch
        from convlines import decoder
        torch.set_num_threads(max(1, os.cpu_count() or 1))
        for name in networks:
            model, cfg = decoder.load_network(name, "cpu")
            models[name] = (model, cfg, decoder.weights_sha256(name))
    rows = []
    rec_path = os.path.join(out_dir, "%s_records.jsonl" % tag)

    def emit(row):
        rows.append(row)
        with open(rec_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

    if control_shots:                                          # control: fresh shots from the authors' circuit
        det, obs = c.compile_detector_sampler(seed=SEED + d).sample(control_shots, separate_observables=True)
        det, obs = det.astype(np.uint8), obs.astype(np.uint8)[:, 0]
        pm, pmc = circuits.pm_decode(m, det), circuits.pm_decode(mc, det, correlated=True)
        row = {"kind": "control", "d": d, "shots": int(control_shots), "seed": SEED + d,
               "plain_pm_failures": int((pm != obs).sum()), "correlated_pm_failures": int((pmc != obs).sum()), "networks": {}}
        for name, (model, cfg, sha) in models.items():
            t = time.time()
            cc = decoder.logits(model, det, "cpu", 256)
            tau = float(cfg["policy"]["tau"])
            routed = decoder.route(cc, tau)
            net = (cc > 0).astype(np.uint8)
            comp = np.where(routed, pmc, net)
            row["networks"][name] = {"network_alone_failures": int((net != obs).sum()), "routed": int(routed.sum()),
                                     "composition_failures": int((comp != obs).sum()), "tau": tau, "q": cfg["policy"].get("q"),
                                     "seconds_per_1000_shots": (time.time() - t) / control_shots * 1000}
        say("control d=%d: %r" % (d, row))
        emit(row)

    for k, path in enumerate(paths):
        ok_path = len(path["edges"]) == d and all(e["single_mechanism"] for e in path["edges"])
        truth = truth_of(masks, path)
        pm = np.zeros(len(masks), np.uint8)
        pmc = np.zeros(len(masks), np.uint8)
        cs = {name: np.zeros(len(masks), np.float32) for name in models}
        for a in range(0, len(masks), chunk):
            det = syndromes(masks[a:a + chunk], path, nd)
            pm[a:a + chunk] = circuits.pm_decode(m, det)
            pmc[a:a + chunk] = circuits.pm_decode(mc, det, correlated=True)
            for name, (model, cfg, sha) in models.items():
                cs[name][a:a + chunk] = decoder.logits(model, det, "cpu", 256)
            if a and (a // chunk) % 8 == 0:
                say("d=%d path %d: %d of %d sets" % (d, k, a, len(masks)))
        base = {"kind": "path", "d": d, "path": k, "sets": int(len(masks)), "detectors": int(nd),
                "path_weight": path["weight"], "path_edges": path["edges"],
                "lightest_walks_with_this_weight": path["lightest_walks_with_this_weight"],
                "path_has_d_single_mechanism_edges": bool(ok_path)}
        wpm, wpmc = pm != truth, pmc != truth
        base["plain_pm"] = {"wrong_by_weight": by_weight(wpm, pc, d), "w_min": w_min(wpm, pc)}
        base["correlated_pm"] = {"wrong_by_weight": by_weight(wpmc, pc, d), "w_min": w_min(wpmc, pc)}
        arrays = {"masks": masks, "weight": pc, "truth": truth, "plain_pm": pm, "correlated_pm": pmc}
        base["networks"] = {}
        for name, (model, cfg, sha) in models.items():
            cc = cs[name]
            tau = float(cfg["policy"]["tau"])
            routed = np.abs(cc.astype(np.float64)) < tau
            net = (cc > 0).astype(np.uint8)
            wnet = net != truth
            comp = np.where(routed, pmc, net)
            wcomp = comp != truth
            conf_wrong = wnet & ~routed
            order = np.lexsort((-np.abs(cc), pc))                      # lightest first, then most confident
            first = [i for i in order if wnet[i]][:12]
            base["networks"][name] = {
                "weights_sha256": sha, "tau": tau, "q": cfg["policy"].get("q"),
                "network_alone": {"wrong_by_weight": by_weight(wnet, pc, d), "w_min": w_min(wnet, pc)},
                "routed_by_weight": by_weight(routed, pc, d),
                "wrong_and_not_routed": {"by_weight": by_weight(conf_wrong, pc, d), "w_min": w_min(conf_wrong, pc)},
                "composition": {"wrong_by_weight": by_weight(wcomp, pc, d), "w_min": w_min(wcomp, pc)},
                "empty_set_logit": float(cc[0]),
                "lightest_wrong_sets": [{"faults": format(int(masks[i]), "0%db" % d)[::-1], "weight": int(pc[i]),
                                         "logit": float(cc[i]), "routed": bool(routed[i])} for i in first],
                "smallest_abs_logit_among_wrong": float(np.abs(cc[wnet]).min()) if wnet.any() else None,
                "largest_abs_logit_among_wrong": float(np.abs(cc[wnet]).max()) if wnet.any() else None}
            arrays["logit__" + name] = cc
        np.savez_compressed(os.path.join(out_dir, "%s_d%d_path%d.npz" % (tag, d, k)), **arrays)
        short = {n: (v["network_alone"]["w_min"], v["wrong_and_not_routed"]["w_min"], v["composition"]["w_min"])
                 for n, v in base["networks"].items()}
        say("d=%d path %d (weight %.4f, d single-mechanism edges %s): plain PM w_min %s, correlated PM w_min %s; "
            "networks (alone, wrong and not routed, composition) %r"
            % (d, k, path["weight"], ok_path, base["plain_pm"]["w_min"], base["correlated_pm"]["w_min"], short))
        emit(base)
    return rows


def run(job, task, out_dir):
    """Entry for a run (called by kjob): the authors' files come from a folder of their own."""
    import tempfile
    import torch
    root, spec = unpack("data", tempfile.mkdtemp(prefix="codecoder_"))
    say("torch %s; files of %s at commit %s, %d files checked" % (torch.__version__, spec["repository"], spec["commit"], len(spec["files"])))
    done = []
    for case in task["cases"]:
        rows = run_distance(root, case["d"], case["networks"], case.get("paths", 1), case.get("control_shots", 0),
                            out_dir, task["tag"])
        done.append({"d": case["d"], "rows": len(rows)})
    return {"kind": "other_path", "tag": task["tag"], "repository": spec["repository"], "commit": spec["commit"],
            "torch": torch.__version__, "cases": done}


# ------------------------------------------------------------------------------------------------ reading
def wilson(k, n, z=3.2905267):                                 # two-sided 99.9 %
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return mid - half, mid + half


def read(jobs):
    res = os.path.join(HERE, "..", "runs", "output")
    rows = []
    for job in jobs:
        for p in sorted(glob.glob(os.path.join(res, job, "*_records.jsonl"))):
            rows += [json.loads(line) for line in open(p, encoding="utf-8")]
    out = {"control": [], "paths": []}
    passed = {}
    for o in [o for o in rows if o["kind"] == "control"]:
        d, n = o["d"], o["shots"]
        shots, p_net, p_pm, p_pmc, p_comp = PUBLISHED[d]
        ok_pm = wilson(o["plain_pm_failures"], n)[0] <= p_pm / shots <= wilson(o["plain_pm_failures"], n)[1]
        ok_pmc = wilson(o["correlated_pm_failures"], n)[0] <= p_pmc / shots <= wilson(o["correlated_pm_failures"], n)[1]
        print("control d=%d, %d shots: plain PM %d (published rate x shots %.1f, inside the interval: %s); correlated PM %d (%.1f, %s)"
              % (d, n, o["plain_pm_failures"], p_pm / shots * n, ok_pm, o["correlated_pm_failures"], p_pmc / shots * n, ok_pmc))
        for name, v in o["networks"].items():
            line = "   %-16s alone %d, routed %d, composition %d" % (name, v["network_alone_failures"], v["routed"], v["composition_failures"])
            if name == PAPER_NETWORK[d]:
                lo, hi = wilson(v["network_alone_failures"], n)
                lo2, hi2 = wilson(v["composition_failures"], n)
                ok = (lo <= p_net / shots <= hi) and (lo2 <= p_comp / shots <= hi2) and ok_pm and ok_pmc
                passed[(d, name)] = ok
                line += " | published x shots: alone %.1f, composition %.1f | routed fraction %.4f against q %s | control passed: %s" % (
                    p_net / shots * n, p_comp / shots * n, v["routed"] / n, v["q"], ok)
            else:
                passed[(d, name)] = None                               # earlier network: no published rate in this table
            print(line + " | %.1f s per 1000 shots" % v["seconds_per_1000_shots"])
        out["control"].append(o)
    for o in [o for o in rows if o["kind"] == "path"]:
        d = o["d"]
        print("d=%d path %d: %d sets, path weight %.4f, d single-mechanism edges %s, lightest walks %d | plain PM wrong on %d sets "
              "(w_min %s) | correlated PM wrong on %d (w_min %s)"
              % (d, o["path"], o["sets"], o["path_weight"], o["path_has_d_single_mechanism_edges"], o["lightest_walks_with_this_weight"],
                 sum(o["plain_pm"]["wrong_by_weight"]), o["plain_pm"]["w_min"], sum(o["correlated_pm"]["wrong_by_weight"]),
                 o["correlated_pm"]["w_min"]))
        for name, v in o["networks"].items():
            print("   %-16s control %s | alone: w_min %s, wrong by size %s | wrong and not routed: w_min %s, by size %s | composition: w_min %s, "
                  "by size %s | half distance %d | |logit| among wrong %s to %s, tau %.4f"
                  % (name, passed.get((d, name)), v["network_alone"]["w_min"], v["network_alone"]["wrong_by_weight"],
                     v["wrong_and_not_routed"]["w_min"], v["wrong_and_not_routed"]["by_weight"], v["composition"]["w_min"],
                     v["composition"]["wrong_by_weight"], (d + 1) // 2,
                     None if v["smallest_abs_logit_among_wrong"] is None else "%.3f" % v["smallest_abs_logit_among_wrong"],
                     None if v["largest_abs_logit_among_wrong"] is None else "%.3f" % v["largest_abs_logit_among_wrong"], v["tau"]))
        out["paths"].append(o)
    out["control_passed"] = {"%d %s" % k: v for k, v in passed.items()}
    json.dump(out, open(os.path.join(HERE, "codecoder_path_results.json"), "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    if sys.argv[1] == "local":
        out = os.path.join(HERE, "_local_test")
        os.makedirs(out, exist_ok=True)
        for dd in [int(x) for x in sys.argv[3].split(",")]:
            run_distance(sys.argv[2], dd, [], int(sys.argv[4]) if len(sys.argv) > 4 else 1, 20000, out, "local", with_net=False)
    elif sys.argv[1] == "read":
        sys.exit(read(sys.argv[2:]))
