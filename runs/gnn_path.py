#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gnn_path.py -- the path test on a second decoder of another group: the graph-neural-network decoder of Lange et al.
(Phys. Rev. Research 7, 023181 (2025), arXiv:2307.01241; code and weights under the MIT licence at
github.com/LangeMoritz/GNN_decoder).  The network reads the whole syndrome of a memory experiment as a graph and
answers the logical class directly; there is no matcher after it.

What is measured, with the authors' own code and weight files, used unchanged (the plan was written down before the run):

  * the circuit is the one the authors' code builds (Stim's generated rotated memory experiment in basis Z, the four
    noise parameters equal to p), with d rounds; the network is the released one for that distance and d rounds;
  * the lightest logical paths of the matching graph (exact search; each path edge is one mechanism of the
    undecomposed detector error model, so a set of path edges is a set of single faults);
  * for every set F of at most (d - 1)/2 edges of a path: the network's logit and answer (logit > 0), and the answers
    of plain and correlated PyMatching.  A set and its complement on the path have the same syndrome and opposite
    logical classes, so these sets cover every subset of the path;
  * every single mechanism of the undecomposed detector error model (every single fault of the circuit, as Stim
    groups them): the network's answer and PyMatching's;
  * a control on freshly sampled shots at the noise the authors tested at: the accuracy, to be compared with the last
    test accuracy that the authors' training wrote into the weight file.

    python -I gnn_path.py local 3,5,7,9          graph part and PyMatching only (no network, nothing downloaded is read)
    python gnn_path.py read JOB [JOB ...]        read the runs' records (../runs/output/JOB/)
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:                                       # our own folder (never a folder of downloaded files)
    sys.path.insert(0, HERE)
import other_path as OP  # noqa: E402

ARCHIVE = "gnn_decoder_files.tar"
TOP = "GNN_decoder"
SEED = 20270101
P_LIST = (0.001, 0.005)
say = OP.say


# ------------------------------------------------------------------------------------------------ circuit and graph
def circuit(d, rounds, p):
    """The call of the authors' Decoder.initialise_simulations, word for word."""
    import stim
    return stim.Circuit.generated("surface_code:rotated_memory_z", rounds=rounds, distance=d,
                                  after_clifford_depolarization=p, after_reset_flip_probability=p,
                                  before_measure_flip_probability=p, before_round_data_depolarization=p)


def matchers(c):
    import pymatching
    dm = c.detector_error_model(decompose_errors=True)
    return (pymatching.Matching.from_detector_error_model(dm),
            pymatching.Matching.from_detector_error_model(dm, enable_correlations=True))


def pm_decode(m, det, correlated=False):
    if len(det) == 0:
        return np.zeros(0, np.uint8)
    out = m.decode_batch(det, enable_correlations=True) if correlated else m.decode_batch(det)
    return np.asarray(out, dtype=np.uint8).reshape(len(det), -1)[:, 0]


def single_faults(c):
    """Every mechanism of the undecomposed detector error model: (detectors, observable, probability)."""
    out = []
    for ins in c.detector_error_model(decompose_errors=False).flattened():
        if ins.type == "error":
            t = ins.targets_copy()
            dets = tuple(sorted(x.val for x in t if x.is_relative_detector_id()))
            obs = sum(1 for x in t if x.is_logical_observable_id()) % 2
            out.append((dets, obs, float(ins.args_copy()[0])))
    return out


def detector_kinds(c, d):
    """1 for a detector that the authors' mask calls an X check, 3 for a Z check (same rule as their mask)."""
    co = c.get_detector_coordinates()
    sz = d + 1
    sx = np.zeros((sz, sz), np.uint8)
    sx[::2, 1:sz - 1:2] = 1
    sx[1::2, 2::2] = 1
    mask = sx + np.rot90(sx) * 3
    kinds = np.zeros(len(co), np.uint8)
    for i in range(len(co)):
        x, y = int(co[i][0]) // 2, int(co[i][1]) // 2
        kinds[i] = mask[y, x]
    return kinds


# ------------------------------------------------------------------------------------------------ files
def unpack(search_root, dst):
    """The authors' files from the archive (or laid out by the host), checked one by one against gnn_files.json."""
    import tarfile
    spec = json.load(open(os.path.join(HERE, "gnn_files.json"), encoding="utf-8"))
    tar, laid_out = None, None
    for folder, _dirs, files in os.walk(search_root):
        if ARCHIVE in files:
            tar = os.path.join(folder, ARCHIVE)
        if os.path.isfile(os.path.join(folder, TOP, "src", "gnn_models.py")):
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
    return os.path.join(dst, TOP), spec


# ------------------------------------------------------------------------------------------------ the authors' stack
def ensure_stack():
    """PyTorch Geometric and torch-cluster (the nearest-neighbour graph of the authors' code needs it); nothing is installed here"""
    import importlib.util
    import torch
    lost = [x for x in ("torch_geometric", "torch_cluster") if importlib.util.find_spec(x) is None]
    if lost:
        raise SystemExit("this run needs %s: install them as their makers say" % " and ".join(lost))
    import torch_geometric
    return {"torch": torch.__version__, "python": sys.version.split()[0], "cuda_build": torch.version.cuda, "steps": [], "torch_geometric": torch_geometric.__version__}


def own_knn_graph(pos, k, batch=None, **_kw):
    """Exact k nearest neighbours inside each graph; equal distances resolved by lower index (TIE = "low", the rule of
    a brute-force scan in index order) or by higher index (TIE = "high"); edges run from the neighbour to the node
    (the convention of knn_graph).  When a graph has at most k + 1 nodes every exact rule gives the same edge set."""
    import torch
    if batch is None:
        batch = torch.zeros(pos.shape[0], dtype=torch.long)
    src, dst = [], []
    b = batch.numpy()
    p = pos.double().numpy()
    start = 0
    n = len(b)
    while start < n:
        end = start
        while end < n and b[end] == b[start]:
            end += 1
        q = p[start:end]
        dd = ((q[:, None, :] - q[None, :, :]) ** 2).sum(-1)
        for i in range(end - start):
            if TIE == "low":
                ranked = np.argsort(dd[i], kind="stable")
            else:
                ranked = np.lexsort((-np.arange(end - start), dd[i]))
            order = [j for j in ranked if j != i][:k]
            src += [start + j for j in order]
            dst += [start + i] * len(order)
        start = end
    return torch.tensor([src, dst], dtype=torch.long)


def plain(o):
    """Settings read from a weight file, as plain Python values."""
    import torch
    if isinstance(o, dict):
        return {str(k): plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [plain(v) for v in o]
    if isinstance(o, torch.Tensor):
        return o.item() if o.numel() == 1 else o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if o is None or isinstance(o, (bool, int, float, str)):
        return o
    return str(o)


class Net(object):
    """One released network, loaded and evaluated through the authors' own classes."""

    def __init__(self, root, rel, sha, tmp, env):
        import torch
        import yaml
        path = os.path.join(root, *rel.split("/")[1:])
        sa = torch.load(path, map_location="cpu", weights_only=False)
        self.rel, self.sha, self.keys = rel, sha, sorted(str(k) for k in sa.keys())
        gs, ms, ts = plain(sa.get("graph_settings") or {}), plain(sa.get("model_settings") or {}), plain(sa.get("training_settings") or {})
        hist = sa.get("training_history") or {}
        self.filled = []
        state = sa["model"]
        sizes = {"hidden_channels_GCN": [int(state["graph_layers.%d.lin_rel.weight" % i].shape[0])
                                         for i in range(len([k for k in state if k.endswith("lin_rel.weight")]))],
                 "hidden_channels_MLP": [int(state["dense_layers.%d.weight" % i].shape[0])
                                         for i in range(len([k for k in state if k.startswith("dense_layers") and k.endswith("weight")]))],
                 "num_classes": int(state["output_layer.weight"].shape[0])}
        for key, value in sizes.items():                       # older files lack some sizes: read from the tensors
            if key not in ms:
                ms[key] = value
                self.filled.append(key + " (from the tensors)")
            elif plain(ms[key]) != value:
                raise SystemExit("%s: the file says %s = %r, its tensors say %r" % (rel, key, ms[key], value))
        for key, default in (("m_nearest_nodes", 10), ("power", 2), ("train_error_rate", None), ("test_error_rate", None)):
            if key not in gs:
                gs[key] = default
                self.filled.append(key)
        self.gs_keys_in_file = sorted(k for k in gs if k not in self.filled)
        named = re.fullmatch(r"d(\d+)_d_t_(\d+)\.pt", os.path.basename(rel))
        if not named:
            raise SystemExit("%s: the file name does not give distance and rounds" % rel)
        for key, value in (("code_size", int(named.group(1))), ("d_t", int(named.group(2)))):
            if key not in gs:                                   # older file: distance and rounds only in the file name
                gs[key] = value
                self.filled.append(key + " (from the file name)")
            elif int(gs[key]) != value:
                raise SystemExit("%s: the file says %s = %r, its name says %d" % (rel, key, gs[key], value))
        self.gs, self.ms, self.ts = gs, ms, ts
        acc = [float(plain(v)) for v in (hist.get("test_accuracy") or [])]
        self.file_test = {"epochs_recorded": len(acc), "last_test_accuracy": acc[-1] if acc else None,
                          "best_test_accuracy": max(acc) if acc else None, "test_error_rate": gs.get("test_error_rate"),
                          "test_set_size": ts.get("test_set_size"), "last_epoch": plain(hist.get("epoch"))}
        cfg = {"paths": {"save_dir": os.path.join(tmp, "out"), "save_model_dir": os.path.join(tmp, "out"), "saved_model_path": path},
               "model_settings": ms, "graph_settings": gs,
               "training_settings": dict(ts, run_training=False, run_test=False, wandb=False, device="cpu", resume_training=False,
                                         current_epoch=0, lr=ts.get("lr", 1e-4))}
        ypath = os.path.join(tmp, "config_%s.yaml" % os.path.basename(rel).replace(".pt", ""))
        yaml.safe_dump(cfg, open(ypath, "w", encoding="utf-8"))
        from src.decoder import Decoder                        # the authors' class, in the isolated run only
        self.dec = Decoder(ypath, "pathtest")
        self.dec.model.load_state_dict(state)                  # as their load_trained_model does (strict)
        self.dec.model.eval()
        self.parameters = int(sum(p.numel() for p in self.dec.model.parameters()))
        self.own_knn = env.get("torch_cluster") is None
        if self.own_knn:
            import src.decoder as SD
            SD.knn_graph = own_knn_graph

    def prepare(self, p):
        self.dec.initialise_simulations(float(p))

    def logits(self, det, chunk=1000, swap_knn=False):
        """The logit of every shot (0.0 and 'empty' for a shot without detection events, which the authors' code never
        gives to the network and counts as 'no flip')."""
        import torch
        import src.decoder as SD
        keep = SD.knn_graph
        if swap_knn:
            SD.knn_graph = own_knn_graph
        try:
            out = np.zeros(len(det), np.float64)
            nonempty = det.any(axis=1)
            idx = np.nonzero(nonempty)[0]
            for a in range(0, len(idx), chunk):
                sub = det[idx[a:a + chunk]]
                x, ei, bl, ea = self.dec.get_batch_of_graphs(sub)
                with torch.no_grad():
                    o = self.dec.model(x, ei, bl, ea)
                if o.shape[0] != len(sub):
                    raise SystemExit("the network returned %d graphs for %d shots" % (o.shape[0], len(sub)))
                out[idx[a:a + chunk]] = o[:, 0].double().numpy()
        finally:
            SD.knn_graph = keep
        return out, nonempty


# ------------------------------------------------------------------------------------------------ one network
def run_network(net, d, n_paths, control_shots, out_dir, tag, emit, variants=None, control_p=None):
    """net is None for the local check (graph part and PyMatching only)."""
    rounds = d
    name = "d%d_d_t_%d" % (d, rounds)
    # ---- control on fresh shots, at the noise of the authors' own test
    if net is not None and control_shots:
        p_test = net.file_test["test_error_rate"]
        known = isinstance(p_test, float)
        p_c = float(control_p) if control_p else (p_test if known else P_LIST[0])
        known = known and not control_p
        c = circuit(d, rounds, p_c)
        m, mc = matchers(c)
        net.prepare(p_c)
        co = np.array([c.get_detector_coordinates()[i] for i in range(c.num_detectors)], dtype=float)
        co[:, :2] = co[:, :2] / 2
        same_coordinates = bool(np.array_equal(co.astype(np.uint8), np.asarray(net.dec.detector_coordinates)))
        det, obs = c.compile_detector_sampler(seed=SEED + d).sample(control_shots, separate_observables=True)
        det, obs = det.astype(np.uint8), obs.astype(np.uint8)[:, 0]
        t = time.time()
        lg, nonempty = net.logits(det)
        ans = ((lg > 0) & nonempty).astype(np.uint8)
        row = {"kind": "control", "d": d, "rounds": rounds, "network": name, "p": p_c, "p_is_the_files_test_rate": bool(known),
               "shots": int(control_shots), "seed": SEED + d, "empty_syndromes": int((~nonempty).sum()),
               "network_failures": int((ans != obs).sum()), "plain_pm_failures": int((pm_decode(m, det) != obs).sum()),
               "correlated_pm_failures": int((pm_decode(mc, det, True) != obs).sum()),
               "mean_detection_events": float(det.sum(axis=1).mean()), "share_of_shots_with_more_than_11_events":
                   float((det.sum(axis=1) > 11).mean()), "file": net.file_test, "own_knn": bool(net.own_knn),
               "seconds_per_1000_shots": (time.time() - t) / control_shots * 1000,
               "our_circuit_has_the_authors_detector_coordinates": same_coordinates}
        if variants:
            # which rule for equal distances were these weights trained with?  Decided on sampled shots only.
            global TIE
            big = det.sum(axis=1) > 11                         # more than k + 1 = 11 nodes: the neighbour rule matters
            pm_wrong = pm_decode(m, det) != obs
            split = lambda wrong: {"all": int(wrong.sum()), "at_most_11_events": int((wrong & ~big).sum()),
                                   "more_than_11_events": int((wrong & big).sum())}
            row["shots_with_more_than_11_events"] = int(big.sum())
            pair = lambda wrong: {"only_network_wrong": int((wrong & ~pm_wrong).sum()), "only_pm_wrong": int((~wrong & pm_wrong).sum())}
            row["by_events"] = {"plain_pm": split(pm_wrong), "run_knn": dict(split(ans != obs), **pair(ans != obs))}
            keep_tie = TIE
            for label in ("low", "high"):
                TIE = label
                lg2, _ = net.logits(det, swap_knn=True)
                ans2 = ((lg2 > 0) & nonempty).astype(np.uint8)
                row["by_events"]["own_knn_ties_%s_index" % label] = dict(
                    split(ans2 != obs), answers_that_differ_from_run=int((ans2 != ans).sum()), **pair(ans2 != obs),
                    answers_that_differ_among_at_most_11=int(((ans2 != ans) & ~big).sum()))
            TIE = keep_tie
        say("control %s: %r" % (name, {k: v for k, v in row.items() if k != "file"}))
        emit(row)
        if variants == "only":
            return
    # ---- every single fault (the mechanisms do not depend on p; PyMatching's weights do)
    c0 = circuit(d, rounds, P_LIST[0])
    nd = c0.num_detectors
    kinds = detector_kinds(c0, d)
    sf = single_faults(c0)
    det = np.zeros((len(sf), nd), np.uint8)
    for i, (dets, _o, _p) in enumerate(sf):
        det[i, list(dets)] = 1
    truth = np.array([o for (_d, o, _p) in sf], np.uint8)
    row = {"kind": "single", "d": d, "rounds": rounds, "network": name, "mechanisms": len(sf), "detectors": int(nd),
           "with_observable": int(truth.sum()), "largest_number_of_detectors": int(det.sum(axis=1).max()), "pm": {}}
    for p in P_LIST:
        cp = circuit(d, rounds, p)
        sfp = single_faults(cp)
        same = [a[:2] for a in sfp] == [a[:2] for a in sf]
        m, mc = matchers(cp)
        row["pm"]["%g" % p] = {"same_mechanisms_as_at_first_p": bool(same), "plain_pm_wrong": int((pm_decode(m, det) != truth).sum()),
                               "correlated_pm_wrong": int((pm_decode(mc, det, True) != truth).sum()),
                               "total_probability": float(sum(a[2] for a in sfp))}
    arrays = {"truth": truth, "probability_at_first_p": np.array([a[2] for a in sf]),
              "n_detectors": det.sum(axis=1).astype(np.uint8),
              "n_x_detectors": (det[:, kinds == 1]).sum(axis=1).astype(np.uint8)}
    if net is not None:
        net.prepare(P_LIST[0])
        lg, nonempty = net.logits(det)
        ans = ((lg > 0) & nonempty).astype(np.uint8)
        wrong = ans != truth
        lg2, _ = net.logits(det, swap_knn=True)
        order = np.argsort(-np.abs(lg))
        row["network_result"] = {
            "wrong": int(wrong.sum()), "wrong_with_observable": int((wrong & (truth == 1)).sum()),
            "wrong_without_observable": int((wrong & (truth == 0)).sum()),
            "probability_of_wrong_at_first_p": float(sum(sf[i][2] for i in np.nonzero(wrong)[0])),
            "smallest_abs_logit": float(np.abs(lg[nonempty]).min()),
            "smallest_abs_logit_among_wrong": float(np.abs(lg[wrong]).min()) if wrong.any() else None,
            "largest_abs_logit_among_wrong": float(np.abs(lg[wrong]).max()) if wrong.any() else None,
            "own_knn_largest_logit_difference": float(np.abs(lg - lg2).max()),
            "own_knn_answers_that_differ": int((((lg2 > 0) & nonempty) != (ans == 1)).sum()),
            "first_wrong": [{"detectors": list(sf[i][0]), "kinds": [int(kinds[j]) for j in sf[i][0]],
                             "coordinates": [list(map(float, c0.get_detector_coordinates()[j])) for j in sf[i][0]],
                             "observable": int(truth[i]), "probability": sf[i][2], "logit": float(lg[i])}
                            for i in order if wrong[i]][:20]}
        arrays["logit"] = lg
    np.savez_compressed(os.path.join(out_dir, "%s_%s_single.npz" % (tag, name)), **arrays)
    say("single faults %s: %d mechanisms; PyMatching %r; network %r"
        % (name, len(sf), row["pm"], {k: v for k, v in row.get("network_result", {}).items() if k != "first_wrong"}))
    emit(row)
    # ---- the path test
    masks, pc = OP.light_masks(d)
    for p in P_LIST:
        cp = circuit(d, rounds, p)
        m, mc = matchers(cp)
        paths = OP.paths_of(cp, m, n_paths)
        if net is not None:
            net.prepare(p)
        for k, path in enumerate(paths):
            ok_path = len(path["edges"]) == d and all(e["single_mechanism"] for e in path["edges"])
            truth = OP.truth_of(masks, path)
            det = OP.syndromes(masks, path, nd)
            pm, pmc = pm_decode(m, det), pm_decode(mc, det, True)
            wpm, wpmc = pm != truth, pmc != truth
            base = {"kind": "path", "d": d, "rounds": rounds, "network": name, "p": p, "path": k, "sets": int(len(masks)),
                    "detectors": int(nd), "path_weight": path["weight"], "path_edges": path["edges"],
                    "path_detector_kinds": sorted(set(int(kinds[j]) for e in path["edges"] for j in e["detectors"])),
                    "path_rounds": sorted(set(int(cp.get_detector_coordinates()[j][2]) for e in path["edges"] for j in e["detectors"])),
                    "lightest_walks_with_this_weight": path["lightest_walks_with_this_weight"],
                    "path_has_d_single_mechanism_edges": bool(ok_path),
                    "largest_number_of_detection_events": int(det.sum(axis=1).max()),
                    "plain_pm": {"wrong_by_weight": OP.by_weight(wpm, pc, d), "w_min": OP.w_min(wpm, pc)},
                    "correlated_pm": {"wrong_by_weight": OP.by_weight(wpmc, pc, d), "w_min": OP.w_min(wpmc, pc)}}
            arrays = {"masks": masks, "weight": pc, "truth": truth, "plain_pm": pm, "correlated_pm": pmc}
            if net is not None:
                lg, nonempty = net.logits(det)
                lg2, _ = net.logits(det, swap_knn=True)
                ans = ((lg > 0) & nonempty).astype(np.uint8)
                wnet = ans != truth
                order = np.lexsort((-np.abs(lg), pc))                  # lightest first, then most confident
                first = [i for i in order if wnet[i]][:12]
                base["network_result"] = {
                    "wrong_by_weight": OP.by_weight(wnet, pc, d), "w_min": OP.w_min(wnet, pc),
                    "wrong_where_plain_pm_is_right": int((wnet & ~wpm).sum()),
                    "lightest_wrong_sets": [{"faults": format(int(masks[i]), "0%db" % d)[::-1], "weight": int(pc[i]),
                                             "logit": float(lg[i]), "events": int(det[i].sum())} for i in first],
                    "smallest_abs_logit": float(np.abs(lg[nonempty]).min()),
                    "smallest_abs_logit_among_wrong": float(np.abs(lg[wnet]).min()) if wnet.any() else None,
                    "largest_abs_logit_among_wrong": float(np.abs(lg[wnet]).max()) if wnet.any() else None,
                    "own_knn_largest_logit_difference": float(np.abs(lg - lg2).max()),
                    "own_knn_answers_that_differ": int((((lg2 > 0) & nonempty) != (ans == 1)).sum())}
                arrays["logit"] = lg
            np.savez_compressed(os.path.join(out_dir, "%s_%s_p%g_path%d.npz" % (tag, name, p, k)), **arrays)
            say("%s p=%g path %d (weight %.4f, %d edges, single-mechanism edges %s, kinds %s, rounds %s, lightest walks %d): "
                "plain PM wrong %s, correlated PM wrong %s; network %r"
                % (name, p, k, path["weight"], len(path["edges"]), ok_path, base["path_detector_kinds"], base["path_rounds"],
                   path["lightest_walks_with_this_weight"], base["plain_pm"]["wrong_by_weight"],
                   base["correlated_pm"]["wrong_by_weight"],
                   {kk: vv for kk, vv in base.get("network_result", {}).items() if kk != "lightest_wrong_sets"}))
            emit(base)


def run(job, task, out_dir):
    """Entry for a run (called by kjob): the authors' files come from a folder of their own."""
    import tempfile
    import types
    import torch
    rec_path = os.path.join(out_dir, "%s_records.jsonl" % task["tag"])

    def emit(row):
        with open(rec_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

    env = ensure_stack()
    say("stack: %r" % env)
    emit(dict(env, kind="env"))
    tmp = tempfile.mkdtemp(prefix="gnn_")
    root, spec = unpack("data", tmp)
    say("files of %s at commit %s, %d files checked" % (spec["repository"], spec["commit"], len(spec["files"])))
    os.environ["WANDB_MODE"] = "disabled"
    try:
        import wandb  # noqa: F401
        env["wandb"] = "installed"
    except Exception:
        sys.modules["wandb"] = types.ModuleType("wandb")       # the authors' module imports it and never uses it here
        env["wandb"] = "empty stand-in"
    sys.path.insert(0, root)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    done = []
    for case in task["cases"]:
        d = case["d"]
        rel = "%s/models/circuit_level_noise/d%d/d%d_d_t_%d.pt" % (TOP, d, d, d)
        net = Net(root, rel, spec["files"][rel], tmp, env)
        if net.dec.code_size != d or net.dec.d_t != d:
            raise SystemExit("%s: the file says distance %s and %s rounds" % (rel, net.dec.code_size, net.dec.d_t))
        emit({"kind": "network", "d": d, "file": rel, "sha256": net.sha, "keys": net.keys, "graph_settings": net.gs,
              "model_settings": net.ms, "training_settings": net.ts, "recorded_test": net.file_test, "parameters": net.parameters,
              "settings_filled_in": net.filled, "graph_settings_keys_in_file": net.gs_keys_in_file,
              "own_knn": bool(net.own_knn), "wandb": env["wandb"]})
        say("network %s: keys %s, graph settings %r, recorded test %r, %d parameters, filled in %s"
            % (rel, net.keys, net.gs, net.file_test, net.parameters, net.filled))
        run_network(net, d, case.get("paths", 3), case.get("control_shots", 0), out_dir, task["tag"], emit,
                    variants=case.get("variants"), control_p=case.get("control_p"))
        done.append({"d": d})
    return {"kind": "gnn_path", "tag": task["tag"], "repository": spec["repository"], "commit": spec["commit"],
            "stack": env, "cases": done}


# ------------------------------------------------------------------------------------------------ reading
def read(jobs):
    res = os.path.join(HERE, "..", "runs", "output")
    rows = []
    for job in jobs:
        for p in sorted(glob.glob(os.path.join(res, job, "*_records.jsonl"))):
            rows += [json.loads(line) for line in open(p, encoding="utf-8")]
    z = 3.2905267                                              # two-sided 99.9 %
    for o in rows:
        if o["kind"] == "env":
            print("stack: torch %s, torch_geometric %s, torch_cluster %s, python %s"
                  % (o["torch"], o.get("torch_geometric"), o.get("torch_cluster"), o["python"]))
        if o["kind"] == "network":
            print("network d=%d: %s, %d parameters, keys %s, settings filled in %s, own kNN %s\n   graph settings %r\n   recorded %r"
                  % (o["d"], o["file"], o["parameters"], o["keys"], o["settings_filled_in"], o["own_knn"], o["graph_settings"],
                     o["recorded_test"]))
    passed = {}
    for o in [o for o in rows if o["kind"] == "control"]:
        n, f = o["shots"], o["file"]
        acc = 1 - o["network_failures"] / n
        line = ("control %s at p=%g (the file's test rate: %s), %d shots: network failures %d (accuracy %.5f), plain PM %d, "
                "correlated PM %d, mean events %.1f, more than 11 events in %.3f of shots, own kNN %s"
                % (o["network"], o["p"], o["p_is_the_files_test_rate"], n, o["network_failures"], acc, o["plain_pm_failures"],
                   o["correlated_pm_failures"], o["mean_detection_events"], o["share_of_shots_with_more_than_11_events"], o["own_knn"]))
        ok = None
        if f["last_test_accuracy"] is not None and f["test_set_size"] and o["p_is_the_files_test_rate"]:
            n2 = int(f["test_set_size"])
            pool = (acc * n + f["last_test_accuracy"] * n2) / (n + n2)
            half = z * (pool * (1 - pool) * (1.0 / n + 1.0 / n2)) ** 0.5
            ok = abs(acc - f["last_test_accuracy"]) <= half
            line += (" | file: last test accuracy %.5f on %d shots (%d epochs recorded, best %.5f) | difference %.5f, allowed %.5f | "
                     "control passed: %s" % (f["last_test_accuracy"], n2, f["epochs_recorded"], f["best_test_accuracy"],
                                             acc - f["last_test_accuracy"], half, ok))
        else:
            line += " | the file gives no usable test record: %r" % f
        passed[o["network"]] = ok
        print(line)
    for o in [o for o in rows if o["kind"] == "single"]:
        line = "single faults %s: %d mechanisms (%d flip the observable), at most %d detectors each" % (
            o["network"], o["mechanisms"], o["with_observable"], o["largest_number_of_detectors"])
        for p, v in o["pm"].items():
            line += " | p=%s: plain PM wrong %d, correlated %d" % (p, v["plain_pm_wrong"], v["correlated_pm_wrong"])
        print(line)
        v = o.get("network_result")
        if v:
            print("   network: wrong on %d (%d with the observable, %d without), probability of these %.3e of %.3e in all; "
                  "|logit| among wrong %s to %s; other kNN rule: largest difference %.2e, answers that differ %d"
                  % (v["wrong"], v["wrong_with_observable"], v["wrong_without_observable"], v["probability_of_wrong_at_first_p"],
                     o["pm"]["%g" % P_LIST[0]]["total_probability"], v["smallest_abs_logit_among_wrong"],
                     v["largest_abs_logit_among_wrong"], v["own_knn_largest_logit_difference"], v["own_knn_answers_that_differ"]))
    for o in [o for o in rows if o["kind"] == "path"]:
        d = o["d"]
        print("%s p=%g path %d: %d sets, weight %.4f, %d edges, single-mechanism edges %s, detector kinds %s, rounds %s, "
              "lightest walks %d, at most %d events | plain PM wrong by size %s | correlated %s"
              % (o["network"], o["p"], o["path"], o["sets"], o["path_weight"], len(o["path_edges"]),
                 o["path_has_d_single_mechanism_edges"], o["path_detector_kinds"], o["path_rounds"],
                 o["lightest_walks_with_this_weight"], o["largest_number_of_detection_events"], o["plain_pm"]["wrong_by_weight"],
                 o["correlated_pm"]["wrong_by_weight"]))
        v = o.get("network_result")
        if v:
            print("   network (control %s): w_min %s of half distance %d, wrong by size %s, wrong where plain PM is right %d; "
                  "|logit| among wrong %s to %s; other kNN rule: largest difference %.2e, answers that differ %d"
                  % (passed.get(o["network"]), v["w_min"], (d + 1) // 2, v["wrong_by_weight"], v["wrong_where_plain_pm_is_right"],
                     v["smallest_abs_logit_among_wrong"], v["largest_abs_logit_among_wrong"], v["own_knn_largest_logit_difference"],
                     v["own_knn_answers_that_differ"]))
    json.dump({"rows": rows, "control_passed": passed}, open(os.path.join(HERE, "gnn_path_results.json"), "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    if sys.argv[1] == "local":
        out = os.path.join(HERE, "_local_test")
        os.makedirs(out, exist_ok=True)
        for dd in [int(x) for x in sys.argv[2].split(",")]:
            run_network(None, dd, 3, 0, out, "gnn_local", lambda row: None)
    elif sys.argv[1] == "read":
        sys.exit(read(sys.argv[2:]))
