#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
weights_compare.py -- are two checkpoints of one architecture related by their training history?

Why: a checkpoint of the Fast architecture released by another group turned out to have almost the path table of
NVIDIA's released model (same ratio).  Before any sentence calls it "independently trained", its numbers are compared
with the released model's.  A network that was STARTED from the released weights keeps its hidden units in the same
places, so the two parameter vectors stay strongly correlated; a network started from random numbers has no reason to
be correlated with the released one, tensor by tensor and unit by unit.

For every pair of checkpoints: for every tensor the two norms, the cosine similarity, the correlation, the largest
difference and the relative difference; the same for the whole parameter vector.  For the first convolution also a
comparison that does not depend on the ORDER of the hidden units: for every filter of the second network the largest
|cosine| with any filter of the first, next to (i) the same statistic for random filters of the same shape drawn
here and (ii) the same statistic between DIFFERENT filters of the first network (how alike two unrelated filters of
one trained network already are).

No network pass and no torch: the files are read by st_reader.py through common.load_net, which checks the SHA-256 of
every file of another group against the published sum.

Task fields: tag, reference (default "fast"), others (list of model names), seed, random_draws.
A model whose file is not among the inputs is recorded under "missing" and skipped.
"""
from __future__ import annotations

import json
import os

import numpy as np

import common as K


def _cos(a, b):
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return None
    return float(np.dot(a, b) / (na * nb))


def _corr(a, b):
    if a.size < 3 or float(np.std(a)) == 0.0 or float(np.std(b)) == 0.0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _unit_rows(A):
    n = np.linalg.norm(A, axis=1, keepdims=True)
    n[n == 0.0] = 1.0
    return A / n


def _best(A, B, exclude_same_index=False):
    """For every row of B the largest |cosine| with a row of A."""
    C = np.abs(_unit_rows(B) @ _unit_rows(A).T)
    if exclude_same_index:
        np.fill_diagonal(C, 0.0)
    return C.max(axis=1)


def _tensor_row(name, x, y, shape):
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    nx = float(np.linalg.norm(x))
    return {"tensor": name, "shape": [int(s) for s in shape], "n": int(x.size), "norm_a": nx, "norm_b": float(np.linalg.norm(y)),
            "cosine": _cos(x, y), "correlation": _corr(x, y), "max_abs_difference": float(np.max(np.abs(x - y))),
            "relative_difference": (float(np.linalg.norm(x - y)) / nx) if nx > 0.0 else None,
            "equal": bool(np.array_equal(x, y))}


def compare(name_a, A, name_b, B, rng, draws):
    if [l.W.shape for l in A.layers] != [l.W.shape for l in B.layers]:
        raise SystemExit("%s and %s do not have the same shape" % (name_a, name_b))
    rec = {"a": name_a, "b": name_b, "a_sha256": A.sha256, "b_sha256": B.sha256, "tensors": []}
    va, vb = [], []
    for la, lb in zip(A.layers, B.layers):
        rec["tensors"].append(_tensor_row(la.name + ".weight", la.W, lb.W, la.W.shape))
        rec["tensors"].append(_tensor_row(la.name + ".bias", la.b, lb.b, la.b.shape))
        va += [la.W.ravel(), la.b.ravel()]
        vb += [lb.W.ravel(), lb.b.ravel()]
    va, vb = np.concatenate(va).astype(np.float64), np.concatenate(vb).astype(np.float64)
    rec["all"] = _tensor_row("all parameters", va, vb, (va.size,))
    wa, wb = np.concatenate([l.W.ravel() for l in A.layers]), np.concatenate([l.W.ravel() for l in B.layers])
    rec["all_weights_without_biases"] = _tensor_row("all convolution weights", wa, wb, (wa.size,))
    # first convolution, free of the order of the hidden units
    F0a = A.layers[0].W.reshape(A.layers[0].out_ch, -1).astype(np.float64)
    F0b = B.layers[0].W.reshape(B.layers[0].out_ch, -1).astype(np.float64)
    best = _best(F0a, F0b)
    same = np.abs(np.sum(_unit_rows(F0a) * _unit_rows(F0b), axis=1))
    rnd = [float(_best(F0a, rng.standard_normal(F0b.shape)).mean()) for _ in range(draws)]
    own = _best(F0a, F0a, exclude_same_index=True)
    rec["first_convolution"] = {
        "filters": int(F0b.shape[0]), "numbers_per_filter": int(F0b.shape[1]),
        "same_place_abs_cosine_mean": float(same.mean()), "same_place_abs_cosine_median": float(np.median(same)),
        "same_place_above_0.9": int((same > 0.9).sum()), "same_place_above_0.5": int((same > 0.5).sum()),
        "best_match_abs_cosine_mean": float(best.mean()), "best_match_abs_cosine_median": float(np.median(best)),
        "best_match_abs_cosine_min": float(best.min()), "best_match_above_0.9": int((best > 0.9).sum()),
        "random_filters_best_match_mean": float(np.mean(rnd)), "random_filters_best_match_largest": float(np.max(rnd)),
        "random_draws": int(draws),
        "different_filters_of_a_best_match_mean": float(own.mean())}
    # the same for every later convolution, same place only (the order-free version needs the units of the layer
    # before to be matched first; not attempted)
    rec["same_place_by_unit"] = []
    for la, lb in zip(A.layers, B.layers):
        Ua = la.W.reshape(la.out_ch, -1).astype(np.float64)
        Ub = lb.W.reshape(lb.out_ch, -1).astype(np.float64)
        s = np.abs(np.sum(_unit_rows(Ua) * _unit_rows(Ub), axis=1))
        rec["same_place_by_unit"].append({"layer": la.name, "units": int(s.size), "abs_cosine_mean": float(s.mean()),
                                          "abs_cosine_median": float(np.median(s)), "above_0.9": int((s > 0.9).sum()),
                                          "above_0.5": int((s > 0.5).sum())})
    return rec


def run(job, task, out_dir, log=print):
    ref = task.get("reference", "fast")
    names = [ref] + [n for n in task["others"] if n != ref]
    nets, missing = {}, []
    for n in names:
        if not K.weight_path(n):
            missing.append(n)
            log("weights_compare: the file of %s is not among the inputs: skipped" % n)
            continue
        nets[n] = K.load_net(n)
        log("weights_compare: %s read, %d parameters, SHA-256 %s" % (n, nets[n].n_params, nets[n].sha256[:16]))
    if ref not in nets:
        raise SystemExit("the reference %s is not among the inputs" % ref)
    rng = np.random.default_rng(int(task.get("seed", 20261223)))
    draws = int(task.get("random_draws", 20))
    present = [n for n in names if n in nets]
    out = {"tag": task["tag"], "reference": ref, "models": {n: {"sha256": nets[n].sha256, "parameters": nets[n].n_params,
                                                               "metadata": nets[n].metadata} for n in present},
           "missing": missing, "pairs": []}
    for i, a in enumerate(present):
        for b in present[i + 1:]:
            rec = compare(a, nets[a], b, nets[b], rng, draws)
            out["pairs"].append(rec)
            f0 = rec["first_convolution"]
            log("weights_compare: %s against %s: cosine of all parameters %+.4f, relative difference %.3f; first "
                "convolution, same place |cosine| mean %.3f, best match mean %.3f (random filters %.3f)"
                % (a, b, rec["all"]["cosine"], rec["all"]["relative_difference"], f0["same_place_abs_cosine_mean"],
                   f0["best_match_abs_cosine_mean"], f0["random_filters_best_match_mean"]))
    path = os.path.join(out_dir, "%s_weights.json" % task["tag"])
    json.dump(out, open(path, "w", encoding="utf-8"), indent=1)
    return {"tag": task["tag"], "pairs": [{"a": r["a"], "b": r["b"], "cosine_all": r["all"]["cosine"],
                                           "relative_difference_all": r["all"]["relative_difference"]} for r in out["pairs"]],
            "missing": missing}
