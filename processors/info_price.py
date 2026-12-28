#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
info_price.py -- how much of the failure probability from at most two faults is information that the network destroyed
(runs/pairs_info.py; runs law-info-fast-5, law-info-acc-5).  Written before any run had finished.

Events: nothing, one fault, two faults (classes of equal symptoms; probabilities of the circuit at the noise of the run).
W_n(r) = probability of the events of this list that leave the residual r and need the answer n from the next decoder.
Any decoder that receives ONLY the residual gives one answer per residual (a randomised one, a mixture), so it fails with
probability at least   sum over r of min(W_0(r), W_1(r)) .
That is a true lower bound for the complete failure probability at this noise, because the events left out can only add
to W_0(r) and W_1(r).  'Leading order' = the same with the number of faults compared first and the weight second.
The same is computed for the raw syndrome (must be zero: fault distance 5) and for a second decoder that is also told the
network's own flip of the observable.

CONTROL FIRST (stop if it fails): failing pairs of the released pipeline 449 (Fast) or 281 (Accurate), of plain matching
588, no single fault wrong, and the probabilities of processors/pairs_weighted_*_d5.json.
ANNOUNCED (log, 2026-12-23 18:46 UTC, part 3): the best second decoder still loses between 25 and 60 per cent of what the
released pipeline loses, for each network.

    python -I -X utf8 -B info_price.py FILE_events.npz fast|accurate
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "runs"))

import common as K                                                              # noqa: E402
from common import C                                                            # noqa: E402

EXPECT = {"fast": 449, "accurate": 281}


def best(groups, answer, weight, order):
    """(sum of the lighter answers, the same with the number of faults first, groups with both answers, answer chosen per group)"""
    _u, g = np.unique(groups, return_inverse=True)
    g = np.ravel(g)
    n = int(g.max()) + 1
    W = np.zeros((n, 2))
    np.add.at(W, (g, answer), weight)
    low = np.full((n, 2), 99)
    np.minimum.at(low, (g, answer), order)
    both = (low[:, 0] < 99) & (low[:, 1] < 99)
    truth = np.minimum(W[:, 0], W[:, 1]).sum()
    pick = np.where(low[:, 0] < low[:, 1], 0, np.where(low[:, 1] < low[:, 0], 1, np.where(W[:, 0] >= W[:, 1], 0, 1)))
    lead = W[np.arange(n), 1 - pick].sum()
    same_order = both & (low[:, 0] == low[:, 1])
    return float(truth), float(lead), int(both.sum()), int(same_order.sum()), g, pick, W


def main(argv):
    if len(argv) != 2 or argv[1] not in EXPECT:
        print(__doc__)
        return 2
    model = argv[1]
    z = np.load(argv[0], allow_pickle=False)
    if int(z["final"][0]) != 1:
        print("the run did not finish the list: STOP")
        return 1
    d, T, basis, p = 5, 5, "Z", 0.003
    w = K.World(d, basis, p, T)
    mech = C.mechanisms_from_dem(w.circuit.detector_error_model(decompose_errors=False, approximate_disjoint_errors=True))
    cls_of, reps = {}, []
    for i, key in enumerate(mech.keys()):
        if key not in cls_of:
            cls_of[key] = len(reps)
            reps.append([i])
        else:
            reps[cls_of[key]].append(i)
    n = len(reps)
    if mech.n != int(z["mechanisms"][0]) or n != int(z["classes"][0]):
        print("the list rebuilt here is not the one of the file: STOP")
        return 1
    prob = np.asarray(mech.prob, dtype=np.float64)
    odds = prob / (1 - prob)
    P0 = float(np.prod(1 - prob))
    O = np.array([odds[r].sum() for r in reps])
    mult = np.array([len(r) for r in reps])
    a, b = z["first"].astype(np.int64), z["second"].astype(np.int64)
    order = (a >= 0).astype(int) + (b >= 0).astype(int)
    if len(a) != 1 + n + n * (n - 1) // 2 or order[0] != 0 or (order == 2).sum() != n * (n - 1) // 2:
        print("the list of events is not complete: STOP")
        return 1
    weight = P0 * np.where(a >= 0, O[a], 1.0) * np.where(b >= 0, O[b], 1.0)
    m = np.where(a >= 0, mult[a], 1) * np.where(b >= 0, mult[b], 1)
    need, pre = z["need"].astype(np.int64), z["pre_L"].astype(np.int64)
    rel, pla = z["released_wrong"].astype(bool), z["plain_wrong"].astype(bool)
    two = order == 2
    cnt = {"released": int(m[rel & two].sum()), "plain": int(m[pla & two].sum()), "single_released": int(rel[~two].sum()), "single_plain": int(pla[~two].sum())}
    W_rel, W_pla = float(weight[rel].sum()), float(weight[pla].sum())
    old = json.load(open(os.path.join(HERE, "pairs_weighted_%s_d5.json" % model), encoding="utf-8"))["levels"]
    keys = list(old)
    ref_rel, ref_pla = old[keys[0]]["probability_wrong"], old[keys[-1]]["probability_wrong"]
    ref_rel_t = old[keys[0]].get("probability_tied", 0.0)
    print("CONTROL: failing pairs released %d (must be %d), plain %d (must be 588); single faults wrong %d and %d (must be 0); probability released %.6g (census %.6g, ties %.3g), plain %.6g (census %.6g)"
          % (cnt["released"], EXPECT[model], cnt["plain"], cnt["single_released"], cnt["single_plain"], W_rel, ref_rel, ref_rel_t, W_pla, ref_pla))
    if cnt["released"] != EXPECT[model] or cnt["plain"] != 588 or cnt["single_released"] or cnt["single_plain"] or abs(W_pla - ref_pla) > 1e-6 * ref_pla \
            or not (ref_rel * (1 - 1e-6) <= W_rel <= (ref_rel + ref_rel_t) * (1 + 1e-6)):
        print("-> the control fails: STOP")
        return 1
    # raw syndrome of every event
    H = mech.dense_dets([r[0] for r in reps]).astype(np.uint8)
    L = mech.dense_obs([r[0] for r in reps]).astype(np.uint8)[:, 0]
    Hp = np.packbits(H, axis=1)
    syn = np.zeros((len(a), Hp.shape[1]), dtype=np.uint8)
    obs = np.zeros(len(a), dtype=np.int64)
    for q in (a, b):
        ok = q >= 0
        syn[ok] ^= Hp[q[ok]]
        obs[ok] ^= L[q[ok]]
    if (obs ^ pre != need).any():
        print("-> the answers needed are not those rebuilt here: STOP")
        return 1
    key = np.ascontiguousarray(syn).view(np.dtype((np.void, syn.shape[1]))).ravel()
    raw_t, raw_l, raw_both, _s, _g, _p, _W = best(key, obs, weight, order)
    print("best decoder of the raw syndrome: %.3g (syndromes that need both answers: %d; must be 0)" % (raw_t, raw_both))
    if raw_both:
        print("-> two events of at most two faults with one syndrome and two classes: the fault distance is not 5: STOP")
        return 1
    rid = z["rid"].astype(np.int64)
    t, lead, both, same_order, g, pick, W = best(rid, need, weight, order)
    t2, lead2, both2, so2, _g2, _p2, _W2 = best(rid * 2 + pre, obs, weight, order)
    print("\nPROBABILITY OF FAILURE FROM EVENTS OF AT MOST TWO FAULTS (noise %g, d = 5, basis %s)" % (p, basis))
    print("  released pipeline                                       %.4g   (1)" % W_rel)
    print("  best decoder that receives only the residual            %.4g   (%.3f of the released pipeline; leading order %.4g, %.3f)" % (t, t / W_rel, lead, lead / W_rel))
    print("  the same, told the network's own flip as well           %.4g   (%.3f)" % (t2, t2 / W_rel))
    print("  plain matching on the raw syndrome                      %.4g   (%.3f)" % (W_pla, W_pla / W_rel))
    print("  best decoder of the raw syndrome                        0")
    print("residuals %d; that need both answers %d, of them with the same number of faults on both sides %d; told the flip: %d and %d" % (len(np.unique(rid)), both, same_order, both2, so2))
    lost = pick[g] != need
    print("events lost by the best second decoder: %d classes, %d pairs of mechanisms; of them the released pipeline also fails on %d classes, plain matching on %d"
          % (int(lost.sum()), int(m[lost & two].sum()), int((lost & rel).sum()), int((lost & pla).sum())))
    r = lead / W_rel
    print("ANNOUNCED: between 0.25 and 0.60 of the released pipeline -> %.3f: %s" % (r, "holds" if 0.25 <= r <= 0.60 else "WRONG"))
    print("against plain matching: %.3f" % (lead / W_pla))
    json.dump({"model": model, "d": d, "basis": basis, "p": p, "failing_pairs": cnt, "probability": {
        "released": W_rel, "best_second_decoder": t, "best_second_decoder_leading_order": lead, "best_second_decoder_told_the_flip": t2,
        "best_second_decoder_told_the_flip_leading_order": lead2, "plain_matching": W_pla, "best_raw": raw_t},
        "residuals": int(len(np.unique(rid))), "residuals_that_need_both": both, "of_the_same_order": same_order, "told_the_flip_both": both2,
        "pairs_lost_by_the_best_second_decoder": int(m[lost & two].sum())}, open(os.path.join(HERE, "info_price_%s.json" % model), "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
