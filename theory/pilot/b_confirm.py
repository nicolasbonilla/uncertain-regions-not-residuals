#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
b_confirm.py -- step B of the plan: predictions written first, then the real pipeline at distances the tables were
not built from.

  b_confirm.py predict d1 d2 ...   writes predictions_B.json from the tables alone (no network pass) and prints
                                   its SHA-256, to be logged before the next call
  b_confirm.py run                 evaluates every predicted string with the full pipeline (T = d, double
                                   precision, PyMatching) and compares; for the predicted failing sets it also asks
                                   the audit's exact-weight proof (both logical classes, raw and residual syndrome)

Per distance the prediction file holds: the smallest number of faults on the path that fails (whole path, and
interior sets only), up to 12 smallest failing sets of each kind, up to 12 'near misses' (one fault fewer, longest
string: predicted NOT to fail), and 30 random strings of mixed density with their predicted residual and outcome.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
import time

import numpy as np

import common as K
import law as L
import scan as S

PRED = os.path.join(K.HERE, "predictions_B.json")
OUT = os.path.join(K.HERE, "b_records.jsonl")
RES = os.path.join(K.HERE, "b_result.json")
SEED = 20261224


def tables():
    paths = sorted(glob.glob(os.path.join(K.HERE, "a?_records.jsonl")))
    _heads, rows = S.load(paths)
    return L.Tables(rows), [os.path.basename(p) for p in paths]


def predict(dists):
    tb, used = tables()
    if not all(tb.complete):
        raise SystemExit("tables incomplete")
    rng = np.random.default_rng(SEED)
    out = {"what": "predictions of step B, from the tables alone", "tables_from": used, "distances": {}}
    for d in dists:
        items = []

        def add(kind, key):
            pr = tb.predict([int(ch) for ch in key])
            items.append({"kind": kind, "F": key, "faults": key.count("1"), "pred_res": pr["res"],
                          "pred_path_only": pr["path_only"], "pred_string": pr["n_R"], "pred_wrong": pr["wrong"]})

        full = tb.min_failing(d, max_sets=12)
        inter = tb.min_failing(d, max_sets=12, interior_only=True)
        for key in full.get("sets", []):
            add("smallest failing, whole path", key)
        for key in full.get("near_misses", {}).get("sets", []):
            add("near miss, whole path", key)
        for key in inter.get("sets", []):
            add("smallest failing, interior", key)
        for key in inter.get("near_misses", {}).get("sets", []):
            add("near miss, interior", key)
        for _ in range(30):
            dens = rng.uniform(0.04, 0.4)
            add("random", "".join(str(int(v)) for v in (rng.random(d) < dens)))
        out["distances"][str(d)] = {"need_string": (d + 1) // 2, "w_min_path": full["w_min"], "w_min_interior": inter["w_min"],
                                    "longest_string_by_faults": full["longest_string_by_faults"], "items": items}
        print("d=%d: predicted smallest failing weight on the path %s (interior sets only: %s); %d strings to evaluate"
              % (d, full["w_min"], inter["w_min"], len(items)))
    with open(PRED, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=1)
    print("predictions_B.json SHA-256:", hashlib.sha256(open(PRED, "rb").read()).hexdigest())
    return 0


def run(exact_max_events=20, exact_limit=6):
    import exact_matching as EM
    import probe as PR
    pred = json.load(open(PRED, encoding="utf-8"))
    print("predictions_B.json SHA-256:", hashlib.sha256(open(PRED, "rb").read()).hexdigest())
    net = K.load_net("fast")
    summary = {}
    for dkey in sorted(pred["distances"], key=int):
        d = int(dkey)
        items = pred["distances"][dkey]["items"]
        t0 = time.time()
        dg = PR.Diag(d, check_min_path=True)
        print("d=%d: world built in %.0f s; lightest logical path is the diagonal: %s (w_min %.4f); count rule = weight rule: %s"
              % (d, time.time() - t0, dg.min_path["lightest_path_is_the_diagonal"], dg.min_path["w_min"],
                 L.count_rule_holds(d, [float(x) for x in dg.edge_w])))
        sets = [[n for n in range(d) if it["F"][n] == "1"] for it in items]
        t1 = time.time()
        recs = dg.run(net, sets)
        print("   %d strings in %.0f s" % (len(sets), time.time() - t1))
        tally = {}
        rows = []
        oracle = None
        n_exact = 0
        for i, (it, r) in enumerate(zip(items, recs)):
            res = "".join(str(v) for v in r["res_path"])
            ok_res = (res == it["pred_res"])
            ok_path = (r["path_only"] == it["pred_path_only"])
            ok_wrong = (it["pred_wrong"] is None) or (r["wrong"] == it["pred_wrong"])
            row = {"d": d, "kind": it["kind"], "F": it["F"], "faults": it["faults"], "res": res, "path_only": r["path_only"],
                   "string": len(r["R"]), "wrong": r["wrong"], "lemma_wrong": r["lemma_wrong"],
                   "pred_wrong": it["pred_wrong"], "ok_res": ok_res, "ok_path": ok_path, "ok_wrong": ok_wrong}
            if it["kind"].startswith("smallest failing") and r["wrong"] and n_exact < exact_limit:
                n_events = int(dg.last["dets"][i].sum())
                if max(n_events, int(dg.last["residual"][i].sum())) <= exact_max_events:
                    if oracle is None:
                        oracle = EM.MatchingOracle(matcher=dg.w.matcher, dem=dg.w.dem, num_detectors=dg.w.mechs.num_detectors,
                                                   name="d%d_X" % d, max_events=exact_max_events)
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
        with open(OUT, "a", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
        for kind in tally:
            t = tally[kind]
            print("   %-30s n=%2d | residual as predicted %2d | on-path flag as predicted %2d | outcome as predicted %2d | pipeline wrong %2d | exact proof %d of %d"
                  % (kind, t["n"], t["residual_as_predicted"], t["on_path_as_predicted"], t["outcome_as_predicted"], t["wrong"],
                     t["exact_proof_holds"], t["exact_proof_asked"]))
        summary[dkey] = {"min_path": dg.min_path, "tally": tally, "w_min_path_predicted": pred["distances"][dkey]["w_min_path"],
                         "w_min_interior_predicted": pred["distances"][dkey]["w_min_interior"]}
        json.dump(summary, open(RES, "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "predict":
        sys.exit(predict([int(x) for x in sys.argv[2:]]))
    if len(sys.argv) >= 2 and sys.argv[1] == "run":
        sys.exit(run())
    print(__doc__)
