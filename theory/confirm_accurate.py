#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
confirm_accurate.py -- predictions for the Accurate model at distances its tables were not built from, written and
hashed BEFORE any evaluation (the evaluation is the 'confirm' task of ../runs/kjob.py).

  confirm_accurate.py predict d1 d2 ...   predictions_accurate.json from the tables alone + its SHA-256
  confirm_accurate.py read                 prints the tallies of ../runs/output/law-acc-confirm/
"""
import glob
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyse as A  # noqa: E402
import law_r as L    # noqa: E402

PRED = os.path.join(HERE, "predictions_accurate.json")
SEED = 20261227


def predict(dists):
    paths = sorted(glob.glob(os.path.join(A.RES, "law-acc-*", "acc_*_records.jsonl")))
    _h, rows = A.load(paths)
    tb = L.Tables(rows, 6)
    if not (all(tb.complete) and len(tb.cbulk) == 1 << tb.ne and not any(tb.clash.values()) and tb.bulk_anomalies == 0):
        raise SystemExit("tables incomplete or inconsistent: no prediction")
    rng = np.random.default_rng(SEED)
    out = {"what": "predictions for the Accurate model, from the tables alone", "tables_from": [os.path.basename(p) for p in paths],
           "distances": {}}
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
            dens = rng.uniform(0.04, 0.6)
            add("random", "".join(str(int(v)) for v in (rng.random(d) < dens)))
        out["distances"][str(d)] = {"need_string": (d + 1) // 2, "w_min_path": full["w_min"], "w_min_interior": inter["w_min"],
                                    "longest_string_by_faults": full["longest_string_by_faults"], "items": items}
        print("d=%d: predicted smallest failing number of faults on the path %s (interior sets only: %s); %d strings to evaluate"
              % (d, full["w_min"], inter["w_min"], len(items)))
    with open(PRED, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=1)
    print("predictions_accurate.json SHA-256:", hashlib.sha256(open(PRED, "rb").read()).hexdigest())
    return 0


def read():
    res = json.load(open(os.path.join(A.RES, "law-acc-confirm", "acc_confirm_result.json"), encoding="utf-8"))
    print("predictions SHA-256 used by the run:", res["predictions_sha256"])
    print("predictions SHA-256 of the local file:  ", hashlib.sha256(open(PRED, "rb").read()).hexdigest())
    for dkey in sorted(res["distances"], key=int):
        o = res["distances"][dkey]
        print("d=%s (T=%s): diagonal lightest path %s (%.4f); count rule %s; predicted smallest failing %s (interior %s)"
              % (dkey, o["T"], o["min_path"]["lightest_path_is_the_diagonal"], o["min_path"]["w_min"], o["count_rule"],
                 o["w_min_path_predicted"], o["w_min_interior_predicted"]))
        for kind, t in o["tally"].items():
            print("   %-30s n=%2d | residual as predicted %2d | on-path flag as predicted %2d | outcome as predicted %2d | pipeline wrong %2d | exact proof %d of %d"
                  % (kind, t["n"], t["residual_as_predicted"], t["on_path_as_predicted"], t["outcome_as_predicted"], t["wrong"],
                     t["exact_proof_holds"], t["exact_proof_asked"]))
    return 0


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "predict":
        sys.exit(predict([int(x) for x in sys.argv[2:]]))
    if len(sys.argv) >= 2 and sys.argv[1] == "read":
        sys.exit(read())
    print(__doc__)
