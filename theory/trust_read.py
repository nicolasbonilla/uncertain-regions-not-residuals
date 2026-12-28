#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
trust_read.py -- the advice pipeline at large distances against the predictions hashed beforehand
(predictions_trust_fast.json, predictions_trust_accurate.json; made by trust_law.py from the tables alone).

    python -I -B trust_read.py fast|accurate RECORDS_FILE_OR_FOLDER [...]

Order of reading: (1) the control: tau = 2 through the new program must equal the released pipeline on every set;
(2) the run's own path weights against the weights assumed when the predictions were written (if they differ, the
rule is applied again with the run's weights and both readings are reported); (3) the network's corrections on
the path against the tables' (set by set); (4) for every tau the answer against the prediction, on the sets whose
corrections lie exactly on path edges and which are not listed as near ties.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import sys

from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import trust_law as TL  # noqa: E402

KEY = {"2": "2.0000", "3/2": "1.5000", "4/3": "1.3333", "1": "1.0000", "2/3": "0.6667", "1/2": "0.5000"}


def main(argv):
    model = argv[0]
    pred_path = os.path.join(HERE, "predictions_trust_%s.json" % model)
    print("SHA-256 of %s: %s" % (os.path.basename(pred_path), hashlib.sha256(open(pred_path, "rb").read()).hexdigest()))
    pred = json.load(open(pred_path, encoding="utf-8"))["distances"]
    t = TL.tables(model)
    files = []
    for a in argv[1:]:
        files += sorted(glob.glob(os.path.join(a, "*_records.jsonl"))) if os.path.isdir(a) else [a]
    out = []
    for f in files:
        head, rows = None, {}
        for line in open(f, encoding="utf-8"):
            o = json.loads(line)
            if o.get("header"):
                head = o
            else:
                rows[o["F"]] = o
        if head is None or str(head["d"]) not in pred:
            continue
        d = head["d"]
        case = pred[str(d)]
        items = {it["F"]: it for it in case["items"]}
        w_assumed = np.asarray(case["weights_assumed"], dtype=np.float64)
        w_real = np.asarray(head["edge_weights"], dtype=np.float64)
        same_w = bool(len(w_real) == len(w_assumed) and np.max(np.abs(w_real - w_assumed)) < 1e-6)
        ctrl = sum(1 for r in rows.values() if r["soft"]["2.0000"] != r["hard"])
        literal = [F for F, r in rows.items() if r["x_edges_off_path"] == 0 and r["other_touching_x"] == 0]
        table_p = {}
        p_diff = 0
        for F in rows:
            pr = t.predict([int(c) for c in F])
            P = "".join("1" if a != b else "0" for a, b in zip(F, pr["R"]))
            table_p[F] = (pr["R"], P)
            p_diff += int(P != rows[F]["P_path"])
        print("== %s: %s d=%d T=%d, %d sets (%d in the hashed list) | control tau=2 against released: %d differ | "
              "run's path weights equal to the assumed ones: %s (max difference %.2e) | corrections exactly on path edges: %d sets | "
              "network's corrections on the path different from the tables': %d sets"
              % (os.path.basename(f), model, d, head["T"], len(rows), sum(1 for F in rows if F in items), ctrl, same_w,
                 float(np.max(np.abs(w_real - w_assumed))) if len(w_real) == len(w_assumed) else float("nan"), len(literal), p_diff))
        res = {"file": os.path.basename(f), "model": model, "d": d, "sets": len(rows), "control_differ": ctrl, "weights_equal": same_w,
               "literal_on_path": len(literal), "path_corrections_differ_from_tables": p_diff, "by_tau": {}}
        for tk_frac, tk in KEY.items():
            if tk not in head["taus"]:
                continue
            agree = differ = near = notlit = 0
            wrong_sets, flips, bad = [], 0, []
            for F, r in rows.items():
                if F not in items:
                    continue
                w = r["soft"][tk] != r["obs"]
                if w:
                    wrong_sets.append(F)
                pi = items[F]["pred"][tk_frac]
                p_wrong, p_near = pi["wrong"], pi["near_tie"]
                if not same_w:
                    p_wrong, gap = TL.rule(F, table_p[F][0], w_real, float(Fraction(tk_frac)))
                    p_near = gap <= 1e-3
                if F not in literal:
                    notlit += 1
                elif p_near:
                    near += 1
                elif w == p_wrong:
                    agree += 1
                else:
                    differ += 1
                    bad.append(F)
                flips += int(bool(r["wrong_hard"]) and not w)
            kmin = min([F.count("1") for F in wrong_sets] or [None])
            law = case["law"].get(tk_frac)
            entry = {"wrong": len(wrong_sets), "fewest_faults_among_wrong": kmin, "law": law, "agree": agree, "differ": differ,
                     "near_ties": near, "left_out_not_on_path_edges": notlit, "released_wrong_now_right": flips, "examples_differ": bad[:5]}
            res["by_tau"][tk_frac] = entry
            print("   tau=%-4s wrong %3d of %d; fewest faults among them %s (law %s) | against the prediction: agree %d, DIFFER %d, "
                  "near ties %d, left out %d | wrong in the released pipeline and right here: %d"
                  % (tk_frac, len(wrong_sets), len(rows), kmin, law, agree, differ, near, notlit, flips))
        out.append(res)
    with open(os.path.join(HERE, "trust_read_%s.json" % model), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
