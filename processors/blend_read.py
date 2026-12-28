#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
blend_read.py -- constant trust against the network's graded confidence ('prior blending') and its bounded form.
Written before any result; the order is the one fixed in the log (2026-12-23 11:18 UTC):

  1. control: tau = 2 equals the released pipeline on every set / shot;
  2. the same program twice: the answers that an earlier run already stored are found again, set by set / shot by shot;
  3. the predictions hashed beforehand for tau = 1/4 and 1/10 (predictions_soft2.json);
  4. the bounded variants on sets lighter than D a / (1 + a): a wrong answer there is a defect of the program;
  5. only then the comparison (exploratory).

    python -I -B blend_read.py lists NEW_FOLDER [NEW_FOLDER ...] [--old OLD_FOLDER ...]
    python -I -B blend_read.py shots NEW_FILE [--old OLD_FILE]
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PRED_TAUS = ("0.2500", "0.1000")


def load_records(path):
    head, rows = None, {}
    for line in open(path, encoding="utf-8"):
        o = json.loads(line)
        if o.get("header"):
            head = o
        else:
            rows[o["F"]] = o
    return head, rows


def files_of(folders):
    out = []
    for a in folders:
        out += sorted(glob.glob(os.path.join(a, "*_records.jsonl"))) if os.path.isdir(a) else [a]
    return out


def split_args(argv):
    if "--old" in argv:
        i = argv.index("--old")
        return argv[:i], argv[i + 1:]
    return argv, []


def cmd_lists(argv):
    new, old = split_args(argv)
    pred_path = os.path.join(HERE, "predictions_soft2.json")
    pred_txt = open(pred_path, "rb").read()
    print("SHA-256 of predictions_soft2.json:", hashlib.sha256(pred_txt).hexdigest())
    pred = json.loads(pred_txt.decode("utf-8"))["cases"]
    old_by = {}
    for f in files_of(old):
        h, r = load_records(f)
        if h is not None:
            old_by[(h["model"], h["d"])] = r
    for a in new:
        st = os.path.join(a, "STATUS.txt")
        if os.path.isdir(a):
            print("run folder %s: status %s" % (os.path.basename(a), open(st).read().strip() if os.path.isfile(st) else "no STATUS.txt"))
    out = []
    for f in files_of(new):
        head, rows = load_records(f)
        if head is None:
            continue
        model, d = head["model"], head["d"]
        gkeys = head.get("graded", [])
        w = np.asarray(head["edge_weights"], dtype=np.float64)
        D = float(w.sum())
        res = {"file": os.path.basename(f), "model": model, "d": d, "sets": len(rows), "asked": head["n"]}
        print("== %s: %s d=%d, %d of %d sets; graded variants %s" % (res["file"], model, d, len(rows), head["n"], gkeys))
        # 1. control
        ctrl = sum(1 for r in rows.values() if r["soft"].get("2.0000") is not None and r["soft"]["2.0000"] != r["hard"])
        res["control_differ"] = ctrl
        print("   1. control, tau = 2 against the released pipeline: %d differ" % ctrl)
        # 2. the same program twice
        o = old_by.get((model, d))
        if o is None:
            print("   2. no earlier records for this model and distance")
        else:
            both = [F for F in rows if F in o]
            cmp_ = {"released": sum(1 for F in both if rows[F]["hard"] != o[F]["hard"])}
            for tk in ("1.0000", "0.5000"):
                if tk in head["taus"]:
                    cmp_["tau=" + tk] = sum(1 for F in both if tk in o[F]["soft"] and rows[F]["soft"][tk] != o[F]["soft"][tk])
            lo = [F for F in both if "logodds" in o[F] and "b=1.0000" in rows[F].get("graded", {})]
            cmp_["beta=1 against the stored log-odds variant"] = sum(1 for F in lo if rows[F]["graded"]["b=1.0000"] != o[F]["logodds"])
            res["against_earlier_run"] = {"sets_in_both": len(both), "with_log_odds": len(lo), "differ": cmp_}
            print("   2. against the earlier run (%d sets in both, %d with the log-odds variant): differences %r" % (len(both), len(lo), cmp_))
        # 3. predictions
        case = pred.get("%s d=%d" % (model, d))
        res["predictions"] = {}
        for tk in PRED_TAUS:
            pk = "tau=%s" % tk
            if case is None or pk not in case or tk not in head["taus"]:
                print("   3. tau=%s: no prediction for this case" % tk)
                continue
            pw, near, left = set(case[pk]["predicted_wrong"]), set(case[pk]["near_ties_not_predicted"]), set(case["left_out_residual_off_path"])
            agree = differ = n_near = near_wrong = n_left = n_notlit = 0
            bad = []
            for F, r in rows.items():
                wr = r["soft"][tk] != r["obs"]
                if F in left:
                    n_left += 1
                elif r["x_edges_off_path"] or r["other_touching_x"]:
                    n_notlit += 1
                elif F in near:
                    n_near += 1
                    near_wrong += int(wr)
                elif wr == (F in pw):
                    agree += 1
                else:
                    differ += 1
                    bad.append(F)
            wrong_all = [F for F, r in rows.items() if r["soft"][tk] != r["obs"]]
            kmin = min([F.count("1") for F in wrong_all] or [None])
            res["predictions"][tk] = {"agree": agree, "differ": differ, "near_ties": n_near, "near_ties_wrong": near_wrong,
                                      "left_out_residual_off_path": n_left, "left_out_corrections_not_on_path_edges": n_notlit,
                                      "wrong_all_sets": len(wrong_all), "smallest_failing": kmin,
                                      "predicted_smallest_failing": case[pk]["smallest_failing"], "examples_differ": bad[:5]}
            print("   3. tau=%s: agree %d, DIFFER %d; near ties %d (wrong in %d); left out %d + %d; wrong on all sets %d, smallest failing %s "
                  "(predicted %s)" % (tk, agree, differ, n_near, near_wrong, n_left, n_notlit, len(wrong_all), kmin, case[pk]["smallest_failing"]))
        # 4. the bounded variants below their proved radius
        res["bounded"] = {}
        for k in gkeys:
            if ",a=" not in k:
                continue
            a = float(k.split(",a=")[1])
            a = 1.0 / 3.0 if abs(a - 0.3333) < 1e-9 else a
            thr = D * a / (1.0 + a)
            below = [F for F in rows if float(w[np.frombuffer(F.encode(), np.uint8) == 49].sum()) < thr - 1e-9]
            bad = sum(1 for F in below if rows[F]["graded"][k] != rows[F]["obs"])
            res["bounded"][k] = {"radius": thr, "sets_below": len(below), "wrong_below": bad}
            print("   4. %s: proved radius D a/(1+a) = %.3f (D = %.3f); sets below it %d, decoded wrongly %d" % (k, thr, D, len(below), bad))
        # 5. the comparison
        table = {"released": [F for F, r in rows.items() if r["hard"] != r["obs"]]}
        for tk in head["taus"]:
            table["tau=" + tk] = [F for F, r in rows.items() if r["soft"][tk] != r["obs"]]
        for k in gkeys:
            table["graded " + k] = [F for F, r in rows.items() if r["graded"][k] != r["obs"]]
        rel = set(table["released"])
        res["comparison"] = {}
        print("   5. sets decoded wrongly (plain matching: none, every set has at most (d-1)/2 faults on one path)")
        for name, lst in table.items():
            kmin = min([F.count("1") for F in lst] or [None])
            by_k = {}
            for F in lst:
                by_k[F.count("1")] = by_k.get(F.count("1"), 0) + 1
            res["comparison"][name] = {"wrong": len(lst), "smallest_failing": kmin, "by_number_of_faults": {str(k): v for k, v in sorted(by_k.items())},
                                       "wrong_where_released_is_right": sum(1 for F in lst if F not in rel)}
            print("      %-26s wrong %6d  smallest failing %-4s  wrong where the released pipeline is right %5d  by faults %s"
                  % (name, len(lst), kmin, res["comparison"][name]["wrong_where_released_is_right"], dict(sorted(by_k.items()))))
        out.append(res)
    json.dump(out, open(os.path.join(HERE, "blend_read_lists.json"), "w", encoding="utf-8"), indent=1)
    return 0


def bits(hexstr, n):
    a = np.unpackbits(np.frombuffer(bytes.fromhex(hexstr), dtype=np.uint8))
    return a[:n].astype(bool)


def mcnemar(only_a, only_b):
    """exact two-sided p-value for 'the two decoders fail equally often' from the shots where exactly one fails"""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


def cmd_shots(argv):
    new, old = split_args(argv)
    doc = json.load(open(new[0], encoding="utf-8"))
    old_cases = {}
    if old:
        for c in json.load(open(old[0], encoding="utf-8"))["cases"]:
            old_cases[(c["d"], c["p"], c["seed"], c["shots_asked"])] = c
    out = []
    for c in doc["cases"]:
        done, n = c["shots_done"], c.get("graded_shots", 0)
        hx = c["failure_bits_hex"]
        res = {"d": c["d"], "p": c["p"], "shots_drawn": c.get("shots_drawn"), "shots_done": done, "graded_shots": n}
        print("== d=%d p=%g: %d shots drawn, %d decoded, graded variants on the first %d" % (c["d"], c["p"], c.get("shots_drawn", -1), done, n))
        # 1. control
        hard, t2 = bits(hx["hard"], done), bits(hx["tau=2.0000"], done)
        res["control_differ"] = int((hard != t2).sum())
        print("   1. control, tau = 2 against the released pipeline: %d of %d shots differ (the run counted %d)"
              % (res["control_differ"], done, c["control_tau2_against_released_disagreements"]))
        # 2. the same program twice
        oc = old_cases.get((c["d"], c["p"], c["seed"], c["shots_asked"]))
        if oc is None:
            print("   2. no earlier run with the same case and seed")
        else:
            m = min(done, oc["shots_done"])
            cmp_ = {}
            for k in ("plain", "hard", "tau=1.0000", "tau=0.5000"):
                if k in hx and k in oc["failure_bits_hex"]:
                    cmp_[k] = int((bits(hx[k], m) != bits(oc["failure_bits_hex"][k], m)).sum())
            mo = min(n, oc.get("logodds_shots", 0))
            if mo and "graded:b=1.0000" in hx:
                cmp_["beta=1 against the stored log-odds variant (%d shots)" % mo] = int(
                    (bits(hx["graded:b=1.0000"], mo) != bits(oc["failure_bits_hex"]["logodds"], mo)).sum())
            res["against_earlier_run"] = {"common_shots": m, "differ": cmp_}
            print("   2. against the earlier run on the %d common shots: differences %r" % (m, cmp_))
        # 5. the comparison on the common shots
        m = n if n else done
        keys = [k for k in hx if len(bits(hx[k], m)) >= m and k != "logodds"]
        fb = {k: bits(hx[k], m) for k in keys}
        plain, rel = fb["plain"], fb["hard"]
        res["comparison"] = {}
        print("   5. logical failures on the same %d shots (paired; p-values are exact, two-sided, from the shots where exactly one fails)" % m)
        for k in keys:
            a = fb[k]
            vs_p = (int((a & ~plain).sum()), int((~a & plain).sum()))
            vs_r = (int((a & ~rel).sum()), int((~a & rel).sum()))
            res["comparison"][k] = {"failures": int(a.sum()), "rate": float(a.mean()),
                                    "only_this_fails_vs_plain": vs_p[0], "only_plain_fails": vs_p[1], "p_vs_plain": mcnemar(*vs_p),
                                    "only_this_fails_vs_released": vs_r[0], "only_released_fails": vs_r[1], "p_vs_released": mcnemar(*vs_r)}
            print("      %-26s failures %6d (%.5f) | against plain matching: only this fails %5d, only plain fails %5d, p = %.3g | "
                  "against the released pipeline: %5d, %5d, p = %.3g"
                  % (k, int(a.sum()), a.mean(), vs_p[0], vs_p[1], mcnemar(*vs_p), vs_r[0], vs_r[1], mcnemar(*vs_r)))
        out.append(res)
    json.dump(out, open(os.path.join(HERE, "blend_read_shots.json"), "w", encoding="utf-8"), indent=1)
    return 0


def main(argv):
    if len(argv) >= 2 and argv[0] == "lists":
        return cmd_lists(argv[1:])
    if len(argv) >= 2 and argv[0] == "shots":
        return cmd_shots(argv[1:])
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
