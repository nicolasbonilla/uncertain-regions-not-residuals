#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
qadb_read.py -- read the run of the fourth group's SECOND released checkpoint of the Fast architecture (a third
separate training of that architecture: see the log, 2026-12-23 12:47 UTC).  No network pass in this file.

Written on 2026-12-23 before anything of that run was fetched.  Order and rules fixed in the log (12:38 and
12:47 UTC):
  1. THE CONTROL.  The release gives one number for this checkpoint: the logical error per round of the network
     followed by matching at d = 9, 9 rounds, q = (1 - (1 - 2p)^(1/9)) / 2 per basis, then the mean of the two bases.
     Its number of shots is not stated, so ours must lie within three of OUR standard errors alone (the stricter
     reading).  Plain matching on the same shots is printed for information (no published number for it there).
  2. Only if the control passes: THE TABLES, by the same reader as for the released Fast model (theory/analyse.report).
  3. Only if the tables are clean: the ratio, read against the prediction 13/7, with the outcome sentence fixed
     beforehand; entries different from the released model and from that group's first checkpoint; smallest failing
     numbers at d = 21, 25, 31, 41, 61, 101.

    python -I -X utf8 -B qadb_read.py RESULT_FOLDER
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STAGE2 = os.path.join(HERE, "..", "theory")
N_SETS = 1232                                    # 1024 corner sets at d = 21 and 208 bulk sets at d = 31
DISTS = (21, 25, 31, 41, 61, 101)


def per_round(p, rounds):
    return 0.5 * (1.0 - (1.0 - 2.0 * p) ** (1.0 / rounds))


def control(folder):
    path = os.path.join(folder, "qadb_control_control.json")
    if not os.path.isfile(path):
        print("1. CONTROL: the file qadb_control_control.json is not there: nothing else is read")
        return None
    c = json.load(open(path, encoding="utf-8"))
    pub = c["published"]
    q_pub, R = float(pub["q_per_round"]), int(pub["rounds"])
    rows = c["rows"]
    done = sum(r["shots_done"] for r in rows)
    asked = sum(r["shots_asked"] for r in rows)
    out = {"shots_done": done, "shots_asked": asked, "bases": [r["basis"] for r in rows], "published_q_per_round": q_pub}
    print("1. CONTROL (d = %d, %d rounds, the authors' noise; %d of %d shots)" % (c["d"], c["T"], done, asked))
    qs, var, qs_plain = [], 0.0, []
    for r in rows:
        n = r["shots_done"]
        p = r["failures_pipeline"] / max(n, 1)
        q = per_round(p, R)
        slope = (1.0 / R) * (1.0 - 2.0 * p) ** (1.0 / R - 1.0)            # dq/dp
        var += slope * slope * p * (1.0 - p) / max(n, 1)
        qs.append(q)
        qs_plain.append(per_round(r["failures_plain"] / max(n, 1), R))
        eq = r.get("passes_equal_on_first_shots")
        print("   basis %s: %d shots, failures plain %d, pipeline %d, both %d; per round: plain %.6f, pipeline %.6f; mean events "
              "%.2f, left by the network %.2f%s"
              % (r["basis"], n, r["failures_plain"], r["failures_pipeline"], r["failures_both"], qs_plain[-1], q, r["mean_events"],
                 r["mean_residual_events"], "" if not eq else "; the two passes on the first shots: %d decisions differ" % eq["decisions_that_differ"]))
    complete = done == asked and len(rows) == 2
    if not rows:
        print("   no basis done: control NOT PASSED")
        out["passed"] = False
        return out
    q_ours = sum(qs) / len(qs)
    se = math.sqrt(var) / len(qs)
    z = (q_ours - q_pub) / se
    ok = complete and abs(z) <= 3.0
    out.update({"q_per_round_ours": q_ours, "our_standard_error": se, "z": z, "q_per_round_plain_matching_ours": sum(qs_plain) / len(qs_plain),
                "complete": complete, "passed": bool(ok)})
    print("   network + matching, per round, mean of the bases: ours %.8f | published %.8f | difference %+.8f = %+.2f of our "
          "standard errors (%.8f) | %s" % (q_ours, q_pub, q_ours - q_pub, z, se, "within three" if abs(z) <= 3.0 else "OUTSIDE three"))
    print("   plain matching on the same shots, per round: %.8f (no published number for it in that file)" % out["q_per_round_plain_matching_ours"])
    print("   control %s" % ("PASSED" if ok else "NOT PASSED (or not complete): the path results are not read"))
    return out


def tables(folder):
    sys.path.insert(0, STAGE2)
    import analyse as A
    import law_r as L
    paths = sorted(glob.glob(os.path.join(folder, "qadb_*_records.jsonl")))
    heads, rows = A.load(paths)
    print("2. TABLES: %d record files, %d sets of %d" % (len(paths), len(rows), N_SETS))
    ref = L.Tables(A.pilot_rows(), 4, log=lambda *_a: None).cbulk
    rec = A.report("qadapt-best", heads, rows, 4, N_SETS, ref=ref, dists=DISTS)
    rec["worlds_seen"] = sorted(set((h["d"], h["T"], h.get("basis", "X"), h.get("model")) for h in heads))
    return rec


def main(argv):
    if len(argv) != 1:
        raise SystemExit(__doc__)
    folder = argv[0]
    st = os.path.join(folder, "STATUS.txt")
    print("run status: %s" % (open(st).read().strip() if os.path.isfile(st) else "no STATUS.txt"))
    out = {"control": control(folder)}
    if out["control"] and out["control"]["passed"]:
        rec = tables(folder)
        out["tables"] = rec
        if rec.get("bulk_clean"):
            first = None
            fp = os.path.join(HERE, "qad_read_results.json")
            if os.path.isfile(fp):
                first = (json.load(open(fp, encoding="utf-8")).get("tables") or {}).get("edge_table")
            diff_first = None if not first else sum(1 for a, b in zip(first, rec["edge_table"]) if a != b)
            out["entries_different_from_first_checkpoint"] = diff_first
            same = rec["ratio"] == "13/7"
            print("3. RATIO of this network: %s = %.4f (prediction 13/7 = %.4f): %s"
                  % (rec["ratio"], rec["ratio_float"], 13 / 7, "THE SAME" if same else "DIFFERENT"))
            print("   corrects the central edge in %d of 512 windows; entries different from the released model: %s; from that "
                  "group's first checkpoint: %s; smallest failing numbers %s"
                  % (rec["corrects"], rec.get("entries_different_from_reference"), diff_first,
                     rec.get("w_min", "not computed: tables not complete")))
            if same:
                print("   OUTCOME (a): 'three separate trainings of this architecture, by two groups on two noise models, give the same ratio'")
            else:
                print("   OUTCOME (b): 'the ratio is not fixed by the architecture and the training code: two of three separate "
                      "trainings give 13/7 and one gives %s'" % rec["ratio"])
            out["outcome"] = "a" if same else "b"
        else:
            print("3. NO RATIO: the bulk table is not clean (see the line above)")
    json.dump(out, open(os.path.join(HERE, "qadb_read_results.json"), "w", encoding="utf-8"), indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
