#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
twins_run_read.py -- the pairs announced in theory/predictions_twins.json against the run on the real circuit
(runs law-twins-fast, law-twins-acc).  Written before any of the two runs had finished.

Announced for EVERY pair (log, 2026-12-23 18:46 UTC, part 1): the two sets leave the same residual syndrome in every
detector of the circuit, the answers needed from the next decoder are opposite, and the released pipeline is wrong on
exactly the one named in the file.  Printed besides, not announced: whether the strings left on the path are the
announced ones, and whether the network's own flip of the observable is the same for the two sets (then even a second
decoder that is told that flip cannot serve both).

    python -I -X utf8 -B twins_run_read.py RESULT_FOLDER [RESULT_FOLDER ...]
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PRED = os.path.join(HERE, "..", "theory", "predictions_twins.json")
SHA = "c8f5d68e753d32a7c0dbbee61a84d50dbb1db0f4faeb3b027e55cb6ab17b6f73"
TAG = {"fast": "twins_fast", "accurate": "twins_acc"}


def main(argv):
    raw = open(PRED, "rb").read()
    if hashlib.sha256(raw).hexdigest() != SHA:
        print("the file of predictions is not the one of the log: STOP")
        return 1
    pred = json.loads(raw.decode("utf-8"))["models"]
    out, total, broken = {}, 0, []
    for model, by_d in pred.items():
        for d, spec in by_d.items():
            files = [f for a in argv for f in glob.glob(os.path.join(a, "%s_d%s_records.jsonl" % (TAG[model], d)))]
            if not files:
                continue
            heads, rows = [], {}
            for f in files:
                with open(f, encoding="utf-8") as fh:
                    for line in fh:
                        o = json.loads(line)
                        if o.get("header"):
                            heads.append(o)
                        else:
                            rows.setdefault(o["F"], o)
            h = heads[0]
            if (h["model"], str(h["d"]), h["basis"], h["round"], h["T"]) != (model, d, "X", 1, int(d)):
                print("header %r is not the announced setting: STOP" % ({k: h[k] for k in ("model", "d", "basis", "round", "T")},))
                return 1
            c = {"pairs": 0, "missing": 0, "same_residual": 0, "opposite": 0, "wrong_on_the_named_one": 0, "all_three": 0,
                 "left_as_announced": 0, "same_flip": 0, "too_many_events_off_the_path": 0, "smallest_abs_logit": None}
            kinds = {}
            for q in spec["pairs"]:
                a, b = rows.get(q["F"]), rows.get(q["G"])
                if a is None or b is None:
                    c["missing"] += 1
                    continue
                c["pairs"] += 1
                total += 1
                if len(a["off_path"]) >= 12 or len(b["off_path"]) >= 12:            # the record keeps at most 12 of them
                    c["too_many_events_off_the_path"] += 1
                same = a["res"] == b["res"] and sorted(map(tuple, a["off_path"])) == sorted(map(tuple, b["off_path"]))
                opp = (a["obs"] ^ a["pre_L"]) != (b["obs"] ^ b["pre_L"])
                wrong = [k for k, r in (("F", a), ("G", b)) if r["wrong"]]
                named = wrong == [q["wrong_with_matching"]]
                c["same_residual"] += same
                c["opposite"] += opp
                c["wrong_on_the_named_one"] += named
                c["all_three"] += bool(same and opp and named)
                c["left_as_announced"] += a["R"] == q["left_F"] and b["R"] == q["left_G"]
                c["same_flip"] += a["pre_L"] == b["pre_L"]
                m = min(float(a["margin"]), float(b["margin"]))
                c["smallest_abs_logit"] = m if c["smallest_abs_logit"] is None else min(m, c["smallest_abs_logit"])
                k = kinds.setdefault(q["kind"], [0, 0])
                k[0] += bool(same and opp and named)
                k[1] += 1
                if not (same and opp and named):
                    broken.append({"model": model, "d": int(d), "pair": q, "same": same, "opposite": opp, "wrong": wrong})
            c["kinds"] = kinds
            c["smallest_twins_announced"] = spec["smallest_twins"]
            out["%s_d%s" % (model, d)] = c
            print("%-8s d = %s: %d pairs (%d missing); same residual in every detector %d; opposite answers %d; released pipeline wrong on exactly the named one %d; "
                  "ALL THREE %d; left strings as announced %d; same own flip %d; smallest |logit| %.3g; by kind %s"
                  % (model, d, c["pairs"], c["missing"], c["same_residual"], c["opposite"], c["wrong_on_the_named_one"], c["all_three"],
                     c["left_as_announced"], c["same_flip"], c["smallest_abs_logit"], ", ".join("%s %d of %d" % (k, v[0], v[1]) for k, v in kinds.items())))
    good = sum(c["all_three"] for c in out.values())
    print("TOTAL: %d of %d pairs as announced in the three counts" % (good, total))
    for b in broken[:20]:
        print("AGAINST:", json.dumps(b))
    json.dump({"by_distance": out, "pairs": total, "as_announced": good, "against": broken},
              open(os.path.join(HERE, "twins_run_read_results%s.json" % ("" if len(set(k.split("_")[0] for k in out)) != 1 else "_" + next(iter(out)).split("_")[0])), "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
