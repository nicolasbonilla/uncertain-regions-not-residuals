#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
twins_read.py -- twins in the records that already exist: two REAL inputs of a released network that leave the same
residual syndrome (every detector of the circuit) and need opposite answers from whatever decoder comes next.

Input: the complete lists of sets of 1 .. (d - 1)/2 faults on the straight path, already evaluated with the released
weights (runs/output/law-x-*, law-qs-*).  For each set the record holds the residual on the path, whether anything is
left elsewhere, the network's own logical flip and the true observable.  The next decoder must answer obs xor pre_L.
For every residual that occurs: the fewest faults of a set that leaves it and needs 0, and the same for 1.  The least,
over residuals, of the larger of the two is m*(d): NO second decoder corrects every set of m*(d) faults.

    python twins_read.py
"""
from __future__ import annotations

import glob
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "runs", "output")
WHAT = (("fast", "law-x-fast-*", "xfast"), ("accurate", "law-x-acc-*", "xacc"), ("quantispect", "law-qs-*", "xqs"))


def main():
    out = []
    print("model        d  round   sets (complete)   residuals   shared by both answers   fails with matching from   NO second decoder from   sets of that size in such residuals   example")
    for model, folder, tag in WHAT:
        for d in (7, 9, 11, 13, 15, 17):
            for rnd in (1, 2, 3):
                files = sorted(glob.glob(os.path.join(RES, folder, "%s_d%d_r%d_records.jsonl" % (tag, d, rnd))))
                if not files:
                    continue
                best, seen, wrong_min, left_out = {}, set(), None, 0
                for path in files:
                    with open(path, encoding="utf-8") as fh:
                        for line in fh:
                            if line.startswith('{"header"'):
                                continue
                            o = json.loads(line)
                            F = o["F"]
                            if F in seen:
                                continue
                            seen.add(F)
                            k = F.count("1")
                            if o["wrong"] and (wrong_min is None or k < wrong_min):
                                wrong_min = k
                            if len(o["off_path"]) >= 12:                 # the record keeps at most 12 events off the path
                                left_out += 1
                                continue
                            key = (o["res"], tuple(tuple(e) for e in o["off_path"]))
                            need = o["obs"] ^ o["pre_L"]
                            v = best.setdefault(key, {})
                            if need not in v or k < v[need][0]:
                                v[need] = (k, F, 1)
                            elif k == v[need][0]:
                                v[need] = (k, v[need][1], v[need][2] + 1)
                total = sum(math.comb(d, j) for j in range(1, (d - 1) // 2 + 1))
                both = {q: v for q, v in best.items() if len(v) == 2}
                m = min((max(v[0][0], v[1][0]) for v in both.values()), default=None)
                ex = None
                if m is not None:
                    q, v = min(((q, v) for q, v in both.items() if max(v[0][0], v[1][0]) == m), key=lambda x: (len(x[0][1]), x[1][0][0] + x[1][1][0], x[0]))
                    ex = {"F": v[0][1], "G": v[1][1], "residual_on_path": q[0], "residual_off_path": [list(e) for e in q[1]]}
                row = {"model": model, "d": d, "round": rnd, "sets": len(seen), "sets_asked": total, "complete": len(seen) == total,
                       "residuals": len(best), "residuals_that_need_both_answers": len(both), "least_failing_with_matching": wrong_min,
                       "no_second_decoder_from": m, "plain_matching_corrects_up_to": (d - 1) // 2, "example": ex, "left_out": left_out}
                out.append(row)
                print("%-11s %2d   %d   %6d (%s)   %6d   %6d   %s   %s   %s"
                      % (model, d, rnd, len(seen), "yes" if row["complete"] else "of %d" % total, len(best), len(both), wrong_min, m,
                         ex and "%s | %s  residual %s%s" % (ex["F"], ex["G"], ex["residual_on_path"], " + %d elsewhere" % len(ex["residual_off_path"]) if ex["residual_off_path"] else "")), flush=True)
    same = sum(1 for r in out if r["least_failing_with_matching"] == r["no_second_decoder_from"])
    print("rows %d; the two sizes are equal in %d" % (len(out), same))
    json.dump({"rows": out}, open(os.path.join(HERE, "twins_read_results.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
