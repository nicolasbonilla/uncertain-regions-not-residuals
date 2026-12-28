#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
halves_read.py -- the two halves of random shortest logical fault paths, anywhere in the volume (runs/
halves.py; runs law-halves-*).  Written before any of the runs had finished.

Scored as announced in the log (2026-12-23 18:46 UTC, part 2), a 'side' being one direction of one path:
  H1 (forced)  events of A more than 2r cells apart  ->  answer to A = sum of the answers to its two events: 100 per cent;
  H2 (forced)  the same and the single end fault cleared  ->  A and B are twins and the released pipeline is wrong on
               exactly one of them: 100 per cent;
  H3 (guess)   the single end fault is cleared in at least 99 per cent of the sides (all distances and bases of a network);
  H4 (guess)   twins in at least 90 per cent (Fast, d = 9 to 17) or 80 per cent (Accurate, d = 9 to 25) of the sides,
               counted over all those distances and both bases together;
  H5 (guess)   plain matching wrong on fewer than 15 per cent of the halves (two per side, all distances).

    python -I -X utf8 -B halves_read.py RESULT_FOLDER [RESULT_FOLDER ...]        (all runs of ONE network)
"""
from __future__ import annotations

import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FORCED = {"fast": 19, "accurate": 27}
KEYS = ("sides", "far", "single_cleared", "additive", "additive_far", "twins", "far_and_cleared", "twins_far_and_cleared", "exactly_one",
        "exactly_one_far_and_cleared", "exactly_one_of_twins", "same_residual", "released_wrong_A", "released_wrong_B", "plain_wrong_A", "plain_wrong_B", "within_one_round")


def share(a, b):
    return "-" if not b else "%.1f %%" % (100.0 * a / b)


def main(argv):
    tab, against, model, summary = {}, [], None, {}
    for folder in argv:
        for f in sorted(glob.glob(os.path.join(folder, "*halves_*_records.jsonl"))):
            with open(f, encoding="utf-8") as fh:
                h = json.loads(fh.readline())
                model = model or h["model"]
                if h["model"] != model or h["fault_distance"] != h["d"]:
                    print("two networks in one reading, or a wrong fault distance: STOP")
                    return 1
                c = tab.setdefault((h["d"], h["basis"]), dict.fromkeys(KEYS, 0))
                for line in fh:
                    o = json.loads(line)
                    tw = o["same_residual"] and o["opposite_answers"]
                    one = sum(o["released_wrong"]) == 1
                    for k, v in (("sides", 1), ("far", o["far"]), ("single_cleared", o["single_cleared"]), ("additive", o["additive"]),
                                 ("additive_far", o["additive"] and o["far"]), ("twins", tw), ("far_and_cleared", o["far"] and o["single_cleared"]),
                                 ("twins_far_and_cleared", tw and o["far"] and o["single_cleared"]), ("exactly_one", one),
                                 ("exactly_one_far_and_cleared", one and o["far"] and o["single_cleared"]), ("exactly_one_of_twins", one and tw),
                                 ("same_residual", o["same_residual"]), ("released_wrong_A", o["released_wrong"][0]), ("released_wrong_B", o["released_wrong"][1]),
                                 ("plain_wrong_A", o["plain_wrong"][0]), ("plain_wrong_B", o["plain_wrong"][1]), ("within_one_round", o["rounds"][0] == o["rounds"][1])):
                        c[k] += int(v)
                    if (o["far"] and not o["additive"]) or (o["far"] and o["single_cleared"] and not (tw and one)) or (tw and not one):
                        against.append(dict(o, d=h["d"], basis=h["basis"]))
        p = os.path.join(folder, "SUMMARY.json")
        if os.path.exists(p):
            summary[os.path.basename(folder.rstrip("/\\"))] = len(json.load(open(p, encoding="utf-8")).get("tasks", []) or [])
    if not tab:
        print(__doc__)
        return 2
    print("network: %s" % model)
    print("  d basis  sides  far apart  single end fault cleared  A = sum of its events (far)  TWINS (same residual, opposite answers)  released wrong on exactly one  released wrong on A / B  plain matching wrong on A / B  both events in one round")
    for (d, b), c in sorted(tab.items()):
        print("%3d  %s  %6d  %6d   %s   %d (%d of %d)   %d (%s)   %d   %d / %d   %d / %d   %d"
              % (d, b, c["sides"], c["far"], share(c["single_cleared"], c["sides"]), c["additive"], c["additive_far"], c["far"], c["twins"], share(c["twins"], c["sides"]),
                 c["exactly_one"], c["released_wrong_A"], c["released_wrong_B"], c["plain_wrong_A"], c["plain_wrong_B"], c["within_one_round"]))
    tot = {k: sum(c[k] for c in tab.values()) for k in KEYS}
    lo, lim = FORCED[model], {"fast": 0.90, "accurate": 0.80}[model]
    mid = [c for (d, _b), c in tab.items() if 9 <= d < lo]
    ms, mt = sum(c["sides"] for c in mid), sum(c["twins"] for c in mid)
    big = [c for (d, _b), c in tab.items() if d >= lo]
    print("\nH1: %d of %d far sides additive -> %s" % (tot["additive_far"], tot["far"], "as forced" if tot["additive_far"] == tot["far"] else "AGAINST: stop and look"))
    print("H2: %d of %d far and cleared sides are twins, released pipeline wrong on exactly one in %d -> %s"
          % (tot["twins_far_and_cleared"], tot["far_and_cleared"], tot["exactly_one_far_and_cleared"],
             "as forced" if tot["twins_far_and_cleared"] == tot["far_and_cleared"] == tot["exactly_one_far_and_cleared"] else "AGAINST: stop and look"))
    print("    every path from d = %d on is 'far': %s" % (lo, all(c["far"] == c["sides"] for c in big)))
    print("H3: single end fault cleared in %d of %d sides = %s -> %s" % (tot["single_cleared"], tot["sides"], share(tot["single_cleared"], tot["sides"]),
                                                                            "holds" if tot["single_cleared"] >= 0.99 * tot["sides"] else "WRONG"))
    print("H4: twins in %d of %d sides at d = 9 to %d = %s (announced at least %d %%) -> %s" % (mt, ms, lo - 2, share(mt, ms), round(100 * lim), "holds" if mt >= lim * ms else "WRONG"))
    pw = tot["plain_wrong_A"] + tot["plain_wrong_B"]
    print("H5: plain matching wrong on %d of %d halves = %s (announced below 15 %%) -> %s" % (pw, 2 * tot["sides"], share(pw, 2 * tot["sides"]), "holds" if pw < 0.15 * 2 * tot["sides"] else "WRONG"))
    print("    released pipeline wrong on %d of %d halves = %s" % (tot["released_wrong_A"] + tot["released_wrong_B"], 2 * tot["sides"],
                                                                    share(tot["released_wrong_A"] + tot["released_wrong_B"], 2 * tot["sides"])))
    print("twins on which the released pipeline is not wrong on exactly one (must be none): %d" % (tot["twins"] - tot["exactly_one_of_twins"]))
    for o in against[:12]:
        print("LOOK:", json.dumps(o))
    json.dump({"model": model, "by_distance_and_basis": {"d%d_%s" % k: v for k, v in sorted(tab.items())}, "total": tot, "cases_to_look_at": against[:200], "tasks_in_summary": summary},
              open(os.path.join(HERE, "halves_read_%s.json" % model), "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
