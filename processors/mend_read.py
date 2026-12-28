#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mend_read.py -- the corrections that were mended along the path on which the check fails (places.py with mend.py, jobs law-places-7 and law-places-5).  Written before these
runs were opened; guesses: log, entry 239 (M).

  released   the released pipeline's own correction, all shots;   late, other   broken decoders, the first shots of every source.
  mended     the check alone and no second decoder: the path on which it fails is flipped until there is a proof (weights of the shot).
Compared on the same shots: the decoder alone, mended, and matching with the weights of the shot.  Exact two-sided sign tests, not fixed as tests beforehand.

usage: python -I -X utf8 -B mend_read.py OUT.json FOLDER [FOLDER ...]
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from places_read import load, per_cycle, sign_test                              # noqa: E402


def main(argv):
    cells = {}
    for f in sorted(f for d in argv[1:] for f in glob.glob(os.path.join(d, "pl[57]_d*.npz"))):
        name = os.path.basename(f)[4:-4]
        d, T = int(name[1]), int(name.rsplit("_", 1)[1])
        a, _pcs = load(f)
        ob = a["obs"]
        for who in ("released", "late", "other"):
            m = a["ans_mended_" + who] != 9
            v, x, k = a["ans_" + who][m] != ob[m], a["ans_mended_" + who][m] != ob[m], a["flips_" + who][m]
            c = cells.setdefault("d%d_c%d" % (d, T), {}).setdefault(who, dict.fromkeys(("shots", "alone", "mended", "matching", "one_kind", "only_mended_wrong", "only_alone_wrong", "shots_mended", "flips", "most_flips"), 0))
            for key, val in (("shots", m.sum()), ("alone", v.sum()), ("mended", x.sum()), ("matching", (a["matching"][m] != ob[m]).sum()), ("one_kind", (a["plain"][m] != ob[m]).sum()),
                             ("only_mended_wrong", (x & ~v).sum()), ("only_alone_wrong", (v & ~x).sum()), ("shots_mended", (k > 0).sum()), ("flips", k.sum())):
                c[key] += int(val)
            c["most_flips"] = max(c["most_flips"], int(k.max()))
    out = {"cells": cells, "scores": {}}
    for q in sorted(cells, key=lambda s: (int(s[1]), int(s.split("_c")[1]))):
        T = int(q.split("_c")[1])
        for who, c in cells[q].items():
            c["mended/alone"], c["mended/matching"], c["p"] = c["mended"] / max(c["alone"], 1), c["mended"] / max(c["matching"], 1), sign_test(c["only_mended_wrong"], c["only_alone_wrong"])
            c["flips_per_mended_shot"], c["share_mended"] = c["flips"] / max(c["shots_mended"], 1), c["shots_mended"] / max(c["shots"], 1)
            c["per_cycle"] = {k: per_cycle(c[k], c["shots"], T) for k in ("alone", "mended", "matching")}
            print("%-8s %-9s %7d shots: alone %6d, mended %6d (%.3f of alone, p %.2g; %.3f of matching), matching %6d; mended in %.2f %% of the shots, %.3f flips each, at most %d" % (
                q, who, c["shots"], c["alone"], c["mended"], c["mended/alone"], c["p"], c["mended/matching"], c["matching"], 100 * c["share_mended"], c["flips_per_mended_shot"], c["most_flips"]))
    g = lambda q, who, k: cells.get(q, {}).get(who, {}).get(k)                                                                               # noqa: E731

    def say(name, val, lo, hi):
        if val is None:
            return
        out["scores"][name] = {"value": val, "from": lo, "to": hi, "holds": bool(lo <= val <= hi)}
        print("  %-70s %.3f in [%.2f, %.2f]: %s" % (name, val, lo, hi, "holds" if lo <= val <= hi else "FAILS"))
    say("M1 released, mended / alone, d = 7, 13 cycles", g("d7_c13", "released", "mended/alone"), .80, .97)
    say("M2 released, mended / alone, d = 5, 13 cycles", g("d5_c13", "released", "mended/alone"), .88, 1.02)
    for d in (7, 5):
        base = g("d%d_c13" % d, "released", "mended/alone")
        for T in (30, 50):
            v = g("d%d_c%d" % (d, T), "released", "mended/alone")
            if base is not None and v is not None:
                say("M3 the same at %d cycles minus the one at 13, d = %d" % (T, d), v - base, -.05, .05)
        say("M4 flips per mended shot, 13 cycles, d = %d" % d, g("d%d_c13" % d, "released", "flips_per_mended_shot"), 1.0, 1.15)
    say("M5 'other' mended / matching, d = 7, 13 cycles", g("d7_c13", "other", "mended/matching"), 2.0, 1e9)
    json.dump(out, open(argv[0], "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
