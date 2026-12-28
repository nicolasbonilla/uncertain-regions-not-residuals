#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
qs_lists_read.py -- the path lists of the third group's network (QuantiSpect), read only after its control against
the authors' own table passed (the plan was written down before the run).

Written on 2026-12-23 BEFORE any list was opened: only the header and the first record of one file (a single fault,
decoded right) had been looked at, to learn the format.

    python -I -X utf8 -B qs_lists_read.py

What it prints, in this order:
  1. integrity of every list (complete, headers as planned, the diagonal is the lightest path);
  2. the numbers named in the plan: smallest failing number, counts by size, residual off the path, count rule;
     the same numbers for NVIDIA's two networks on the same lists, as the yardstick;
  3. set by set against the networks already tested;
  4. the sealed prediction: transfer_prediction.read() with its criteria untouched.  Its loader looked for the lists
     in folders named law-x-*; the runs of this network are named law-qs-*, so only that folder pattern is
     redirected here (no criterion, no list and no number of the prediction file is changed; its SHA-256 is printed);
  5. exploratory, defined here before the lists were opened: is the correction of an interior path edge a function
     of the 2r + 1 syndrome bits around it?  (It must be for a strictly local network; QuantiSpect normalises over
     the whole volume, so it need not be.)  r = 6 for QuantiSpect and Accurate, 4 for Fast.  Reported: windows read,
     windows seen with two different corrections inside one distance, and across distances.
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                                           # our own folder (never a folder of downloaded files)
import cross_table as CT          # noqa: E402
import path_rates as PR           # noqa: E402
import transfer_prediction as TP  # noqa: E402

RES = CT.RES
OUT = os.path.join(HERE, "qs_lists_results.json")
ROUNDS = {7: (1, 2, 3), 9: (1, 2, 3), 11: (1, 2, 3), 13: (1, 2, 3), 15: (1, 2, 3), 17: (1,)}
REACH = {"quantispect": 6, "accurate": 6, "fast": 4}
_orig = CT.nvidia


def load_qs(d, rnd):
    """{F: record} of the QuantiSpect list; the same checks as cross_table.nvidia, folders law-qs-*."""
    files = sorted(glob.glob(os.path.join(RES, "law-qs-*", "xqs_d%d_r%d_records.jsonl" % (d, rnd))))
    if not files:
        return None
    rows, heads, doubles = {}, [], 0
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                o = json.loads(line)
                if o.get("header"):
                    heads.append(o)
                    continue
                F = o["F"]
                assert len(F) == d
                if F in rows:
                    doubles += 1
                    assert rows[F]["wrong"] == o["wrong"], "two records of one set disagree"
                rows[F] = o
    for h in heads:
        assert (h["d"] == d and h["T"] == d and h["round"] == rnd and h["basis"] == "X" and abs(h["p"] - 0.006) < 1e-12
                and h["model"] == "quantispect"), h
    return rows, heads, doubles


def patched(tagp, d, rnd):
    return load_qs(d, rnd) if tagp == "xqs" else _orig(tagp, d, rnd)


CT.nvidia = patched                                                # only the folder of the "xqs" lists


def k_of(F):
    return F.count("1")


def numbers(rows, d):
    """The numbers of the plan for one list."""
    half = (d - 1) // 2
    wrong = [F for F, o in rows.items() if o["wrong"]]
    by = {k: [0, math.comb(d, k)] for k in range(1, half + 1)}
    for F in wrong:
        by[k_of(F)][0] += 1
    off = [F for F, o in rows.items() if not o["path_only"]]
    rule_bad = sum(1 for o in rows.values() if o["path_only"] and bool(o["wrong"]) != bool(o["lemma_wrong"]))
    return {"sets": len(rows), "complete": len(rows) == 2 ** (d - 1) - 1, "wrong": len(wrong),
            "smallest_failing": min([k_of(F) for F in wrong] or [None]),
            "wrong_by_faults": {str(k): v for k, v in by.items()},
            "residual_leaves_the_path": len(off), "of_them_wrong": sum(1 for F in off if rows[F]["wrong"]),
            "count_rule_misses_on_path": rule_bad,
            "smallest_abs_logit": min(o["margin"] for o in rows.values())}


def line(name, n):
    return ("    %-12s sets %6d%s | wrong %6d, smallest %s | by faults %s | residual off the path %5d (wrong %4d) | "
            "count rule misses %d | smallest |logit| %.3g"
            % (name, n["sets"], "" if n["complete"] else " INCOMPLETE", n["wrong"], n["smallest_failing"],
               " ".join("%s:%d/%d" % (k, v[0], v[1]) for k, v in n["wrong_by_faults"].items()),
               n["residual_leaves_the_path"], n["of_them_wrong"], n["count_rule_misses_on_path"], n["smallest_abs_logit"]))


def edge_windows(rows, d, r):
    """{13-bit window: set of corrections seen} for the interior path edges; records whose residual stays on the path."""
    tab = {}
    for o in rows.values():
        if not o["path_only"]:
            continue
        c = [int(a) ^ int(b) for a, b in zip(o["F"], o["R"])]
        for n in range(r + 1, d - r - 1):                         # path edges r+1 .. d-r-2
            tab.setdefault(o["s"][n - r:n + r + 1], set()).add(c[n])
    return tab


def main():
    out = {"lists": {}, "set_by_set": {}, "edge_windows": {}}
    data = {}
    print("1-2. LISTS (every set of 1 to (d-1)/2 faults on the diagonal path; basis X; T = d; p = 0.006)")
    for d in sorted(ROUNDS):
        for rnd in ROUNDS[d]:
            got = load_qs(d, rnd)
            if got is None:
                print("  d=%d round %d: no QuantiSpect list" % (d, rnd))
                continue
            rows, heads, doubles = got
            light = all(h.get("min_path", {}).get("lightest_path_is_the_diagonal") for h in heads)
            print("  d=%2d round %d: %d header(s), %d repeated records, diagonal lightest: %s" % (d, rnd, len(heads), doubles, light))
            entry = {"quantispect": numbers(rows, d), "diagonal_lightest": bool(light)}
            data[("quantispect", d, rnd)] = rows
            print(line("quantispect", entry["quantispect"]))
            for model, tag in CT.MODELS:
                g = _orig(tag, d, rnd)
                if g is None or len(g[0]) != 2 ** (d - 1) - 1:
                    continue
                data[(model, d, rnd)] = g[0]
                entry[model] = numbers(g[0], d)
                print(line(model, entry[model]))
            out["lists"]["d%d_r%d" % (d, rnd)] = entry

    print("\n3. SET BY SET (round 1): on how many sets is each pair of decoders wrong together")
    for d in sorted(ROUNDS):
        if ("quantispect", d, 1) not in data:
            continue
        try:
            dec, _lam = PR.decoders(d, 1)
        except Exception as exc:                                   # a file of the earlier analysis is missing
            dec = {m: {F: bool(o["wrong"]) for F, o in data[(m, d, 1)].items()} for m in ("fast", "accurate") if (m, d, 1) in data}
            print("  d=%d: only NVIDIA's networks compared (%s)" % (d, type(exc).__name__))
        q = {F: bool(o["wrong"]) for F, o in data[("quantispect", d, 1)].items()}
        Q = set(F for F, w in q.items() if w)
        row = {"quantispect_wrong": len(Q)}
        txt = "  d=%2d: quantispect wrong on %d" % (d, len(Q))
        others = [n for n in dec if n != "matching alone"]
        for n in others:
            W = set(F for F, w in dec[n].items() if w)
            both = len(Q & W)
            exp = sum(sum(1 for F in Q if k_of(F) == k) * sum(1 for F in W if k_of(F) == k) / math.comb(d, k)
                      for k in range(1, (d - 1) // 2 + 1))
            row[n] = {"wrong": len(W), "both": both, "only_quantispect": len(Q - W), "only_other": len(W - Q),
                      "expected_if_spread_at_random_by_size": exp}
            txt += " | %s %d, both %d (at random by size %.1f)" % (n, len(W), both, exp)
        any_other = set()
        for n in others:
            any_other |= set(F for F, w in dec[n].items() if w)
        row["quantispect_only_no_other_network"] = len(Q - any_other)
        nv = [set(F for F, w in dec[n].items() if w) for n in ("fast", "accurate") if n in dec]
        if len(nv) == 2:
            row["both_nvidia_wrong_quantispect_right"] = len((nv[0] & nv[1]) - Q)
            txt += " | wrong where no other network is: %d | right where both NVIDIA networks are wrong: %d" % (
                row["quantispect_only_no_other_network"], row["both_nvidia_wrong_quantispect_right"])
        print(txt)
        out["set_by_set"]["d%d" % d] = row

    print("\n4. THE SEALED PREDICTION (criteria and lists of predictions_quantispect.json, untouched)")
    print("   SHA-256 of transfer_prediction.py: %s" % hashlib.sha256(open(os.path.join(HERE, "transfer_prediction.py"), "rb").read()).hexdigest())
    TP.read()

    print("\n5. EXPLORATORY: is the correction of an interior path edge a function of the 2r+1 syndrome bits around it?")
    for model in ("quantispect", "accurate", "fast"):
        r = REACH[model]
        per_d, merged = {}, {}
        for d in sorted(ROUNDS):
            tab = {}
            for rnd in (1,):
                if (model, d, rnd) in data:
                    for key, vals in edge_windows(data[(model, d, rnd)], d, r).items():
                        tab.setdefault(key, set()).update(vals)
            if tab:
                per_d[d] = tab
        res = {"reach": r, "by_distance": {}}
        txt = "  %-11s (r = %d):" % (model, r)
        for d, tab in per_d.items():
            two = sum(1 for v in tab.values() if len(v) > 1)
            res["by_distance"][str(d)] = {"windows": len(tab), "with_two_corrections": two}
            txt += " d=%d: %d windows, %d with two corrections;" % (d, len(tab), two)
            for key, vals in tab.items():
                merged.setdefault(key, {})[d] = vals
        cross = sum(1 for v in merged.values() if len(v) > 1 and len(set.union(*v.values())) > 1
                    and all(len(x) == 1 for x in v.values()))
        shared = sum(1 for v in merged.values() if len(v) > 1)
        res["windows_seen_at_two_distances"] = shared
        res["of_them_with_a_different_correction_at_another_distance"] = cross
        txt += " seen at two distances: %d, of them with different corrections: %d (of %d windows possible)" % (shared, cross, 1 << (2 * r + 1))
        print(txt)
        out["edge_windows"][model] = res
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
