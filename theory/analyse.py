#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analyse.py -- read the outputs of the runs (../runs/output/) and build the tables.  No network pass.

  python analyse.py accurate     tables of the Accurate model (reach 6); the law only if the tables are complete
                                 and free of contradictions (rule written in the log before the runs ran)
  python analyse.py fastcert     the rounding proof of the Fast model's tables, shot by shot, against the pilot
  python analyse.py acccert      the same for the Accurate model, against its scans
  python analyse.py population   the fine-tuned models of the registered study, one table each
  python analyse.py basisz       both released models in basis Z
"""
from __future__ import annotations

import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "runs", "output")
PILOT = os.path.join(HERE, "..", "theory", "pilot")
sys.path.insert(0, HERE)

import law_r as L  # noqa: E402


def load(paths):
    heads, rows = [], []
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                o = json.loads(line)
                (heads if o.get("header") else rows).append(o)
    return heads, rows


def accurate_paths():
    """The scans of the Accurate model in basis X (the confirmation run writes another kind of record)."""
    return [p for p in sorted(glob.glob(os.path.join(RES, "law-acc-*", "acc_*_records.jsonl")))
            if "confirm" not in os.path.basename(p)]


def accurate():
    paths = accurate_paths()
    heads, rows = load(paths)
    out = {"files": [os.path.basename(p) for p in paths]}
    by_tag = {}
    for o in rows:
        by_tag[o["tag"]] = by_tag.get(o["tag"], 0) + 1
    print("strings by list:", dict(sorted(by_tag.items())), "total", len(rows), "distinct", len(set((o["d"], o["F"]) for o in rows)))
    print("worlds: %s; diagonal = lightest path in every header: %s"
          % (sorted(set((h["model"], h["d"], h["T"]) for h in heads)),
             all(h["min_path"]["lightest_path_is_the_diagonal"] for h in heads)))
    for p in sorted(glob.glob(os.path.join(RES, "law-acc-*", "SUMMARY.json"))):
        for t in json.load(open(p, encoding="utf-8"))["tasks"]:
            if "same" in t:
                print("reduced T against full T (d=%d, T=%d against %d): same on %d of %d strings" % (t["d"], t["T"], t["T_ref"], t["same"], t["strings"]))
    on = [o for o in rows if o["path_only"]]
    print("residual on the path: %d of %d strings; 'heavier than half' = pipeline on %d of %d of them"
          % (len(on), len(rows), sum(1 for o in on if o["lemma_wrong"] == o["wrong"]), len(on)))
    print("strings with X corrections %d, with measurement predictions %d, with Z corrections off the path edges of round 1: %d"
          % (sum(1 for o in rows if o["n_x"]), sum(1 for o in rows if o["n_sx"] or o["n_sz"]), sum(1 for o in rows if o["z_not_on_path"])))
    t = L.Tables(rows, 6)
    out.update({"complete": list(t.complete), "clash": t.clash, "bulk_anomalies": t.bulk_anomalies, "reads": t.reads,
                "entries": {"bulk": len(t.bulk), "c": len(t.cbulk), "top": len(t.top), "bottom": len(t.bot)},
                "c_ones": sum(t.cbulk.values()), "top_not_ok": sum(1 for v in t.top.values() if not v[-1]),
                "bottom_not_ok": sum(1 for v in t.bot.values() if not v[-1])})
    clean = all(t.complete) and len(t.cbulk) == 1 << t.ne and not any(t.clash.values()) and t.bulk_anomalies == 0
    out["clean"] = clean
    if not clean:
        print("TABLES NOT COMPLETE OR NOT CONSISTENT: no law is computed.")
    else:
        bad = L.check_against_records(t, rows)
        out["records_against_tables_differences"] = bad
        num, den, pat, string = t.max_cycle_ratio()
        print("largest string/faults over all periodic patterns: %d/%d = %.4f (faults %s, string %s)" % (num, den, num / den, pat, string))
        out["max_ratio"] = {"numerator": num, "denominator": den, "faults": pat, "string": string}
        law = {}
        for d in list(range(27, 63, 2)) + [81, 101, 151, 201]:
            a = t.min_failing(d, max_sets=0)
            b = t.min_failing(d, max_sets=0, interior_only=True)
            law[d] = {"need": a["need"], "w_min": a["w_min"], "w_min_interior": b["w_min"],
                      "longest": a["longest_string_by_faults"]}
            print("d=%3d: string needed %3d; smallest failing number of faults on the path %s (interior only %s)"
                  % (d, a["need"], a["w_min"], b["w_min"]))
        out["law"] = law
    json.dump(out, open(os.path.join(HERE, "accurate_tables.json"), "w", encoding="utf-8"), indent=1)
    return 0


def fastcert():
    stored_rows = load([os.path.join(PILOT, nm) for nm in ("a2_records.jsonl", "a3_records.jsonl")])[1]
    return _cert(stored_rows, pilot_rows(), sorted(glob.glob(os.path.join(RES, "law-fast-cert*", "fast_*_certified.jsonl"))),
                 4, "fast_certification.json")


def acccert():
    """The rounding proof of the Accurate model's tables: the same comparison, against the scans of basis X."""
    ref_rows = load(accurate_paths())[1]
    return _cert(ref_rows, ref_rows, sorted(glob.glob(os.path.join(RES, "law-acc-cert-*", "acc_*_certified.jsonl"))),
                 6, "accurate_certification.json")


def _cert(stored_rows, ref_rows, paths, r, out_name):
    stored = {}
    for o in stored_rows:
        stored[(o["d"], o["F"])] = o
    heads, allrows = load(paths)
    if not allrows:
        print("no certified shots yet")
        return 0
    print("worlds:", sorted(set((h["model"], h["d"], h["T"]) for h in heads)))
    skipped = [o for o in allrows if o.get("skipped")]
    rows = [o for o in allrows if not o.get("skipped")]
    keys = ("res", "c", "pre_L", "path_only", "off_path", "wrong", "R")
    n = same = cert = 0
    worst = float("inf")
    not_cert, differ, per_d = [], [], {}
    for o in rows:
        n += 1
        ref = stored.get((o["d"], o["F"]))
        eq = ref is not None and all(o[k] == ref[k] for k in keys if k in o and k in ref) and any(k in o and k in ref for k in keys)
        same += int(eq)
        if not eq:
            differ.append((o["d"], o["F"]))
        ok = o["certified"] and o["n_uncertain"] == 0 and o["n_contradicting"] == 0 and o["f64_logits_inside"] is True
        cert += int(ok)
        if not ok:
            not_cert.append((o["d"], o["F"], o["n_uncertain"]))
        worst = min(worst, o["min_margin_over_radius"])
        per_d.setdefault(o["d"], set()).add(o["F"])
    want = {}
    for (d, F) in stored:
        want.setdefault(d, set()).add(F)
    cover = {d: (len(per_d.get(d, set()) & want[d]), len(want[d])) for d in sorted(want)}
    print("shots %d (distinct %d), skipped %d; same record as the stored one: %d; certified with 0 uncertain voxels: %d; "
          "smallest margin / radius %.3g; backend %s; decision voxels per shot %s"
          % (n, len(set((o["d"], o["F"]) for o in rows)), len(skipped), same, cert, worst, sorted(set(o["backend"] for o in rows)),
             sorted(set((o["d"], o["n_decision_voxels"]) for o in rows))))
    print("stored strings covered by a certified shot, by distance (covered, stored):", cover)
    good = [o for o in rows if o["certified"] and o["n_uncertain"] == 0 and o["n_contradicting"] == 0]
    t = L.Tables(good, r, log=lambda *_a: None)
    t0 = L.Tables(ref_rows, r, log=lambda *_a: None)
    eq = {}
    for name, x, y in (("bulk", t.bulk, t0.bulk), ("edge", t.cbulk, t0.cbulk), ("top", t.top, t0.top), ("bottom", t.bot, t0.bot),
                       ("top events", t.top_off, t0.top_off), ("bottom events", t.bot_off, t0.bot_off)):
        eq[name] = {"entries_certified": len(x), "entries_pilot": len(y),
                    "different": sum(1 for k in x if k in y and x[k] != y[k]), "not_in_pilot": sum(1 for k in x if k not in y)}
        print("table %-13s: %5d of %5d entries rebuilt from certified shots only; different from the pilot's: %d"
              % (name, len(x), len(y), eq[name]["different"]))
    print("contradictions inside the certified shots:", t.clash, "; complete:", list(t.complete))
    json.dump({"shots": n, "skipped": len(skipped), "same_record": same, "certified": cert, "min_margin_over_radius": worst,
               "not_certified": not_cert, "different_record": differ, "coverage": {str(k): v for k, v in cover.items()},
               "tables": eq, "clash": t.clash, "complete": list(t.complete)},
              open(os.path.join(HERE, out_name), "w", encoding="utf-8"), indent=1)
    return 0


def pilot_rows():
    return load([os.path.join(PILOT, nm) for nm in ("a1_records.jsonl", "a2_records.jsonl", "a3_records.jsonl")])[1]


_CHAINS = {}


def report(label, heads, rows, r, n_expected, ref=None, dists=(21, 31, 41, 61, 101), top_extra=0):
    """One network, one basis: tables from its scans, and its law if the tables allow one.  The path-edge table is
    read in two independent ways that must agree: from the exact string of the strings whose residual lies on the
    path, and from the bulk detector table alone (summed from either side).  Two levels: the BULK statement (largest
    ratio) needs a clean bulk table; the smallest failing numbers need every table and every string."""
    import numpy as np
    import certify_ratio as CR
    import tradeoff as T
    quiet = lambda *_a: None
    ne = 2 * r + 1
    rec = {"strings": len(rows), "on_path": sum(1 for o in rows if o["path_only"]),
           "half_rule_equals_pipeline": sum(1 for o in rows if o["path_only"] and o["lemma_wrong"] == o["wrong"]),
           "lightest_path_is_the_line": all(h["min_path"]["lightest_path_is_the_diagonal"] for h in heads),
           "count_rule": all(L.count_rule_holds(h["d"], h["edge_weights"]) for h in heads),
           "worlds": sorted(set((h.get("basis", "X"), h["d"], h["T"]) for h in heads)), "top_extra": top_extra}
    t = L.Tables(rows, r, log=quiet, exact_c=True, top_extra=top_extra)
    from_bulk, differ = t.edge_table_from_bulk()
    agree = from_bulk is not None and all(from_bulk[k] == v for k, v in t.cbulk.items())
    bulk_clean = (t.complete[0] and t.clash["bulk"] == 0 and t.clash["c"] == 0 and t.clash["c_vs_delta"] == 0
                  and t.bulk_anomalies == 0 and differ == 0 and agree and rec["lightest_path_is_the_line"] and rec["count_rule"])
    clean = bulk_clean and len(rows) == n_expected and all(t.complete) and not any(t.clash.values())
    rec.update({"all_strings_present": len(rows) == n_expected, "tables_complete": list(t.complete), "clash": t.clash,
                "entries": {"bulk": len(t.bulk), "top": len(t.top), "bottom": len(t.bot)}, "sizes": t.sizes,
                "bulk_anomalies": t.bulk_anomalies, "edge_entries_from_exact_string": len(t.cbulk),
                "edge_table_two_sums_differ": differ, "edge_table_readings_agree": agree, "bulk_clean": bulk_clean, "clean": clean,
                "top_not_ok": sum(1 for v in t.top.values() if not v[-1]), "bottom_not_ok": sum(1 for v in t.bot.values() if not v[-1])})
    head = "%-12s strings %5d of %d, on path %5d" % (label, rec["strings"], n_expected, rec["on_path"])
    if not bulk_clean:
        print(head + " | NO LAW: tables complete %s, contradictions %s, off the path in the bulk %d, edge table: %d entries from "
              "the exact string, two sums differ on %s windows, readings agree %s; lightest path is the line %s; count rule %s"
              % (rec["tables_complete"], rec["clash"], rec["bulk_anomalies"], len(t.cbulk), differ, agree,
                 rec["lightest_path_is_the_line"], rec["count_rule"]), flush=True)
        return rec
    t.cbulk = from_bulk                                         # complete, and equal to the other reading where that exists
    src, dst, Fc, Rn = t.edge_arrays()
    num, den, pat, _string = t.max_cycle_ratio()
    gain = (den * Rn - num * Fc).astype(np.int64)
    pi, _rounds = CR.potentials(src, dst, gain, 1 << ne)
    f = np.zeros(1 << ne, dtype=np.int64)
    for key, val in t.cbulk.items():
        f[int(key, 2)] = val
    level = 0
    for tt in (1, 2, 3, 4):
        ch = _CHAINS.setdefault((r, tt), T.chain_t(r, r + 1, tt))
        if all(int(f[k]) == v for k, v in ch.fixed.items()):
            level = tt
        else:
            break
    second = _CHAINS[(r, 1)].rho(f)[0] if level >= 1 else None
    rec.update({"ratio": "%d/%d" % (num, den), "ratio_float": num / den, "ratio_second_programme": str(second),
                "certificate_holds": bool((gain + pi[src] - pi[dst] <= 0).all()),
                "potential_range": int(pi.max() - pi.min()), "witness": pat, "level_H": level, "corrects": int(f.sum()),
                "edge_table": "".join(str(int(x)) for x in f)})
    if ref is not None:
        rec["entries_different_from_reference"] = sum(1 for k in t.cbulk if t.cbulk[k] != ref[k])
    line = (head + " | table: corrects %4d of %d, H_%d%s | ratio %-7s = %.4f (second programme %s, certificate %s)"
            % (rec["corrects"], 1 << ne, level,
               "" if ref is None else ", differs from the reference in %d entries" % rec["entries_different_from_reference"],
               rec["ratio"], rec["ratio_float"], second, rec["certificate_holds"]))
    if clean:
        rec["records_against_tables_differences"] = L.check_against_records(t, rows, log=quiet)
        law = {d: t.min_failing(d, max_sets=0)["w_min"] for d in dists}
        rec["w_min"] = law
        line += (" | tables against records: %d differences | smallest failing %s"
                 % (rec["records_against_tables_differences"], " ".join("%d:%s" % (d, law[d]) for d in dists)))
    else:
        line += (" | BULK ONLY: strings present %s, tables complete %s (entries %s of %s), contradictions %s"
                 % (rec["all_strings_present"], rec["tables_complete"], rec["entries"], rec["sizes"], rec["clash"]))
    print(line, flush=True)
    return rec


def population():
    """The path tables of our own fine-tuned checkpoints (Fast architecture), one by one, against the released model."""
    import re
    import statistics
    quiet = lambda *_a: None
    stored = {}
    for nm in ("a2_records.jsonl", "a3_records.jsonl"):
        for o in load([os.path.join(PILOT, nm)])[1]:
            stored[(o["d"], o["F"])] = o
    ref = L.Tables(pilot_rows(), 4, log=quiet).cbulk
    keys = ("res", "c", "pre_L", "path_only", "off_path", "wrong", "R")
    files = {}
    for p in sorted(glob.glob(os.path.join(RES, "law-pop-*", "pop_*_records.jsonl"))):
        m = re.match(r"pop_(.+)_(corners_d21|bulk_d31)_records\.jsonl$", os.path.basename(p))
        files.setdefault(m.group(1), {})[m.group(2)] = p
    out = {}
    for label in sorted(files, key=lambda x: (x != "fast", x)):
        heads, rows = load([files[label][k] for k in sorted(files[label])])
        rec = report(label, heads, rows, 4, 1232, ref=ref)
        rec["same_record_as_released"] = sum(1 for o in rows if (o["d"], o["F"]) in stored
                                             and all(o[k] == stored[(o["d"], o["F"])][k] for k in keys))
        if label == "fast":
            print("   control: the released model through these runs gives the stored record on %d of %d strings"
                  % (rec["same_record_as_released"], len(rows)), flush=True)
        out[label] = rec
    arms = {}
    for label, rec in out.items():
        if label != "fast":
            arms.setdefault(label.split("_")[0], []).append(rec)
    print("by arm: models, with a law | ratio min / median / max | kept fraction of d (1/ratio) at the median | entries changed, median")
    for arm in sorted(arms):
        ok = [r for r in arms[arm] if r["clean"]]
        if not ok:
            print("  %-7s %2d  %2d" % (arm, len(arms[arm]), 0))
            continue
        rs = sorted(r["ratio_float"] for r in ok)
        print("  %-7s %2d  %2d | %.4f / %.4f / %.4f | %.3f | %s"
              % (arm, len(arms[arm]), len(ok), rs[0], statistics.median(rs), rs[-1], 1.0 / statistics.median(rs),
                 statistics.median(r["entries_different_from_reference"] for r in ok)))
    json.dump(out, open(os.path.join(HERE, "population_tables.json"), "w", encoding="utf-8"), indent=1)
    return 0


def basisz():
    """Both released models in basis Z, against their own tables of basis X."""
    quiet = lambda *_a: None
    out = {}
    for label, pattern, r, n, ref_rows, dists in (
            ("fast, Z", os.path.join(RES, "law-fastz*", "fastz*_records.jsonl"), 4, 1232 + 2048, pilot_rows(), (21, 31, 41, 61, 101)),
            ("accurate, Z", os.path.join(RES, "law-accz-*", "accz_*_records.jsonl"), 6, 2048 + 158 + 32768, load(accurate_paths())[1],
             (29, 31, 41, 61, 101))):
        paths = [q for q in sorted(glob.glob(pattern)) if "confirm" not in os.path.basename(q)]   # scans only
        if not paths:
            print("%s: no results yet" % label)
            continue
        heads, rows = load(paths)
        ref = L.Tables(ref_rows, r, log=quiet).cbulk
        out[label] = report(label, heads, rows, r, n, ref=ref, dists=dists, top_extra=1)
    for p in sorted(glob.glob(os.path.join(RES, "law-accz-*", "SUMMARY.json")) + glob.glob(os.path.join(RES, "law-fastz*", "SUMMARY.json"))):
        for t in json.load(open(p, encoding="utf-8"))["tasks"]:
            if "same" in t:
                print("reduced T against full T (basis %s, d=%d, T=%d against %d): same on %d of %d strings"
                      % (t.get("basis", "X"), t["d"], t["T"], t["T_ref"], t["same"], t["strings"]))
    json.dump(out, open(os.path.join(HERE, "basis_z_tables.json"), "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit({"accurate": accurate, "fastcert": fastcert, "acccert": acccert, "population": population,
              "basisz": basisz}[sys.argv[1]]())
