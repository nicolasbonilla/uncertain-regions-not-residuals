#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
trust_low_read.py -- reads the runs of 'the trust levels at low noise' (runs/trust_sampled.py).
WRITTEN BEFORE ANY RESULT OF A SESSION EXISTS (2026-12-23).  Plan, replication control, outcome sentences and guesses:
log of 2026-12-23, entry 'PLAN, WRITTEN BEFORE ANY SESSION: THE TRUST LEVELS AT LOW NOISE'.

    python -I -X utf8 -B trust_low_read.py FILE_OR_FOLDER [FILE_OR_FOLDER ...]

ORDER OF READING (a later block is printed only if the earlier ones pass):
0  integrity: every file is final; shots = blocks x block; the failures of every decoder are the number of stored rows
   with its bit; no row twice; two files never hold the same noise level and basis with the same seed; the arithmetic
   audits of the runs are zero.
1  replication of the audit's separate low-noise measurement (its report 46: d = T = 9, Fast, two bases together),
   fixed in the log BEFORE any run: at each noise level the rate of plain matching and the rate of the released
   pipeline must not differ from the audit's (exact conditional test of two counts; level 0.001 each).
   The same test against the audit's measurement fixed in advance at p = 0.0015 and 0.001 (added before any result).
   Files of d = 11 are read in a run of their own: reference = the audit's measurement fixed in advance at d = 11,
   p = 0.0015; a family of four tests of its own (level 0.05 / 4); its own guesses (added before any result).
   If one differs: STOP, nothing else is printed.
2  controls of the method: trust 2 against the released pipeline, trust 0 against plain matching on the shots where the
   runner's view is the raw syndrome and no decision is other than an edge, the slow implementation against the fixed
   graphs.  All must be zero.  If not: STOP.
3  the sentences fixed beforehand.  Replication of the direction (level 0.05 / 2): the released pipeline against plain
   matching at p = 0.0015 and 0.001.  Primary family (8 exact sign tests, level 0.05 / 8 = 0.00625): the network as
   advice at trust 1 and at trust 1/2, against the released pipeline and against plain matching, at p = 0.0015 and
   0.001, two bases together.
4  everything else, descriptive: every decoder at every noise level, against plain matching and against the released
   pipeline; per basis.
5  the guesses written in the log before the runs: held or not.
6  information: events per shot, time per shot of every stage, shots per second, shots decided in double precision.
"""
from __future__ import annotations

import collections
import glob
import hashlib
import json
import math
import os
import sys

from scipy import stats

# the audit's low-noise measurement, two bases together (its report 46, table of section 2): shots, pipeline, matcher
MEASURE_F = {0.003: (1900000, 2347, 2368), 0.002: (3600000, 729, 658), 0.0015: (6600000, 387, 276), 0.001: (15600000, 181, 88)}
# the audit's measurement fixed in advance at the same distance (its file paper/data/measure_g_numbers.md, orders 1 and 2):
# shots, pipeline, matcher.  Added to the reader on 2026-12-23 BEFORE any result of a run existed (log, 'ADDITION').
MEASURE_G = {0.0015: (6000000, 345, 224), 0.001: (14000000, 123, 76)}
# the audit's measurement fixed in advance at d = T = 11 (same file, order 3).  Added with the run of d = 11, BEFORE
# any result of a run existed (log, 'SECOND ADDITION').
MEASURE_G11 = {0.0015: (8000000, 139, 84)}
REFERENCES = {9: (("report 46", MEASURE_F), ("the audit's measurement fixed in advance", MEASURE_G)),
              11: (("the audit's measurement fixed in advance at d = 11", MEASURE_G11),)}
LEVEL_REPLICATION = 0.001
# noise levels of the sentences: d = 9 is the primary family (8 tests); d = 11 a second family of its own (4 tests)
PRIMARY_P_BY_D = {9: (0.0015, 0.001), 11: (0.0015,)}
PRIMARY_TAU = ("1.0000", "0.5000")
# guesses of the log (ratio of failures to plain matching, two bases together)
GUESS_RATIO_11 = {("1.0000", 0.0015): (1.0, 1.6), ("0.5000", 0.0015): (0.55, 1.0)}
GUESS_RATIO = {("1.0000", 0.001): (1.3, 2.0), ("0.5000", 0.001): (0.75, 1.3),
               ("1.0000", 0.0015): (1.0, 1.45), ("0.5000", 0.0015): (0.6, 1.0),
               ("1.0000", 0.002): (0.85, 1.2), ("0.5000", 0.002): (0.55, 0.85),
               ("1.0000", 0.003): (0.8, 1.0), ("0.5000", 0.003): (0.6, 0.85)}


def files_of(args):
    out = []
    for a in args:
        out += sorted(glob.glob(os.path.join(a, "*_trust.json"))) if os.path.isdir(a) else [a]
    return out


def sign_test(b, c):
    """exact two-sided p-value of b against c under equal chances (1 if there is no discordant shot)."""
    n = b + c
    if n == 0:
        return 1.0
    return float(stats.binomtest(b, n, 0.5, alternative="two-sided").pvalue)


def ratio_interval(n10, n01, n11, level=0.95):
    """(n10 + n11) / (n01 + n11) and its interval conditional on the discordant shots (Clopper-Pearson on n10 of m)."""
    m = n10 + n01
    a, b = n10 + n11, n01 + n11
    ratio = (a / b) if b else float("inf")
    if m == 0:
        return ratio, float("nan"), float("nan")
    al = 1.0 - level
    lo = 0.0 if n10 == 0 else float(stats.beta.ppf(al / 2, n10, m - n10 + 1))
    hi = 1.0 if n10 == m else float(stats.beta.ppf(1 - al / 2, n10 + 1, m - n10))

    def r(th):
        den = (1 - th) * m + n11
        return (th * m + n11) / den if den > 0 else float("inf")

    return ratio, r(lo), r(hi)


def two_counts(k1, n1, k2, n2):
    """exact conditional test that two counts come from the same rate: k2 of k1 + k2 with chance n2 / (n1 + n2)."""
    if k1 + k2 == 0:
        return 1.0
    return float(stats.binomtest(k2, k1 + k2, n2 / float(n1 + n2), alternative="two-sided").pvalue)


def rate_interval(k, n, level=0.95):
    al = 1.0 - level
    lo = 0.0 if k == 0 else float(stats.beta.ppf(al / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - al / 2, k + 1, n - k))
    return k / float(n), lo, hi


def paired(rows, ia, ib):
    """(n10, n01, n11) of decoder a against decoder b from the stored masks."""
    n10 = n01 = n11 = 0
    for mask in rows:
        a, b = (mask >> ia) & 1, (mask >> ib) & 1
        n10 += a & (1 - b)
        n01 += (1 - a) & b
        n11 += a & b
    return n10, n01, n11


def main(argv):
    files = files_of(argv)
    if not files:
        print(__doc__)
        return 2
    problems = []
    names = None
    by = collections.OrderedDict()            # (p, basis) -> list of cases
    forward = []
    print("files:")
    for f in files:
        raw = open(f, "rb").read()
        body = json.loads(raw.decode("utf-8"))
        h = body["header"]
        print("  %s (SHA-256 %s...), model %s, d = %d, rounds %d, final %s, %.0f s" % (
            os.path.basename(f), hashlib.sha256(raw).hexdigest()[:16], h["model"], h["d"], h["T"], h["final"], h["seconds"]))
        if not h["final"]:
            problems.append("%s is not final" % os.path.basename(f))
        if names is None:
            names = h["decoders"]
            head0 = h
        elif names != h["decoders"] or any(head0[k] != h[k] for k in ("model", "d", "T", "taus", "thresholds", "block")):
            problems.append("%s has another list of decoders or another setting" % os.path.basename(f))
        forward.append((os.path.basename(f), h["forward"]))
        for c in body["cases"]:
            by.setdefault((float(c["p"]), c["basis"]), []).append(c)
    idx = {n: i for i, n in enumerate(names)}
    dd = int(head0["d"])
    PRIMARY_P = PRIMARY_P_BY_D.get(dd, ())
    n_tests = 2 * len(PRIMARY_TAU) * len(PRIMARY_P)
    LEVEL_PRIMARY = 0.05 / n_tests if n_tests else 0.05
    LEVEL_DIRECTION = 0.05 / len(PRIMARY_P) if PRIMARY_P else 0.05
    refs = REFERENCES.get(dd, ())

    print("\n0  INTEGRITY")
    for (p, basis), cs in by.items():
        seeds = [c["seed"] for c in cs]
        if len(set(seeds)) != len(seeds):
            problems.append("p = %g basis %s: two files with the same seed" % (p, basis))
        for c in cs:
            if c["shots"] != c["blocks"] * c["block"]:
                problems.append("p = %g basis %s: shots are not blocks x block" % (p, basis))
            seen = set()
            cnt = collections.Counter()
            for blk, i, mask in c["rows"]:
                if (blk, i) in seen or mask == 0 or blk >= c["blocks"] or i >= c["block"]:
                    problems.append("p = %g basis %s: a bad or repeated row" % (p, basis))
                    break
                seen.add((blk, i))
                for n, k in idx.items():
                    cnt[n] += (mask >> k) & 1
            for n in names:
                if cnt[n] != c["failures"][n]:
                    problems.append("p = %g basis %s: %s has %d failures and %d rows" % (p, basis, n, c["failures"][n], cnt[n]))
    for fname, fw in forward:
        bad = fw.get("audit_decisions_that_differ", 0) + fw.get("wrong_shots_decisions_that_differ", 0) \
            + (fw.get("against_the_numpy_pass") or {}).get("decisions_that_differ", 0)
        print("  %s: pass '%s'; shots %d; decided in double precision %d; audited %d (differ %d); wrong shots decided again %d "
              "(differ %d); against the numpy pass: %r; largest difference single against double %s; margin %s"
              % (fname, fw.get("pass"), fw.get("shots", 0), fw.get("decided_in_double", 0), fw.get("audit_shots", 0),
                 fw.get("audit_decisions_that_differ", 0), fw.get("wrong_shots_decided_again", 0),
                 fw.get("wrong_shots_decisions_that_differ", 0), fw.get("against_the_numpy_pass"),
                 fw.get("largest_difference_single_against_double"), fw.get("margin")))
        if bad:
            problems.append("%s: the arithmetic audits are not zero" % fname)
    ps = sorted({p for p, _b in by}, reverse=True)
    tot = {}
    for p in ps:
        shots = sum(c["shots"] for (pp, _b), cs in by.items() if pp == p for c in cs)
        rows = [m for (pp, _b), cs in by.items() if pp == p for c in cs for _blk, _i, m in c["rows"]]
        fails = {n: sum(c["failures"][n] for (pp, _b), cs in by.items() if pp == p for c in cs) for n in names}
        per_basis = {b: sum(c["shots"] for c in cs) for (pp, b), cs in by.items() if pp == p}
        cut = any(c.get("cut_by_the_clock") for (pp, _b), cs in by.items() if pp == p for c in cs)
        tot[p] = {"shots": shots, "rows": rows, "fails": fails, "per_basis": per_basis, "cut": cut}
        print("  p = %g: %d shots (%s)%s; shots with some decoder wrong %d" % (
            p, shots, ", ".join("%s %d" % kv for kv in sorted(per_basis.items())), "; cut by the clock" if cut else "", len(rows)))
        if len(set(per_basis.values())) > 1:
            print("     note: the two bases do not have the same number of shots")
    if problems:
        print("-> PROBLEMS: " + "; ".join(problems))
        print("STOP")
        return 1
    print("-> passed")

    print("\n1  REPLICATION OF THE AUDIT'S LOW-NOISE MEASUREMENTS (two bases together)")
    stop = False
    for p in ps:
        if not any(p in ref for _n, ref in refs):
            print("  p = %g, d = %d: the audit has no measurement at this point" % (p, dd))
            continue
        n2, kp2, km2 = tot[p]["shots"], tot[p]["fails"]["hard"], tot[p]["fails"]["plain"]
        for ref_name, ref in refs:
            if p not in ref:
                continue
            n1, kp1, km1 = ref[p]
            for label, k1, k2 in (("plain matching", km1, km2), ("released pipeline", kp1, kp2)):
                pv = two_counts(k1, n1, k2, n2)
                r, lo, hi = rate_interval(k2, n2)
                print("  p = %g, %s: here %d in %d (rate %.4g, 95 %% interval %.4g to %.4g); %s %d in %d (rate %.4g); "
                      "same rate? p-value %.3g%s" % (p, label, k2, n2, r, lo, hi, ref_name, k1, n1, k1 / float(n1), pv,
                                                     "  <-- DIFFERENT" if pv < LEVEL_REPLICATION else ""))
                stop = stop or pv < LEVEL_REPLICATION
    if stop:
        print("-> a rate differs from the audit's measurement at the level %g: the run is not measuring the same thing" % LEVEL_REPLICATION)
        print("STOP")
        return 1
    print("-> the rates of the audit's measurement are reproduced")

    print("\n2  CONTROLS OF THE METHOD")
    c_tot = collections.Counter()
    for cs in by.values():
        for c in cs:
            for k, v in c["controls"].items():
                c_tot[k] += v
    print("  trust 2 against the released pipeline: %d of %d shots differ" % (c_tot["tau2_differs_from_released"], c_tot["tau2_compared"]))
    print("  trust 0 against plain matching: %d of %d shots differ (shots where the runner's view is the raw syndrome and no "
          "decision is other than an edge); on all the shots of those blocks: %d differ" % (
              c_tot["tau0_differs_from_plain"], c_tot["tau0_compared"], c_tot["tau0_differs_from_plain_on_all_shots"]))
    print("  slow implementation (weights replaced shot by shot) against the fixed graphs: %d of %d answers differ" % (
        c_tot["slow_differs"], c_tot["slow_compared"]))
    if c_tot["tau2_differs_from_released"] or c_tot["tau0_differs_from_plain"] or c_tot["slow_differs"] \
            or not c_tot["tau2_compared"] or not c_tot["tau0_compared"] or not c_tot["slow_compared"]:
        print("-> a control of the method is not zero (or was not run)")
        print("STOP")
        return 1
    print("-> all controls of the method are zero")

    def versus(p, a, b):
        n10, n01, n11 = paired(tot[p]["rows"], idx[a], idx[b])
        ratio, lo, hi = ratio_interval(n10, n01, n11)
        return n10, n01, n11, sign_test(n10, n01), ratio, lo, hi

    print("\n3  THE SENTENCES FIXED BEFOREHAND")
    print("  replication of the direction (level %.4g): the released pipeline against plain matching" % LEVEL_DIRECTION)
    for p in PRIMARY_P:
        if p not in tot:
            print("  R.00: p = %g was not measured." % p)
            continue
        n10, n01, n11, pv, ratio, lo, hi = versus(p, "hard", "plain")
        a, b, n = n10 + n11, n01 + n11, tot[p]["shots"]
        if pv < LEVEL_DIRECTION and n10 > n01:
            print("  R.01: replicated at p = %g, d = %d: the Fast pipeline made more logical errors than plain matching on the same "
                  "shots: %d against %d in %d shots; ratio %.3g (95 %% conditional interval %.3g to %.3g); p-value %.3g."
                  % (p, dd, a, b, n, ratio, lo, hi, pv))
        elif pv < LEVEL_DIRECTION:
            print("  R.02: CONTRADICTED at p = %g: the Fast pipeline made FEWER logical errors than plain matching: %d against %d "
                  "in %d shots; p-value %.3g." % (p, a, b, n, pv))
        else:
            print("  R.03: at p = %g the difference between the Fast pipeline and plain matching is not significant at this sample "
                  "size: %d against %d in %d shots (p-value %.3g, above the level %.4g)." % (p, a, b, n, pv, LEVEL_DIRECTION))
    print("  %s (%d exact sign tests, level %.5g)" % ("primary family" if dd == 9 else "family of this distance", n_tests, LEVEL_PRIMARY))
    for p in PRIMARY_P:
        for tau in PRIMARY_TAU:
            for ref, ref_name in (("hard", "the released pipeline"), ("plain", "plain matching")):
                if p not in tot:
                    print("  A.00: p = %g was not measured." % p)
                    continue
                n10, n01, n11, pv, ratio, lo, hi = versus(p, "tau=" + tau, ref)
                a, b, n = n10 + n11, n01 + n11, tot[p]["shots"]
                if pv < LEVEL_PRIMARY and n10 < n01:
                    print("  A.01: at p = %g, d = %d, the Fast network used as advice at trust %s made FEWER logical errors than %s "
                          "on the same shots: %d against %d in %d shots; ratio %.3g (95 %% conditional interval %.3g to %.3g); "
                          "p-value %.3g." % (p, dd, tau, ref_name, a, b, n, ratio, lo, hi, pv))
                elif pv < LEVEL_PRIMARY:
                    print("  A.02: at p = %g, d = %d, the Fast network used as advice at trust %s made MORE logical errors than %s on "
                          "the same shots: %d against %d in %d shots; ratio %.3g (95 %% conditional interval %.3g to %.3g); "
                          "p-value %.3g." % (p, dd, tau, ref_name, a, b, n, ratio, lo, hi, pv))
                else:
                    print("  A.03: at p = %g, d = %d, advice at trust %s against %s: the difference is not significant at this sample "
                          "size: %d against %d in %d shots; ratio %.3g (%.3g to %.3g); p-value %.3g, above the level %.5g."
                          % (p, dd, tau, ref_name, a, b, n, ratio, lo, hi, pv, LEVEL_PRIMARY))

    print("\n4  EVERY DECODER AT EVERY NOISE LEVEL (descriptive; p-values exact, two-sided, not corrected)")
    for p in ps:
        n = tot[p]["shots"]
        print("  p = %g, %d shots%s" % (p, n, " (cut by the clock)" if tot[p]["cut"] else ""))
        for name in names:
            k = tot[p]["fails"][name]
            line = "    %-12s failures %6d (rate %.4g)" % (name, k, k / float(n))
            for ref in ("plain", "hard"):
                if name == ref:
                    continue
                n10, n01, n11, pv, ratio, lo, hi = versus(p, name, ref)
                line += " | against %s: only this fails %5d, only the other %5d, both %5d; ratio %.3g (%.3g to %.3g); p = %.3g" % (
                    "plain matching" if ref == "plain" else "the released pipeline", n10, n01, n11, ratio, lo, hi, pv)
            print(line)
        for (pp, basis), cs in by.items():
            if pp == p:
                print("    basis %s: %s" % (basis, ", ".join("%s %d" % (nm, sum(c["failures"][nm] for c in cs)) for nm in names)))

    print("\n5  THE GUESSES WRITTEN BEFORE THE SESSIONS")

    def f(p, name):
        return tot[p]["fails"][name]

    for p in PRIMARY_P:
        if p in tot:
            print("  G1 (the released pipeline has more failures than plain matching at p = %g): %d against %d: %s"
                  % (p, f(p, "hard"), f(p, "plain"), "held" if f(p, "hard") > f(p, "plain") else "DID NOT HOLD"))
    if dd == 11 and 0.0015 in tot:
        seq = [f(0.0015, "tau=0.5000"), f(0.0015, "tau=0.6667"), f(0.0015, "tau=1.0000"), f(0.0015, "hard")]
        print("  G7 (d = 11, order of the levels at p = 0.0015: 1/2 <= 2/3 <= 1 <= released): %r: %s"
              % (seq, "held" if all(x <= y for x, y in zip(seq, seq[1:])) else "DID NOT HOLD"))
    if dd == 9 and 0.001 in tot:
        a, b, c = f(0.001, "plain"), f(0.001, "tau=1.0000"), f(0.001, "hard")
        print("  G2 (order at p = 0.001: plain matching < trust 1 < released pipeline): %d, %d, %d: %s"
              % (a, b, c, "held" if a < b < c else "DID NOT HOLD"))
        seq = [f(0.001, "tau=0.5000"), f(0.001, "tau=0.6667"), f(0.001, "tau=1.0000"), f(0.001, "hard")]
        print("  G6 (order of the levels at p = 0.001: 1/2 <= 2/3 <= 1 <= released): %r: %s"
              % (seq, "held" if all(x <= y for x, y in zip(seq, seq[1:])) else "DID NOT HOLD"))
    for (tau, p), (lo, hi) in sorted({9: GUESS_RATIO, 11: GUESS_RATIO_11}.get(dd, {}).items(), key=lambda kv: (-kv[0][1], kv[0][0])):
        if p not in tot:
            continue
        b = f(p, "plain")
        r = f(p, "tau=" + tau) / float(b) if b else float("nan")
        print("  %s (ratio of trust %s to plain matching at p = %g within %.2f to %.2f): %.3f: %s"
              % ("G3-G5" if dd == 9 else "G8", tau, p, lo, hi, r, "held" if lo <= r <= hi else "DID NOT HOLD"))

    print("\n6  INFORMATION")
    for (p, basis), cs in by.items():
        n = sum(c["shots"] for c in cs)
        if not n:
            continue
        ev = collections.Counter()
        sec = collections.Counter()
        dec = collections.Counter()
        for c in cs:
            ev.update(c["event_sums"])
            sec.update(c["seconds"])
            dec.update(c["shots_decoded"])
        print("  p = %g basis %s, %d shots: events per shot %s" % (p, basis, n, ", ".join("%s %.3f" % (k, v / float(n)) for k, v in sorted(ev.items()))))
        parts = []
        for k, v in sorted(sec.items()):
            m = dec.get(k[len("decode_tau="):], n) if k.startswith("decode_tau=") else n
            parts.append("%s %.1f" % (k, 1e6 * v / float(m)))
        print("      microseconds per shot: %s; in all %.0f shots per second" % (", ".join(parts), n / max(sum(sec.values()), 1e-9)))
        print("      shots with a decision that is no edge: %d; shots where the runner's view differs from the raw events: %d" % (
            sum(c["shots_with_other_decisions"] for c in cs), sum(c["shots_where_the_runner_view_differs"] for c in cs)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
