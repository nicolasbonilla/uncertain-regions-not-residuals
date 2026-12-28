#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
low_best_read.py -- reads the runs of low_best.py (the best use of a released network at low noise).
WRITTEN BEFORE ANY RESULT OF A SESSION EXISTS (2026-12-24).  Plan, tests and guesses: log, 2026-12-24, entry 'PLAN, WRITTEN BEFORE ANY
SESSION: THE BEST USE OF A RELEASED NETWORK AT LOW NOISE'.

    python -I -X utf8 -B processors/low_best_read.py OUT.json FOLDER [FOLDER ...]

ORDER: 0 controls (all in the runs; here: every case complete, no seed twice; released answers equal; advice on the plain weights equal
to the stored answers but for ties); a failed control = nothing else is printed.  1 the tests fixed beforehand.  2 every decoder.
3 how far the candidates reach (answers changed by the advice, by gap).  4 commit, prove, fall back.  5 the guesses.
"""
import collections
import glob
import json
import os
import sys

import numpy as np
from scipy import stats

TAUS = ("0.25", "0.5", "1")
MARGIN = 3.0
LEVEL = 0.05 / 10                                                          # ten tests: five settings, trust 1/4 and 1/2


def sign(b, c):
    return float(stats.binomtest(int(b), int(b + c), 0.5).pvalue) if b + c else 1.0


def ratio(b, c, both, level=0.95):
    """errors of the first over errors of the second, with its interval conditional on the shots where exactly one errs"""
    m, al = b + c, 1 - level
    if both + c == 0:
        return float("nan"), float("nan"), float("nan")
    lo = 0.0 if b == 0 else float(stats.beta.ppf(al / 2, b, m - b + 1)) if m else 0.0
    hi = 1.0 if b == m else float(stats.beta.ppf(1 - al / 2, b + 1, m - b))

    def r(t):
        den = (1 - t) * m + both
        return (t * m + both) / den if den > 0 else float("inf")
    return (b + both) / (c + both), r(lo), r(hi)


def load(folders):
    cases = collections.OrderedDict()
    problems, seeds = [], set()
    for f in folders:
        for j in sorted(glob.glob(os.path.join(f, "*_low_best.json"))):
            body = json.load(open(j, encoding="utf-8"))
            for c in body["cases"]:
                z = np.load(os.path.join(f, "%s_%s.npz" % (body["tag"], c["name"])), allow_pickle=False)
                a = {k: z[k] for k in z.files}
                key = (c["d"], c["T"], c["basis"], c["p"], c["seed"])
                if key in seeds:
                    problems.append("%s twice" % (key,))
                seeds.add(key)
                if c["cut"]:
                    problems.append("%s is cut: %d of %d shots" % (c["name"], c["shots"], c["shots_of_the_run"]))
                if c["control_released_differs"] or any(v[1] for v in c["control_advice_on_plain_weights"].values()):
                    problems.append("%s: a control is not zero" % c["name"])
                if c["errors"]["plain"] != c["stored_failures"]["plain"]:
                    problems.append("%s: plain matching %d, stored %d" % (c["name"], c["errors"]["plain"], c["stored_failures"]["plain"]))
                names = sorted(c["stored_failures"])
                cases.setdefault((c["d"], c["p"]), []).append((c, a))
    return cases, problems


ORDER = ("plain", "hard", "tau=1.0000", "tau=0.6667", "tau=0.5000", "tau=0.2500", "thr=2", "thr=5")


RULES = ("nothing left", "nothing left, proof (faults)", "proof (faults)", "proof (plain weights)", "proof (weights of the shot)")


def accepted(a):
    """on the shots with proofs: is the pipeline's own correction kept?"""
    empty = a["left"][a["proof_at"]] == 0
    return dict(zip(RULES, (empty, empty & a["proof_own_faults"], a["proof_own_faults"], a["proof_own_plain"], a["proof_own_shot"])))


def errors(c, a):
    """candidates x decoders: does it err (0/1); a shot that is no candidate has no error of any of them"""
    ob, e = a["obs"], {}
    for i, n in enumerate(ORDER):                                          # the order of the masks is the one of trust_sampled.py
        e[n] = (a["mask"] >> i) & 1
    e["correlated"], e["shot"] = a["corr"], a["a0"] ^ ob
    for t in TAUS:
        e["shot+advice " + t] = a["adv_shot_" + t] ^ ob
    # the guard of the released pipeline: rule fixed before (proof and margin 3); also without margin, and with the plain weights
    at = a["proof_at"]
    where = np.full(len(ob), -1, dtype=np.int64)
    where[at] = np.arange(len(at))
    rel = a["released"] ^ ob
    for rule, name in (("conditional", "guard"), ("plain", "guard, plain weights")):
        base = (a["a0"] if rule == "conditional" else a["plain"] ^ ob)
        for g, tail in ((MARGIN, ""), (np.inf, ", no margin")):
            ans, need = rel.copy(), np.flatnonzero(rel != base)
            k = where[need]
            if (k < 0).any():
                raise SystemExit("a shot without its proofs: stop")
            keep = a["proof_both_" + rule][k] & (a["proof_gap_" + rule][k] <= g)
            low = a["proof_a0_" + rule][k]
            keep |= low == rel[need]                                       # ties of the weights: the released answer is a lightest one
            ans[need] = np.where(keep, rel[need], low)
            e[name + tail] = ans ^ ob
    # commit, prove, fall back: the pipeline's own correction is kept if ...; else a matching of the original events answers
    for rule, ok in accepted(a).items():
        for name, wrong in (("plain", a["plain"]), ("correlated", a["corr"]), ("shot", a["a0"] ^ ob)):
            x = np.zeros(len(ob), dtype=np.uint8)                          # elsewhere all of them are right
            x[at] = np.where(ok, a["proof_own_answer"] ^ ob[at], wrong[at])
            e["%s -> %s" % (rule, name)] = x
    free = np.zeros(len(ob), bool)
    free[at] = a["proof_both_conditional"] & (a["proof_gap_conditional"] <= MARGIN)
    e["worst under the guard"], e["best under the guard"] = ((e["shot"] > 0) | free).astype(np.uint8), ((e["shot"] > 0) & ~free).astype(np.uint8)
    return {k: np.asarray(v, dtype=np.uint8) for k, v in e.items()}


def num0(data, d, p, k):
    return int(data[(d, p)][1][k].sum())


def main():
    dest, folders = sys.argv[1], sys.argv[2:]
    cases, problems = load(folders)
    print("cases: " + "; ".join("d = %d, p = %g: %s" % (d, p, ", ".join("%s %d" % (c["name"], c["shots"]) for c, _a in v)) for (d, p), v in cases.items()))
    print("\n0  CONTROLS")
    print("-> passed" if not problems else "-> PROBLEMS: " + "; ".join(problems))
    if problems:
        print("STOP")
        return 1
    out = {"settings": []}
    data = {}
    for (d, p), v in sorted(cases.items(), key=lambda x: (x[0][0], -x[0][1])):
        es = [errors(c, a) for c, a in v]
        e = {k: np.concatenate([x[k] for x in es]) for k in es[0]}
        data[(d, p)] = (sum(c["shots"] for c, _a in v), e, np.concatenate([a["gap"] for _c, a in v]), v)
        for c, a in v:                                                     # the stored masks and the stored counts must agree
            x = errors(c, a)
            for n in ORDER:
                if n in c["stored_failures"] and int(x[n].sum()) != c["stored_failures"][n]:
                    raise SystemExit("%s: %s counts %d, stored %d" % (c["name"], n, x[n].sum(), c["stored_failures"][n]))

    def versus(e, x, y):
        b, c, m = int((e[x] & (1 - e[y])).sum()), int((e[y] & (1 - e[x])).sum()), int((e[x] & e[y]).sum())
        return b, c, m, sign(b, c), ratio(b, c, m)
    print("\n1  TESTS FIXED BEFOREHAND: the network as advice ON TOP of the weights of the shot, against the weights of the shot alone (level %.4g each)" % LEVEL)
    for (d, p), (n, e, _g, _v) in data.items():
        for t in ("0.25", "0.5"):
            b, c, m, pv, r = versus(e, "shot+advice " + t, "shot")
            word = "NOT SIGNIFICANT" if pv >= LEVEL else ("FEWER errors" if b < c else "MORE errors")
            print("  d = %2d, p = %-6g trust %-4s: %4d against %4d in %d shots; ratio %.3f (%.3f to %.3f); p-value %.3g: %s" % (d, p, t, b + m, c + m, n, r[0], r[1], r[2], pv, word))
    print("\n2  EVERY DECODER (errors; ratio to matching with the weights of the shot, to plain matching, to the released pipeline)")
    for (d, p), (n, e, _g, v) in data.items():
        print("  d = %d, p = %g, %d shots" % (d, p, n))
        rec = {"d": d, "p": p, "shots": n, "decoders": {}}
        for k in list(ORDER) + ["correlated", "shot"] + ["shot+advice " + t for t in TAUS] + ["guard", "guard, no margin", "guard, plain weights", "guard, plain weights, no margin", "best under the guard", "worst under the guard"]:
            x = int(e[k].sum())
            rr = [versus(e, k, y) for y in ("shot", "plain", "hard")]
            print("    %-34s %6d   %s" % (k, x, "   ".join("%.3f (%.3f to %.3f) p %.2g" % (q[4] + (q[3],)) for q in rr)))
            rec["decoders"][k] = {"errors": x, "against": {y: {"only_this": q[0], "only_the_other": q[1], "both": q[2], "p_value": q[3], "ratio": q[4]} for y, q in zip(("shot", "plain", "hard"), rr)}}
        h = np.sum([c["gap_histogram"] for c, _a in v], axis=0)
        rec["gap_histogram"], rec["gap_of_the_candidates"] = h.tolist(), [c["gap_of_the_candidates"] for c, _a in v]
        out["settings"].append(rec)
    print("\n3  HOW FAR THE CANDIDATES REACH: shots whose answer the advice changes, by gap (0-2, 2-4, ...; the last bin ends at the limit of the candidates)")
    for (d, p), (n, e, gap, v) in data.items():
        lim = max(c["gap_of_the_candidates"] for c, _a in v)
        bins = np.arange(0, lim + 2, 2)
        for t in TAUS:
            ch = np.concatenate([a["adv_shot_" + t] != a["a0"] for _c, a in v])
            print("  d = %2d, p = %-6g trust %-4s: %s; beyond the limit (stored shots only) %d" % (d, p, t, np.histogram(gap[ch], bins=bins)[0].tolist(), int((ch & (gap > lim)).sum())))
    print("\n4  COMMIT, PROVE, FALL BACK: the pipeline's own correction if accepted, else a matching of the original events")
    share = {}
    for (d, p), (n, e, gap, v) in data.items():
        full = [(a["blk"][a["proof_at"]] < c["all_blocks"], accepted(a), c, a) for c, a in v]
        m = sum(int(x[0].sum()) for x in full)
        print("  d = %d, p = %g (shares of accepted shots: %d shots, every shot of the first blocks); released pipeline %d errors, library correlated %d, weights of the shot %d" % (d, p, m, num0(data, d, p, "hard"), num0(data, d, p, "correlated"), num0(data, d, p, "shot")))
        for r in RULES:
            share[(d, p, r)] = sum(int((x[1][r] & x[0]).sum()) for x in full) / max(1, m)
            kept = sum(int((x[1][r] & (x[3]["proof_own_answer"] != x[3]["obs"][x[3]["proof_at"]])).sum()) for x in full)
            print("    %-32s accepted %8.4f %%; wrong among the accepted %4d; errors with the fallback plain / correlated / weights of the shot: %s" % (
                r, 100 * share[(d, p, r)], kept, " / ".join("%d" % num0(data, d, p, "%s -> %s" % (r, x)) for x in ("plain", "correlated", "shot"))))
            for rec in out["settings"]:
                if rec["d"] == d and rec["p"] == p:
                    rec.setdefault("fall_back", {})[r] = {"accepted": share[(d, p, r)], "shots_of_the_share": m, "wrong_accepted": kept, "errors": {x: num0(data, d, p, "%s -> %s" % (r, x)) for x in ("plain", "correlated", "shot")}}
        q = versus(e, "proof (faults) -> correlated", "hard")
        print("    proof (faults) -> correlated against the released pipeline: ratio %.3f (%.3f to %.3f), p-value %.2g" % (q[4] + (q[3],)))
        q = versus(e, "proof (faults) -> correlated", "correlated")
        print("    proof (faults) -> correlated against library correlated:    ratio %.3f (%.3f to %.3f), p-value %.2g" % (q[4] + (q[3],)))
    print("\n5  THE GUESSES")

    def num(d, p, k):
        return int(data[(d, p)][1][k].sum())

    def rat(d, p, x, y):
        return num(d, p, x) / max(1, num(d, p, y))

    def say(name, val, lo, hi):
        print("  %-86s %.3f in [%.2f, %.2f]: %s" % (name, val, lo, hi, "holds" if lo <= val <= hi else "FAILS"))
    for (d, p), lo, hi in (((9, .003), .38, .62), ((9, .002), .33, .60), ((9, .0015), .30, .58), ((9, .001), .22, .55), ((11, .0015), .22, .55)):
        if (d, p) in data:
            say("B1 library correlated / plain matching, d = %d, p = %g" % (d, p), rat(d, p, "correlated", "plain"), lo, hi)
    pool = [k for k in data if k[0] == 9 and k[1] in (.003, .002)]
    if pool:
        say("B2 weights of the shot / library correlated, d = 9, p = .003 and .002 together", sum(num(d, p, "shot") for d, p in pool) / max(1, sum(num(d, p, "correlated") for d, p in pool)), .85, 1.02)
    for (d, p) in data:
        x, y = num(d, p, "tau=0.2500"), num(d, p, "correlated")
        print("  B3 d = %d, p = %g: advice at trust 1/4 on the plain weights makes more errors than correlated matching: %d against %d: %s" % (d, p, x, y, "holds" if x > y else "FAILS"))
    for (d, p), lo, hi in (((9, .003), .82, .98), ((9, .002), .80, 1.0), ((9, .0015), .78, 1.05), ((9, .001), .75, 1.1), ((11, .0015), .7, 1.15)):
        if (d, p) in data:
            say("B4 advice 1/4 on the weights of the shot / those weights alone, d = %d, p = %g" % (d, p), rat(d, p, "shot+advice 0.25", "shot"), lo, hi)
    for (d, p) in ((9, .0015), (9, .001), (11, .0015)):
        if (d, p) in data:
            say("B5 trust 1 on the weights of the shot / those weights alone, d = %d, p = %g" % (d, p), rat(d, p, "shot+advice 1", "shot"), 1.05, 2.5)
    for (d, p), hi in (((9, .003), .60), ((9, .002), .45), ((9, .0015), .35), ((9, .001), .25), ((11, .0015), .25)):
        if (d, p) in data:
            say("B6 guard of the released pipeline / released pipeline, d = %d, p = %g" % (d, p), rat(d, p, "guard", "hard"), 0, hi)
            say("B7 guard of the released pipeline / weights of the shot alone, d = %d, p = %g" % (d, p), rat(d, p, "guard", "shot"), .85, 1.10)
    for (d, p), hi in (((9, .0015), .40), ((9, .001), .30), ((11, .0015), .35)):
        if (d, p) in data:
            say("B8 proof in number of faults, else library correlated / released pipeline, d = %d, p = %g" % (d, p), rat(d, p, "proof (faults) -> correlated", "hard"), 0, hi)
            say("B9 the same / library correlated alone, d = %d, p = %g" % (d, p), rat(d, p, "proof (faults) -> correlated", "correlated"), 1.0, 1.7)
            w = sum(int((a["released"] > 0).sum()) for _c, a in data[(d, p)][3])
            k = {r: sum(int((accepted(a)[r] & (a["released"][a["proof_at"]] > 0)).sum()) for _c, a in data[(d, p)][3]) for r in RULES}
            say("B11 share of the pipeline's errors with nothing left and a proof (faults), d = %d, p = %g" % (d, p), k[RULES[1]] / max(1, w), 0, .15)
            say("B11 share of the pipeline's errors with a proof (faults), d = %d, p = %g" % (d, p), k[RULES[2]] / max(1, w), 0, .35)
    for (d, p), lo in (((9, .003), .99), ((9, .002), .998), ((9, .0015), .998), ((9, .001), .998), ((11, .0015), .998)):
        if (d, p) in data:
            say("B10 share of shots whose own correction has a proof (faults), d = %d, p = %g" % (d, p), share[(d, p, RULES[2])], lo, 1.0)
    json.dump(out, open(dest, "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
