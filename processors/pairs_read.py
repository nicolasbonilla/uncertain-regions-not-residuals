#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pairs_read.py -- reads the census of all pairs of fault mechanisms at a small distance at every trust level
(runs/pairs_census.py).  WRITTEN BEFORE ANY RESULT OF A SESSION EXISTS (2026-12-23).
Plan, replication control and outcome sentences: log of 2026-12-23 12:56 UTC; method as sent: log entry of the send.

    python -I -X utf8 -B pairs_read.py FILE_OR_FOLDER [FILE_OR_FOLDER ...]      (all parts of ONE model at ONE distance)

ORDER OF READING (a later block is printed only if the earlier ones pass):
0  integrity: the parts are of one model, distance, noise level and list of trust levels; their slices cover every pair
   of distinct symptoms exactly once; every part is complete and final; no row was dropped.
1  replication of the published counts (arXiv:2612.11630, Table 6), fixed in the log BEFORE any run:
     d = 5: 1,687 mechanisms; plain matching wrong on 588 pairs; released Fast pipeline on 449 to 451 (published 450);
            Accurate on 280 to 282 (published 281);
     d = 7: 5,701 mechanisms; plain matching 0; Accurate 0; Fast exactly ONE pair, mechanisms 136 and 818;
     no single mechanism fails for the released pipeline or for plain matching; the empty syndrome is decoded right.
   If a count is outside: STOP, nothing else is printed.
2  controls of the new method: trust 2 against the released pipeline and trust 0 against plain matching on every shot
   that is not a tie; inside the run: answers recomputed in double precision; the stock matcher's two class costs
   against the audit's exact oracle on the same graph; the lighter class and its cost against the oracle on the graph
   with one boundary; the answer against the slow implementation (weights replaced shot by shot); single precision
   against double precision.  All must be zero.  If not: STOP.
3  what the theorems forbid (a nonzero count = an error of ours somewhere, not a result): a shot not right below the
   any-advice radius D (1 - tau) / (2 - tau); two class costs that add up to less than D, or (trust up to 1) to less than
   the distance left by the proposals.
4  the result: number of failing pairs (counted as in the published work: pairs of mechanisms of the published list)
   and of ties at each trust level; the fate of the released pipeline's failing pairs and of plain matching's failing
   pairs at each level; failures that are new at a level (neither the released pipeline nor plain matching fails
   there); pairs whose answer is not monotone in trust; the patterns of answers.
5  d = 7 only, the sentence fixed beforehand:
     (a) the one failing pair of Fast is right at trust 1 and no pair fails or ties at trust 1;
     (b) it is still wrong at trust 1;
     (c) other failing pairs appear at some level (printed with their number at each level; may hold together with a or b).
6  information compared with the published details (not a control): true answers, distinct mechanisms, the most
   frequent mechanism, new / shared / fixed against plain matching.
"""
from __future__ import annotations

import collections
import glob
import hashlib
import json
import os
import sys

PUBLISHED = {
    5: {"mechanisms": 1687, "plain": (588, 588), "fast": (449, 451), "accurate": (280, 282)},
    7: {"mechanisms": 5701, "plain": (0, 0), "fast": (1, 1), "accurate": (0, 0)},
}
FAST_D7_PAIR = (136, 818)
DETAILS = {                    # printed in the article for d = 5 (half precision); ours may differ by one
    "plain": {"wrong": 588, "distinct_mechanisms": 118, "most_frequent": 22, "true_answer_no_flip": 588},
    "fast": {"wrong": 450, "new": 401, "shared": 49, "fixed": 539, "distinct_mechanisms": 300, "false_alarms": 402},
    "accurate": {"wrong": 281, "new": 261, "shared": 20, "fixed": 568, "distinct_mechanisms": 192},
}


def say(text=""):
    print(text, flush=True)


TEST = False              # --test: a failed check is printed and the reading goes on (to try the reader on a slice only)


def stop(text):
    say("")
    if TEST:
        say("WOULD STOP (test mode, nothing below is a result): " + text)
        return
    say("STOP: " + text)
    sys.exit(2)


def load(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            files += sorted(glob.glob(os.path.join(p, "*_census.json")))
        else:
            files.append(p)
    if not files:
        stop("no *_census.json file found")
    parts = []
    for f in files:
        raw = open(f, "rb").read()
        body = json.loads(raw.decode("utf-8"))
        body["_file"] = os.path.basename(f)
        body["_sha"] = hashlib.sha256(raw).hexdigest()
        parts.append(body)
    return parts


def published_pairs(row, reps):
    """All pairs (i < j) of the published list behind one row of symptom classes."""
    a, b = reps[str(row["i"])], reps[str(row["j"])]
    return [tuple(sorted((x, y))) for x in a for y in b]


def main(argv):
    parts = load(argv)
    h0 = parts[0]["header"]
    model, d, keys = h0["model"], int(h0["d"]), list(h0["taus"])
    say("files: " + "; ".join("%s (SHA-256 %s...)" % (b["_file"], b["_sha"][:16]) for b in parts))
    say("model %s, d = %d, rounds %d, basis %s, weights of p = %g, trust levels %s" % (model, d, h0["T"], h0["basis"], h0["p"], " ".join(keys)))
    kind = "fast" if "fast" in model else ("accurate" if "accurate" in model else None)
    thr = float(h0.get("decision_threshold", 0.0))          # decisions taken at logit >= thr; 0 = the released rule
    released = model in ("fast", "accurate") and thr == 0.0
    if thr != 0.0:
        say("DECISION THRESHOLD %g: a decision is 'yes' at logit >= %g.  'Trust 2' is then the released network's pipeline WITH THAT "
            "THRESHOLD, not the released pipeline; only the mechanisms and plain matching have published counts." % (thr, thr))

    # ---- 0 integrity ---------------------------------------------------------------------------------------------
    say("")
    say("0  INTEGRITY")
    for b in parts:
        h = b["header"]
        for f in ("model", "d", "T", "basis", "p", "taus", "mechanisms", "distinct_symptoms", "pairs_published",
                  "pairs_of_distinct_symptoms", "net_sha256"):
            if h[f] != h0[f]:
                stop("%s: header field %s differs between the parts" % (b["_file"], f))
        if float(h.get("decision_threshold", 0.0)) != thr:
            stop("%s: the decision threshold differs between the parts" % b["_file"])
        if not (h["complete"] and h["final"]):
            stop("%s is not complete (done to %d of slice %r) or not final" % (b["_file"], h["done_to"], h["slice"]))
        if b["counts"]["rows_dropped"]:
            stop("%s dropped %d rows" % (b["_file"], b["counts"]["rows_dropped"]))
    slices = sorted(tuple(b["header"]["slice"]) for b in parts)
    pos = 0
    for lo, hi in slices:
        if lo != pos:
            stop("the slices do not follow each other: %r" % (slices,))
        pos = hi
    if pos != h0["pairs_of_distinct_symptoms"]:
        stop("the slices end at %d, there are %d pairs of distinct symptoms" % (pos, h0["pairs_of_distinct_symptoms"]))
    N = h0["mechanisms"]
    if h0["pairs_published"] != N * (N - 1) // 2:
        stop("the published number of pairs is not N (N - 1) / 2")
    say("parts %d, slices %r: every one of the %d pairs of distinct symptoms once; %d mechanisms, %d distinct symptoms, "
        "%d pairs of the published list, %d of them of two mechanisms with the same symptom (empty syndrome)"
        % (len(parts), slices, pos, N, h0["distinct_symptoms"], h0["pairs_published"], h0["pairs_with_the_same_symptom"]))

    def total(path, idx=None):
        s = 0
        for b in parts:
            v = b["counts"]
            for k in path:
                v = v[k]
            s += v if idx is None else v[idx]
        return s

    def first(path):
        v = parts[0]["counts"]
        for k in path:
            v = v[k]
        return v

    rows, reps = [], {}
    for b in parts:
        rows += [r for r in b["interesting"] if r["what"] == "pairs"]
        reps.update(b["class_representatives"])
    single_rows = [r for r in parts[0]["interesting"] if r["what"] != "pairs"]
    empty_wrong = first(("empty", "hard_wrong"))[0] + first(("empty", "plain_wrong"))[0] + sum(
        first(("empty", "wrong", k))[0] + first(("empty", "tie", k))[0] for k in keys)
    same = h0["pairs_with_the_same_symptom"]

    # ---- 1 replication -------------------------------------------------------------------------------------------
    say("")
    say("1  REPLICATION OF THE PUBLISHED COUNTS (arXiv:2612.11630, Table 6)")
    if d not in PUBLISHED:
        stop("no published count for d = %d" % d)
    pub = PUBLISHED[d]
    plain_wrong = total(("pairs", "plain_wrong"), 1)
    hard_wrong = total(("pairs", "hard_wrong"), 1)
    say("mechanisms: %d (published %d)" % (N, pub["mechanisms"]))
    say("empty syndrome: wrong or tied anywhere: %d (so the %d pairs with the same symptom are right at every level: %s)"
        % (empty_wrong, same, "yes" if empty_wrong == 0 else "NO"))
    say("single mechanisms (%d distinct symptoms): released wrong %d, plain matching wrong %d"
        % (first(("singles", "n")), first(("singles", "hard_wrong"))[1], first(("singles", "plain_wrong"))[1]))
    say("plain matching wrong on %d pairs (published %s)" % (plain_wrong, pub["plain"][0]))
    bad = []
    if N != pub["mechanisms"]:
        bad.append("number of mechanisms")
    if empty_wrong:
        bad.append("the empty syndrome")
    if (thr == 0.0 and first(("singles", "hard_wrong"))[1]) or first(("singles", "plain_wrong"))[1]:
        bad.append("a single mechanism fails")
    if not (pub["plain"][0] <= plain_wrong <= pub["plain"][1]):
        bad.append("plain matching")
    if released:
        lo, hi = pub[kind]
        say("released %s pipeline wrong on %d pairs (allowed %d to %d)" % (kind, hard_wrong, lo, hi))
        if not (lo <= hard_wrong <= hi):
            bad.append("the released pipeline")
        if d == 7 and kind == "fast" and hard_wrong == 1:
            hw = [r for r in rows if r["hard"] != r["obs"]]
            pp = [p for r in hw for p in published_pairs(r, reps)]
            say("the failing pair: mechanisms %r (published: %r); true answer %s, pipeline says %s"
                % (pp, FAST_D7_PAIR, "flip" if hw[0]["obs"] else "no flip", "flip" if hw[0]["hard"] else "no flip"))
            if pp != [FAST_D7_PAIR]:
                bad.append("the failing pair is not the published one")
    else:
        say("%s: its pipeline is wrong on %d pairs (no published count)"
            % (("network '%s' with the decision threshold %g" % (model, thr)) if thr != 0.0 else ("network '%s' is not a released one" % model), hard_wrong))
    if bad:
        stop("replication failed: " + "; ".join(bad))
    say("-> the published counts are reproduced")

    # ---- 2 controls of the method --------------------------------------------------------------------------------
    say("")
    say("2  CONTROLS OF THE METHOD")
    c2, n2 = total(("control_tau2_differs",)), total(("control_tau2_compared",))
    c0, n0 = total(("control_tau0_differs",)), total(("control_tau0_compared",))
    c0all = total(("tau0_differs_from_plain_on_all_shots",))
    say("trust 2 against the released pipeline: %d of %d shots differ" % (c2, n2))
    say("trust 0 against plain matching: %d of %d shots differ (shots where the runner's view is the raw syndrome and no decision "
        "is other than an edge); on all shots: %d differ; shots with a decision that is no edge: %d; runner's view differs "
        "from the raw syndrome: %d" % (c0, n0, c0all, total(("other_decisions_shots",)), total(("base_differs_from_events",))))
    names = ["answers_that_differ_from_the_main_loop", "free_answer_is_not_the_lighter_class", "oracle_same_graph_costs_differ",
             "oracle_one_boundary_lighter_class_differs", "oracle_one_boundary_other_class_lighter_than_the_matcher",
             "slow_implementation_differs"]
    agg = collections.Counter()
    worst = 0.0
    for b in parts:
        ch = b["checks"]
        if ch is None or not ch.get("complete"):
            stop("%s: the checks inside the run are missing or not complete" % b["_file"])
        for k in names + ["pairs_recomputed_in_double", "of_them_wrong_or_tied_somewhere", "pairs_compared_level_by_level",
                          "oracle_same_graph_compared", "oracle_one_boundary_compared", "slow_implementation_compared",
                          "oracle_skipped_too_many_events", "other_class_cheaper_through_a_free_logical_route",
                          "exact_ties", "near_ties_decided", "guard_checked", "sum_of_class_costs_below_distance_left",
                          "wrong_although_twice_the_right_cost_is_below_it"]:
            agg[k] += ch[k]
        worst = max(worst, ch["oracle_same_graph_largest_difference"], ch["oracle_one_boundary_largest_difference_of_the_lighter_cost"])
    say("inside the runs, in double precision: %d pairs computed again (%d of them wrong or tied somewhere): %d answers differ"
        % (agg["pairs_recomputed_in_double"], agg["of_them_wrong_or_tied_somewhere"], agg["answers_that_differ_from_the_main_loop"]))
    say("  level by level on %d pairs: exact oracle on the same graph, both class costs: %d of %d differ; oracle with one boundary, "
        "lighter class and its cost: %d of %d differ (its other class lighter than the matcher's: %d; heavier, i.e. the matcher's "
        "other class uses a free logical route: %d); largest cost difference %.2e; not compared, too many events: %d"
        % (agg["pairs_compared_level_by_level"], agg["oracle_same_graph_costs_differ"], agg["oracle_same_graph_compared"],
           agg["oracle_one_boundary_lighter_class_differs"], agg["oracle_one_boundary_compared"],
           agg["oracle_one_boundary_other_class_lighter_than_the_matcher"], agg["other_class_cheaper_through_a_free_logical_route"],
           worst, agg["oracle_skipped_too_many_events"]))
    say("  slow implementation (weights replaced shot by shot): %d of %d answers differ; free answer not the lighter class: %d"
        % (agg["slow_implementation_differs"], agg["slow_implementation_compared"], agg["free_answer_is_not_the_lighter_class"]))
    fw = [b["header"]["forward"] for b in parts]
    say("  network pass: %s; shots decided again in double precision: %d of %d; audit of the others: %d of %d decisions differ"
        % (fw[0].get("pass"), sum(f.get("rechecked_in_double", 0) for f in fw), sum(f.get("shots", 0) for f in fw),
           sum(f.get("audit_decisions_that_differ", 0) for f in fw), sum(f.get("audit_shots", 0) for f in fw)))
    if c2 or c0 or any(agg[k] for k in names) or any(f.get("audit_decisions_that_differ", 0) for f in fw):
        stop("a control of the method is not zero")
    say("-> all controls of the method are zero")

    # ---- 3 what the theorems forbid ------------------------------------------------------------------------------
    say("")
    say("3  WHAT THE THEOREMS FORBID")
    rv, rc = total(("radius_violations",)), total(("radius_checked",))
    sd = total(("sum_of_class_costs_below_D",))
    say("not right below the any-advice radius D (1 - tau) / (2 - tau), trust below 1: %d of %d shot-levels" % (rv, rc))
    say("two class costs adding up to less than D = %.6f: %d; to less than the distance left by the proposals (trust up to 1): "
        "%d of %d; wrong although twice the right cost is below it: %d"
        % (h0["D"], sd, agg["sum_of_class_costs_below_distance_left"], agg["guard_checked"],
           agg["wrong_although_twice_the_right_cost_is_below_it"]))
    if rv or sd or agg["sum_of_class_costs_below_distance_left"] or agg["wrong_although_twice_the_right_cost_is_below_it"]:
        stop("a statement that is proved is violated: an error of ours, to be found before anything is read")
    say("-> none")

    # ---- 4 the result --------------------------------------------------------------------------------------------
    say("")
    say("4  RESULT: FAILING PAIRS AT EACH TRUST LEVEL (pairs of mechanisms of the published list; %d pairs in all)" % h0["pairs_published"])
    say("%-8s %10s %8s %22s %24s %10s %18s" % ("trust", "wrong", "ties", "released-wrong, right", "plain-wrong, right", "new here", "other class computed"))
    hw_rows = [r for r in rows if r["hard"] != r["obs"]]
    pw_rows = [r for r in rows if r["plain"] != r["obs"]]
    n_hw, n_pw = sum(r["mult"] for r in hw_rows), sum(r["mult"] for r in pw_rows)
    table = {}
    for a, k in enumerate(keys):
        wrong, ties = total(("pairs", "wrong", k), 1), total(("pairs", "tie", k), 1)
        w_rows = sum(r["mult"] for r in rows if r["state"][a] == "w")
        if w_rows != wrong:
            stop("level %s: the rows hold %d wrong pairs, the counter says %d" % (k, w_rows, wrong))
        hw_right = sum(r["mult"] for r in hw_rows if r["state"][a] == "r")
        pw_right = sum(r["mult"] for r in pw_rows if r["state"][a] == "r")
        new = sum(r["mult"] for r in rows if r["state"][a] == "w" and r["hard"] == r["obs"] and r["plain"] == r["obs"])
        table[k] = {"wrong": wrong, "ties": ties, "released_wrong_right_here": hw_right, "plain_wrong_right_here": pw_right, "new": new}
        say("%-8s %10d %8d %15d of %-5d %17d of %-5d %10d %18d"
            % (k, wrong, ties, hw_right, n_hw, pw_right, n_pw, new, total(("pairs", "other_class_computed", k))))
    say("single mechanisms wrong at each level: " + " ".join("%s:%d" % (k, first(("singles", "wrong", k))[1]) for k in keys)
        + "; tied: " + " ".join("%s:%d" % (k, first(("singles", "tie", k))[1]) for k in keys))
    if single_rows:
        say("rows of single mechanisms or of the empty syndrome that are wrong or tied somewhere: %d" % len(single_rows))
    pat = collections.Counter()
    for r in rows:
        pat[r["state"]] += r["mult"]
    say("patterns of answers from trust %s to %s (r right, w wrong, t tie), pairs: " % (keys[0], keys[-1])
        + "; ".join("%s %d" % kv for kv in pat.most_common(14)))
    not_mono = 0
    for r in rows:
        s = r["state"].replace("t", "w")
        if "rw" in s and "wr" in s:
            not_mono += r["mult"]
    up = sum(r["mult"] for r in rows if "wr" in r["state"].replace("t", "w") and "rw" not in r["state"].replace("t", "w"))
    down = sum(r["mult"] for r in rows if "rw" in r["state"].replace("t", "w") and "wr" not in r["state"].replace("t", "w"))
    say("pairs wrong at high trust and right from some level down, once: %d; right at high trust and wrong from some level down, once: %d; "
        "changing more than once: %d" % (up, down, not_mono))
    best = min(keys, key=lambda k: (table[k]["wrong"] + table[k]["ties"], -float(k)))
    say("fewest failing or tied pairs: %d at trust %s (released pipeline %d, plain matching %d)"
        % (table[best]["wrong"] + table[best]["ties"], best, hard_wrong, plain_wrong))
    logit = sorted(r["min_abs_logit"] for r in rows)
    if logit:
        say("smallest |logit| among the pairs that are wrong or tied somewhere: least %.4f, median %.4f" % (logit[0], logit[len(logit) // 2]))

    # ---- 5 the sentence fixed beforehand (d = 7, a released network) ---------------------------------------------
    if d == 7 and released:
        say("")
        say("5  THE SENTENCE FIXED BEFOREHAND")
        a1 = keys.index("1.0000")
        others = {k: sum(r["mult"] for r in rows if r["state"][a] != "r" and r["hard"] == r["obs"]) for a, k in enumerate(keys)}
        if hw_rows:
            st = hw_rows[0]["state"]
            say("the released pipeline's failing pair at each level: %s" % " ".join("%s:%s" % (k, st[a]) for a, k in enumerate(keys)))
            if st[a1] == "r" and table["1.0000"]["wrong"] + table["1.0000"]["ties"] == 0:
                say("(a) HOLDS: handing the same proposals to the matcher as free edges removes the only two-fault failure at d = 7")
            elif st[a1] == "w":
                say("(b) HOLDS: the two-fault failure is not a matter of trust (it is still wrong at trust 1)")
            else:
                say("NEITHER (a) NOR (b) as worded: the pair is '%s' at trust 1 and %d pairs are wrong or tied there"
                    % (st[a1], table["1.0000"]["wrong"] + table["1.0000"]["ties"]))
        else:
            say("the released pipeline has no failing pair at d = 7 (as published for this network)")
        if any(others.values()):
            say("(c) HOLDS: pairs on which the released pipeline is right fail or tie at some level: "
                + " ".join("%s:%d" % (k, others[k]) for k in keys))
        else:
            say("(c) does not hold: no pair on which the released pipeline is right fails or ties at any level")

    # ---- 6 information against the published details -------------------------------------------------------------
    say("")
    say("6  DETAILS (information; the article's numbers are for half precision)")

    def detail(label, sel):
        pp = [p for r in sel for p in published_pairs(r, reps)]
        cnt = collections.Counter(x for p in pp for x in p)
        top = cnt.most_common(1)[0] if cnt else (None, 0)
        say("%s: %d pairs; true answer 'no flip' in %d; distinct mechanisms %d; the most frequent (%s) in %d pairs"
            % (label, len(pp), sum(r["mult"] for r in sel if r["obs"] == 0), len(cnt), top[0], top[1]))
        return set(pp)

    P_plain = detail("plain matching", pw_rows)
    P_hard = detail("pipeline at trust 2 (hard)", hw_rows)
    say("pipeline against plain matching: new %d, shared %d, fixed %d" % (len(P_hard - P_plain), len(P_hard & P_plain), len(P_plain - P_hard)))
    if d == 5:
        say("published for d = 5: plain %r; %s" % (DETAILS["plain"], "; ".join("%s %r" % (k, DETAILS[k]) for k in ("fast", "accurate"))))
    for a, k in enumerate(keys):
        if k in ("1.0000", "0.5000"):
            Pk = set(p for r in rows if r["state"][a] == "w" for p in published_pairs(r, reps))
            say("trust %s against plain matching: new %d, shared %d, fixed %d; against the released pipeline: new %d, shared %d, fixed %d"
                % (k, len(Pk - P_plain), len(Pk & P_plain), len(P_plain - Pk), len(Pk - P_hard), len(Pk & P_hard), len(P_hard - Pk)))
    secs = collections.Counter()
    for b in parts:
        for k, v in b["counts"]["seconds"].items():
            secs[k] += v
    say("time in the runs (s): " + ", ".join("%s %.0f" % kv for kv in secs.items()) + "; checks %.0f" % sum(b["checks"]["seconds"] for b in parts))
    out = {"files": {b["_file"]: b["_sha"] for b in parts}, "model": model, "d": d, "levels": keys, "table": table,
           "released_wrong": hard_wrong, "plain_wrong": plain_wrong, "patterns": dict(pat), "not_monotone": not_mono}
    name = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pairs_read_%s_d%d%s.json" % (model.replace("-", "_"), d, "" if thr == 0.0 else ("_thr%g" % thr).replace("-", "m").replace(".", "p")))
    say("")
    if TEST:
        say("test mode: nothing written")
        return
    with open(name, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    say("written: " + os.path.basename(name))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--test"]
    TEST = "--test" in sys.argv[1:]
    if not args:
        sys.exit(__doc__)
    main(args)
