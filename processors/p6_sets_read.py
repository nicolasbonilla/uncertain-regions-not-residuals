#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
p6_sets_read.py -- reading of the runs 'law-p6sets-*': the audit's certified failing sets decoded with the network
as advice (soft_sets.py).  Written and tested BEFORE any run result; the order of reading is fixed here.

    <python with stim> -I -X utf8 -B p6_sets_read.py FOLDER [FOLDER ...]
    (--partial: a test on a few sets; missing records and another sets file are allowed and said)

 0  integrity     the runs used the sets file of the predictions (SHA-256); every set has a record
 1  controls      (a) tau = 2 gives the released pipeline's answer on every set
                  (b) the run's frame and residual events are those of the audit's public record
                  (c) the released pipeline is wrong on every set the audit certified at that noise level
                  (d) plain matching is right on every set
                  (e) every answer of the run recomputed here, on this machine, from the stored proposals
                  (f) D'(P) recomputed here; D'(P) <= D; D' does not fall when the trust falls
                  (g) is the diagonal path a lightest logical set (its weight against D)?
    A failure of (a), (b) or (e) stops the reading before the predictions are compared.
 2  predictions   sets on a diagonal path, criterion of predictions_p6_sets.json; near ties apart; what is not blind is said
 3  theorems      with an explicit explanation E of the faults in the matcher's graph (from the members): the three
                  sufficient conditions (smoothness, the guard's, robustness) must never hold on a wrong answer
 4  exploratory   counts of wrong answers by place, number of faults and trust level; graded variants; monotonicity
                  in the trust; the guard (acceptance and the guarded pipeline)
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import sys

import numpy as np
import pymatching

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(os.path.dirname(HERE), "runs")
sys.path.insert(0, CODE)
import common as K  # noqa: E402
from common import P  # noqa: E402
import exact_matching as EM  # noqa: E402
import probe as PR  # noqa: E402
import soft_path as SP  # noqa: E402

NEAR = 1e-3
PHIS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)
# the same sets, at this noise level, were in the exhaustive lists already read (log of 2026-12-23)
NOT_BLIND = {("fast", "X", 9, 0.006), ("fast", "X", 11, 0.006), ("fast", "X", 13, 0.006)}


def fkey(tau):
    return "%.4f" % tau


class Local(object):
    """The matcher's side of one case, rebuilt on this machine (no network)."""

    def __init__(self, d, T, basis, p):
        self.w = K.World(d, basis, p, T=T, with_matcher=True)
        self.d, self.T, self.basis, self.p = d, T, basis, p
        self.nd = int(self.w.mechs.num_detectors)
        self.g = EM.MatchingGraph.from_matcher(self.w.matcher, num_detectors=self.nd)
        self.km = self.g.key_map()
        self.wts = np.asarray(self.g.w, dtype=np.float64)
        self.kind = np.asarray(self.w.layout["kind"])
        self.m = pymatching.Matching.from_detector_error_model(self.w.dem)
        self.plain = pymatching.Matching.from_detector_error_model(self.w.dem)
        SP.guard_setup(self, log=lambda s: None)                    # uses g, nd, wts, d, T; sets guard_D
        self.paths = {}

    def eid(self, u, v, par=None):
        key = (u, -1) if v < 0 else (min(u, v), max(u, v))
        e = self.km.get(key)
        if e is None or (par is not None and int(self.g.par[e]) != int(par)):
            raise SystemExit("a stored proposal (%d, %d, %r) is not an edge of the graph rebuilt here: stop" % (u, v, par))
        return e

    def set_weight(self, ei, weight):
        g = self.g
        u, v = g.u[ei], g.v[ei]
        fid = {0} if g.par[ei] else set()
        if v < 0:
            self.m.add_boundary_edge(u, fault_ids=fid, weight=float(weight), merge_strategy="replace")
        else:
            self.m.add_edge(u, v, fault_ids=fid, weight=float(weight), merge_strategy="replace")

    def decode(self, events, edges, flips, flag, tau):
        x = np.array(events, dtype=np.uint8, copy=True)
        for k in flips:
            x[k] ^= 1
        for ei in edges:
            self.set_weight(int(ei), (1.0 - tau) * self.wts[ei])
        pred = int(np.asarray(self.m.decode(x)).reshape(-1)[0])
        for ei in edges:
            self.set_weight(int(ei), self.wts[ei])
        return pred ^ int(flag)

    def path(self, rnd):
        if rnd not in self.paths:
            dg = PR.Diag(self.d, p=self.p, T=self.T, basis=self.basis, rnd=rnd, with_matcher=False)
            D, d = dg.D, self.d
            ids = [self.eid(D[0], -1)] + [self.eid(D[n - 1], D[n]) for n in range(1, d - 1)] + [self.eid(D[d - 2], -1)]
            self.paths[rnd] = ids
        return self.paths[rnd]

    def explanation(self, members):
        """Edges of the graph that explain the faults with their own observable, or None."""
        cnt = collections.Counter()
        for i in members:
            dets = [int(k) for k in self.w.mechs.dets[int(i)]]
            ob = int(bool(self.w.mechs.obs[int(i)]))
            key = (dets[0], -1) if len(dets) == 1 else ((min(dets), max(dets)) if len(dets) == 2 else None)
            e = self.km.get(key) if key is not None else None
            if e is not None and int(self.g.par[e]) == ob:
                cnt[e] += 1
                continue
            if not hasattr(self.plain, "decode_to_edges_array"):
                return None
            x = np.zeros(self.nd, dtype=np.uint8)
            x[dets] = 1
            par = 0
            got = []
            for a, b in np.asarray(self.plain.decode_to_edges_array(x)):
                a, b = int(a), int(b)
                if a < 0:
                    a, b = b, a
                ee = self.eid(a, b)
                got.append(ee)
                par ^= int(self.g.par[ee])
            if par != ob:
                return None
            for ee in got:
                cnt[ee] += 1
        return sorted(e for e, c in cnt.items() if c & 1)


def load(folders):
    cases, dup = {}, 0
    for folder in folders:
        for fn in sorted(os.listdir(folder)):
            if not (fn.startswith("p6") and fn.endswith("_records.jsonl")):
                continue
            key = None
            for line in open(os.path.join(folder, fn), encoding="utf-8"):
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r.get("header"):
                    key = (r["model"], int(r["d"]), r["basis"], float(r["p"]))
                    if key in cases:
                        dup += 1
                    cases[key] = {"head": r, "recs": {}, "file": fn}
                else:
                    cases[key]["recs"][r["label"]] = r
    return cases, dup


def main(folders):
    partial = "--partial" in folders
    folders = [f for f in folders if f != "--partial"]
    if partial:
        print("PARTIAL READING (a test on a few sets): missing records and another sets file are allowed")
    sets_path = os.path.join(CODE, "p6_certified_sets.json")
    raw = open(sets_path, "rb").read()
    sets_sha = hashlib.sha256(raw).hexdigest()
    spec = json.loads(raw.decode("utf-8"))
    pred_path = os.path.join(HERE, "predictions_p6_sets.json")
    praw = open(pred_path, "rb").read()
    pred = json.loads(praw.decode("utf-8"))
    print("sets file SHA-256        %s" % sets_sha)
    print("predictions file SHA-256 %s" % hashlib.sha256(praw).hexdigest())
    if pred["sets_sha256"] != sets_sha:
        raise SystemExit("the predictions were written for another sets file: stop")
    by_case = {(c["model"], int(c["d"]), c["basis"]): {s["label"]: s for s in c["sets"]} for c in spec["cases"]}
    cases, dup = load(folders)
    if not cases:
        raise SystemExit("no record files found")
    report = {"sets_sha256": sets_sha, "predictions_sha256": hashlib.sha256(praw).hexdigest(), "cases": {}}
    stop = False
    # ---------------------------------------------------------------- 0 and 1: integrity and controls
    print("\n0-1  INTEGRITY AND CONTROLS")
    locs = {}
    for key in sorted(cases):
        model, d, basis, p = key
        c = cases[key]
        head, recs = c["head"], c["recs"]
        ref = by_case[(model, d, basis)]
        T = int(head["T"])
        taus = [float(x) for x in head["taus"]]
        gts = [float(x) for x in head["guard_taus"]]
        out = {"sets": len(ref), "records": len(recs)}
        ok_sha = head["sets_sha256"] == sets_sha
        missing = [lab for lab in ref if lab not in recs]
        loc = locs[key] = Local(d, T, basis, p)
        D_here, D_ses = loc.guard_D, (head["guard"] or {}).get("D")
        a_bad = b_bad = c_n = c_bad = d_bad = e_bad = e_n = f_bad = f_n = f_order = f_above = base_diff = 0
        for lab, r in recs.items():
            s = ref[lab]
            if r["soft"].get(fkey(2.0)) is not None and r["soft"][fkey(2.0)] != r["hard"]:
                a_bad += 1
            if int(r["frame"]) != int(s["audit_frame"]) or sorted(r["residual"]) != sorted(s["audit_residual"]):
                b_bad += 1
            if ("%g" % p) in s["certified_at"]:
                c_n += 1
                c_bad += int(not r["wrong_hard"])
            d_bad += int(r["wrong_plain"])
            base_diff += int(r["base_differs_from_events"])
            ev = np.zeros(loc.nd, dtype=np.uint8)
            ev[s["syndrome"]] = 1
            if r["base_differs_from_events"]:
                _l, res = P.postprocess(ev[None, :], np.zeros((1, 4, T, d, d), dtype=np.uint8), d, T, basis)
                ev = np.asarray(res[0], dtype=np.uint8)
            edges = [loc.eid(u, v, par) for u, v, par in r["edges"]]
            flips = [k for sym, _f in r["other"] for k in sym]
            flag = 0
            for _sym, f in r["other"]:
                flag ^= int(f)
            r["_edges"], r["_flips"], r["_flag"], r["_ev"] = edges, flips, flag, ev
            for tau in taus:
                e_n += 1
                if loc.decode(ev, edges, flips, flag, tau) != r["soft"][fkey(tau)]:
                    e_bad += 1
            last = None
            for x in sorted(gts, reverse=True):
                f_n += 1
                here = SP.guard_distance(loc, np.asarray(edges, dtype=np.int64), x)
                if abs(here - r["guard"][fkey(x)]) > 1e-4:
                    f_bad += 1
                if here > D_here + 1e-6:
                    f_above += 1
                if last is not None and here < last - 1e-6:
                    f_order += 1
                last = here
        w_path = None
        try:
            w_path = float(sum(loc.wts[e] for e in loc.path(1)))
        except (AssertionError, SystemExit):
            pass
        out.update({"sets_file_as_predicted": ok_sha, "sets_without_record": len(missing),
                    "a_tau2_differs_from_released": a_bad, "b_frame_or_residual_differs_from_audit": b_bad,
                    "c_certified_at_this_p": c_n, "c_released_right_where_certified": c_bad, "d_plain_wrong": d_bad,
                    "e_answers_recomputed": e_n, "e_differ": e_bad, "f_guard_values": f_n, "f_differ": f_bad,
                    "f_above_D": f_above, "f_falls_when_trust_falls": f_order, "base_events_differ_from_events": base_diff,
                    "D_here": D_here, "D_run": D_ses, "path_weight_round1": w_path,
                    "path_is_a_lightest_logical_set": None if w_path is None else bool(abs(w_path - D_here) < 1e-6)})
        report["cases"]["%s d=%d basis %s p=%g" % key] = out
        print("%-8s d=%2d %s p=%g: %4d sets, %4d records%s | (a) tau=2 vs released: %d differ | (b) frame/residual vs audit: %d differ | "
              "(c) released right where certified: %d of %d | (d) plain wrong: %d | (e) recomputed here: %d of %d differ | "
              "(f) D' here vs run: %d of %d differ, above D %d, order %d | (g) D %.6f (run %s), path %s -> lightest: %s"
              % (model, d, basis, p, len(ref), len(recs), "" if ok_sha else " [OTHER SETS FILE]", a_bad, b_bad, c_bad, c_n, d_bad,
                 e_bad, e_n, f_bad, f_n, f_above, f_order, D_here, "%.6f" % D_ses if D_ses is not None else "-",
                 "-" if w_path is None else "%.6f" % w_path, out["path_is_a_lightest_logical_set"]))
        if ((not ok_sha) and not partial) or (missing and not partial) or a_bad or b_bad or e_bad:
            stop = True
    if dup:
        print("note: %d case(s) had more than one header in the files (a rerun appended); the last records are read" % dup)
    json.dump(report, open(os.path.join(HERE, "p6_sets_read.json"), "w", encoding="utf-8"), indent=1)
    if stop:
        print("\nSTOP: a control failed (sets file, missing records, tau = 2, the audit's record or the recomputation). "
              "The predictions are NOT compared.")
        return 2
    # ---------------------------------------------------------------- 2: predictions
    print("\n2  PREDICTIONS FOR THE SETS ON A DIAGONAL PATH (seven trust levels below 2)")
    tot = collections.Counter()
    for key in sorted(cases):
        model, d, basis, p = key
        loc, recs, head = locs[key], cases[key]["recs"], cases[key]["head"]
        ref = by_case[(model, d, basis)]
        block = pred["cases"].get("%s d=%d basis %s p=%g" % key)
        if not block:
            continue
        taus = [float(x) for x in head["taus"] if float(x) != 2.0]
        pk = 0 if basis == "X" else 1
        n_sets = n_crit = n_prop_differ = n_off = 0
        dec = collections.Counter()
        miss = collections.Counter()
        tie_n = collections.Counter()
        tie_wrong = collections.Counter()
        missed = []
        for lab, pr in block["sets"].items():
            if lab not in recs:
                continue
            r, s = recs[lab], ref[lab]
            n_sets += 1
            ids = loc.path(int(pr["round"]))
            pos = {e: n for n, e in enumerate(ids)}
            mine = [e for e in r["_edges"] if loc.kind[loc.g.u[e]] == pk]
            off = [e for e in mine if e not in pos]
            touch = any(int(f) or any(loc.kind[k] == pk for k in sym) for sym, f in r["other"])
            if off or touch:
                n_off += 1
                continue
            Pp = "".join("1" if (ids[n] in set(mine)) else "0" for n in range(d))
            want = "".join("1" if a != b else "0" for a, b in zip(pr["F"], pr["R"]))
            if Pp != want:
                n_prop_differ += 1
                continue
            n_crit += 1
            for tau in taus:
                k = fkey(tau)
                wrong = bool(r["soft"][k] != r["obs"])
                if pr["pred"][k] == "tie":
                    tie_n[k] += 1
                    tie_wrong[k] += int(wrong)
                    continue
                dec[k] += 1
                if wrong != (pr["pred"][k] == "wrong"):
                    miss[k] += 1
                    missed.append([lab, k, pr["pred"][k], pr["gap"][k]])
        blind = (model, basis, d, p) not in NOT_BLIND
        nd_, nm_ = sum(dec.values()), sum(miss.values())
        tot["decided" if blind else "decided_not_blind"] += nd_
        tot["missed" if blind else "missed_not_blind"] += nm_
        tot["ties"] += sum(tie_n.values())
        report["cases"]["%s d=%d basis %s p=%g" % key]["predictions"] = {
            "sets_with_prediction": n_sets, "criterion_met": n_crit, "proposals_off_the_path_or_other_decisions": n_off,
            "proposals_differ_from_the_audit_record": n_prop_differ, "blind": blind,
            "decided_by_tau": dict(dec), "missed_by_tau": dict(miss), "near_ties_by_tau": dict(tie_n),
            "near_ties_wrong_by_tau": dict(tie_wrong), "missed": missed[:40]}
        print("%-8s d=%2d %s p=%g%s: %3d sets with prediction, criterion met on %3d (off-path proposals or other decisions %d, "
              "proposals differ from the audit's record %d); decided answers %4d, MISSES %d; near ties %d (wrong at them: %d)"
              % (model, d, basis, p, "" if blind else " [not blind]", n_sets, n_crit, n_off, n_prop_differ, nd_, nm_,
                 sum(tie_n.values()), sum(tie_wrong.values())))
        for row in missed[:6]:
            print("      miss: %s" % (row,))
    print("ALL CASES: blind decided answers %d, misses %d; not blind %d, misses %d; near ties left out %d"
          % (tot["decided"], tot["missed"], tot["decided_not_blind"], tot["missed_not_blind"], tot["ties"]))
    report["predictions_total"] = dict(tot)
    # ---------------------------------------------------------------- 3: theorems
    print("\n3  THE SUFFICIENT CONDITIONS, WITH AN EXPLICIT EXPLANATION OF THE FAULTS (a wrong answer under a condition = violation)")
    viol_total = 0
    for key in sorted(cases):
        model, d, basis, p = key
        loc, recs, head = locs[key], cases[key]["recs"], cases[key]["head"]
        ref = by_case[(model, d, basis)]
        taus = [float(x) for x in head["taus"]]
        gts = set(float(x) for x in head["guard_taus"])
        D = loc.guard_D
        n_expl = n_noexpl = n_other = 0
        met = collections.Counter()
        vio = collections.Counter()
        for lab, r in recs.items():
            if r["other"]:
                n_other += 1
                continue
            E = loc.explanation(ref[lab]["members"])
            if E is None:
                n_noexpl += 1
                continue
            n_expl += 1
            Es, Ps = set(E), set(r["_edges"])
            wE = float(sum(loc.wts[e] for e in Es))
            wEP = float(sum(loc.wts[e] for e in Es & Ps))
            wX = float(sum(loc.wts[e] for e in Es ^ Ps))
            r["_wE"] = wE
            for tau in taus:
                k = fkey(tau)
                wrong = bool(r["soft"][k] != r["obs"])
                if (2.0 - tau) * wE + tau * wX < D - 1e-9:
                    met["S " + k] += 1
                    vio["S " + k] += int(wrong)
                if tau < 1.0 and wE < D * (1.0 - tau) / (2.0 - tau) - 1e-9:
                    met["R " + k] += 1
                    vio["R " + k] += int(wrong)
                if tau in gts and 2.0 * ((wE - wEP) + max(1.0 - tau, 0.0) * wEP) < r["guard"][k] - 1e-6:
                    met["G " + k] += 1
                    vio["G " + k] += int(wrong)
        v = sum(vio.values())
        viol_total += v
        report["cases"]["%s d=%d basis %s p=%g" % key]["theorems"] = {
            "sets_with_explanation": n_expl, "no_explanation": n_noexpl, "sets_with_other_decisions_left_out": n_other,
            "conditions_met": dict(met), "violations": dict(vio)}
        print("%-8s d=%2d %s p=%g: explanation for %4d sets (none for %d; other decisions %d); conditions met: smoothness %s | "
              "guard %s | robustness %s; VIOLATIONS %d"
              % (model, d, basis, p, n_expl, n_noexpl, n_other,
                 " ".join("%d" % met["S " + fkey(t)] for t in taus), " ".join("%d" % met["G " + fkey(t)] for t in taus if t in gts),
                 " ".join("%d" % met["R " + fkey(t)] for t in taus if t < 1.0), v))
    print("ALL CASES: violations of a sufficient condition: %d%s" % (viol_total, "" if not viol_total else "   <-- STOP: find the error"))
    report["theorem_violations_total"] = viol_total
    # ---------------------------------------------------------------- 4: exploratory
    print("\n4  EXPLORATORY: HOW MANY OF THE CERTIFIED FAILING SETS STILL FAIL (trust levels %s)" % " ".join(
        fkey(float(x)).rstrip("0").rstrip(".") for x in next(iter(cases.values()))["head"]["taus"]))
    for key in sorted(cases):
        model, d, basis, p = key
        loc, recs, head = locs[key], cases[key]["recs"], cases[key]["head"]
        taus = [float(x) for x in head["taus"]]
        gts = [float(x) for x in head["guard_taus"]]
        gks = head["graded"]
        D = loc.guard_D
        groups = collections.defaultdict(list)
        for lab, r in recs.items():
            groups[(r["place"], int(r["n_faults"]))].append(r)
        expl = {}
        nonmono = 0
        for (place, nf), rs in sorted(groups.items()):
            row = {"n": len(rs), "wrong_by_tau": {}, "graded_wrong": {}}
            for tau in taus:
                row["wrong_by_tau"][fkey(tau)] = sum(1 for r in rs if r["soft"][fkey(tau)] != r["obs"])
            for k in gks:
                row["graded_wrong"][k] = sum(1 for r in rs if r["graded"][k] != r["obs"])
            nm = 0
            for r in rs:
                seq = [r["soft"][fkey(t)] != r["obs"] for t in sorted(taus, reverse=True)]
                if any((not a) and b for a, b in zip(seq, seq[1:])):          # right at a higher trust, wrong at a lower one
                    nm += 1
            row["not_monotone_in_trust"] = nm
            nonmono += nm
            row["plain_wrong"] = sum(1 for r in rs if r["wrong_plain"])
            row["other_decisions"] = sum(1 for r in rs if r["other"])
            expl["%s, %d faults" % (place, nf)] = row
            print("%-8s d=%2d %s p=%g  %-4s %d faults: %4d sets | wrong at each trust: %s | blend %s | not monotone %d"
                  % (model, d, basis, p, place, nf, len(rs), " ".join("%d" % row["wrong_by_tau"][fkey(t)] for t in taus),
                     " ".join("%s:%d" % (k.replace("b=", "").replace("a=", "/"), row["graded_wrong"][k]) for k in gks), nm))
        guard = {}
        rs = [r for r in recs.values()]
        for x in gts:
            k = fkey(x)
            ratio = np.array([r["guard"][k] / D for r in rs])
            g_row = {"mean_ratio": float(ratio.mean()), "min_ratio": float(ratio.min()), "by_phi": {}}
            for phi in PHIS:
                acc = [r for r in rs if (not r["other"]) and r["guard"][k] >= phi * D - 1e-9]
                acc_wrong = sum(1 for r in acc if r["soft"][k] != r["obs"])
                rej_wrong = sum(1 for r in rs if r not in acc and r["wrong_plain"])
                light = [r for r in rs if "_wE" in r and r["_wE"] < phi * D / 2.0 - 1e-9]
                light_wrong = sum(1 for r in light if ((r["soft"][k] != r["obs"]) if r in acc else r["wrong_plain"]))
                g_row["by_phi"]["%.2f" % phi] = {"accepted": len(acc), "accepted_wrong": acc_wrong, "rejected_wrong": rej_wrong,
                                                 "lighter_than_the_radius": len(light), "of_them_wrong": light_wrong}
            guard[k] = g_row
            print("%-8s d=%2d %s p=%g  guard at trust %s: mean D'/D %.3f, least %.3f | accepted (wrong among them) at phi = %s: %s"
                  % (model, d, basis, p, k.rstrip("0").rstrip("."), g_row["mean_ratio"], g_row["min_ratio"],
                     ", ".join("%.2g" % f for f in PHIS),
                     "  ".join("%d (%d)" % (g_row["by_phi"]["%.2f" % f]["accepted"], g_row["by_phi"]["%.2f" % f]["accepted_wrong"]) for f in PHIS)))
            bad = sum(v["of_them_wrong"] for v in g_row["by_phi"].values())
            if bad:
                print("      <-- STOP: %d set(s) lighter than the guaranteed radius are wrong under the guarded pipeline" % bad)
        report["cases"]["%s d=%d basis %s p=%g" % key]["exploratory"] = {"groups": expl, "guard": guard, "not_monotone": nonmono}
    json.dump(report, open(os.path.join(HERE, "p6_sets_read.json"), "w", encoding="utf-8"), indent=1)
    print("\nwritten: p6_sets_read.json")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
