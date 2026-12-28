#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
blind_ledger.py -- one ledger of every answer that was compared with a prediction fixed beforehand.

Each answer has a full key (network, basis, d, T, noise level of the weights, round, fault set, trust level), so that an
answer reached by two runs is counted ONCE and an answer that somebody had already seen when the prediction was
written is counted apart.  Nothing is decoded with a network here; the stored answers are read as data.

    <python with stim> -I -X utf8 -B blind_ledger.py [FOLDER WITH THE TRIAL RECORDS OF 2026-12-23]

Rows (section 5.5 of the harmonised document):
  1  Fast, distances 25 and 41, five trust levels          predictions_trust_fast.json      law-trust-fast
  2  Accurate, distances 33 and 41, five trust levels      predictions_trust_accurate.json  law-trust-acc
  3  Fast, complete lists 9..17, five trust levels         predictions_soft.json            law-soft-fast-a, -b, -c
  4  Fast, complete lists 9..15, trust 1/4 and 1/10        predictions_soft2.json           law-blend-fast-a, -b
  5  Accurate, complete lists 9..15 (17 when read)         predictions_soft.json            law-soft-acc-a
  6  both released pipelines, 118 sets at distance 41      predictions_joint_d41.json       law-joint-fast, law-joint-acc
  7  the audit's certified sets on a diagonal path         predictions_p6_sets.json         law-p6sets-fast, law-p6sets-acc
"""
from __future__ import annotations

import collections
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "runs", "output")
sys.path.insert(0, HERE)

FRAC = {"2": "2.0000", "3/2": "1.5000", "4/3": "1.3333", "1": "1.0000", "2/3": "0.6667", "1/2": "0.5000"}
# seen before the predictions of row 7 were written: the complete lists of the Fast network at these distances
SEEN_BEFORE_ROW7 = {("fast", "X", 9, 0.006), ("fast", "X", 11, 0.006), ("fast", "X", 13, 0.006)}


def records(folder):
    """(header, record) for every record of every *_records.jsonl file of a run."""
    for f in sorted(glob.glob(os.path.join(RES, folder, "*_records.jsonl"))):
        head = None
        for line in open(f, encoding="utf-8"):
            o = json.loads(line)
            if o.get("header"):
                head = o
            else:
                yield head, o


def jload(*parts):
    return json.load(open(os.path.join(ROOT, *parts), encoding="utf-8"))


class Ledger(object):
    def __init__(self):
        self.blind = {}                       # key -> (row, missed)
        self.rows = collections.OrderedDict()
        self.repeated = collections.Counter()
        self.repeated_sets = collections.defaultdict(set)
        self.conflict = 0

    def add(self, row, key, missed, blind=True):
        r = self.rows.setdefault(row, collections.Counter())
        r["answers"] += 1
        r["missed"] += int(missed)
        if not blind:
            r["not_blind"] += 1
            r["not_blind_missed"] += int(missed)
            return
        r["blind"] += 1
        r["blind_missed"] += int(missed)
        old = self.blind.get(key)
        if old is None:
            self.blind[key] = (row, bool(missed))
        else:
            self.repeated[(old[0], row)] += 1
            self.repeated_sets[(old[0], row)].add(key[:-1])
            self.conflict += int(old[1] != bool(missed))


def main(argv):
    L = Ledger()
    # ---------------------------------------------------------------- rows 1 and 2
    for row, model, folder in (("1 Fast large distances", "fast", "law-trust-fast"), ("2 Accurate large distances", "accurate", "law-trust-acc")):
        pred = jload("theory", "predictions_trust_%s.json" % model)["distances"]
        items = {d: {it["F"]: it for it in c["items"]} for d, c in pred.items()}
        for h, r in records(folder):
            it = items[str(h["d"])].get(r["F"])
            if it is None or r["x_edges_off_path"] or r["other_touching_x"]:
                continue
            for fr, tk in FRAC.items():
                if fr == "2" or tk not in r["soft"]:
                    continue
                pi = it["pred"][fr]
                if pi["near_tie"]:
                    L.rows.setdefault(row, collections.Counter())["ties"] += 1
                    continue
                w = r["soft"][tk] != r["obs"]
                L.add(row, (model, h["basis"], h["d"], h["T"], h["p"], h["round"], r["F"], tk), w != pi["wrong"])
    # ---------------------------------------------------------------- rows 3, 4 and 5
    p1, p2 = jload("processors", "predictions_soft.json")["cases"], jload("processors", "predictions_soft2.json")["cases"]
    acc = [f for f in ("law-soft-acc-a", "law-soft-acc-b", "law-soft-acc-c") if os.path.isdir(os.path.join(RES, f))]
    if not os.path.isdir(os.path.join(RES, "law-soft-acc-c")):
        acc = ["law-soft-acc-a"]              # the two halves at distance 17 are read together or not at all
    plan = [("3 Fast complete lists", ("law-soft-fast-a", "law-soft-fast-b", "law-soft-fast-c"), p1),
            ("4 Fast complete lists, trust 1/4 and 1/10", ("law-blend-fast-a", "law-blend-fast-b"), p2),
            ("5 Accurate complete lists", tuple(acc), p1)]
    for row, folders, pred in plan:
        sets_in, sets_out = set(), set()
        cache = {}
        for folder in folders:
            for h, r in records(folder):
                name = "%s d=%d" % (h["model"], h["d"])
                if name not in cache:
                    c = pred[name]
                    cache[name] = (set(c["left_out_residual_off_path"]),
                                   {k[4:]: (set(v["predicted_wrong"]), set(v["near_ties_not_predicted"]))
                                    for k, v in c.items() if k.startswith("tau=")})
                left, by = cache[name]
                sk = (h["model"], h["basis"], h["d"], h["T"], h["p"], h["round"], r["F"])
                if r["F"] in left or r["x_edges_off_path"] or r["other_touching_x"]:
                    sets_out.add(sk)
                    continue
                sets_in.add(sk)
                for tk, (pw, near) in by.items():
                    if tk not in r["soft"]:
                        continue
                    if r["F"] in near:
                        L.rows.setdefault(row, collections.Counter())["ties"] += 1
                        continue
                    w = r["soft"][tk] != r["obs"]
                    L.add(row, sk + (tk,), w != (r["F"] in pw))
        L.rows[row]["sets_in"], L.rows[row]["sets_out"] = len(sets_in), len(sets_out)
    # ---------------------------------------------------------------- row 6
    row = "6 both released pipelines, 118 sets"
    J = {it["F"]: it for it in jload("theory", "predictions_joint_d41.json")["items"]}
    known = {"fast": set(it["F"] for it in jload("theory", "pilot", "predictions_B.json")["distances"]["41"]["items"])
             | set(it["F"] for it in jload("theory", "predictions_trust_fast.json")["distances"]["41"]["items"]),
             "accurate": set(it["F"] for it in jload("theory", "predictions_accurate.json")["distances"]["41"]["items"])}
    for model, folder in (("fast", "law-joint-fast"), ("accurate", "law-joint-acc")):
        for h, r in records(folder):
            it = J[r["F"]]
            wrong = r["wrong"] if "wrong" in r else (r["pred"] != r["obs"])
            L.add(row, (model, h["basis"], h["d"], h["T"], h["p"], h["round"], r["F"], "2.0000"),
                  bool(wrong) != bool(it["pred"][model]["wrong"]), blind=r["F"] not in known[model])
    # ---------------------------------------------------------------- row 7
    row = "7 the audit's certified sets"
    import p6_sets_read as PS                 # its class Local: the matcher's graph and the path, rebuilt here
    pred = jload("processors", "predictions_p6_sets.json")
    trial = set()
    for a in argv:
        for f in sorted(glob.glob(os.path.join(a, "*_records.jsonl"))):
            head = None
            for line in open(f, encoding="utf-8"):
                o = json.loads(line)
                if o.get("header"):
                    head = o
                else:
                    trial.add((head["model"], head["d"], head["basis"], head["p"], o["label"]))
    locs = {}
    not_comp = collections.Counter()
    trial_answers = collections.Counter()
    for folder in ("law-p6sets-fast", "law-p6sets-acc"):
        for h, r in records(folder):
            case = pred["cases"].get("%s d=%d basis %s p=%g" % (h["model"], h["d"], h["basis"], h["p"]))
            pr = case["sets"].get(r["label"]) if case else None
            if pr is None:
                continue
            ck = (h["d"], h["T"], h["basis"], h["p"])
            if ck not in locs:
                locs[ck] = PS.Local(*ck)
            loc = locs[ck]
            pk = 0 if h["basis"] == "X" else 1
            ids = loc.path(int(pr["round"]))
            pos = {e: n for n, e in enumerate(ids)}
            edges = [loc.eid(u, v, par) for u, v, par in r["edges"]]
            mine = [e for e in edges if loc.kind[loc.g.u[e]] == pk]
            off = [e for e in mine if e not in pos]
            touch = any(int(f) or any(loc.kind[k] == pk for k in sym) for sym, f in r["other"])
            Pp = "".join("1" if e in set(mine) else "0" for e in ids)
            want = "".join("1" if a != b else "0" for a, b in zip(pr["F"], pr["R"]))
            decided = [tk for tk in pr["pred"] if tk != "2.0000" and pr["pred"][tk] != "tie"]
            if off or touch or Pp != want:
                not_comp["sets"] += 1
                not_comp["answers"] += len(decided)
                continue
            for tk in pr["pred"]:
                if tk == "2.0000":
                    continue
                if pr["pred"][tk] == "tie":
                    L.rows.setdefault(row, collections.Counter())["ties"] += 1
                    continue
                w = r["soft"][tk] != r["obs"]
                in_trial = (h["model"], h["d"], h["basis"], h["p"], r["label"]) in trial
                seen = (h["model"], h["basis"], h["d"], h["p"]) in SEEN_BEFORE_ROW7
                trial_answers["all"] += int(in_trial)
                trial_answers["not already set apart"] += int(in_trial and not seen)
                L.add(row, (h["model"], h["basis"], h["d"], h["T"], h["p"], int(pr["round"]), pr["F"], tk),
                      w != (pr["pred"][tk] == "wrong"), blind=not (seen or in_trial))
    # ---------------------------------------------------------------- report
    print("%-46s %9s %7s %9s %7s %6s %8s %8s" % ("row", "answers", "missed", "blind", "missed", "ties", "sets in", "left out"))
    tot = collections.Counter()
    for name, c in L.rows.items():
        print("%-46s %9d %7d %9d %7d %6d %8s %8s" % (name, c["answers"], c["missed"], c["blind"], c["blind_missed"], c["ties"],
                                                     c["sets_in"] or "", c["sets_out"] or ""))
        tot.update({k: v for k, v in c.items()})
    print("sum of the rows: answers %d (missed %d), blind %d (missed %d), not blind %d, near ties %d"
          % (tot["answers"], tot["missed"], tot["blind"], tot["blind_missed"], tot["not_blind"], tot["ties"]))
    for (a, b), n in L.repeated.items():
        print("counted in two rows: '%s' and '%s': %d answers of %d sets" % (a, b, n, len(L.repeated_sets[(a, b)])))
    print("answers of one question that differ between two runs: %d" % L.conflict)
    distinct = len(L.blind)
    missed = sum(1 for _r, m in L.blind.values() if m)
    print("DISTINCT BLIND ANSWERS: %d, MISSED %d" % (distinct, missed))
    print("row 7: predicted answers that could not be compared (proposals off the path or other decisions): %d, of %d sets"
          % (not_comp["answers"], not_comp["sets"]))
    print("row 7: answers of the trial sets: %d, of them not already set apart: %d" % (trial_answers["all"], trial_answers["not already set apart"]))
    out = {"rows": {k: dict(v) for k, v in L.rows.items()}, "sum": dict(tot),
           "counted_in_two_rows": {"%s | %s" % k: {"answers": v, "sets": len(L.repeated_sets[k])} for k, v in L.repeated.items()},
           "two_runs_disagree": L.conflict, "distinct_blind_answers": distinct, "distinct_blind_missed": missed,
           "row7_not_compared": dict(not_comp), "row7_trial_answers": dict(trial_answers), "trial_sets_given": len(trial)}
    json.dump(out, open(os.path.join(HERE, "blind_ledger_results.json"), "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
