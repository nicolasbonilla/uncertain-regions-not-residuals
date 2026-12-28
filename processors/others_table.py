#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
others_table.py -- everything that was measured on networks of other groups, collected from the stored results into one file for the paper.
No network is run here and nothing is typed by hand; the three criteria of the sealed prediction are counted again from the complete lists.

    python -I -X utf8 -B others_table.py            writes others_table.json
"""
import glob
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qs_lists_read as Q                                                      # noqa: E402  (our own reader of the lists; it also redirects the tag "xqs")

RES = Q.RES


def j(*p):
    return json.load(open(os.path.join(*p), encoding="utf-8"))


def jl(f):
    return [json.loads(x) for x in open(f, encoding="utf-8") if x.strip()]


def main():
    out = {"fewest": {}, "wrong_by_size": {}}
    f, s = out["fewest"], out["wrong_by_size"]
    for r in j(HERE, "cross_table_results.json")["rows"]:
        if r["round"] != 1:
            continue
        d, c = r["d"], r["codecoder"]
        f.setdefault(r["model"], {})[d], s.setdefault(r["model"], {})[d] = r["smallest_failing_size"], r["wrong_by_size"]
        for a, b in (("codecoder alone", "network_alone"), ("codecoder as published", "composition")):
            w = c[b + "_wrong_by_size"]
            assert f.setdefault(a, {}).get(d, c["smallest_failing_size_" + b]) == c["smallest_failing_size_" + b]
            f[a][d], s.setdefault(a, {})[d] = c["smallest_failing_size_" + b], w
    qs = j(HERE, "qs_lists_results.json")
    for k, x in qs["lists"].items():
        d, rnd = (int(t[1:]) for t in k.split("_"))
        if rnd == 1:
            q = x["quantispect"]
            assert q["complete"] and q["count_rule_misses_on_path"] == 0
            f.setdefault("quantispect", {})[d], s.setdefault("quantispect", {})[d] = q["smallest_failing"], [v[0] for _k, v in sorted(q["wrong_by_faults"].items(), key=lambda t: int(t[0]))]
    out["quantispect rounds"] = {k: {"wrong": x["quantispect"]["wrong"], "smallest": x["quantispect"]["smallest_failing"], "sets": x["quantispect"]["sets"]} for k, x in qs["lists"].items()}
    out["quantispect windows with two corrections"] = qs["edge_windows"]
    g = {}
    for r in jl(os.path.join(RES, "law-gnn-a", "gnn_d3_5_7_9_records.jsonl")):
        if r["kind"] == "path" and r["p"] == 0.001:
            assert r["plain_pm"]["w_min"] is None                              # matching is right on every set of the lists
            g.setdefault(r["d"], []).append((r["path"], r["network_result"]["w_min"], r["network_result"]["wrong_by_weight"][1:]))
    f["graph network"] = {d: (lambda w: w[0] if len(set(w)) == 1 else w)([x[1] for x in sorted(v)]) for d, v in g.items()}
    s["graph network"] = {d: sorted(v)[0][2] for d, v in g.items()}
    out["graph network, three paths"] = {d: [x[2] for x in sorted(v)] for d, v in g.items()}
    # ---- controls, each network against what its makers published
    c = out["controls"] = {}
    z = j(HERE, "quantispect_control_results.json")["control"]
    c["quantispect"] = [{"d": x["d"], "shots": 2 * x["shots_per_basis"], "ours": x["quantispect"]["ours"], "published": x["quantispect"]["theirs"], "z": x["quantispect"]["z"]} for x in z]
    c["codecoder"] = [{"d": x["d"], "shots": x["shots"], "plain": x["plain_pm_failures"], "correlated": x["correlated_pm_failures"],
                       "networks": {n: {"alone": y["network_alone_failures"], "as published": y["composition_failures"], "routed": y["q"]} for n, y in x["networks"].items()}} for x in j(HERE, "codecoder_path_results.json")["control"]]
    c["graph network"] = [{"d": r["d"], "p": r["p"], "shots": r["shots"], "plain": r["plain_pm_failures"], "network": r["by_events"]["own_knn_ties_low_index"]["all"]}
                          for r in jl(os.path.join(RES, "law-gnn-c", "gnn_control_p_records.jsonl")) if r["kind"] == "control"]
    a, b = j(HERE, "qad_read_results.json"), j(HERE, "qadb_read_results.json")
    c["copy 1"] = {k: a["control"][k] for k in ("shots_done", "plain_matching", "pipeline", "passed")}
    c["copy 2"] = {k: b["control"][k] for k in ("shots_done", "published_q_per_round", "q_per_round_ours", "our_standard_error", "z", "passed")}
    # ---- the two copies of the Fast architecture
    ref = j(HERE, "..", "theory", "tie_test_out", "tables_fast.json")
    out["copies"] = {n: {k: t[k] for k in ("ratio", "witness", "corrects", "level_H", "w_min", "entries_different_from_reference", "certificate_holds")} for n, t in (("copy 1", a["tables"]), ("copy 2", b["tables"]))}
    out["copies"]["entries different between the copies"] = b["entries_different_from_first_checkpoint"]
    ta, tb = a["tables"]["edge_table"], b["tables"]["edge_table"]
    from_ref = None
    for v in ref.values():
        if isinstance(v, str) and len(v) == 512 and set(v) <= set("01"):
            from_ref = v
    if from_ref is None:                                                      # the released table, read as the readers of the copies did
        sys.path.insert(0, os.path.join(HERE, "..", "theory"))
        import analyse as A
        import law_r as L
        T = L.Tables(A.pilot_rows(), 4, log=lambda *_a: None).cbulk
        from_ref = "".join(str(int(T[k])) for k in (range(512) if not isinstance(T, dict) else sorted(T)))
    assert sum(x != y for x, y in zip(from_ref, ta)) == a["tables"]["entries_different_from_reference"], "order of the released table"
    assert sum(x != y for x, y in zip(from_ref, tb)) == b["tables"]["entries_different_from_reference"]
    out["copies"]["entries equal in all three"], out["copies"]["entries"] = sum(x == y == w for x, y, w in zip(from_ref, ta, tb)), len(ta)
    w = j(RES, "law-qad-w", "qad_weights_weights.json")
    out["copies"]["cosine of all weights"] = {"%s | %s" % (p["a"], p["b"]): p["all"] for p in w["pairs"]}
    # ---- the sealed prediction about QuantiSpect, counted again
    P = j(HERE, "predictions_quantispect.json")["distances"]
    out["sealed prediction"] = {}
    for d in (9, 11, 13, 15, 17):
        got = Q.load_qs(d, 1)[0]
        W = {F for F, o in got.items() if o["wrong"]}
        A2, U = set(P[str(d)]["A"]), set(P[str(d)]["U"])
        E = sum(sum(F.count("1") == k for F in A2) * sum(F.count("1") == k for F in W) / math.comb(d, k) for k in range(1, (d - 1) // 2 + 1))
        out["sealed prediction"][d] = {"range": P[str(d)]["T2_range"], "smallest": min(F.count("1") for F in W), "both_nvidia_and_it": len(A2 & W), "expected_at_random": E,
                                       "all_three": len(U), "all_three_and_it": len(U & W), "wrong": len(W)}
    # ---- the published fit applied to matching alone
    r = j(HERE, "pm_control_results.json")["replica_fit"]["alpha_weighted"]
    m = sum(r) / len(r)
    out["fit on matching alone"] = {"replicas": len(r), "mean": m, "sd": math.sqrt(sum((x - m) ** 2 for x in r) / (len(r) - 1)), "shots_per_replica_and_point": j(HERE, "pm_control_results.json")["shots_per_replica"]}
    json.dump(out, open(os.path.join(HERE, "others_table.json"), "w", encoding="utf-8"), indent=1, sort_keys=False)
    print("fewest faults:")
    for n, x in f.items():
        print("  %-24s %s" % (n, {int(d): v for d, v in x.items()}))
    print("copies:", json.dumps(out["copies"])[:1800])
    print("sealed:", json.dumps(out["sealed prediction"]))
    print("fit:", out["fit on matching alone"])
    print("graph network:", out["graph network, three paths"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
