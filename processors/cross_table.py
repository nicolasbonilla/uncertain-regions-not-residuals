# Cross-decoder table: NVIDIA's pre-decoders (full pipeline) and the CoDecoder networks on the SAME sets of path faults.
#
#   python -I -B cross_table.py            reads every record that is there and prints the table
#
# Inputs (all written by our own programs):
#   runs/output/law-x-*/x{fast,acc}_d{d}_r{r}_records.jsonl   NVIDIA pipeline, every set of 1..(d-1)/2 path faults
#   runs/output/law-cod-*/cod_*_d{d}_path{k}.npz              CoDecoder: logits and matching answers for the same sets
#   same_path_results.json                                       which of their paths is our path, and in which direction
#   codecoder_path_results.json                                  thresholds of the published composition
# Output: cross_table_results.json
import os, sys, json, glob, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
RES = os.path.join(BASE, "runs", "output")
OUT = os.path.join(HERE, "cross_table_results.json")
PUBLISHED = {7: "d7_b1w64_sv2", 9: "d9_b3_sv2s1", 11: "d11_b5_sv2", 13: "d13_b5_sv2", 15: "d15_b5_sv2", 17: "d17_b5_sv2"}
MODELS = (("fast", "xfast"), ("accurate", "xacc"))


def comb_total(d):
    return [math.comb(d, k) for k in range((d - 1) // 2 + 1)]


def nvidia(tagp, d, rnd):
    """{their mask: record} for one model, distance and round; None if no record file."""
    files = sorted(glob.glob(os.path.join(RES, "law-x-*", "%s_d%d_r%d_records.jsonl" % (tagp, d, rnd))))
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
        assert h["d"] == d and h["T"] == d and h["round"] == rnd and h["basis"] == "X" and abs(h["p"] - 0.006) < 1e-12, h
    return rows, heads, doubles


def their_mask(F, order):
    """Our string (character n = our path edge n) as their bit mask (bit j = their edge j)."""
    d = len(F)
    if order == "reversed":
        return sum(1 << (d - 1 - n) for n in range(d) if F[n] == "1")
    assert order == "same"
    return sum(1 << n for n in range(d) if F[n] == "1")


def codecoder(d, path, taus):
    files = glob.glob(os.path.join(RES, "law-cod-*", "cod_*_d%d_path%d.npz" % (d, path)))
    if len(files) != 1:
        return None
    z = np.load(files[0])
    name = PUBLISHED[d]
    c = z["logit__" + name].astype(np.float64)
    truth = z["truth"]
    net = (c > 0).astype(np.uint8)
    routed = np.abs(c) < taus[name]
    comp = np.where(routed, z["correlated_pm"], net)
    return {"index": {int(m): i for i, m in enumerate(z["masks"])}, "weight": z["weight"], "truth": truth,
            "net_wrong": net != truth, "comp_wrong": comp != truth, "logit": c, "routed": routed, "network": name}


def main():
    same = {r["d"]: r for r in json.load(open(os.path.join(HERE, "same_path_results.json"), encoding="utf-8"))["rows"]}
    rec = json.load(open(os.path.join(HERE, "codecoder_path_results.json"), encoding="utf-8"))
    out = []
    for model, tagp in MODELS:
        for d in (7, 9, 11, 13, 15, 17):
            for rnd in (1, 2, 3):
                got = nvidia(tagp, d, rnd)
                if got is None:
                    continue
                rows, heads, doubles = got
                half = (d - 1) // 2
                total = comb_total(d)
                done = [0] * (half + 1)
                wrong = [0] * (half + 1)
                wrong_on_path = [0] * (half + 1)
                off = 0
                for F, o in rows.items():
                    k = F.count("1")
                    assert 1 <= k <= half
                    done[k] += 1
                    if o["wrong"]:
                        wrong[k] += 1
                        wrong_on_path[k] += int(bool(o["path_only"]))
                    off += int(not o["path_only"])
                w_min = next((k for k in range(1, half + 1) if wrong[k]), None)
                complete_up_to = max([k for k in range(1, half + 1) if all(done[j] == total[j] for j in range(1, k + 1))] or [0])
                row = {"model": model, "d": d, "round": rnd, "matching_guarantee": half, "sets_done_by_size": done[1:],
                       "sets_by_size": total[1:], "complete_up_to_size": complete_up_to, "records_read_twice": doubles,
                       "wrong_by_size": wrong[1:], "wrong_with_residual_on_path_by_size": wrong_on_path[1:],
                       "smallest_failing_size": w_min, "sets_with_residual_off_path": off,
                       "our_path_weight": float(sum(heads[0]["edge_weights"]))}
                m = same.get(d, {}).get("rounds", {}).get(str(rnd), {})
                cod = None
                if m.get("their_path") is not None and m.get("edge_order") in ("same", "reversed"):
                    taus = next((dict((n, v["tau"]) for n, v in p["networks"].items()) for p in rec["paths"]
                                 if p["d"] == d and p["path"] == m["their_path"]), None)
                    cod = codecoder(d, m["their_path"], taus) if taus else None
                if cod is not None:
                    both = [0] * (half + 1)
                    both_comp = [0] * (half + 1)
                    cnet = [0] * (half + 1)
                    ccomp = [0] * (half + 1)
                    seen = [0] * (half + 1)
                    for F, o in rows.items():
                        i = cod["index"][their_mask(F, m["edge_order"])]
                        k = F.count("1")
                        assert int(cod["weight"][i]) == k
                        seen[k] += 1
                        cnet[k] += int(cod["net_wrong"][i])
                        ccomp[k] += int(cod["comp_wrong"][i])
                        both[k] += int(bool(o["wrong"]) and bool(cod["net_wrong"][i]))
                        both_comp[k] += int(bool(o["wrong"]) and bool(cod["comp_wrong"][i]))
                    row["codecoder"] = {
                        "network": cod["network"], "their_path": m["their_path"], "edge_order": m["edge_order"],
                        "network_alone_wrong_by_size": cnet[1:], "composition_wrong_by_size": ccomp[1:],
                        "both_wrong_by_size__nvidia_and_network_alone": both[1:],
                        "both_wrong_by_size__nvidia_and_composition": both_comp[1:],
                        "both_wrong_expected_if_independent__network_alone": [
                            (wrong[k] * cnet[k] / seen[k]) if seen[k] else None for k in range(1, half + 1)],
                        "smallest_failing_size_network_alone": next((k for k in range(1, half + 1) if cnet[k]), None),
                        "smallest_failing_size_composition": next((k for k in range(1, half + 1) if ccomp[k]), None)}
                out.append(row)
    json.dump({"rows": out}, open(OUT, "w", encoding="utf-8"), indent=1)
    print("model     d  round  sets done/asked   smallest failing size (matching corrects up to)   wrong by size   [CoDecoder: alone / published]")
    for r in out:
        c = r.get("codecoder")
        print("%-8s %2d    %d   %6d/%-6d   %s (%d)%s   %s   %s"
              % (r["model"], r["d"], r["round"], sum(r["sets_done_by_size"]), sum(r["sets_by_size"]),
                 r["smallest_failing_size"], r["matching_guarantee"],
                 "" if r["complete_up_to_size"] == r["matching_guarantee"] else "  [complete only up to size %d]" % r["complete_up_to_size"],
                 r["wrong_by_size"],
                 "" if c is None else "[%s / %s]  alone %s  both %s  expected if independent %s" % (
                     c["smallest_failing_size_network_alone"], c["smallest_failing_size_composition"],
                     c["network_alone_wrong_by_size"], c["both_wrong_by_size__nvidia_and_network_alone"],
                     [None if x is None else round(x, 2) for x in c["both_wrong_expected_if_independent__network_alone"]])))
        if r["sets_with_residual_off_path"] or r["wrong_by_size"] != r["wrong_with_residual_on_path_by_size"]:
            print("            residual off the path in %d sets; wrong with residual on the path, by size: %s"
                  % (r["sets_with_residual_off_path"], r["wrong_with_residual_on_path_by_size"]))
    print("written:", os.path.relpath(OUT, BASE))
    return 0


if __name__ == "__main__":
    sys.exit(main())
