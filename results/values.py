#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
values.py -- every number of the paper, computed from the stored results of the study.

    python -I -X utf8 -B values.py                    prints the values (and writes values.json)
    python -I -X utf8 -B values.py --check main.tex   compares every \\val{key}{text} of the TeX file with its value

In the TeX file a number is written \\val{key}{485}: the text is what is printed, the key says where it comes from.  The check reads
the text as a number (thin spaces and commas dropped) and asks for the value of the key at the same number of decimals; a key that
ends in % asks for 100 times the value.  Keys that are not known, and numbers that do not agree, are errors.
"""
import glob
import json
import math
import os
import re
import sys
from statistics import NormalDist

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def j(*p):
    return json.load(open(os.path.join(ROOT, *p), encoding="utf-8"))


def low_noise(v):
    """the measurement at low noise: the two readings of trust_low_read.py"""
    names = {"plain": "plain", "hard": "released", "tau=1.0000": "t1", "tau=0.6667": "t23", "tau=0.5000": "t12", "tau=0.2500": "t14", "thr=2": "thr2", "thr=5": "thr5"}
    for d, f in ((9, "read_d9_pooled.txt"), (11, "read_d11.txt")):
        p = None
        text = open(os.path.join(ROOT, "processors", "low_noise", f), encoding="utf-8").read()
        for line in text[text.index("4  EVERY DECODER"):].splitlines():
            m = re.match(r"  p = ([0-9.]+), ([0-9]+) shots", line)
            if m:
                p = m.group(1).replace("0.", "")
                v["low.d%d.p%s.shots" % (d, p)] = int(m.group(2))
            m = re.match(r"    (\S+)\s+failures\s+([0-9]+) ", line)
            if m and p and m.group(1) in names:
                k = "low.d%d.p%s." % (d, p)
                v[k + names[m.group(1)]] = int(m.group(2))
                r = re.search(r"against plain matching: .*?ratio ([0-9.]+) \(([0-9.]+) to ([0-9.]+)\)", line)
                if r:
                    v[k + names[m.group(1)] + ".lo"], v[k + names[m.group(1)] + ".hi"] = float(r.group(2)), float(r.group(3))
        for k in [x for x in v if x.startswith("low.d%d." % d) and x.count(".") == 3 and not x.endswith(("shots", "plain"))]:
            v[k + "/plain"] = v[k] / v[k.rsplit(".", 1)[0] + ".plain"]
    v["low.shots"] = sum(v[k] for k in v if k.startswith("low.") and k.endswith(".shots"))
    for k in [x for x in v if x.startswith("low.d") and x.endswith(".shots")]:
        v[k + "/1e6"] = v[k] / 1e6
    ps = ("0.003", "0.002", "0.0015", "0.001")                                          # power of p of the error rate at d = 9: straight line of the logarithms,
    for name in ("plain", "released", "t1", "t23", "t12", "t14"):                       # every point weighted with its number of errors
        e = [v["low.d9.p%s.%s" % (p.replace("0.", ""), name)] for p in ps]
        x, y = [math.log(float(p)) for p in ps], [math.log(a / v["low.d9.p%s.shots" % p.replace("0.", "")]) for a, p in zip(e, ps)]
        mx, my = sum(a * b for a, b in zip(e, x)) / sum(e), sum(a * b for a, b in zip(e, y)) / sum(e)
        sxx = sum(a * (b - mx) ** 2 for a, b in zip(e, x))
        v["slope.d9." + name], v["slope.d9.%s.se" % name] = sum(a * (b - mx) * (c - my) for a, b, c in zip(e, x, y)) / sxx, 1 / math.sqrt(sxx)


def laws(v):
    t = j("theory", "trust_law_weights_results.json")
    for net in ("fast", "accurate"):
        for d, by in t[net]["by_d"].items():
            for tau, x in by.items():
                v["law.%s.d%s.t%s" % (net, d, tau)] = x["real_weights"]
    for r in j("processors", "soft_commit_results.json")["rows"]:                      # complete lists on the path at small distance
        for tau, x in r["by_tau"].items():
            if x["smallest_failing"]:
                name = {"2.0": "2", "1.5": "3/2", "1.0": "1", "0.5": "1/2"}[tau]
                v.setdefault("law.%s.d%d.t%s" % (r["model"], r["d"], name), x["smallest_failing"])
    b = j("theory", "best_second_results.json")["fast"]
    for d in b:
        if d.isdigit():
            v["best2.fast.d%s" % d] = b[d]["best_second_decoder"]
            assert b[d]["with_matching"] == b[d]["best_second_decoder"]


def second(v):
    """the least size of two fault sets on the path that leave the same events and need opposite answers: what no second decoder can beat"""
    n = 0
    for net, by in j("theory", "twin_bounds.json").items():
        for d, x in by.items():
            c = os.path.join(ROOT, "theory", "twin_corner_accurate_d%s.json" % d)          # Accurate: with the table of its own for the edge next to the corner
            m = json.load(open(c, encoding="utf-8"))["twins_with_one_event_from"] if net == "accurate" else x["twins_with_one_event_from"]
            assert m == x["twins_with_one_event_from"] == x["least_failing_with_matching"] == v["law.%s.d%s.t2" % (net, d)]
            v["second.%s.d%s" % (net, d)] = m
            n += 1
    v["second.distances"], v["second.dmax"] = n, max(int(k.rsplit(".d", 1)[1]) for k in v if k.startswith("second.") and ".d" in k and k.rsplit(".d", 1)[1].isdigit())
    r = j("processors", "twins_read_results.json")["rows"]                               # complete lists, three networks, d = 7 to 17
    v["second.lists"], v["second.lists.equal"] = len(r), sum(x["least_failing_with_matching"] == x["no_second_decoder_from"] for x in r)
    v["second.lists.sets"] = sum(x["sets"] for x in r)
    t = j("theory", "twin_flip_fast_19_to_101.json"), j("theory", "twin_flip_accurate_27_to_101.json")
    gain = [x["best_edge_for_the_second_decoder"] - x["least_failing_with_matching"] for y in t for x in y.values()]
    v["second.bit.distances"], v["second.bit.gain"], v["second.bit.most"] = len(gain), sum(g > 0 for g in gain), max(gain)


def rules(v):
    """what the view forces, what the trained tables lose beyond it, and a careful rule with the same view (faults on the path)"""
    frac = lambda q: (lambda a, b=1: float(a) / float(b))(*q.split("/"))              # noqa: E731
    for net in ("fast", "accurate"):
        t, b = j("theory", "tie_test_out", "tables_%s.json" % net), j("theory", "tie_test_out", "best_%s.json" % net)
        assert b["met"] and b["upper_bound"] == t["floor"]                                # the best choice on the ties alone reaches the floor
        v["kept.%s" % net], v["kept.%s.floor" % net] = 1 / frac(t["rho"]), 1 / frac(t["floor"])
        v["ties.%s" % net], v["windows.%s" % net] = t["ties"], t["windows"]
    for k in (1, 2, 3):
        for d, x in j("theory", "finite_optimum_out", "explicit_4_5_k%d.json" % k).items():
            v["careful.k%d.d%s" % (k, d)], v["half.d%s" % d] = x["do nothing, careful at the ends"], x["plain matching"]


def blind(v):
    l = j("processors", "blind_ledger_results.json")
    v["blind.answers"], v["blind.missed"] = l["distinct_blind_answers"], l["distinct_blind_missed"]
    full = [x for k, x in l["rows"].items() if k in ("3 Fast complete lists", "5 Accurate complete lists")]     # all sets of up to (d - 1)/2 faults, d = 9 to 17
    v["lists.in"], v["lists"] = sum(x["sets_in"] for x in full), sum(x["sets_in"] + x["sets_out"] for x in full)
    for net in ("fast", "accurate"):
        t = j("processors", "twins_run_read_results_%s.json" % net)
        v["twins.%s" % net], v["twins.%s.ok" % net] = t["pairs"], t["as_announced"]
    v["twins"], v["twins.ok"] = v["twins.fast"] + v["twins.accurate"], v["twins.fast.ok"] + v["twins.accurate.ok"]
    h = j("processors", "halves_read_fast.json")["by_distance_and_basis"]
    v["halves"] = sum(x["sides"] for k, x in h.items() if not k.startswith("d7_"))
    v["halves.ok"] = sum(x["twins"] for k, x in h.items() if not k.startswith("d7_"))
    v["halves.d7"], v["halves.d7.ok"] = (sum(x[y] for k, x in h.items() if k.startswith("d7_")) for y in ("sides", "twins"))
    v["halves.dmax"] = max(int(k[1:].split("_")[0]) for k in h)
    v["halves.matching"] = sum(x["plain_wrong_A"] for k, x in h.items() if not k.startswith("d7_"))      # matching with the weights of the noise is wrong on the half A too
    v["halves.matching.part"] = v["halves.matching"] / v["halves"]


def pairs(v):
    for net in ("fast", "accurate"):
        i = j("processors", "info_price_%s.json" % net)
        p = i["probability"]
        v["info.%s.best2" % net] = p["best_second_decoder"] / p["released"]
        v["info.%s.best2.less" % net] = 1 - v["info.%s.best2" % net]
        v["info.%s.bit" % net] = p["best_second_decoder_told_the_flip"] / p["released"]
        v["info.%s.plain" % net] = p["plain_matching"] / p["released"]
        v["info.%s.over_matching" % net] = p["released"] / p["plain_matching"]
        v["pairs.%s.released" % net], v["pairs.plain"] = i["failing_pairs"]["released"], i["failing_pairs"]["plain"]
        for tau, x in j("processors", "pairs_read_%s_d5.json" % net)["table"].items():
            v["pairs.%s.t%g" % (net, float(tau))], v["pairs.%s.t%g.ties" % (net, float(tau))] = x["wrong"], x["ties"]
        for tau, x in j("processors", "pairs_weighted_%s_d5.json" % net)["levels"].items():      # the same pairs counted by their probability
            v["pairsw.%s.t%g/plain" % (net, float(tau))] = x["ratio_to_plain"]
    v["pairs.n"] = 1422141                                                               # all pairs of mechanisms at d = 5 (LOG 162)
    w = j("processors", "pairs_weighted_fast_d5.json")                                # mean probability of a lost pair against the mean over all pairs
    for tau, x in w["levels"].items():
        v["pairsw.fast.t%g.mean" % float(tau)] = x["probability_wrong"] / x["wrong_pairs"] / (w["probability_of_exactly_two_mechanisms"] / v["pairs.n"])
    n = k = 0                                                                            # the released pipelines on sets at distances without a table
    for f in (("theory", "pilot", "predictions_B.json"), ("theory", "predictions_fastz.json"), ("theory", "predictions_accurate.json"), ("theory", "predictions_accz.json")):
        r = j(*f)
        for x in (r["cases"][0]["distances"] if "cases" in r else r["distances"]).values():
            q = x.get("strings") or x.get("items") or x.get("sets")
            n, k = n + len(q), k + sum(i["pred_wrong"] is not None for i in q)
    v["confirm.sets"], v["confirm.outcomes"] = n, k
    for x in j("theory", "threshold_law_fast.json")["finite"]:                           # fewest faults on the path if a decision needs a larger output
        for t in ("0", "2", "5", "8"):
            v["thr.d%d.t%s" % (x["d"], t)] = x[t]
    v["pairs.fast.clean"], v["pairs.accurate.clean"] = 79, 96                            # wrong pairs that leave no event (LOG 201)
    v["tab.fast"], v["tab.accurate"] = 2 ** (9 + 1), 2 ** (13 + 1)                       # patterns of faults on the W + 1 edges of a complete view


def device(v):
    d = j("processors", "device_read_abc.json")
    for g in d["groups"]:
        if g.get("kind") == "device" or str(g.get("group", "")).startswith("device") or "device" in json.dumps(g)[:200]:
            v.setdefault("_device_groups", []).append(g)
    for f, n in (("conditional_read.json", "shot"),):
        c = j("processors", f)["by_distance"]
        for dd, x in c.items():
            v["dev.d%s.shots" % dd] = x["shots"]
            for rule, y in x["rules"].items():
                v["dev.d%s.%s.fallback" % (dd, rule)] = y["fallback_errors"]
                v["dev.d%s.%s.both" % (dd, rule)] = y["both_share"]
                for name, z in y["decoders"].items():
                    v["dev.d%s.%s" % (dd, name)] = z["errors"]
                    v["dev.d%s.%s.%s.guarded" % (dd, rule, name)] = z["guarded_errors"]
                    v["dev.d%s.%s.%s.change" % (dd, rule, name)] = z["change"]
                    v["dev.d%s.%s.%s.kept" % (dd, rule, name)] = z["kept_share"]
    jn = j("processors", "joins_read.json")
    for dd in ("3", "5", "7"):
        x = jn["d" + dd]
        for name, y in x["decoders"].items():
            v["join.d%s.%s" % (dd, name)] = y["errors"]
            for g, z in y["dial"].items():
                v["join.d%s.%s.g%g" % (dd, name, float(g))] = z["errors"]
    e = j("processors", "envelope_read.json")["groups"]
    for name, y in e.items():
        m = re.match(r"willow d(\d) (\d+) cycles", name)
        if m:
            for rule, z in y.items():
                for g, (b, w) in z["ends"].items():
                    k = "env.d%s.c%s.%s.g%g" % (m.group(1), m.group(2), rule, float(g))
                    v[k + ".best"], v[k + ".worst"], v[k + ".worst/matching"] = b, w, w / z["matching_errors"]


def accurate(v):
    """the second released network (Accurate) on the processor data, 13 cycles: alone, and behind proof and margin 3; Fast and matching on the same shots"""
    f = os.path.join(ROOT, "processors", "device_acc_read.json")
    if not os.path.exists(f):
        return
    G = {g["key"][1]: g["decoders"] for g in j("processors", "device_read_acc.json")["groups"]}
    for d, x in j("processors", "device_acc_read.json")["sizes"].items():
        k, g = "acc.%s." % d, G[int(d[1:])]
        v[k + "shots"] = x["shots"]
        for a in ("accurate", "accurate_list", "plain", "fast", "matching", "accurate_proof", "accurate_rule", "fast_rule"):
            v[k + a], v[k + a + "/plain"], v[k + a + ".per_cycle"] = x[a], x[a] / x["plain"], x["per_cycle"][a]
        v[k + "accurate/fast"], v[k + "accurate/matching"] = x["accurate"] / x["fast"], x["accurate"] / x["matching"]
        r = g["released"]
        assert r["errors"] == x["accurate"] and g["plain"]["errors"] == x["plain"]
        v[k + "accurate.lo"], v[k + "accurate.hi"], v[k + "accurate.guarded"], v[k + "accurate.certified"] = r["ratio_low"], r["ratio_high"], r["guarded"], r["certified"] / r["shots"]


def know(v):
    """what the votes of the two released networks tell about the answer of matching, and the margins around 1"""
    p = os.path.join(ROOT, "processors", "what_networks_know.json")
    if os.path.exists(p):
        for d, x in json.load(open(p, encoding="utf-8"))["sizes"].items():
            for i, r in enumerate(x["rows"]):
                k = "know.%s.%d." % (d, i)
                for a, (n, w) in zip(("none", "fast", "accurate", "both", "all"), r["cells"] + [r["all"]]):
                    v[k + a], v[k + a + ".n"] = w / max(1, n), n
                v[k + "calibrated"] = r["calibrated"]
            for a, y in zip(("constant", "gap", "vote.fast", "vote.accurate"), x["logistic"]["value"]):
                v["know.%s.%s" % (d, a)] = y
            v["know.%s.votes" % d] = v["know.%s.vote.fast" % d] + v["know.%s.vote.accurate" % d]
            e = "env.%s.c13.conditional." % d
            v["know.%s.best/matching" % d] = v[e + "g1.best"] / (v[e + "g1.worst"] / v[e + "g1.worst/matching"])
    p = os.path.join(ROOT, "processors", "second_opinion_ensemble.json")
    if os.path.exists(p):
        for net, by in json.load(open(p, encoding="utf-8"))["sets"].items():
            for g, x in by.items():
                k = "ens.%s.d%s." % (net.lower(), g[4])
                v[k + "ensemble"], v[k + "matching"], v[k + "way"] = x["ensemble"], x["matching"], x["part of the way"]
                v[k + "over"], v[k + "over.p"], v[k + "majority"], v[k + "majority.p"] = x["network over ensemble"]["1"]["ratio"], x["network over ensemble"]["1"]["p"], x["majority"]["1"]["ratio"], x["majority"]["1"]["p"]
    p = os.path.join(ROOT, "processors", "second_opinion_ensemble_cycles.json")                              # the guess of log 241
    if os.path.exists(p):
        for net, by in json.load(open(p, encoding="utf-8"))["sets"].items():
            for g, x in by.items():
                c = re.findall(r"\d+", g)[1:]
                k = "ensc.%s.%s." % (net.lower(), "all" if len(c) > 1 else "c" + c[0])
                v[k + "ensemble"], v[k + "matching"], v[k + "network"], v[k + "way"] = x["ensemble"], x["matching"], x["network"], x["part of the way"]
                v[k + "over"], v[k + "over.p"], v[k + "majority"], v[k + "majority.p"] = x["network over ensemble"]["1"]["ratio"], x["network over ensemble"]["1"]["p"], x["majority"]["1"]["ratio"], x["majority"]["1"]["p"]
    p = os.path.join(ROOT, "processors", "second_opinion.json")
    if os.path.exists(p):
        for s, x in json.load(open(p, encoding="utf-8")).get("sets", {}).items():
            for g, e in x["all"]["margins"].items():
                v["opm.%s.g%g" % (s, float(g))], v["opm.%s.g%g/matching" % (s, float(g))] = e["errors"], e["ratio"]


def low_best(v):
    """low noise with both kinds of detectors: matching with weights of the shot, alone and with the advice of the network; commit, prove, fall back"""
    p = os.path.join(ROOT, "processors", "low_best_read.json")
    if not os.path.exists(p):
        return
    names = {"plain": "plain", "hard": "released", "tau=0.2500": "t14", "tau=0.5000": "t12", "tau=1.0000": "t1", "correlated": "corr", "shot": "shot", "shot+advice 0.25": "shot14",
             "shot+advice 0.5": "shot12", "shot+advice 1": "shot1", "guard": "guard", "worst under the guard": "worst", "best under the guard": "best"}
    rules = {"nothing left": "left", "nothing left, proof (faults)": "clean", "proof (faults)": "proof"}
    for s in json.load(open(p, encoding="utf-8"))["settings"]:
        k = "best.d%d.p%s." % (s["d"], ("%g" % s["p"]).replace("0.", ""))
        v[k + "shots"], v[k + "shots/1e6"] = s["shots"], s["shots"] / 1e6
        for a, b in names.items():
            x = s["decoders"][a]
            v[k + b] = x["errors"]
            for y in ("shot", "plain", "hard"):
                q, o = x["against"][y], {"hard": "released"}.get(y, y)
                v[k + b + "/" + o], v[k + b + "/%s.lo" % o], v[k + b + "/%s.hi" % o] = q["ratio"]
                v[k + b + "/%s.p" % o] = q["p_value"]
        v[k + "corr/shot"], v[k + "shot/corr"] = v[k + "corr"] / v[k + "shot"], v[k + "shot"] / v[k + "corr"]
        for a, b in rules.items():
            q = s["fall_back"][a]
            v[k + b + ".accepted"], v[k + b + ".wrong"], v[k + b + ".called"] = q["accepted"], q["wrong_accepted"], 1 - q["accepted"]
            for y, o in (("plain", "plain"), ("correlated", "corr"), ("shot", "shot")):
                v[k + b + "->" + o] = q["errors"][y]
                v[k + b + "->%s/released" % o], v[k + b + "->%s/%s" % (o, o)] = q["errors"][y] / v[k + "released"], q["errors"][y] / v[k + o]


def levels(v):
    """the list with the certificate at a share theta of D, else matching: errors on the shots of the low-noise runs (log 252, 258)"""
    p = os.path.join(ROOT, "processors", "certlow_read.json")
    if not os.path.exists(p):
        return
    x = json.load(open(p, encoding="utf-8"))["settings"]
    for s in x:
        for r in s["rules"]:
            k = "lvl.d%d.p%s.t%g" % (s["d"], ("%g" % s["p"]).replace("0.", ""), 100 * r["theta"])
            v[k], v[k + "/plain"], v[k + ".accepted"], v[k + ".p"], v[k + ".apart"] = r["errors"], r["errors"] / s["plain"], r["accepted"], r["p_two_sided"], r["only_rule_wrong"] + r["only_plain_wrong"]
        v["lvl.d%d.p%s.plain" % (s["d"], ("%g" % s["p"]).replace("0.", ""))] = s["plain"]
    for t in (0, 50, 75):
        q = [v[k] for k in list(v) if k.startswith("lvl.d") and k.endswith(".t%d/plain" % t)]
        v["lvl.t%d.least" % t], v["lvl.t%d.most" % t] = min(q), max(q)
        q = [v[k] for k in list(v) if k.startswith("lvl.d") and k.endswith(".t%d.accepted" % t)]
        v["lvl.t%d.accepted.least" % t], v["lvl.t%d.accepted.most" % t] = min(q), max(q)
        v["lvl.t%d.apart" % t] = sum(v[k] for k in list(v) if k.startswith("lvl.d") and k.endswith(".t%d.apart" % t))
    v["lvl.shots"] = sum(s["shots"] for s in x)
    v["lvl.d9.p003.t50.refused"] = 1 - v["lvl.d9.p003.t50.accepted"]


def front(v):
    """a released network in front of any other decoder, on data of the processors (processors/front.py; log 257)"""
    who = {"willow13": "fast", "willowlong": "fast", "willow13acc": "acc", "syc": "syc"}
    for f in ("front_willow.json", "front_syc.json"):
        p = os.path.join(ROOT, "processors", f)
        if not os.path.exists(p):
            continue
        for s, x in json.load(open(p, encoding="utf-8")).items():
            for g, r in x["groups"].items():
                if s == "willowlong" and "_" not in g:
                    continue
                k = "front.%s.%s." % (who[s], g if "_" in g or s == "syc" else g + "_c13")
                for a in ("shots", "share_kept", "work", "events_per_shot", "network", "network_in_kept", "minus_log_share_per_event"):
                    v[k + a] = r[a]
                for a, q in r["second"].items():
                    for b in ("errors", "front", "ratio", "lo", "hi", "p", "worse", "better", "in_kept"):
                        v[k + a.replace("their_", "").replace("pub_", "") + "." + b] = q[b]
                    v[k + a.replace("their_", "").replace("pub_", "") + ".loss"], v[k + a.replace("their_", "").replace("pub_", "") + ".gain"] = q["ratio"] - 1, 1 - q["ratio"]


def places(v, p=None, q=None):
    """long experiments: one bit for the run and place by place; corrections mended along the path on which the check fails"""
    p, q = p or os.path.join(ROOT, "processors", "places_read.json"), q or os.path.join(ROOT, "processors", "mend_read.json")
    pc = lambda e, n, T: 0.5 * (1 - (1 - 2 * e / n) ** (1.0 / T)) if 2 * e < n else float("nan")                                         # noqa: E731
    if os.path.exists(p):
        r = json.load(open(p, encoding="utf-8"))
        for name, c in r["cells"].items():
            d, T = (int(x[1:]) for x in name.split("_"))
            k, n, m = "pl.d%d.c%d." % (d, T), c["shots"], c["matching"]
            v[k + "shots"], v[k + "differs"], v[k + "open"] = n, c["differs"] / n, c["open"] / n
            for a, x in c.items():
                if a in ("shots", "differs", "open"):
                    continue
                b = a.replace("|one bit|", ".bit").replace("|place|", ".pl").replace("released, one kind", "onekind").replace("|proof", ".proof").replace("_", "")
                v[k + b], v[k + b + "/matching"], v[k + b + ".rate/matching"] = x, x / max(m, 1), pc(x, n, T) / pc(m, n, T) if m else float("nan")
            v[k + "matching.rate"] = pc(m, n, T)
        for a, t in r["tests"].items():
            k = "plt.%s." % a.replace(" ", "_").replace(",", "")
            v[k + "errors"], v[k + "against"], v[k + "p"], v[k + "ratio"] = t["errors"], t["against"], t["p"], t["errors"] / max(t["against"], 1)
            b, c = t["only_first_wrong"], t["only_second_wrong"]
            s = 1.96 * math.sqrt(b + c) / max(t["against"], 1)
            v[k + "lo"], v[k + "hi"], v[k + "shots"], v[k + "worse"], v[k + "better"] = v[k + "ratio"] - s, v[k + "ratio"] + s, t["shots"], b, c
        if r.get("referee"):
            v["pl.referee.places"], v["pl.referee.right"] = r["referee"]["places"], r["referee"]["network_right"]
            for a, x, s in zip(("constant", "gap", "score"), r["referee"]["constant_gap_score"], r["referee"]["standard_errors"]):
                v["pl.referee." + a], v["pl.referee.%s.se" % a] = x, s
    if os.path.exists(q):
        for name, c in json.load(open(q, encoding="utf-8"))["cells"].items():
            d, T = (int(x[1:]) for x in name.split("_"))
            for who, x in c.items():
                for a in ("shots", "alone", "mended", "matching", "one_kind", "mended/alone", "mended/matching", "p", "flips_per_mended_shot", "share_mended", "most_flips"):
                    v["mend.d%d.c%d.%s.%s" % (d, T, who, a)] = x[a]


def brute(v):
    """the statements about places, mending and short labels, gone through on small graphs"""
    r = [j("theory", "places_check_%d.json" % i) for i in range(1, 9)]
    v["brute.places.wrong"], v["brute.places.flips"], v["brute.places.graphs"] = (sum(x[k] for x in r) for k in ("wrong_pairs", "flips", "graphs"))
    r = [j("theory", "doubt_place_check_%d.json" % i) for i in range(1, 7)]
    if any(x["fail"] for x in r):
        raise SystemExit("doubt_place_check found an exception: stop")
    v["brute.doubt.graphs"], v["brute.doubt.explanations"], v["brute.doubt.sets"], v["brute.doubt.pairs"] = (sum(x[k] for x in r) for k in ("graphs", "events", "sets_U", "pairs_A_F"))
    v["brute.doubt.attained"] = min(x["least_share_over_bound"] for x in r)
    x = j("processors", "label_length_check.json")
    v["brute.labels"], v["brute.labels.dmax"] = x["corrections"], max(int(k[1:]) for k in x["least_labels"])
    r = [json.load(open(p, encoding="utf-8")) for p in glob.glob(os.path.join(ROOT, "theory", "any_code_check_out", "check_*.json"))]
    for k in ("codes", "with_triples", "proof_wrong", "margin_wrong", "place_choices", "place_wrong"):
        v["brute.code." + k] = sum(x[k] for x in r)


def colour(v):
    """the colour code on hardware (colour_read.py)"""
    p = os.path.join(ROOT, "processors", "colour_read.json")
    if not os.path.exists(p):
        return
    x = json.load(open(p, encoding="utf-8"))
    for key, t in x["tables"].items():
        k = "col." + key.replace("|", ".") + "."
        for a, y in t.items():
            if isinstance(y, dict):
                for b, z in y.items():
                    if isinstance(z, list):
                        v[k + a + "." + b], v[k + a + "." + b + ".lo"], v[k + a + "." + b + ".hi"] = z
                    else:
                        v[k + a + "." + b.replace(" ", "_")] = z
            else:
                v[k + a.replace(" ", "_")] = y
        v[k + "open"] = (t["worst"] - t["best"]) / t["shots"]
    for m, by in x["per_cycle"].items():
        for d, t in by.items():
            for a, y in t.items():
                if a != "cycles":
                    v["col.%s.%s.rate.%s" % (m, d.replace("/", "_over_"), a.replace(" ", "."))] = y
    v["col.shots"] = sum(t["shots"] for k, t in x["tables"].items() if re.fullmatch(r"cal\|d\d\|all", k))
    v["col.shots/1e6"] = v["col.shots"] / 1e6


def expectations(v):
    """how many of the expectations written down in advance held (guesses.py)"""
    f = os.path.join(HERE, "guesses_summary.json")
    if os.path.exists(f):
        for k, x in json.load(open(f, encoding="utf-8")).items():
            v["guess." + k] = x


def middle(v):
    """constant trust and the network's own odds at 0.3 to 0.6 per cent, basis X"""
    names = {"plain": "plain", "hard": "released", "tau=1.0000": "t1", "tau=0.5000": "t12", "tau=0.2500": "t14", "graded:b=1.0000": "odds"}
    for c in j("processors", "blend_read_shots.json"):
        k = "mid.d%d.p%s." % (c["d"], ("%g" % c["p"]).replace("0.", ""))
        v[k + "shots"] = c["shots_done"]
        for a, b in names.items():
            v[k + b] = c["comparison"][a]["failures"]
        for b in ("released", "t1", "t12", "t14", "odds"):
            v[k + b + "/plain"] = v[k + b] / v[k + "plain"]


def others(v):
    """networks of other groups on the path, two copies of the Fast architecture, the sealed prediction, and the published fit applied to matching alone"""
    o = j("processors", "others_table.json")
    for net, by in o["fewest"].items():
        for d, x in by.items():
            if x is not None:
                v["oth.%s.d%s" % (net.replace(" ", "_"), d)] = x
    c = o["copies"]
    v["oth.entries"], v["oth.entries.equal"] = c["entries"], c["entries equal in all three"]
    for k, n in (("copy 1", "copy1"), ("copy 2", "copy2")):
        assert c[k]["ratio"] == "13/7" and c[k]["certificate_holds"]
        v["oth.%s.differ" % n] = c[k]["entries_different_from_reference"]
        for d, x in c[k]["w_min"].items():
            v["oth.%s.d%s" % (n, d)] = x
    v["oth.copies.differ"] = c["entries different between the copies"]
    for d, x in o["sealed prediction"].items():
        k = "oth.sealed.d%s." % d
        v[k + "all"], v[k + "hit"], v[k + "both"], v[k + "chance"], v[k + "wrong"] = x["all_three"], x["all_three_and_it"], x["both_nvidia_and_it"], x["expected_at_random"], x["wrong"]
        v[k + "ratio"], v[k + "share"] = x["both_nvidia_and_it"] / x["expected_at_random"], x["all_three_and_it"] / x["all_three"]
    w = {k: x["cosine"] for k, x in c["cosine of all weights"].items()}
    v["oth.copy1.cosine"], v["oth.copy2.cosine"], v["oth.copies.cosine"] = w["fast | qadapt-fast"], w["fast | qadapt-fast-best"], w["qadapt-fast | qadapt-fast-best"]
    q = j("processors", "qs_lists_results.json")
    for d, x in q["set_by_set"].items():
        v["oth.qs.%s.only" % d], v["oth.qs.%s.right" % d] = x["quantispect_only_no_other_network"], x["both_nvidia_wrong_quantispect_right"]
    for d, x in q["edge_windows"]["quantispect"]["by_distance"].items():
        v["oth.qs.d%s.windows" % d], v["oth.qs.d%s.two" % d] = x["windows"], x["with_two_corrections"]
    for net in ("fast", "accurate"):
        assert not any(x["with_two_corrections"] for x in q["edge_windows"][net]["by_distance"].values())
    f = o["fit on matching alone"]
    v["oth.fit"], v["oth.fit.sd"], v["oth.fit.replicas"] = f["mean"], f["sd"], f["replicas"]
    for net in ("quantispect",):
        for x in o["controls"][net]:
            v["oth.control.%s.d%d" % (net, x["d"])] = x["z"]
    v["oth.control.copy1"], v["oth.control.copy2"], v["oth.control.copies.shots"] = o["controls"]["copy 1"]["pipeline"]["z"], o["controls"]["copy 2"]["z"], o["controls"]["copy 1"]["shots_done"]
    assert o["controls"]["copy 2"]["shots_done"] == o["controls"]["copy 1"]["shots_done"]
    for net in ("fast", "accurate"):
        v["oth.control.%s.max" % net] = max(abs(x[net]["z"]) for x in j("processors", "quantispect_control_results.json")["control"])


def own_setting(v):
    """three recurrent networks of another group in the simulated setting they were trained for, alone, behind the check and as a second opinion"""
    r = {k: x for k, x in j("processors", "gen_read.json").get("cells", j("processors", "gen_read.json")).items() if k.startswith("d=")}
    s = j("processors", "second_opinion_controls_gen.json")["sets"]["gen"]
    n = {}
    for k, x in r.items():
        m = re.match(r"d=(\d+), (\d+) rounds, p=([0-9.]+)$", k)
        q = "gen.d%s.T%s.p%s." % (m.group(1), m.group(2), m.group(3).replace("0.", ""))
        z = s["d = %s, %s rounds, p = %s" % m.groups()]
        assert z["matching"] == x["errors"]["matching"] and z["shots"] == x["shots"]
        v[q + "shots"] = x["shots"]
        for a, b in x["errors"].items():
            v[q + a] = b
        v[q + "second"] = z["second"]["network | 1"]["errors"]
        n[q] = x
    v["gen.cells"], v["gen.shots"] = len(n), sum(x["shots"] for x in n.values())
    v["gen.control.max"] = max(abs(t[2]) for x in n.values() for t in x["published"].values())
    net = [v[q + "network"] / v[q + "matching"] for q in n]
    rule = [v[q + "rule"] / v[q + "network"] for q in n]
    v["gen.network/matching.min"], v["gen.network/matching.max"] = min(net), max(net)
    v["gen.removed.min"], v["gen.removed.max"] = 1 - max(rule), 1 - min(rule)
    v["gen.worst.min"], v["gen.worst.max"] = min(x["worst_over_matching"] for x in n.values()), max(x["worst_over_matching"] for x in n.values())
    v["gen.second.better"] = sum(v[q + "second"] < v[q + "matching"] for q in n)


def opinion(v):
    """a network as a second opinion of matching at margin 1, and the same step without a network"""
    for f, name in (("gen", "gen"), ("known", "known"), ("new", "new")):
        p = os.path.join(ROOT, "processors", "second_opinion_controls_%s.json" % f)
        if not os.path.exists(p):
            continue
        for s, by in json.load(open(p, encoding="utf-8"))["sets"].items():
            for g, x in by.items():
                k = "op.%s.%s." % (s if name == "new" else name, g.replace(" ", "").replace("d=", "d"))
                v[k + "shots"], v[k + "matching"] = x["shots"], x["matching"]
                for a, y in x["second"].items():
                    a, m = a.split(" | ")
                    if m == "1":
                        a = a.replace("library ", "").replace("always the other", "worst").replace(" ", "_")
                        v[k + a], v[k + a + "/matching"], v[k + a + ".p"] = y["errors"], y["ratio"], y["p"]
                        v[k + a + ".repaired"], v[k + a + ".spoiled"] = y["repaired"], y["spoiled"]
                for a, y in x["alone"].items():
                    v[k + a.replace("library ", "").replace("always the other", "worst").replace(" ", "_") + ".alone"] = y


def optional(*p):
    p = os.path.join(ROOT, *p)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def doubts(v):
    """what the accurate decoder has to see if the first stage hands on its doubts, its leftovers or whole runs (windows_read.py): two processors and simulated noise"""
    x = optional("processors", "windows_read.json")
    if not x:
        return
    short = {"whole shots": "whole", "safe10_4 + proof": "proof", "safe10_4": "doubt", "commit": "left"}

    def put(k, q):
        if q and q["ratio"]:
            v[k], v[k + ".lo"], v[k + ".hi"] = q["ratio"]
            v[k + ".less"], v[k + ".less.lo"], v[k + ".less.hi"] = 1 - q["ratio"][0], 1 - q["ratio"][2], 1 - q["ratio"][1]
            v[k + ".more"] = q["ratio"][0] - 1
        for a in ("errors", "strong", "worse", "better", "share", "share_min", "share_max", "shots", "p"):
            if a in q:
                v["%s.%s" % (k, a.replace("_", "."))] = q[a]
        v[k + ".kept"] = 1 - q["share"]
        if "share_min" in q:
            v[k + ".kept.min"], v[k + ".kept.max"] = 1 - q["share_max"], 1 - q["share_min"]
    for m, rules in x["pooled"].items():
        for r, q in rules.items():
            put("db.%s.%s" % (m, short.get(r, r)), q)
    for part in ("device_first", "device_new"):
        for name, g in x[part].items():
            machine, model, d, c = name.split()
            k = "%s.%s.%s.%s.%s." % ("db" if part == "device_first" else "dbn", {"willow": "w", "sycamore": "s"}[machine], model, d, c)
            for a in ("shots", "events", "plain", "released", "strong", "whole_shots_kept", "final_proof", "no_window"):
                v[k + a.replace("_", ".")] = g[a]
            v[k + "D"], v[k + "G/D"] = g["D"][0], 10.0 / g["D"][0]
            for r, q in g["rules"].items():
                put(k + short.get(r, r), q)
    for part, s in (("simulated_first", "dsim0"), ("simulated_new", "dsim")):
        for name, g in x[part].items():
            model, d, p = name.split()
            k = "%s.%s.%s.%s." % (s, model, d, p)
            for a in ("shots", "events_per_shot", "strong", "released", "plain"):
                v[k + a] = g[a]
            v[k + "D"] = g["D"][0]
            for r, q in g["rules"].items():
                put(k + short.get(r, r), q)
            for r, (n, ok) in g["proofs"].items():
                if n:
                    v[k + r + ".proof"] = ok / n
    for t, q in x["tests"].items():
        if isinstance(q, dict) and q.get("pooled"):
            put("db.test." + t.split()[0], q["pooled"])


def behind(v):
    """does it matter how good the second decoder is? correlated against plain matching on all events and on what the network leaves (behind_leftovers.py)"""
    x = optional("processors", "behind_leftovers.json")
    for name, q in (x or {"processor": {}})["processor"].items():
        k = "bl." + name.replace(" pooled", "").replace(" ", ".") + "."
        v[k + "shots"], v[k + "wrong.both.ways"] = q["shots"], q["either way wrong on the leftovers"]
        for a, b in (("all", "all events: correlated against plain"), ("left", "leftovers: correlated against plain"), ("left/all.plain", "leftovers with correlated against all events with plain")):
            y = q[b]
            v[k + a + ".strong"], v[k + a + ".plain"], v[k + a + ".worse"], v[k + a + ".better"] = y["errors"], y["against"], y["worse"], y["better"]
            v[k + a], v[k + a + ".lo"], v[k + a + ".hi"] = y["ratio"]
            v[k + a + ".less"], v[k + a + ".less.lo"], v[k + a + ".less.hi"] = 1 - y["ratio"][0], 1 - y["ratio"][2], 1 - y["ratio"][1]
    for s in ("dsim0", "dsim"):                                                      # simulated noise: how many times more errors plain matching makes
        for k in [k[:-len("released")] for k in v if k.startswith(s + ".") and k.endswith(".released")]:
            if v.get(k + "strong") and v.get(k + "left.errors"):
                v[k + "gain.all"], v[k + "gain.left"] = v[k + "plain"] / v[k + "strong"], v[k + "released"] / v[k + "left.errors"]
    for name in sorted({k.split(".", 1)[1][:-len("released")] for k in v if k.startswith(("dsim0.", "dsim.")) and k.endswith(".released")}):       # both sets of simulated runs together
        got, p = [s + name for s in ("dsim0.", "dsim.") if v.get(s + name + "strong") and v.get(s + name + "left.errors")], "dsp." + name
        if got:
            for a in ("shots", "strong", "plain", "released", "left.errors", "left.worse", "left.better"):
                v[p + a] = sum(v[k + a] for k in got)
            r, e = v[p + "left.errors"] / v[p + "strong"], 1.959964 * (v[p + "left.worse"] + v[p + "left.better"]) ** 0.5 / v[p + "strong"]
            v[p + "left"], v[p + "left.lo"], v[p + "left.hi"], v[p + "gain.all"], v[p + "gain.left"] = r, r - e, r + e, v[p + "plain"] / v[p + "strong"], v[p + "released"] / v[p + "left.errors"]


def all_runs():
    """the larger network on all runs of the processor (acc_read.py), as soon as it has been read"""
    x = optional("processors", "acc_read.json")
    return x if x and "all" in x["groups"] else None


def fresh_runs(v):
    """tests FA1 to FA3 (log 443) on the runs that the larger network had not seen: fa.{1|2|3}.…, fa.all.…, fa.dX.cY.…"""
    x = all_runs()
    if not x or not x["tests"]:
        return
    for t, q in x["tests"].items():
        k = "fa.%s." % t[2:]
        v[k + "ratio"], v[k + "lo"], v[k + "hi"] = q["ratio"]
        v[k + "less"], v[k + "more"] = 1 - q["ratio"][0], q["ratio"][0] - 1
        for a in ("errors", "alone", "worse", "better", "p", "runs"):
            v[k + a] = q[a]
    for k, q in x["guesses"].items():
        v["fa.guess." + k] = q["value"]
    q = [(g["libra_rl"]["G15"]["runs handed on"], g["runs"]) for n, g in x["fresh"].items() if n != "all" and "libra_rl" in g]
    v["fa.1.handed"], v["fa.3.handed"] = x["fresh"]["all"]["harmony_rl"]["G15"]["runs handed on"], sum(h * n for h, n in q) / sum(n for _h, n in q)
    for name, g in x["fresh"].items():
        for dec in ("harmony_rl", "libra_rl", "library"):
            if dec in g:
                for r in ("G10", "G15"):
                    k = "fa.%s.%s.%s." % (name.replace(" ", "."), dec.replace("_rl", ""), r.lower())
                    v[k + "ratio"], v[k + "lo"], v[k + "hi"] = g[dec][r]["ratio"]
                    v[k + "handed"], v[k + "errors"], v[k + "alone"] = g[dec][r]["runs handed on"], g[dec][r]["errors"], g[dec]["alone"]


def called(v):
    """the strong matching is called only in runs with a round in doubt (called_read.py): keys cl.{model}[.dX.cY].…, cln.… (new runs), cs0.… and cs.… (simulated, first and new)"""
    x = optional("processors", "called_read.json")
    if not x:
        return
    acc = all_runs()
    if acc:                                                                              # Accurate on the same runs as Fast (log 443); before, its first 300,000 runs
        x["pooled"]["accurate"] = acc["groups"]["all"]
        x["processor"].update({"willow accurate " + k: q for k, q in acc["groups"].items() if k != "all"})
    exact = optional("processors", "one_definition.json")
    if exact and all("all" in g for g in exact["groups"].values()):                      # the place of a doubt as in Eq. (1) for both networks (log 461)
        q = x["pooled"]["fast"]["safe10_4"]                                              # the first program, with the wider definition: cl0.fast.*
        v["cl0.fast.errors"], v["cl0.fast.share"], v["cl0.fast.ratio"] = q["errors"], q["share"], q["ratio"][0]
        for m, g in exact["groups"].items():
            x["pooled"][m] = g["all"]
            x["processor"].update({"willow %s %s" % (m, k): q for k, q in g.items() if k != "all"})

    def put(k, q):
        for a in ("errors", "strong", "worse", "better", "share", "runs"):
            if a in q:
                v[k + a] = q[a]
        if q.get("ratio"):
            r = v[k + "ratio"], v[k + "lo"], v[k + "hi"] = q["ratio"]
            v[k + "less"], v[k + "more"] = 1 - r[0], r[0] - 1
        if "share" in q:
            v[k + "kept"] = 1 - q["share"]

    def group(k, g, main):
        for rule, q in g.items():
            if not isinstance(q, dict):
                continue
            s = {"leftovers": "left.", "whole runs with leftovers": "any."}.get(rule, "" if rule == main else rule.split("_")[0] + ".")
            put(k + s, q)
            if "runs in doubt" in q:
                v[k + s + "doubt"], v[k + s + "calm"], v[k + s + "differ"], v[k + s + "share.old"] = q["runs in doubt"], 1 - q["runs in doubt"], q["answers that differ"], q["share with leftovers everywhere"]
                put(k + s + "calm.", q["calm"]); put(k + s + "hot.", q["in doubt"]); put(k + s + "whole.", q["whole runs in doubt"])
                if "runs" in q or k + s + "runs" in v:
                    v[k + s + "calls"] = int(round(q["runs in doubt"] * v[k + s + "runs"]))
                if "with the last check" in q:
                    put(k + s + "check.", q["with the last check"]); v[k + s + "check.proof"] = q["with the last check"]["proof"]
            if "runs kept" in q:
                v[k + s + "runs.kept"] = q["runs kept"]
    for name, g in x["pooled"].items():
        big = name.startswith("large")
        group({"fast": "cl.fast.", "accurate": "cl.accurate.", "large codes first": "cs0.large.", "large codes new": "cs.large."}[name], g, "safe50_4" if big else "safe10_4")
    for part, s in (("processor", "cl"), ("processor_new", "cln")):
        for name, g in x[part].items():
            machine, m, d, c = name.split()
            group("%s%s.%s.%s.%s." % (s, "" if machine == "willow" else ".s", m, d, c), g, "safe10_4")
    for part, s in (("simulated", "cs0"), ("simulated_new", "cs")):
        for name, g in x[part].items():
            m, d, q = name.split()
            group("%s.%s.%s.%s." % (s, m, d, q), g, "safe50_4")
    for m in ("fast", "accurate"):
        for k in [k for k in v if k.startswith("cl.%s." % m) and k.endswith("check.proof")]:
            v[k[:-5] + "fail"] = 1 - v[k]                                                    # runs that fail the last check
        v["cl.%s.calm.of_errors" % m] = v["cl.%s.calm.errors" % m] / v["cl.%s.errors" % m]              # share of the remaining errors that fall in runs without a doubt
    for c in (30, 50):
        v["cl.fast.grow.%d" % c] = v["cl.fast.d7.c%d.share" % c] / v["cl.fast.d7.c13.share"]                 # the share after 30 and 50 cycles in units of that after 13
    for m in ("fast", "accurate"):                                                                       # the threshold near half of D at both distances: 10 at d = 5, 15 at d = 7
        e = [("cl.%s.d5.c13." % m, "cl.%s.d5.c13." % m)] + [("cl.%s.d7.c%d.safe15." % (m, c), "cl.%s.d7.c%d." % (m, c)) for c in (10, 13, 30, 50)]
        v["cl.%s.nearhalf.errors" % m], v["cl.%s.nearhalf.ratio" % m] = sum(v[p + "errors"] for p, _q in e), sum(v[p + "errors"] for p, _q in e) / sum(v[q + "strong"] for _p, q in e)
    v["cl.runs.compared"] = sum(q["safe10_4"]["runs"] for q in x["processor"].values()) + sum(q["safe50_4"]["runs"] for q in x["simulated"].values())
    v["cl.differ"] = sum(q["safe10_4"]["answers that differ"] for q in x["processor"].values()) + sum(q["safe50_4"]["answers that differ"] for q in x["simulated"].values())


def older(v):
    """the rule on the processor of 2022, 5 to 25 rounds together (called_read.py): keys sy.{left|rule|six|whole}.{errors|strong|ratio|lo|hi|share|runs}, sy.D.min, sy.D.max; six: threshold 6 in place of 10 (read, no test)"""
    C = sorted(int(k.split(".")[4][1:]) for k in v if re.fullmatch(r"cln\.s\.fast\.d5\.c\d+\.runs", k))
    if len(C) < 6 or "dbn.s.fast.d5.c5.events" not in v:
        return
    ev = {c: v["dbn.s.fast.d5.c%d.events" % c] for c in C}
    for name, r in (("left", "left."), ("rule", ""), ("six", "safe6."), ("whole", "any."), ("check", "check.")):
        t = {a: sum(v["cln.s.fast.d5.c%d.%s%s" % (c, r, a)] for c in C) for a in ("errors", "strong", "worse", "better")}
        k, h = "sy.%s." % name, 1.96 * math.sqrt(t["worse"] + t["better"]) / t["strong"]
        v[k + "errors"], v[k + "strong"], v[k + "ratio"] = t["errors"], t["strong"], t["errors"] / t["strong"]
        v[k + "lo"], v[k + "hi"], v[k + "less"] = v[k + "ratio"] - h, v[k + "ratio"] + h, 1 - v[k + "ratio"]
        q = {c: v["cln.s.fast.d5.c%d.%sshare" % (c, r)] for c in C}
        v[k + "share"], v[k + "share.min"], v[k + "share.max"] = sum(ev[c] * q[c] for c in C) / sum(ev.values()), min(q.values()), max(q.values())
    D = [v["dbn.s.fast.d5.c%d.D" % c] for c in C]
    dens = [ev[c] / v["dbn.s.fast.d5.c%d.shots" % c] / (24 * c) for c in C]                                # events per detector: (d^2 - 1) detectors a round
    new = [v[k] / v[k[:-6] + "shots"] / ((int(k.split(".")[3][1:]) ** 2 - 1) * int(k.split(".")[4][1:])) for k in v if re.fullmatch(r"db\.w\.fast\.d[57]\.c\d+\.events", k)]
    v["sy.density.min"], v["sy.density.max"], v["sy.density.new.min"], v["sy.density.new.max"], v["sy.density.times"] = min(dens), max(dens), min(new), max(new), (sum(dens) / len(dens)) / (sum(new) / len(new))
    v["sy.runs"], v["sy.D.min"], v["sy.D.max"], v["sy.G/D"], v["sy.6/D"] = sum(v["cln.s.fast.d5.c%d.runs" % c] for c in C), min(D), max(D), 10 / (sum(D) / len(D)), 6 / (sum(D) / len(D))


def signs(v):
    """each of the two signs of doubt alone, and where the errors are (signs_read.py): keys sg.{model}.{delta|room|both}.…, sg.{model}.runs.{none|delta|room|both}.…"""
    for m, x in (optional("processors", "signs_read.json") or {}).items():
        k = "sg.%s." % m
        v[k + "released"], v[k + "strong"] = x["released"], x["strong"]
        for name, s in (("delta only", "delta."), ("room only", "room."), ("both", "both.")):
            q = x[name]
            v[k + s + "ratio"], v[k + s + "lo"], v[k + s + "hi"] = q["ratio"]
            v[k + s + "share"], v[k + s + "errors"], v[k + s + "doubt"] = q["share"], q["errors"], q["runs in doubt"]
        for name, s in (("no sign", "none"), ("only delta", "delta"), ("only room", "room"), ("both signs", "both")):
            q = x["runs with " + name]
            for a in ("runs", "released", "strong"):
                v[k + "runs.%s.%s" % (s, a)], v[k + "runs.%s.%s.part" % (s, a)] = q[a], q[a] / x[a]
        for a in ("runs", "released", "strong"):
            v[k + "runs.any.%s.part" % a] = 1 - v[k + "runs.none.%s.part" % a]
        v["sg.extra." + m] = v[k + "both.share"] - v[k + "delta.share"]                      # what the second sign costs, share of the events


def best_decoders(v):
    """whole runs with a round in doubt go to the best published decoders (front_doubt.py): fd.{fast|accurate|fast7}[.dX.cY].{decoder}.…; where the errors cross (cross_read.py): cr.…"""
    x = optional("processors", "front_doubt.json")
    if x:
        w, acc = x["willow"], all_runs()
        v["fd0.accurate.harmony.g15"], v["fd0.accurate.harmony.g15.lo"], v["fd0.accurate.harmony.g15.hi"] = w["pooled"]["accurate, all"]["harmony_rl"]["G15"]["ratio"]      # its first 300,000 runs
        if acc:
            w["pooled"]["accurate, all"], w["pooled"]["accurate, d = 7, 10, 30, 50"] = acc["front"]["all"], acc["front"]["d = 7, 10, 30, 50"]
            w["groups"].update({"accurate " + k: q for k, q in acc["front"].items() if re.fullmatch(r"d\d+ c\d+", k)})
        L = x.get("long") or {}                                                      # longer experiments, tests FT4 and FT5
        for dec, q in ((x.get("sycamore") or {}).get("pooled") or {}).get("fast, d = 5, 5 to 25", {}).items():      # the processor of 2022, test FT3
            if isinstance(q, dict):
                for rule in ("G10", "G15"):
                    z = "fd.fastS.%s.%s." % (dec, rule.lower())
                    v[z + "ratio"], v[z + "lo"], v[z + "hi"] = q[rule]["ratio"]
                    v[z + "handed"], v[z + "share"], v[z + "alone"], v[z + "errors"] = q[rule]["runs handed on"], q[rule]["share"], q["alone"], q[rule]["errors"]
        for name, g in [z for y in (w, L) for part in ("groups", "pooled") for z in y.get(part, {}).items()]:
            k = {"fast, all": "fd.fast.", "accurate, all": "fd.accurate.", "fast, d = 7, 10, 30, 50": "fd.fast7.", "accurate, d = 7, 10, 30, 50": "fd.accurate7.", "fast, long": "fd.fastL."}.get(name) or "fd.%s.%s.%s." % tuple(name.split())
            v[k + "runs"] = g["runs"]
            for dec, q in g.items():
                if not isinstance(q, dict):
                    continue
                s = k + dec.replace("_rl", "") + "."
                v[s + "alone"] = q["alone"]
                for g1, a in q.get("matching first", {}).items():                     # control: plain matching in the place of the network
                    z = s + "first." + {"same number": "same"}.get(g1, g1.lower()) + "."
                    v[z + "ratio"], v[z + "lo"], v[z + "hi"], v[z + "handed"], v[z + "errors"] = *a["ratio"], a["runs handed on"], a["errors"]
                    v[z + "more"], v[z + "less"] = a["ratio"][0] - 1, 1 - a["ratio"][0]
                for rule, a in q.items():
                    if rule == "matching first":
                        continue
                    if isinstance(a, dict):
                        z = s + {"G10 with the last check": "check"}.get(rule, rule.lower()) + "."
                        v[z + "more"], v[z + "less"] = a["ratio"][0] - 1, 1 - a["ratio"][0]
                        v[z + "ratio"], v[z + "lo"], v[z + "hi"] = a["ratio"]
                        v[z + "errors"], v[z + "handed"], v[z + "kept"], v[z + "share"] = a["errors"], a["runs handed on"], 1 - a["runs handed on"], a["share"]
                        if "calm" in a:
                            v[z + "calm.released"], v[z + "calm.alone"], v[z + "calm.ratio"] = a["calm"]["errors"], a["calm"]["alone"], a["calm"]["ratio"][0] if a["calm"]["ratio"] else None
    y = optional("processors", "cross_read.json")
    if y:
        for name, k in (("fast, all", "cr.fast."), ("fast, libra", "cr.fast7."), ("accurate, all", "cr.accurate."), ("accurate, d = 7", "cr.accurate7."), ("accurate, libra", "cr.accurateL.")):
            if name not in y:
                continue
            g = y[name]
            v[k + "runs"] = g["runs"]
            for dec, c in g["crossing"].items():
                v[k + dec], v[k + dec + ".lo"], v[k + dec + ".hi"] = c["at"], c["from"], c["to"]
            for i, b in enumerate(g["bins"]):
                for dec in g["crossing"]:
                    v["%s%s.b%d" % (k, dec, i)] = b["released"] / b[dec]
            for dec, c in g["rule"].items():                                         # the whole curve: runs handed on against errors, network first and matching first
                for y1 in c["points"]:
                    v["%srule.%s.g%d.ratio" % (k, dec, y1["G"])], v["%srule.%s.g%d.handed" % (k, dec, y1["G"])] = y1["ratio"], y1["handed on"]
                for y1 in g["matching first"]["rule"][dec]:
                    v["%sfirst.%s.g%g.ratio" % (k, dec, y1["G"])], v["%sfirst.%s.g%g.handed" % (k, dec, y1["G"])] = y1["ratio"], y1["handed on"]
                v["%sfirst.%s.least" % (k, dec)] = min(y1["ratio"] for y1 in g["matching first"]["rule"][dec])
                v["%sfirst.%s.least.less" % (k, dec)] = 1 - v["%sfirst.%s.least" % (k, dec)]
            far = [b for b in g["bins"] if b["from"] >= 0.599]
            v[k + "far.part"] = sum(b["runs"] for b in far) / g["runs"]
            for a in ["runs", "released"] + list(g["crossing"]):
                v[k + "far." + a] = sum(b[a] for b in far)
        for a in ("rounds", "whole"):
            v["cr.zone.%s.ratio" % a], v["cr.zone.%s.lo" % a], v["cr.zone.%s.hi" % a] = y["zone"][a]["ratio"]
            v["cr.zone.%s.errors" % a], v["cr.zone.strong"] = y["zone"][a]["errors"], y["zone"][a]["alone"]
        v["cr.zone.runs"], v["cr.zone.doubt"] = y["zone"]["runs"], y["zone"]["in doubt"]
        q = y["simulated, all"]
        v["cr.sim"], v["cr.sim.lo"], v["cr.sim.hi"], v["cr.sim.runs"] = q["crossing"]["at"], q["crossing"]["from"], q["crossing"]["to"], q["runs"]
        for name, g in y["simulated"].items():
            k = "cr.%s" % name.replace(" ", ".")
            v[k], v[k + ".lo"], v[k + ".hi"], v[k + ".runs"], v[k + ".D"] = g["crossing"]["at"], g["crossing"]["from"], g["crossing"]["to"], g["runs"], g["D"]
            for i, b in enumerate(g["wide"]):
                if b["library"]:
                    v["%s.w%d" % (k, i)] = b["released"] / b["library"]
            for G, a in g["whole runs"].items():
                v["%s.whole%s" % (k, G)] = a["errors"] / max(1, g["library"])


def check_alone(v):
    """the leftovers with the last check; the runs handed on to an ensemble, as a share of runs and of events; all large simulated settings together (check_alone.py, last critical reading): keys ca.{net}[.dX.cY].…, ca.hand.{all|libra}.gG.{runs|events}, ca.large.{r35|a35|r50|a50}.…"""
    x = optional("processors", "check_alone.json")
    if not x:
        return
    for m in ("fast", "accurate"):
        for g, q in x[m].items():
            k = "ca.%s." % m if g == "all" else "ca.%s.%s." % (m, g.replace(" ", "."))
            v[k + "runs"], v[k + "strong"], v[k + "errors"], v[k + "share"], v[k + "fail"] = q["runs"], q["strong"], q["errors"], q["share"], q["runs that fail the check"]
            v[k + "once"] = q["share, each event once"]
            v[k + "ratio"], v[k + "lo"], v[k + "hi"] = q["ratio"]
    for g, q in x["handed on"].items():
        k = "ca.hand.%s." % g.replace(" ", ".")
        v[k + "of"], v[k + "runs"], v[k + "events"] = q["runs"], q["handed on, runs"], q["handed on, events"]
    v["ca.wide.change"] = v["cl.fast.ratio"] - v["cl0.fast.ratio"]                      # the wider definition of delta_t against Eq. (1), Fast
    for g, q in x["larger codes, first runs"].items():
        rule, how = g.split()
        k = "ca.large.%s%s." % ("r" if how == "rounds" else "a", rule[4:6])
        v[k + "errors"], v[k + "strong"], (v[k + "ratio"], v[k + "lo"], v[k + "hi"]) = q["errors"], q["strong"], q["ratio"]


def long_sims(v):
    """simulated computations of 3d rounds, zones of four rounds and of (d-1)/2 rounds on each side (long_read.py, log 434): keys ls.dX.{left|r35|w35|a35|r50|w50|a50}.…, r: four rounds, w: (d-1)/2 rounds, a: whole runs in doubt"""
    x = optional("processors", "long_read.json")
    for name, g in (x or {"groups": {}})["groups"].items():
        d, T = name.split()
        k = "ls.%s." % d
        v[k + "rounds"], v[k + "runs"], v[k + "strong"], v[k + "plain"], wide = int(T[1:]), g["runs"], g["strong"], g["plain"], (int(d[1:]) - 1) // 2
        v[k + "zone"] = wide
        for a, q in [("left", g["leftovers"])] + [("%s%d" % (b, G), g["rules"][r % G]) for G in (35, 50) for b, r in (("r", "safe%d_4"), ("w", "safe%%d_%d" % wide), ("a", "whole %d"))]:
            v[k + a + ".errors"], v[k + a + ".share"] = q["errors"], q["share"]
            v[k + a + ".ratio"], v[k + a + ".lo"], v[k + a + ".hi"] = q["ratio"]
            v[k + a + ".less"], v[k + a + ".more"] = 1 - q["ratio"][0], q["ratio"][0] - 1
            if "runs in doubt" in q:
                v[k + a + ".doubt"] = q["runs in doubt"]
        for G in (35, 50):
            q = g["wide against four, %d" % G]
            v[k + "w%d.p" % G], v[k + "w%d.wide" % G], v[k + "w%d.four" % G] = q["p, one-sided"], q["wide alone wrong"], q["four alone wrong"]


def last_check(v):
    """the last check made round by round (last_read.py, log 436): keys lc.{pool|late|long|dX.cY}.{before|whole|local|local16|local0}.…; and the network's own confidence as the sign (own_read.py, log 435): own.…"""
    x = optional("processors", "last_read.json")
    if x:
        sets = [("lc.%s." % k.replace(" ", "."), g) for k, g in x["groups"].items()] + [(k, x[n]) for n, k in (("pooled", "lc.pool."), ("d7 c30 and c50", "lc.late."), ("long", "lc.long.")) if n in x]
        for k, g in sets:
            v[k + "runs"], v[k + "strong"], v[k + "fails"], v[k + "fails.part"] = g["runs"], g["strong"], g["first check fails"], g["first check fails"] / g["runs"]
            v[k + "never"], v[k + "eight"], v[k + "beyond"] = g["fails, and no room with all events either"], g["fails, room with half-width 8"], g["room only beyond 8"]
            v[k + "never.part"] = v[k + "never"] / g["runs"]
            v[k + "never.of.fails"], v[k + "handed.whole"] = g["fails, and no room with all events either"] / max(1, g["first check fails"]), g["runs given whole by the check of the run"] / g["runs"]
            for n, a in (("before", "before"), ("whole run", "whole"), ("local 8", "local"), ("local 16", "local16"), ("local 0", "local0")):
                r = g["against strong"][n]
                v[k + a + ".errors"], v[k + a + ".share"] = r["errors"], g["share"][n]
                v[k + a + ".ratio"], v[k + a + ".lo"], v[k + a + ".hi"] = r["ratio"]
                v[k + a + ".less"], v[k + a + ".more"] = 1 - r["ratio"][0], r["ratio"][0] - 1
                if n != "before":
                    v[k + a + ".added"] = g["added"][n]
                if n + ", sum" in g["share"]:
                    v[k + a + ".sum"] = g["share"][n + ", sum"]
        for t, q in x["tests"].items():
            if "ratio" in q and not isinstance(q["ratio"], list):
                v["lc.test.%s" % t] = q["ratio"]
        if "PR1" in x["tests"]:
            v["lc.exact"], v["lc.stored"], v["lc.exact.runs"] = (x["tests"]["PR1"][a] for a in ("exact place", "stored", "runs"))
    for pre, name in (("own.", "own_read.json"), ("owa.", "own_read_accurate.json")):        # Fast, Accurate
        y = optional("processors", name)
        if not y or not y["pooled"]:
            continue
        for group, g in [("", y["pooled"])] + [(k.replace(" ", ".") + ".", x1) for k, x1 in y["groups"].items()]:
            v[pre + group + "runs"], v[pre + group + "handed"] = g["runs"], g["handed on"]
            for n in ["doubts"] + [a for a in g if a.split("_")[0] in ("lost", "least", "wrong", "on")]:
                k, q = pre + group + "%s." % n.replace("_", "."), g[n]
                v[k + "errors"], (v[k + "ratio"], v[k + "lo"], v[k + "hi"]) = q["errors"], q["ratio"]
                v[k + "more"], v[k + "less"] = q["ratio"][0] - 1, 1 - q["ratio"][0]
                if "against the doubts" in q:
                    v[k + "p"], v[k + "both"] = q["against the doubts"]["one-sided p"], q["in both"]
                    v[k + "kept.wrong"], v[k + "kept.wrong.doubt"] = q["kept and wrong"]["runs"], q["kept and wrong"]["with a doubt"] / max(1, q["kept and wrong"]["runs"])
        g = y["pooled"]
        v[pre + "best"] = y["guesses"]["OG2"]["ratio"][0]
        for x1, line in g["other shares"].items():
            for n, q in line.items():
                v[pre + "at%s.%s" % (x1, n.replace("_", ".").replace(" ", "."))] = q["ratio"][0]
        v[pre + "least"] = min(line["lost_own"]["ratio"][0] for line in g["other shares"].values())
        v[pre + "least.any"] = min(q["ratio"][0] for line in g["other shares"].values() for n, q in line.items() if n != "delta alone")     # the best of the eight numbers at the best share


def fast_signs(v):
    """what the rule costs behind the network if the signs come from tables of distances (time_signs.py): keys tm.{d7.c10|d7.c30|sim.d9 ...}.…, tm.all.{min|max}, tm.signs.{min|max};
    tc.…: a first version of the program on a machine of the cloud (law-time-1), tc.sim.d13.p0.3 for the lower noise; te.…: the final program there, more runs (law-time-2)"""
    signs_timed(v, optional("processors", "time_signs.json"), "tm.")
    signs_timed(v, optional("runs", "output", "law-time-1", "time1_time_signs.json"), "tc.")
    signs_timed(v, optional("runs", "output", "law-time-2", "time2_time_signs.json"), "te.")
    if "tm.runs" in v and "te.runs" in v:                                                # both machines together: tb.…
        for q in ("runs", "marks", "missed", "more", "open", "checks.apart"):
            v["tb." + q] = v["tm." + q] + v["te." + q]
        for q in ("all", "signs", "again", "check", "left"):
            v["tb.%s.min" % q], v["tb.%s.max" % q] = min(v["tm.%s.min" % q], v["te.%s.min" % q]), max(v["tm.%s.max" % q], v["te.%s.max" % q])


def signs_timed(v, x, pre):
    if not x:
        return
    ks, sums = [], {}
    for g in x["runs"]:
        a = g["source"].split(":")
        k = pre + ("sim.d%d.%s" % (g["d"], "" if pre + "sim.d%d." % g["d"] not in ks else "p%g." % (100 * float(a[4]))) if a[0] == "sim" else "d%d.c%s." % (g["d"], a[2]))
        ks.append(k)
        u, c = g["in units of the strong matching"], g["control"]
        for q in ("left", "delta", "whole", "room", "again", "check"):
            v[k + q] = u[q]
        v[k + "runs"], v[k + "doubt"], v[k + "needed"], v[k + "micro"] = g["runs"], g["runs in doubt"], g["runs in which delta was needed"], 1e6 * g["seconds per run"]["strong"]
        if a[0] == "sim":
            v[k + "round"] = v[k + "micro"] / float(a[2])                                # microseconds of the strong decoder per round
        v[k + "signs"], v[k + "all"], v[k + "saved"], v[k + "events"], v[k + "leftovers"] = g["signs"], g["everything behind the network"], 1 - g["everything behind the network"], g["events per run"], g["leftovers per run"]
        for q, z in (("runs", g["runs"]), ("marks", c["rounds marked by the slow programs"]), ("missed", c["missed by the fast ones"]), ("more", c["marked by one only"] - c["missed by the fast ones"]),
                     ("runs.more", c["runs with other marks"]), ("open", c["runs whose sweep did not end"]), ("checks.apart", c["last check: runs that differ"]), ("other", c["runs with another correction"])):
            sums[q] = sums.get(q, 0) + z
    v[pre + "tables.max"], v[pre + "pairs.max"] = max(g["seconds for the tables"] for g in x["runs"]), max(g["checks"] for g in x["runs"]) ** 2 / 1e6      # seconds; millions of pairs of detectors
    for q, a in (("all", "all"), ("signs", "signs"), ("again", "again"), ("check", "check"), ("left", "left")):
        z = [v[k + a] for k in ks]
        v["%s%s.min" % (pre, q)], v["%s%s.max" % (pre, q)] = min(z), max(z)
    for q, z in sums.items():
        v[pre + q] = z


def by_hand(v):
    """a first stage written by hand, no network (by_hand.py, by_hand_read.py, log 439): keys bh.{d5.p2|d5.p4|d7.p4 ...|pool}.{left|doubts}.…"""
    x = optional("processors", "by_hand.json")
    if not x:
        return
    for k, g in list(x["settings"].items()) + [("pool", x["pooled"])]:
        k = "bh.%s." % k
        v[k + "runs"], v[k + "strong"], v[k + "other"] = g["runs"], g["strong"], g["other answer"]
        for a in ("left", "doubts"):
            r = g[a]["ratio"] if isinstance(g[a], dict) else g[a]
            v[k + a], v[k + a + ".lo"], v[k + a + ".hi"], v[k + a + ".more"] = r[0], r[1], r[2], r[0] - 1
            if isinstance(g[a], dict):
                v[k + a + ".errors"], v[k + a + ".share"] = g[a]["errors"], g["share"][a]
        if "asked" in g:
            v[k + "asked"], v[k + "failed"] = g["asked"], g["failed check"]
    for a in ("left", "doubts"):
        z = [v["bh.%s.%s" % (k, a)] for k, g in x["settings"].items() if g["p"] == 0.004]
        v["bh.%s.min" % a], v["bh.%s.max" % a] = min(z), max(z)
        z = [v["bh.%s.%s.share" % (k, a)] for k, g in x["settings"].items() if g["p"] == 0.004]
        v["bh.%s.share.min" % a], v["bh.%s.share.max" % a] = min(z), max(z)


def two_programs(v):
    """the rule written twice, compared run by run on simulated runs with Fast (two_programs.py, log 440): keys pp.{runs|marked|missed|more|answers|checks|leftovers}"""
    x = optional("processors", "two_programs.json")
    if not x:
        return
    s = lambda k: sum(q[k] for q in x)                                                                              # noqa: E731
    v["pp.runs"], v["pp.marked"], v["pp.missed"], v["pp.answers"], v["pp.checks"], v["pp.leftovers"] = s("runs"), s("rounds in doubt"), s("missed by the new one"), s("other answer"), s("other outcome of the last check"), s("other leftovers")
    v["pp.more"], v["pp.missed.same"] = s("in one only") - s("missed by the new one"), s("with the same explanation: rounds missed")


def window_tests(v):
    """the tests and expectations of log entry 262, windows in simulated noise (reopen_win_read.py on all jobs): keys wn.…"""
    x = optional("processors", "reopen_win_read_all.json")
    if not x:
        return
    T = {k: q["value"] for k, q in x["tests"].items()}
    for k in ("W1", "W2", "W11"):
        v["wn." + k], v["wn.%s.lo" % k], v["wn.%s.hi" % k] = T[k]
    v["wn.W10"], v["wn.W10.lo"], v["wn.W10.hi"] = T["W10"]["test"]
    for a, k in (("costly", "costly win35_4 / costly"), ("costly/strong", "costly / strong")):
        v["wn.W8." + a], v["wn.W8.%s.lo" % a], v["wn.W8.%s.hi" % a] = T["W8"][k]
    for k in ("W3", "W4", "W7", "W13"):
        for s, y in T[k].items():
            v["wn.%s.%s" % (k, s.replace(" p0.00", ".p0."))] = y
        v["wn.%s.min" % k], v["wn.%s.max" % k] = min(T[k].values()), max(T[k].values())
    for s, y in T["W5"].items():
        for a, z in y.items():
            v["wn.W5.%s.%s" % (s.replace(" p0.00", ".p0."), a)] = z
    y = T["W6"]["win35_4/strong d9"] + T["W6"]["d13"]
    v["wn.W6.win.d9.max"], v["wn.W6.win.d9.min"], v["wn.W6.win.d13"], v["wn.W6.win.min"], v["wn.W6.win.max"] = max(y[:3]), min(y[:3]), y[3], min(y), max(y)
    v["wn.W6.safe.min"], v["wn.W6.safe.max"] = min(T["W6"]["safe35_4/strong d9"]), max(T["W6"]["safe35_4/strong d9"])
    for d, y in T["W12"].items():
        v["wn.W12.d" + d] = y


def frames(v):
    """the released network on the processor with c and with c + 1 layers of events, against the published outcomes (frame_read.py)"""
    x = optional("processors", "frame_read.json")
    for name, q in (x or {"pooled": {}})["pooled"].items():
        k = "frame.%s." % name.replace("_", ".")
        v[k + "shots"], v[k + "experiments"] = q["shots"], q["experiments"]
        for a, y in q["errors"].items():
            v[k + a] = y
        v[k + "released_c1/plain_c1"] = q["errors"]["released_c1"] / q["errors"]["plain_c1"]
        if "published_errors" in q:
            v[k + "published"], v[k + "same"], v[k + "same_least"] = q["published_errors"], q["same_outcome_c"], q["same_outcome_c_least"]
            v[k + "different"] = round((1 - q["same_outcome_c"]) * q["shots"])
            v[k + "published/released_c1"] = q["published_errors"] / q["errors"]["released_c1"]
    if x:
        P = [q for q in x["pooled"].values() if "published_errors" in q]
        v["frame.shots"], v["frame.different"] = sum(q["shots"] for q in P), sum(round((1 - q["same_outcome_c"]) * q["shots"]) for q in P)
        v["frame.same"], v["frame.experiments"] = 1 - v["frame.different"] / v["frame.shots"], sum(q["experiments"] for q in P)


def margins(v):
    """the rule with proof and margin 3 on records that had not been looked at when the margin was fixed (margin_read.py)"""
    x = optional("processors", "margin_read.json")
    if not x:
        return
    ratios, worst, shots = {}, {}, 0
    for tab in ("pooled", "fine"):
        for name, r in x[tab].items():
            p = name.split("|")
            k = "mar.%s.d%s." % (p[0].replace("uniform 0.", "u").replace(" ", "_"), p[1]) + ("c%s." % p[2] if tab == "fine" else "")
            m = r["matching_errors"]
            v[k + "shots"], v[k + "matching"], v[k + "both"], v[k + "worst"], v[k + "best"] = r["shots"], m, r["both_proven"], r["best_worst"]["3"][1], r["best_worst"]["3"][0]
            v[k + "worst.proof"], v[k + "worst/matching"] = r["best_worst"]["inf"][1], r["best_worst"]["3"][1] / m if m else float("nan")
            for a, y in r["other_matchings"].items():
                v[k + a] = y
            for a, q in r["decoders"].items():
                a = a.replace(" ", "_")
                if a in ("matching", "shots", "both", "worst", "best"):             # a published decoder of that name (the authors' matching of 2022) must not hide our own count
                    a = "their_" + a
                v[k + a], v[k + a + ".shots"], v[k + a + ".proof"], v[k + a + ".g3"] = q["errors"], q["shots"], q["none"]["errors"], q["margin"]["errors"]
                v[k + a + ".g3/alone"], v[k + a + ".g3.half"], v[k + a + ".g3.kept"] = q["margin"]["ratio"], q["margin"]["half_width"], q["margin"]["kept"]
                v[k + a + ".proof.kept"] = q["none"]["kept"]
                if tab == "pooled" and not a.startswith(("broken", "released")) and not p[0].startswith("uniform"):
                    ratios[(p[0], p[1], a)] = q["margin"]["ratio"]
            if tab == "pooled" and not p[0].startswith("uniform"):
                shots += r["shots"]
                if m >= 100:
                    worst[(p[0], p[1])] = r["best_worst"]["3"][1] / m
    v["mar.shots"], v["mar.cells"], v["mar.ratio.min"], v["mar.ratio.max"] = shots, len(ratios), min(ratios.values()), max(ratios.values())
    cell = re.compile(r"mar\.willow\.d(\d)\.c(\d+)\.(\w+)\.g3/alone$")                       # the processor of 2024 at the cycles on which the rule was not fixed
    q = {}
    for k in list(v):
        m = cell.match(k)
        if m and not m.group(3).startswith(("broken", "released")):
            q[k] = v[k]
    if q:
        v["mar.cycles.ratio.min"], v["mar.cycles.ratio.max"] = min(q.values()), max(q.values())
        top = max(q, key=q.get)
        v["mar.cycles.top"] = top.split(".")[4]
        b = [v[k] / float(v[k[:-len("g3")].rsplit(".", 2)[0] + ".matching"]) for k in v if re.match(r"mar\.willow\.d\d\.c\d+\.broken_\w+\.g3$", k)]
        v["mar.cycles.broken.min"], v["mar.cycles.broken.max"] = min(b), max(b)
        v["mar.cycles.broken.alone.max"] = max(v[k[:-len(".g3")]] / float(v[k[:-len("g3")].rsplit(".", 2)[0] + ".matching"]) for k in v if re.match(r"mar\.willow\.d\d\.c\d+\.broken_\w+\.g3$", k))
        w = [v[k] for k in v if re.match(r"mar\.willow\.d\d\.c\d+\.worst/matching$", k)]
        if w:
            v["mar.cycles.worst.min"], v["mar.cycles.worst.max"] = min(w), max(w)
        v["mar.cycles.shots"] = sum(v[k] for k in v if re.match(r"mar\.willow\.d\d\.shots$", k))
    three = ("syc", "dyn", "ibm", "ibm stability")                               # the three public records of other processors and circuits
    r3 = [y for (a, d, n), y in ratios.items() if a in three]
    w3 = [y for (a, d), y in worst.items() if a in three]
    if r3:
        v["mar.records.shots"] = sum(r["shots"] for name, r in x["pooled"].items() if name.split("|")[0] in three)
        v["mar.records.ratio.min"], v["mar.records.ratio.max"], v["mar.records.worst.min"], v["mar.records.worst.max"] = min(r3), max(r3), min(w3), max(w3)
    v["mar.stopped"], v["mar.files"] = len(x["stopped"]), len(x["files"]) if isinstance(x["files"], list) else x["files"]
    for e, q in x.get("per_round_ibm", {}).items():
        v["mar.ibm.per_round.%s.shot" % e], v["mar.ibm.per_round.%s.their" % e] = q["matching with the weights of the shot"], q["their matching"]
    v["mar.improved"] = sum(r < 1 for r in ratios.values())
    v["mar.worst.min"], v["mar.worst.max"] = min(worst.values()), max(worst.values())


def dist(v):
    """uniform noise of 0.6 per cent up to distance 21: the released pipeline, its own proofs, and the rule with weights of the shot (dist_read.py)"""
    x = optional("processors", "dist_read.json")
    for d, r in (x or {"distances": {}})["distances"].items():
        k = "dist.d%s." % d
        v[k + "shots"], v[k + "own_proof"], v[k + "certified"] = r["shots"], r["own_proof"], r["certified"]
        N = {"own proof, else matching": "own", "any witness, else matching": "any", "matching, weights of the shot": "shot", "guard, weights of the shot": "guard", "guard and margin 3, weights of the shot": "g3"}
        for a, y in r["errors"].items():
            v[k + N.get(a, a)] = y
        for a, y in r["against_released"].items():
            if y:
                v[k + N.get(a, a) + "/released"], v[k + N.get(a, a) + "/released.lo"], v[k + N.get(a, a) + "/released.hi"] = y[:3]
        s = r.get("weights_of_the_shot")
        if s:
            v[k + "w.shots"], v[k + "w.released"], v[k + "w.both"], v[k + "w.worst"], v[k + "w.kept"] = s["shots"], s["released"], s["both_proven"], s["ends_margin"][1], s["kept_margin"]
            for a, y in s["errors"].items():
                v[k + "w." + N[a]] = y
            for a, y in s["against_released"].items():
                if y:
                    v[k + "w." + N[a] + "/released"], v[k + "w." + N[a] + "/released.lo"], v[k + "w." + N[a] + "/released.hi"] = y[:3]


def syc(v):
    """the released network on the processor of 2022 (syc_read.py)"""
    x = optional("processors", "syc_read.json")
    N = {"own proof, else matching": "own", "any witness, else matching": "any", "matching, weights of the shot": "shot", "guard, weights of the shot": "guard", "guard and margin 3, weights of the shot": "g3"}
    for d, r in (x or {"distances": {}})["distances"].items():
        k = "syc.d%s." % d
        v[k + "shots"] = r["shots"]
        v[k + "released/plain"], v[k + "released/plain.lo"], v[k + "released/plain.hi"] = r["released_against_plain"]
        for a, y in r["errors"].items():
            v[k + N.get(a, a).replace("published ", "pub_")] = y
        for a, y in r["against_released"].items():
            if y:
                v[k + N.get(a, a).replace("published ", "pub_") + "/released"] = y[0]
        for a, y in r["per_round_percent"].items():
            if y is not None:
                v[k + N.get(a, a).replace("published ", "pub_") + ".rate"] = y
        if "shot" in [N.get(a) for a in r["errors"]]:
            v[k + "g3/shot"] = v[k + "g3"] / v[k + "shot"]
    if x and {"3", "5"} <= set(x["distances"]):
        v["syc.shots"], v["syc.d5/d3.rate"] = v["syc.d3.shots"] + v["syc.d5.shots"], v["syc.d5.released.rate"] / v["syc.d3.released.rate"]


def trained(v):
    """networks that another group trained on data of the processors, alone and behind the rule (trained_read.py)"""
    x = optional("processors", "trained_read.json")
    for name, r in (x or {"pools": {}})["pools"].items():
        p = [a.strip() for a in name.split(",")]
        if p[-1] != "all rounds" and not re.fullmatch(r"\d+ rounds", p[-1]):
            continue
        k = "tr.%s." % ".".join([a.replace("=", "").replace(" ", "_") for a in p[:-1]] + ([] if p[-1] == "all rounds" else ["c" + p[-1].split()[0]]))
        v[k + "shots"], v[k + "runs"], v[k + "network"], v[k + "matching"] = r["shots"], r["runs"], r["errors"], r["matching"]
        v[k + "g3"], v[k + "proof"], v[k + "network/matching"] = r["rule"]["errors"], r["no_margin"]["errors"], r["errors"] / max(r["matching"], 1)
        v[k + "g3/alone"], v[k + "g3/alone.lo"], v[k + "g3/alone.hi"] = r["rule"]["ratio"]
        v[k + "g3/matching"] = r["rule"]["errors"] / max(r["matching"], 1)
    for m in sorted({r["model"] for r in (x or {"rows": []})["rows"] if r["kind"] == "simulation"}):      # networks trained on simulated circuits, given the data of the processor
        q = [r for r in x["rows"] if r["model"] == m and r["kind"] == "simulation"]
        e, a, g = (sum(y(r) for r in q) for y in (lambda r: r["errors"], lambda r: r["matching"], lambda r: r["rule"]["errors"]))
        v["tr.sim.%s.network/matching" % m], v["tr.sim.%s.g3/matching" % m], v["tr.sim.%s.shots" % m] = e / max(a, 1), g / max(a, 1), sum(r["shots"] for r in q)
    f = [m for m in ("memory_d3", "memory_d5", "memory_d7") if "tr.sim.%s.shots" % m in v]
    if f:                                                                                                            # trained on circuits of another shape
        for a in ("network", "g3"):
            y = [v["tr.sim.%s.%s/matching" % (m, a)] for m in f]
            v["tr.other_circuit.%s/matching.min" % a], v["tr.other_circuit.%s/matching.max" % a] = min(y), max(y)
    for d in (3, 5):                                                                                                 # 13 cycles: the own patch against another patch of the processor of 2024
        if "tr.willow.moved.d%d.c13.network" % d in v and "tr.willow.own.d%d.c13.network" % d in v:
            o, w = v["tr.willow.own.d%d.c13.network" % d] / float(v["tr.willow.own.d%d.c13.shots" % d]), v["tr.willow.moved.d%d.c13.shots" % d]
            n, g = v["tr.willow.moved.d%d.c13.network" % d], v["tr.willow.moved.d%d.c13.g3" % d]
            v["tr.moved/own.d%d" % d], v["tr.wonback.d%d" % d] = n / (o * w), (n - g) / (n - o * w)


def one_pass(v):
    """an ensemble of matchings of our own: how many matchings one pass of a network replaces, and what it adds to the ensemble (ensemble_read.py)"""
    x = optional("processors", "ensemble_read.json")
    if not x:
        return
    v["pass.sigma"] = x["sigma"]
    for g, q in x["sets"].items():
        k = "pass.%s." % g.replace("_", ".")
        v[k + "shots"], v[k + "members"] = q["shots"], q["members"]
        for a, y in q["errors"].items():
            v[k + a] = y
            v[k + a + "/matching"] = y / q["errors"]["matching"]
        for a, y in q["e"].items():
            v[k + "e%s" % a] = y
        for net in ("fast", "acc"):
            if net not in q:
                continue
            t, n = q[net], k + net + "."
            for a in ("shots", "alone", "matching", "ensemble", "harmony", "worth"):
                v[n + a] = t[a]
            for a, y in t["e"].items():
                v[n + "e%s" % a] = y[0]
            for a, b in (("second", "second opinion of matching"), ("both", "second opinion of the ensemble"), ("control", "control: matching in place of the network")):
                y = t[b]
                v[n + a], v[n + a + ".p"], v[n + a + ".repaired"], v[n + a + ".spoiled"] = y["after"], y["p"], y["repaired"], y["spoiled"]
                v[n + a + ".ratio"], v[n + a + ".lo"], v[n + a + ".hi"] = y["ratio"]
            for a in ("matching", "ensemble"):
                y = t["fit with " + a]
                if y:
                    v[n + "vote." + a], v[n + "vote.%s.se" % a], v[n + "vote.%s.z" % a] = y["vote"][0], y["vote"][1], y["vote"][0] / y["vote"][1]
    for a, y in x["tests"].items():
        v["pass.%s" % a], v["pass.%s.before" % a], v["pass.%s.p" % a] = y["after"], y["before"], y["p"]
        v["pass.%s.ratio" % a], v["pass.%s.lo" % a], v["pass.%s.hi" % a] = y["ratio"]


def front_windows(v):
    """the released network in front, the strong matching only in windows around a doubt: processor of 2024 (reopen_device_read.py) and simulation (reopen_win_read.py)"""
    x = optional("processors", "reopen_device_read.json")
    if x:
        for g, r in x["groups"].items():
            for a, y in r["errors"].items():
                v["redev.%s.%s" % (g, a)] = y
            for a, y in r["work"].items():
                v["redev.%s.%s.work" % (g, a)] = y
            v["redev.%s.shots" % g] = r["shots"]
        for t, y in x["scores"].items():
            if t.startswith(("DT1", "DT2")):
                a = json.loads(y["numbers"])
                k = "redev." + t.split()[0]
                v[k], v[k + ".lo"], v[k + ".hi"] = a
                v[k + ".gain"], v[k + ".gain.lo"], v[k + ".gain.hi"] = 1 - a[0], 1 - a[2], 1 - a[1]
        five = [g for g in x["groups"] if g != "fast_d3_c13"]
        w = [v["redev.%s.safe10_4.work" % g] for g in five]
        v["redev.work.min"], v["redev.work.max"], v["redev.saved.min"], v["redev.saved.max"] = min(w), max(w), 1 - max(w), 1 - min(w)
        v["redev.shots5"] = sum(v["redev.%s.shots" % g] for g in five)
        t = x["tests"]["safe10_4"]                                                   # the runs of the test alone; the others served to choose a rule
        v["redev.test.shots"], v["redev.test.errors"], v["redev.test.strong"] = sum(r["shots"] for r in t["groups"].values()), t["errors"], t["strong"]
        w = [r["work"] for r in t["groups"].values()]
        v["redev.test.work.min"], v["redev.test.work.max"] = min(w), max(w)
    x = optional("processors", "reopen_device_read_all.json")                     # the larger network in front, the rule named before
    if x:
        t = x["tests"]["accurate"]
        v["redev.acc"], v["redev.acc.lo"], v["redev.acc.hi"] = t["ratio"]
        v["redev.acc.errors"], v["redev.acc.strong"], v["redev.acc.p"] = t["errors"], t["strong"], t["p"]
        v["redev.acc.shots"] = sum(r["shots"] for r in t["groups"].values())
        w = [r["work"] for r in t["groups"].values()]
        v["redev.acc.work.min"], v["redev.acc.work.max"] = min(w), max(w)
    x = optional("processors", "reopen_win_read.json")
    if x:
        for t, y in x["tests"].items():
            if t in ("W1", "W2"):
                z = y["value"] if isinstance(y, dict) and "value" in y else y
                z = json.loads(z) if isinstance(z, str) else z
                if isinstance(z, list):
                    v["win." + t], v["win.%s.lo" % t], v["win.%s.hi" % t] = z[:3]


def whole_shots(v):
    """the released network in front, correlated matching for the whole shot in doubt: simulation, d = 9 to 21, rule chosen on other blocks (reopen_read.py)"""
    x = optional("processors", "reopen_read.json")
    if not x:
        return
    p, S = x["test"]["pooled"], x["test"]["settings"]
    v["whole.ratio"], v["whole.lo"], v["whole.hi"] = p["ratio"]
    v["whole.p"], v["whole.strong"], v["whole.rule"], v["whole.g"] = p["p"], p["strong"], sum(r["rule"] for r in S.values()), x["chosen"]["g"]
    v["whole.shots"], v["whole.settings"], v["whole.released"] = sum(r["shots"] for r in S.values()), len(S), sum(r["released"] for r in S.values())
    for k, r in S.items():
        t = x["settings"][k]["time"]["commit"] + r["again"]                               # time of the strong matching: on what is left, and once more for the shots in doubt
        for a, y in (("ratio", r["ratio"][0]), ("work", r["work"]), ("again", r["again"]), ("time", t), ("rule", r["rule"]), ("strong", r["strong"]), ("released", r["released"]), ("commit/strong", r["commit"] / r["strong"])):
            v["whole.%s.%s" % (k, a)] = y
    for a in ("work", "time", "ratio", "commit/strong"):
        y = [v["whole.%s.%s" % (k, a)] for k in S]
        v["whole.%s.min" % a], v["whole.%s.max" % a] = min(y), max(y)


def three(v):
    """W, P, B as three values of one distribution function: the check that only counts (theory/three_values.py)"""
    x = optional("theory", "bound", "three_values.json")
    if x:
        v["three.codes"], v["three.margins"], v["three.above"], v["three.bits"] = x["codes"], x["margins"], x["above"], x["bits at most"]


CIRCUIT = {"ours": "A", "stim": "B"}
ends = lambda v, k, q: v.update({k + ".min": min(q), k + ".max": max(q)}) if q else None                                       # noqa: E731


SEARCH_COUNTED = {5: (968, 130, 93), 7: (3482, 533, 332), 9: (1048, 185, 143), 11: (416, 99, 61), 13: (222, 73, 26)}      # arXiv:2612.06400, Table IX, circuit B, 0.2 %: errors of its near-exact decoder; runs in which only it is right; only Tesseract


def new_to_accurate(v):
    """the runs that were new to the larger network (log 443): how many of them stand in the main table of the paper on doubts, and how many do not"""
    v["fa.table.runs"] = v["cl.accurate.any.runs"] - v["owa.runs"]
    v["fa.more.runs"] = v["fa.1.runs"] - v["fa.table.runs"]


def values():
    v = {}
    for f in (doubts, behind, called, older, fresh_runs, signs, check_alone, long_sims, last_check, fast_signs, by_hand, two_programs, window_tests, best_decoders, low_noise, laws, second, rules, blind, pairs, device, middle, others, own_setting, opinion, accurate, know, brute, colour, frames, margins, dist, syc, trained, one_pass, low_best, levels, front, places, expectations, front_windows, whole_shots, new_to_accurate):
        f(v)
    return v


def number(s):
    t = re.sub(r"\\[,;: ]|\\thinspace|~|,|\$|\\%", "", s).replace(" ", "")
    m = re.fullmatch(r"-?\d+(\.\d+)?", t)
    if not m:
        raise ValueError(s)
    return float(t), len(m.group(1)) - 1 if m.group(1) else 0


def check(tex, v):
    text = re.sub(r"(?<!\\)%.*", "", open(tex, encoding="utf-8").read())          # comments out
    text = text.replace(r"\newcommand{\val}[2]{#2}", "")
    bad = n = 0
    for m in re.finditer(r"\\val\{([^{}]+)\}\{([^{}]+)\}", text):
        key, shown = m.group(1), m.group(2)
        n += 1
        k, f = (key[:-1], 100.0) if key.endswith("%") else (key, 1.0)
        k = k.replace("\\", "")
        line = text.count("\n", 0, m.start()) + 1
        if k not in v:
            print("line %d: unknown key %s" % (line, key)); bad += 1
            continue
        try:
            x, dec = number(shown)
        except ValueError:
            print("line %d: %s is no number: %s" % (line, key, shown)); bad += 1
            continue
        if abs(round(v[k] * f, dec) - x) > 0.5 * 10 ** (-dec) * 1e-6 + 1e-9:
            print("line %d: %s printed %s, value %s" % (line, key, shown, v[k] * f)); bad += 1
        e = re.match(r"\((\d+)\)", text[m.end():])
        if e and k + ".se" in v:
            n += 1
            if int(e.group(1)) not in (round(v[k + ".se"] * f * 10 ** dec), math.floor(v[k + ".se"] * f * 10 ** dec + .5)):
                print("line %d: %s standard error printed %s, value %s" % (line, key, e.group(1), v[k + ".se"] * f * 10 ** dec)); bad += 1
    print("%d numbers checked, %d errors" % (n, bad))
    return bad


if __name__ == "__main__":
    val = values()
    if "--check" in sys.argv:
        sys.exit(1 if check(sys.argv[sys.argv.index("--check") + 1], val) else 0)
    out = {k: x for k, x in sorted(val.items()) if not k.startswith("_")}
    json.dump(out, open(os.path.join(HERE, "values.json"), "w", encoding="utf-8"), indent=0)
    print(len(out), "values")
    if len(sys.argv) > 1:
        for k in out:
            if k.startswith(sys.argv[1]):
                print("%-52s %s" % (k, out[k]))
