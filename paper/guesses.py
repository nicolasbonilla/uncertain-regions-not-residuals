#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
guesses.py -- what was written in the log before each measurement, against what came (Sec. "What we expected, and what came" of the
Supplemental Material).  The limits are those of the log, entry by entry (the number behind each block is the entry of the work journal); the
measured values are read from the stored results, and the program, not a person, says whether a value lies inside its limits.

    python -I -X utf8 -B guesses.py          writes tables/guess_*.tex and guesses_summary.json

Guesses about quantities that the paper does not report are not in the tables; they are in the log.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "results"))
import values as V  # noqa: E402

OUT = os.path.join(HERE, "tables")
j = V.j
COUNT = {"all": 0, "held": 0, "good_side": 0, "open": 0}


def frac(s):
    a, _, b = str(s).partition("/")
    return float(a) / float(b or 1)


class One:
    """one expectation with its outcome"""

    def __init__(self, expected, found, held, good=False):
        self.expected, self.found, self.held, self.good = expected, found, held, good
        COUNT["all"] += 1
        if held is None:
            COUNT["open"] += 1
        elif held:
            COUNT["held"] += 1
        elif good:
            COUNT["good_side"] += 1

    def tex(self):
        if self.held is None:
            return r"\emph{%s}" % ("open" if self.found == "running" else self.found)          # no result when the text was closed
        return self.found if self.held else r"{\boldmath\textbf{%s}}%s" % (self.found, r"$^\dagger$" if self.good else "")


def num(x, n):
    s = "%.*f" % (n, x)
    return "$%s$" % s if s.startswith("-") else s


def rng(x, lo, hi, n=2, better=None):
    """a range; better = 'low' or 'high': the side on which a miss is favorable"""
    ok = lo <= x <= hi
    return One("%s--%s" % (num(lo, n) if lo < 0 else "%.*f" % (n, lo), "%.*f" % (n, hi)), num(x, n), ok, (better == "low" and x < lo) or (better == "high" and x > hi))


def least(x, lo, n=2):
    return One(r"$\ge%s$" % ("%.*f" % (n, lo)), num(x, n), x >= lo)


def most(x, hi, n=2):
    return One(r"$\le%s$" % ("%.*f" % (n, hi)), num(x, n), x <= hi)


def above(x, lo, n=2):
    return One(r"$>%s$" % ("%.*f" % (n, lo)), num(x, n), x > lo)


def below(x, hi, n=2):
    return One(r"$<%s$" % ("%.*f" % (n, hi)), num(x, n), x < hi)


def says(expected, found, held, good=False):
    return One(expected, found, held, good)


def same(items):
    """the same expectation for several values: written once"""
    e = [i.expected for i in items]
    assert len(set(e)) == 1, e
    return ("each " + e[0] if len(e) > 1 else e[0]), "; ".join(i.tex() for i in items)


def row(what, items, once=False):
    if once:
        e, f = same(items)
    else:
        e, f = "; ".join(i.expected for i in items), "; ".join(i.tex() for i in items)
    return [what, e, f]


def yes(ok, found="yes", expected="yes", good=False):
    return One(expected, found if ok else ("no" if found == "yes" else found), bool(ok), good)


# ------------------------------------------------------------------------------------------------------------------------------------
def path(v):
    o = j("processors", "others_table.json")
    copy2 = j("processors", "qadb_read_results.json")["tables"]["ratio"]
    fast = j("theory", "tie_test_out", "best_fast.json")
    acc = j("theory", "tie_test_out", "best_accurate.json")
    rho = lambda x: x["rho"] if "rho" in x else x["upper_bound"]                                                    # noqa: E731
    best = j("theory", "best_second_results.json")
    thr = {c["threshold_above"]: c for c in j("theory", "threshold_law_fast.json")["curve"]}
    at = lambda t: thr[max(k for k in thr if k <= t)]                                                               # noqa: E731
    h = j("processors", "halves_read_fast.json")["by_distance_and_basis"]
    sides, cleared = sum(x["sides"] for x in h.values()), sum(x["single_cleared"] for x in h.values())
    far = {k: x for k, x in h.items() if int(k[1:].split("_")[0]) >= 9}
    twins, all9 = sum(x["twins"] for x in far.values()), sum(x["sides"] for x in far.values())
    plain = sum(x["plain_wrong_A"] + x["plain_wrong_B"] for x in h.values()) / (2.0 * sides)
    T = {t: j("processors", "pairs_weighted_fast_d5%s.json" % s) for t, s in ((-2, "_thrm2"), (-1, "_thrm1"), (0, ""), (1, "_thr1"), (2, "_thr2"), (5, "_thr5"))}
    w = lambda t, tau: ratio_of(T[t], tau)                                                                          # noqa: E731
    flat = v["pairs.fast.t0.25"] / float(v["pairs.plain"])
    levels = ("2.0000", "1.5000", "1.3333", "1.0000", "0.6667", "0.5000", "0.2500")
    falls = [w(t, "0.2500") for t in (-2, -1, 0, 1, 2, 5)]
    low = min(("2.0000", "1.5000", "1.3333", "1.0000", "0.6667", "0.5000", "0.2500", "0.1000", "0.0000"), key=lambda q: w(0, q))
    R = []
    R.append(row(r"$\rho$ of the second copy of Fast (Sec.~\ref{ssec:others})", [says("13/7", copy2, copy2 == "13/7")]))
    R.append(row(r"Network of Ref.~\cite{gao2026quantispect}: smallest failing number between those of three others at $d=9$ to 17; wrong together with the released networks, relative to chance, $d=13$, 15, 17; "
                 r"share of the sets that defeat all three on which it is wrong, $d=15$, 17",
                 [says("all five", "all five", between_all(o)), One(r"each $\ge1.5$", "; ".join("%.1f" % v["oth.sealed.d%d.ratio" % d] for d in (13, 15, 17)), min(v["oth.sealed.d%d.ratio" % d] for d in (13, 15, 17)) >= 1.5),
                  One(r"each $\ge0.5$", "; ".join("%.2f" % v["oth.sealed.d%d.share" % d] for d in (15, 17)), min(v["oth.sealed.d%d.share" % d] for d in (15, 17)) >= 0.5)]))
    R.append(row(r"Only ties changed, in the best way: $\rho$ of Fast; of Accurate", [says("5/3", rho(fast), rho(fast) == "5/3"), says("above 7/4", rho(acc), frac(rho(acc)) > 1.75, True)]))
    # log 177: careful rule 11 of 13 at d = 25, 13 of 16 at 31 (a better rule may lose 2), 17 of 21 at 41; every rule of level 1 loses at least 2 at 41
    loss = {d: (d + 1) // 2 - v["careful.k2.d%d" % d] for d in (11, 13, 15, 17, 19, 21, 25, 31, 41)}
    R.append(row(r"View of Fast, best rule of level 2 on the path: faults lost against matching at $d=11$ to 25; at 31; at 41. The same for level 1 up to 41",
                 [says(r"$\le2$", "%d" % max(loss[d] for d in (11, 13, 15, 17, 19, 21, 25)), max(loss[d] for d in (11, 13, 15, 17, 19, 21, 25)) <= 2),
                  says(r"$\le2$", "2 or %d, open" % loss[31], None), says(r"$\le4$", "%d" % loss[41], loss[41] <= 4), says(r"$\le1$", r"$\ge2$", False)]))
    b = lambda d: v["best2.fast.d%d" % d]                                                                           # noqa: E731
    star = best["fast"]["ratio"]["rho_star"]
    R.append(row(r"Best second decoder behind Fast on the path: fewest faults at $d=9$; 11; 21; 41; and $\rho$",
                 [says("4", "%d" % b(9), b(9) == 4), says("4", "%d" % b(11), b(11) == 4), says("8", "%d" % b(21), b(21) == 8), says("14--16", "%d" % b(41), 14 <= b(41) <= 16), says("7/5--8/5", star, 1.4 <= frac(star) <= 1.6)]))
    R.append(row(r"Fast with the threshold 2; 5: $\rho$. With 5 every set of one and two faults on a long path is still corrected",
                 [says(r"$\le5/3$", at(2)["rho"], frac(at(2)["rho"]) <= 5 / 3 + 1e-9), says(r"$\le3/2$", at(5)["rho"], frac(at(5)["rho"]) <= 1.5), yes(at(5)["level"] >= 2)]))
    R.append(row(r"Halves of random shortest paths, Fast (\%): first fault corrected; twins from $d=9$ on; halves that defeat matching with the weights of the noise",
                 [least(100.0 * cleared / sides, 99, 0), least(100.0 * twins / all9, 90, 0), below(100.0 * plain, 15, 0)]))
    R.append(row(r"Part of the loss of the released pipeline that no second decoder avoids, events of up to two faults at $d=5$: Fast; Accurate",
                 [rng(v["info.fast.best2"], 0.25, 0.60, 3), rng(v["info.accurate.best2"], 0.25, 0.60, 3)]))
    R.append(row(r"Pairs of faults at $d=5$, Fast, weighted by probability, relative to matching: $\tau=\frac14$; $\tau=\frac1{10}$; released use",
                 [above(w(0, "0.2500"), 1.2, 1), above(w(0, "0.1000"), 1.2, 1), rng(w(0, "2.0000"), 0.6, 0.9, 2)]))
    R.append(row(r"The same: $\tau=\frac14$ better than without the probabilities (%.2f); trust with the fewest errors" % flat,
                 [yes(w(0, "0.2500") < flat, "no, %.2f" % w(0, "0.2500")), says(r"1 or $\frac23$", "0" if low == "0.0000" else low, low in ("1.0000", "0.6667"))]))
    R.append(row(r"The same with the threshold 2: $\tau=\frac14$; released use. With 5: all levels of trust",
                 [below(w(2, "0.2500"), 2.0, 2), rng(w(2, "2.0000"), 1.0, 1.3, 2, better="low"),
                  One("0.90--1.10", "%.2f--%.2f" % (min(w(5, q) for q in levels), max(w(5, q) for q in levels)), min(w(5, q) for q in levels) >= 0.9 and max(w(5, q) for q in levels) <= 1.1, True)]))
    worse = [q for q in levels if not w(-2, q) > w(0, q)]
    R.append(row(r"With the threshold $-2$: every trust from $\frac14$ to 2 worse than with 0. At $\tau=\frac14$ better with every step from $-2$ to 5",
                 [yes(not worse, "no, not $\\tau=1$ (ties)" if worse else "yes"), yes(all(a > b_ for a, b_ in zip(falls, falls[1:])))]))
    return "guess_path", "Expected and found: one path, twins and pairs of faults (Secs.~\\ref{ssec:tables} to~\\ref{ssec:pairs})", R


def between_all(o):
    """criterion 1 of the sealed prediction, recounted from the complete lists: smallest failing number between those of the three others"""
    x = o["fewest"]
    for d in ("9", "11", "13", "15", "17"):
        three = [x[k][d] for k in ("fast", "accurate", "codecoder alone")]
        if not min(three) <= x["quantispect"][d] <= max(three):
            return False
    return True


def ratio_of(t, tau):
    """probability of the wrong pairs at one trust, relative to matching alone (trust 0 at the released threshold is the same decoder)"""
    return float(t["levels"][tau]["ratio_to_plain"])


# ------------------------------------------------------------------------------------------------------------------------------------
def doubts(v):
    """the network does the work, the strong matching what is in doubt: the processor (log 259, read in 273 and 296)"""
    x = j("processors", "reopen_device_read_all.json")
    T, G = x["tests"], x["groups"]
    a, c, b = T["safe10_4"], T["chosen"], T["accurate"]
    work = {k: G[k]["work"]["safe10_4"] for k in G}
    fast, acc = ["fast_d5_c13"] + ["fast_d7_c%d" % n for n in (10, 13, 30, 50)], ["accurate_d5_c13", "accurate_d7_c13", "accurate_d7_c30"]
    left = {k: G[k]["errors"]["commit"] / float(G[k]["errors"]["strong"]) for k in G}
    R = []
    R.append(row(r"Rounds around a doubt ($G=10$, four rounds), Fast, five groups together, against the strong decoder: upper end of the interval; ratio", [below(a["ratio"][2], 1.05, 3), rng(a["ratio"][0], 0.97, 1.02, 3, better="low")]))
    R.append(row(r"The same with Accurate, three groups", [below(b["ratio"][2], 1.05, 3), rng(b["ratio"][0], 0.96, 1.01, 3, better="low")]))
    R.append(row(r"Its share of the events$^a$ below that of Fast in each of these groups", [yes(all(work[k] < work[k.replace("accurate", "fast")] for k in acc))]))
    R.append(row(r"The rule with the least share that is as good as the strong decoder (within 2\,\%) on one third of the runs: is a rule by rounds; its share; upper end of its interval on the other runs",
                 [yes(c["rule"][:3] in ("win", "saf", "roo")), most(sum(q["work"] for q in c["groups"].values()) / len(c["groups"]), 0.15, 2), below(c["ratio"][2], 1.05, 3)]))
    R.append(row(r"Share of the events$^a$ at $G=10$ in each group: Fast; Accurate", [One("0.10--0.20", "%.2f--%.2f" % (min(work[k] for k in fast), max(work[k] for k in fast)), all(0.10 <= work[k] <= 0.20 for k in fast)),
                                                                             One("0.07--0.16", "%.2f--%.2f" % (min(work[k] for k in acc), max(work[k] for k in acc)), all(0.07 <= work[k] <= 0.16 for k in acc))]))
    R.append(row(r"The share$^a$ after 30 and after 50 cycles, over that after 13 ($d=7$)", [most(work["fast_d7_c%d" % n] / work["fast_d7_c13"], 1.15, 2) for n in (30, 50)]))
    R.append(row(r"Leftovers handed on, Fast, against the strong decoder: $d=7$, each length; $d=5$", [One("1.4--2.2", "%.2f--%.2f" % (min(left[k] for k in fast[1:]), max(left[k] for k in fast[1:])), all(1.4 <= left[k] <= 2.2 for k in fast[1:])), rng(left["fast_d5_c13"], 1.1, 1.4, 2)]))
    box = [n for n in range(5) if sum(G[k]["errors"]["box%d" % n] for k in fast) <= 1.02 * sum(G[k]["errors"]["strong"] for k in fast)]
    R.append(row(r"The least zone around the leftovers that is as good (within 2\,\%), in steps; its share at $d=7$, 13 cycles", [says("3 or 4", "%d" % box[0], box[0] in (3, 4)), least(G["fast_d7_c13"]["work"]["box%d" % box[0]], 0.40, 2)]))
    R.append(row(r"Runs whose final correction has a proof, $d=7$: 13 cycles; 50 cycles", [least(v["cl.fast.d7.c13.check.proof"], 0.97, 3), least(v["cl.fast.d7.c50.check.proof"], 0.90, 3)]))
    e = lambda k: sum(G[g]["errors"][k] for g in fast)                                                              # noqa: E731
    R.append(row(r"Errors with both signs and with $\delta_t$ alone differ by less than 1\,\%, Fast", [says("yes", "no, %.1f\\,\\%%" % (100 * abs(e("safe10_4") / e("win10_4") - 1)) if abs(e("safe10_4") / e("win10_4") - 1) >= 0.01 else "yes", abs(e("safe10_4") / e("win10_4") - 1) < 0.01, True)]))
    d3 = G["fast_d3_c13"]
    R.append(row(r"$d=3$, Fast: ratio; share$^a$", [rng(d3["errors"]["safe10_4"] / float(d3["errors"]["strong"]), 0.99, 1.01, 3, better="low"), rng(work["fast_d3_c13"], 0.08, 0.16, 2)]))
    fd = lambda m, dec, g: [v["fd.%s.%s.%s.%s" % (m, dec, g, a)] for a in ("ratio", "lo", "hi")]                    # noqa: E731
    a, c = fd("fast", "harmony", "g10"), fd("accurate", "harmony", "g10")
    R.append(row(r"Runs with a round in doubt ($G=10$) handed as a whole to Harmony, against Harmony on all runs, Fast: upper end of the interval; ratio", [below(a[2], 1.05, 3), rng(a[0], 1.00, 1.05, 3)]))
    R.append(row(r"The same with Accurate", [below(c[2], 1.05, 3), rng(c[0], 0.95, 1.01, 3)]))
    R.append(row(r"In the runs without a doubt, released pipeline against Harmony: Fast; Accurate", [rng(v["fd.fast.harmony.g10.calm.ratio"], 1.00, 1.12, 2), rng(v["fd.accurate.harmony.g10.calm.ratio"], 0.90, 1.02, 2)]))
    R.append(row(r"Harmony with $G=15$, Fast; Libra with $G=10$, Fast, $d=7$ with 10, 30 and 50 cycles", [rng(fd("fast", "harmony", "g15")[0], 0.98, 1.03, 3), rng(fd("fast7", "libra", "g10")[0], 1.00, 1.07, 3)]))
    return "guess_doubts", "Expected and found: rounds around a doubt on the processor (Sec.~\\ref{ssec:doubts}). $^a$Here the leftovers count in every run", R


def windows(v):
    """the same in simulated noise, by rounds (log 262; read in 271 and 358) and with whole runs (log 254; read in 278)"""
    w = lambda k: v["wn." + k]                                                                                      # noqa: E731
    R = []
    R.append(row(r"Whole runs in which the least $\delta_t$ is below 20, $d=9$ to 21 together, against the strong decoder: upper end of the interval; in each setting", [below(v["whole.hi"], 1.05, 3), most(v["whole.ratio.max"], 1.10, 2)]))
    k = ("d9_p0.003", "d9_p0.005", "d13_p0.004", "d13_p0.005", "d17_p0.005", "d17_p0.006", "d21_p0.005")
    share = [v["whole.%s.work" % q] for q in k if not q.endswith("006")]
    R.append(row(r"Share of the events that these runs hold (a run that is decoded twice counts twice), settings up to 0.5\,\%", [One("0.04--0.20", "%.3f--%.3f" % (min(share), max(share)), min(share) >= 0.04 and max(share) <= 0.20, max(share) <= 0.20)]))
    q = [v["whole.%s.commit/strong" % s] for s in k]
    R.append(row(r"Leftovers handed on, against the strong decoder: $d=9$, 0.3\,\%; each other setting", [rng(q[0], 1.8, 3.5, 1), One("1.3--4", "%.1f--%.1f" % (min(q[1:]), max(q[1:])), min(q[1:]) >= 1.3 and max(q[1:]) <= 4)]))
    R.append(row(r"By rounds, $G=0.35D$, $d=9$ and 13 together: upper end of the interval; the same with $\delta_t$ alone", [below(w("W1.hi"), 1.05, 3), below(w("W2.hi"), 1.10, 3)]))
    R.append(row(r"The same in each of these four settings", [One("0.95--1.08", "%.3f--%.3f" % (w("W3.min"), w("W3.max")), w("W3.min") >= 0.95 and w("W3.max") <= 1.08, w("W3.max") <= 1.08)]))
    s = [("d9.p0.3", .03, .08), ("d9.p0.4", .04, .10), ("d9.p0.5", .05, .12), ("d13.p0.5", .04, .10)]
    R.append(row(r"Its share of the events$^a$: $d=9$, 0.3; 0.4; 0.5\,\%; $d=13$, 0.5\,\%", [rng(w("W4." + a), lo, hi, 3, better="low") for a, lo, hi in s]))
    R.append(row(r"Runs whose final correction has a proof, the same settings", [least(w("W5.%s.safe35_4" % a), lo, 3) for (a, _x, _y), lo in zip(s, (.98, .98, .95, .95))]))
    R.append(row(r"$G=0.35D$, $d=13$ to 21 together: upper end of the interval", [below(w("W11.hi"), 1.05, 3)]))
    R.append(row(r"Its share$^a$ at 0.5\,\% falls from $d=9$ to 13, 17 and 21", [yes(w("W12.d9") > w("W12.d13") > w("W12.d17") > w("W12.d21"))]))
    R.append(row(r"The rule with the least share that is as good (within 2\,\%) on one third of the runs, $d=9$ and 13: upper end of the interval on the others", [below(w("W10.hi"), 1.05, 3)]))
    R.append(row(r"Time behind the network, one matching as the strong decoder, $\delta_t$ alone, over the time of that matching on all events: $d=9$; 13; 17 and 21", [One("0.5--1.5", "%.1f--%.1f" % (w("W6.win.d9.min"), w("W6.win.d9.max")), w("W6.win.d9.max") <= 1.5),
                                                                              below(w("W6.win.d13"), 1.0, 1), One("$<0.8$", "%.1f--%.1f" % (w("W13.min"), w("W13.max")), w("W13.max") < 0.8)]))
    R.append(row(r"The same with 15 matchings that vote as the strong decoder, $d=9$ and 13", [One("0.10--0.35", "%.2f--%.2f" % (w("W7.min"), w("W7.max")), w("W7.max") <= 0.35)]))
    R.append(row(r"Errors with this decoder: behind the network, over those on all events; its own, over those of one correlated matching", [rng(w("W8.costly"), 0.95, 1.10, 2), rng(w("W8.costly/strong"), 0.95, 1.02, 2, better="low")]))
    return "guess_windows", "Expected and found: rounds around a doubt in simulated noise (Sec.~\\ref{ssec:doubts}). $^a$Here the leftovers count in every run", R


def coming(v):
    """written on 27 December before any of the new runs existed (log 430 and 431); a line is filled in when its runs have been read"""
    x = j("processors", "windows_read.json")["tests"]
    y = j("processors", "called_read.json")
    T = {k.split()[0]: q for k, q in x.items() if k not in ("PS1 by rounds",)}
    wait = lambda expected: One(expected, "running", None)                                                          # noqa: E731
    pool = lambda k: (T[k].get("pooled") or {}).get("ratio")                                                        # noqa: E731
    R = []
    q = pool("PT1")
    R.append(row(r"Fresh runs, $G=D/2$, $d=13$ (0.4\,\%), 17 and 21 (0.5\,\%) together: upper end of the interval; ratio", [below(q[2], 1.05, 3), rng(q[0], 0.93, 1.02, 3, better="low")] if q else [wait("$<1.05$"), wait("0.93--1.02")]))
    s = {k: a[0] for k, a in T["PT2"].items() if a}
    R.append(row(r"The same at $d=13$; 17; 21", [most(s[k], 1.10, 2) if k in s else wait(r"$\le1.10$") for k in ("13 0.4", "17 0.5", "21 0.5")]))
    for p in ("0.2", "0.3"):
        z = T["PT3"].get(p) or {}
        R.append(row(r"Share of the events at %s\,\%% noise falls from $d=9$ to 13, 17 and 21" % p, [yes(z["9"] > z["13"] > z["17"] > z["21"]) if len(z) == 4 else wait("yes")]))
    z = (y["pooled"].get("large codes new") or {}).get("safe50_4")
    R.append(row(r"Whole runs with a round in doubt instead, the same settings together: upper end of the interval; ratio", [below(z["whole runs in doubt"]["ratio"][2], 1.02, 3), rng(z["whole runs in doubt"]["ratio"][0], 0.92, 0.99, 3, better="low")] if z else [wait("$<1.02$"), wait("0.92--0.99")]))
    q = pool("PL1")
    R.append(row(r"Processor of 2024, $G=10$, $d=7$ with 110 and 250 cycles and $d=5$ with 30, 50 and 110 together: upper end of the interval; ratio", [below(q[2], 1.05, 3), rng(q[0], 0.95, 1.00, 3, better="low")] if q else [wait("$<1.05$"), wait("0.95--1.00")]))
    q = pool("PL3")
    R.append(row(r"The same with the last check: upper end of the interval", [below(q[2], 1.05, 3) if q else wait("$<1.05$")]))
    z = T["PL2"]
    R.append(row(r"Share of the events$^a$ at $d=7$ after 110 and 250 cycles", [rng(z[c], 0.19, 0.22, 3, better="low") if c in z else wait("0.19--0.22") for c in ("110", "250")]))
    z = T["PG6"]
    R.append(row(r"Every run that has leftovers handed on: share after 110 and 250 cycles", [above(z[c], 0.995, 4) if c in z else wait("$>0.995$") for c in ("110", "250")]))
    q = pool("PS1")
    R.append(row(r"Processor of 2022, $d=5$, 5 to 25 rounds, $G=10$: upper end of the interval; ratio; share$^a$", [below(q[2], 1.05, 3), rng(q[0], 0.97, 1.01, 3, better="low"), rng(T["PS1"]["pooled"]["share"], 0.35, 0.70, 2, better="low")] if q else [wait("$<1.05$"), wait("0.97--1.01"), wait("0.35--0.70")]))
    z = T["PR1"]
    R.append(row(r"Table~\ref{M-tab:doubts} with $\delta_t$ exactly as in Eq.~(\ref{M-eq:signs}): errors change by less than 1\,\%", [yes(z["holds"]) if z.get("holds") is not None else wait("yes")]))
    new = [a[k]["answers that differ"] for part in ("processor_new", "simulated_new") for a in y[part].values() for k in ("safe10_4", "safe50_4") if k in a]
    R.append(row(r"Runs without a round in doubt in which the strong decoder, given the leftovers, changes the answer", [says("0", "%d" % sum(new), sum(new) == 0) if new else wait("0")]))
    z = V.optional("processors", "front_doubt.json")
    z = (z or {}).get("tests", {})
    q = lambda k: z[k]["ratio"] if k in z else None                                                                # noqa: E731
    a, c, e = q("FT4"), q("FT5"), q("FG6")
    R.append(row(r"Processor of 2024, $d=5$ with 30, 50, 110 and $d=7$ with 110, 250 cycles together, whole runs with a round in doubt handed on. To Harmony, $G=15$: upper end; ratio. To Libra, $G=15$: upper end; ratio. To Harmony, $G=10$: ratio",
                 [below(a[2], 1.02, 3), rng(a[0], 0.985, 1.01, 3)] + [below(c[2], 1.03, 3), rng(c[0], 0.99, 1.02, 3)] + [rng(e[0], 1.00, 1.05, 3)] if a and c and e else [wait("$<1.02$"), wait("0.985--1.010"), wait("$<1.03$"), wait("0.990--1.020"), wait("1.00--1.05")]))
    a = q("FT3")
    R.append(row(r"Processor of 2022, $d=5$, 5 to 25 rounds, runs with a round in doubt ($G=10$) handed to the deposited tensor network: upper end; ratio", [below(a[2], 1.03, 3), rng(a[0], 0.995, 1.02, 3)] if a else [wait("$<1.03$"), wait("0.995--1.020")]))
    w = (V.optional("processors", "long_read.json") or {}).get("tests")
    if w:
        a, b, c, e = (w[k]["ratio"] for k in ("LT1", "LT2", "LT3 d13", "LT3 d17"))
        R.append(row(r"Computations of $3d$ rounds, noise 0.5\,\%, $G=D/2$, zones of $(d-1)/2$ rounds: $d=13$, upper end; ratio; $d=17$, upper end; ratio", [below(a[2], 1.03, 3), rng(a[0], 0.93, 1.00, 3, better="low"), below(b[2], 1.10, 3), rng(b[0], 0.92, 1.04, 3, better="low")]))
        R.append(row(r"The same with $G=0.35D$: upper end at $d=13$; at $d=17$; fewer errors than with a zone of four rounds at $d=17$ (level 0.05)", [below(c[2], 1.10, 3), below(e[2], 1.10, 3), yes(w["LG1"]["holds"])]))
        R.append(row(r"Its share of the events with $G=D/2$: $d=13$; $d=17$; below 0.75 of that of whole runs with a doubt", [rng(w["LG2"]["d13"], 0.17, 0.26, 2, better="low"), rng(w["LG2"]["d17"], 0.22, 0.32, 2, better="low"), yes(w["LG2"]["below"])]))
        R.append(row(r"Leftovers handed on: $d=13$; $d=17$", [rng(w["LG3"]["d13"], 3.0, 3.8, 1), rng(w["LG3"]["d17"], 5, 7, 1)]))
    else:
        R.append(row(r"Computations of $3d$ rounds, noise 0.5\,\%, $G=D/2$, zones of $(d-1)/2$ rounds: $d=13$, upper end; ratio; $d=17$, upper end; ratio", [wait("$<1.03$"), wait("0.93--1.00"), wait("$<1.10$"), wait("0.92--1.04")]))
        R.append(row(r"The same with $G=0.35D$: upper end at $d=13$; at $d=17$; fewer errors than with a zone of four rounds at $d=17$ (level 0.05)", [wait("$<1.10$"), wait("$<1.10$"), wait("yes")]))
        R.append(row(r"Its share of the events with $G=D/2$: $d=13$; $d=17$; below 0.75 of that of whole runs with a doubt", [wait("0.17--0.26"), wait("0.22--0.32"), wait("yes")]))
        R.append(row(r"Leftovers handed on: $d=13$; $d=17$", [wait("3.0--3.8"), wait("5--7")]))
    return "guess_coming", "Expected and found: larger codes, longer computations and another processor (Sec.~\\ref{ssec:doubts}), written down before these runs were made. $^a$Here the leftovers count in every run", R


def more(v):
    """the parts of the rule one by one: log 435, 436 (the network's own confidence as the sign, the last check made round by round), 437 (time) and 439 (a first stage written by hand)"""
    wait = lambda expected: One(expected, "running", None)                                                          # noqa: E731
    R = []
    # log 435 and 436: the network's own confidence as the sign, and the last check made round by round
    for name, line in (("own_read.json", r"Processor of 2024, Fast; as many whole runs as with the doubts, but those of which the network itself is least sure: more errors than with the doubts (level 0.01); ratio to the strong decoder; the best of eight numbers read from its outputs is worse than the doubts, too; most runs kept and wrong have a doubt"),
                       ("own_read_accurate.json", "The same with Accurate")):
        x = V.optional("processors", name)
        x = x if x and x["pooled"] else None
        R.append(row(line, [yes(x["tests"]["OD1"]["holds"]), rng(x["guesses"]["OG1"]["ratio"], 1.05, 1.25, 3, better="high"), yes(x["guesses"]["OG2"]["holds"]), yes(x["guesses"]["OG3"]["holds"])] if x
                     else [wait("yes"), wait("1.050--1.250"), wait("yes"), wait("yes")]))
    x = V.optional("processors", "last_read.json") or {"tests": {}, "guesses": {}}
    T, W = x["tests"], x["guesses"]
    a = T.get("LC1")
    R.append(row(r"Last check round by round, zones of at most eight rounds, all groups of Table~\ref{M-tab:doubts} for Fast together: upper end of the interval; ratio", [below(a["ratio"][2], 1.0, 3), rng(a["ratio"][0], 0.95, 0.98, 3, better="low")] if a else [wait("$<1.000$"), wait("0.950--0.980")]))
    R.append(row(r"Events that it adds at $d=7$ after 30 and 50 cycles, divided by those that the check of the whole run adds", [most(T["LC2"]["ratio"], 0.60) if "LC2" in T else wait(r"$\le0.60$")]))
    R.append(row(r"Runs per thousand that it leaves without room although the whole run would give room", [most(1000 * T["LC3"]["runs"] / T["LC3"]["of"], 1.0) if "LC3" in T else wait(r"$\le1.00$")]))
    R.append(row(r"Events that it adds at $d=7$ after 110 cycles, divided by those after 30; in \% of all events; the same for the check of the whole run",
                 [most(T["LC4"]["ratio"], 1.30), rng(100 * W["LCG3"]["local 8"], 1.5, 3.5, 1, better="low"), rng(100 * W["LCG3"]["whole run"], 12, 25, 1)] if "LC4" in T else [wait(r"$\le1.30$"), wait("1.5--3.5"), wait("12.0--25.0")]))
    R.append(row(r"Of the runs that fail the check, the part in which no room is left even if the strong decoder sees all events", [least(W["LCG4"]["part"], 0.5) if "LCG4" in W else wait(r"$\ge0.50$")]))
    # log 443: the larger network on runs that it had not seen, before correlated matching and before the two ensembles
    x = V.optional("processors", "acc_read.json") or {"tests": {}, "guesses": {}}
    T, W = x["tests"], {k: q["value"] for k, q in x["guesses"].items()}
    new = r"Accurate on 500\,000 runs that it had not seen, "
    R.append(row(new + r"the rule of Table~\ref{M-tab:doubts} without the last check: fewer errors than correlated matching (level 0.01); ratio; share of the events",
                 [yes(T["FA2"]["holds"]), rng(W["FAG2"], 0.90, 0.94, 3, better="low"), rng(W["FAG6"], 0.07, 0.12, 3, better="low")] if T else [wait("yes"), wait("0.900--0.940"), wait("0.070--0.120")]))
    R.append(row(new + r"whole runs with a doubt at $G=15$ to Harmony: fewer errors than Harmony alone (level 0.01); ratio; runs handed on",
                 [yes(T["FA1"]["holds"]), rng(W["FAG1"], 0.980, 1.000, 3, better="low"), rng(W["FAG4"], 0.15, 0.27, 2, better="low")] if T else [wait("yes"), wait("0.980--1.000"), wait("0.15--0.27")]))
    R.append(row(r"The same with Libra, where its answers are deposited: upper end of the interval; ratio. Leftovers of Accurate to correlated matching after 50 cycles, ratio",
                 [below(T["FA3"]["ratio"][2], 1.02, 3), rng(W["FAG3"], 0.985, 1.015, 3, better="low"), rng(W["FAG5"], 1.15, 1.30)] if T else [wait("$<1.020$"), wait("0.985--1.015"), wait("1.15--1.30")]))
    # log 437, 442 and 439: the time on another machine, and a first stage written by hand
    for k, r, line in (("tc.", ((0.35, 0.75), (0.05, 0.35)), "Time on another machine, first version of the program, eight settings"), ("te.", ((0.28, 0.65), (0.09, 0.30)), "The same with the final program, more runs, ten settings")):
        R.append(row(line + r": rounds in doubt that are missed; all that follows the network, and the signs alone, in units of one correlated matching, lowest and highest value",
                     [says("0", "%d" % v[k + "missed"], v[k + "missed"] == 0)] + [rng(v[k + q + e], lo, hi, 3 if k == "te." else 2, better="low") for q, (lo, hi) in zip(("all.", "signs."), r) for e in ("min", "max")]
                     if k + "missed" in v else [wait("0")] + [wait("%.2f--%.2f" % z) for z in r for _ in (0, 1)]))
    x = V.optional("processors", "by_hand.json")
    if x:
        g, at4 = x["guesses"], [x["settings"][k] for k in ("d5.p4", "d7.p4", "d9.p4", "d11.p4")]
        a, b, d2 = [q["left"]["ratio"][0] for q in at4], [q["share"]["doubts"] for q in at4], [q["doubts"]["ratio"][0] for q in x["settings"].values()]
        R.append(row(r"First stage by hand, noise 0.4\,\%, leftovers handed on: more errors than the strong decoder at $d=5$, 7, 9 and 11 (level 0.01); lowest and highest ratio; growing from $d=5$ to 9",
                     [yes(x["tests"]["BH1"]["holds"]), rng(min(a), 1.3, 1.7), rng(max(a), 1.3, 1.7), yes(g["BHG1"]["grows from 5 to 9"])]))
        R.append(row(r"The same with the doubts handed on, five settings: upper end of the interval, together; lowest and highest ratio; runs per thousand with another answer than the strong decoder",
                     [below(x["pooled"]["doubts"][2], 1.05, 3), rng(min(d2), 0.99, 1.01, 3), rng(max(d2), 0.99, 1.01, 3), below(1000 * g["BHG2"]["other answer"], 1, 3)]))
        R.append(row(r"Its share of the events at 0.4\,\%, lowest and highest; smaller at 0.2\,\%", [rng(min(b), 0.35, 0.65, better="low"), rng(max(b), 0.35, 0.65, better="low"), yes(max(g["BHG3"]["at 0.2 %"]) < min(b))]))
    return "guess_more", "Expected and found: the network's own confidence in place of the signs, the last check round by round, the larger network on runs that it had not seen, the time of the rule, and a first stage written by hand (Sec.~\\ref{ssec:doubts}), written down before the final runs", R


# ------------------------------------------------------------------------------------------------------------------------------------
def low(v):
    L = lambda k: v["low." + k + "/plain"]                                                                         # noqa: E731
    P = ("d9.p003", "d9.p002", "d9.p0015", "d9.p001", "d11.p0015")
    R = []
    # log 164 (d = 9), 169 (d = 11)
    R.append(row(r"Released use of Fast against matching, errors: $d=9$, $p=0.15$; 0.1\,\%; $d=11$, 0.15\,\%", [One("$>1$", "%.2f" % L(k + ".released"), L(k + ".released") > 1) for k in ("d9.p0015", "d9.p001", "d11.p0015")]))
    R.append(row(r"Trust 1 against matching: $d=9$, $p=0.3$; 0.2; 0.15; 0.1\,\%; $d=11$, 0.15\,\%",
                 [rng(L(k + ".t1"), a, b, 2, better="low") for k, (a, b) in zip(P, ((0.8, 1.0), (0.85, 1.2), (1.0, 1.45), (1.3, 2.0), (1.0, 1.6)))]))
    R.append(row(r"Trust $\frac12$ against matching, the same five settings",
                 [rng(L(k + ".t12"), a, b, 2, better="low") for k, (a, b) in zip(P, ((0.6, 0.85), (0.55, 0.85), (0.6, 1.0), (0.75, 1.3), (0.55, 1.0)))]))
    order = lambda k: v["low.%s.t12" % k] <= v["low.%s.t23" % k] <= v["low.%s.t1" % k] <= v["low.%s.released" % k]   # noqa: E731
    R.append(row(r"Errors grow with the trust ($\frac12$, $\frac23$, 1, released use) at $d=9$, 0.1\,\%; at $d=11$", [yes(order("d9.p001")), yes(order("d11.p0015"))]))
    return "guess_low", "Expected and found: the list as advice at low noise (Table~\\ref{stab:low})", R


# ------------------------------------------------------------------------------------------------------------------------------------
# ------------------------------------------------------------------------------------------------------------------------------------
# ------------------------------------------------------------------------------------------------------------------------------------
# ------------------------------------------------------------------------------------------------------------------------------------
def second(v):
    """the Accurate network on the processor, and the second opinion (log 228, 235, 236)"""
    a = lambda d, k: v["acc.d%d.%s" % (d, k)]                                                                       # noqa: E731
    R = []
    R.append(row(r"Released Accurate against matching of one kind, errors, 13 cycles: $d=3$; 5; 7", [rng(a(d, "accurate/plain"), lo, hi, 3, better="low") for d, lo, hi in ((3, 0.80, 0.90), (5, 0.72, 0.83), (7, 0.70, 0.88))]))
    R.append(row(r"Its error per cycle falls from $d=3$ to 5 to 7", [yes(a(3, "accurate.per_cycle") > a(5, "accurate.per_cycle") > a(7, "accurate.per_cycle"))]))
    R.append(row(r"Accurate errs less than Fast on the same shots, $d=5$; 7", [yes(a(d, "accurate") < a(d, "fast")) for d in (5, 7)]))
    R.append(row(r"Matching with weights of the shot errs less than Accurate at $d=7$", [yes(a(7, "matching") < a(7, "accurate"))]))
    sets = [("C1", r"processor 2024, $d=7$, 10, 30, 50 cycles, Fast", 0.93, 0.985), ("C2", r"processor 2022, $d=5$, Fast", 0.94, 0.99), ("C3", r"simulated, 0.6\,\%, $d=9$ to 21, Fast", 0.86, 0.97),
            ("C4", r"processor 2024, $d=7$, 13 cycles, Accurate", 0.86, 0.96), ("C5", r"processor 2024, $d=5$, 13 cycles, Accurate", 0.92, 0.98)]
    for s, name, lo, hi in sets:
        k = "op.%s.all." % s
        if k + "network" in v:
            R.append(row(r"Second opinion against matching alone: %s; significant at the level 0.01" % name, [rng(v[k + "network/matching"], lo, hi, 3, better="low"), yes(v[k + "network.p"] < 0.01 and v[k + "network"] < v[k + "matching"])]))
    got = [s for s, *_ in sets if "op.%s.all.network" % s in v]
    R.append(row(r"The same if the second opinion is matching of one kind (%s)" % ", ".join("test %s" % s[1] for s in got), [rng(v["op.%s.all.plain/matching" % s], 0.985, 1.04, 3) for s in got], once=True))
    R.append(row(r"The same if it is correlated matching", [rng(v["op.%s.all.correlated/matching" % s], 1.01, 1.08, 3) for s in got], once=True))
    if "ensc.fast.all.over" in v:                                                                                   # log 241, written before these weights were opened
        R.append(row(r"Fast and the ensemble of matchings published with the data~\cite{google2025belowdata}, $d=7$, 10, 30 and 50 cycles: ensemble with the network as second opinion, over the ensemble; majority of ensemble, matching and network, over the ensemble; share of the way from matching to the ensemble covered by the second opinion of the network",
                     [rng(v["ensc.fast.all.over"], 1.01, 1.08, 3), rng(v["ensc.fast.all.majority"], 0.98, 1.02, 3), rng(v["ensc.fast.all.way"], 0.15, 0.45, 2, better="high")]))
    return "guess_second", "Expected and found: the Accurate network on the processor, and a network as a second opinion (Sec.~\\ref{ssec:opinion})", R


# ------------------------------------------------------------------------------------------------------------------------------------
def best(v):
    """low noise with both kinds of detectors: is there a use of the released network on top of a stronger matching? (log 231, 232; read in log 250)"""
    if "best.d9.p003.shot" not in v:
        return None
    S = (("d9.p003", "$d=9$, 0.3"), ("d9.p002", "0.2"), ("d9.p0015", "0.15"), ("d9.p001", "0.1"), ("d11.p0015", r"$d=11$, 0.15\,\%"))
    B = lambda s, k: v["best.%s.%s" % (s, k)]                                                                       # noqa: E731
    name = lambda S: "; ".join(n for _s, n in S)                                                                   # noqa: E731
    R = []
    R.append(row(r"Correlated matching against matching of one kind: %s" % name(S), [rng(B(s, "corr/plain"), lo, hi, 3) for (s, _n), (lo, hi) in zip(S, ((.38, .62), (.33, .60), (.30, .58), (.22, .55), (.22, .55)))]))
    R.append(row(r"Weights of the shot against correlated matching, $d=9$, 0.3 and 0.2\,\% together", [rng((B("d9.p003", "shot") + B("d9.p002", "shot")) / float(B("d9.p003", "corr") + B("d9.p002", "corr")), .85, 1.02, 3)]))
    R.append(row(r"Advice of Fast with trust $1/4$ to matching of one kind makes more errors than correlated matching: %s" % name(S), [yes(B(s, "t14") > B(s, "corr")) for s, _n in S], once=True))
    R.append(row(r"The same advice to matching with weights of the shot against that matching alone: %s" % name(S), [rng(B(s, "shot14/shot"), lo, hi, 3, better="low") for (s, _n), (lo, hi) in zip(S, ((.82, .98), (.80, 1.0), (.78, 1.05), (.75, 1.1), (.7, 1.15)))]))
    T = (("d9.p0015", "$d=9$, 0.15"), S[3], S[4])
    R.append(row(r"The same with trust 1: %s" % name(T), [rng(B(s, "shot1/shot"), 1.05, 2.5, 3, better="low") for s, _n in T], once=True))
    return "guess_best", "Expected and found: low noise with both kinds of detectors (Table~\\ref{stab:best})", R


# ------------------------------------------------------------------------------------------------------------------------------------
# ------------------------------------------------------------------------------------------------------------------------------------
def frame(v):
    """the evaluation of Ref. manor2026sim repeated with c and with c + 1 layers (log 208; read in log 247)"""
    if "frame.d7.c13.published" not in v:
        return None
    F = lambda d, c, k: v["frame.d%d.c%d.%s" % (d, c, k)]                                                           # noqa: E731
    cells = [(3, 13), (5, 13), (7, 10), (7, 13), (7, 30)]
    R = []
    R.append(row(r"With $c$ layers, the published outcome in each experiment (least share): $d=3$, 13 cycles; $d=5$; $d=7$, 10, 13, 30 cycles", [least(F(d, c, "same_least"), 0.999, 4) for d, c in cells], once=True))
    R.append(row(r"Matching with $c$ layers against the network with $c$ layers, 13 cycles: $d=3$; 5; 7", [most(abs(F(d, 13, "plain_c") / float(F(d, 13, "released_c")) - 1), 0.35 if d < 7 else 0.10, 3) for d in (3, 5, 7)]))
    R.append(row(r"Network with $c+1$ layers against the published errors, 13 cycles: $d=5$; 7", [most(1 / F(d, 13, "published/released_c1"), 0.6 if d == 5 else 0.20, 3) for d in (5, 7)]))
    per = lambda d, k: F(d, 13, k) / float(F(d, 13, "shots"))                                                        # noqa: E731
    R.append(row(r"With $c+1$ layers the error per shot falls from $d=3$ to 5 to 7; with $c$ layers it does not fall from 5 to 7", [yes(per(3, "released_c1") > per(5, "released_c1") > per(7, "released_c1")), yes(per(7, "released_c") >= per(5, "released_c"))]))
    R.append(row(r"Network with $c+1$ layers against matching with the same weights, 13 cycles: $d=3$; 5; 7", [rng(F(d, 13, "released_c1/plain_c1"), 0.60, 0.95, 3) for d in (3, 5, 7)], once=True))
    return "guess_frame", "Expected and found: an experiment of $c$ cycles given to the network with $c$ and with $c+1$ layers (Table~\\ref{stab:frame})", R


# ------------------------------------------------------------------------------------------------------------------------------------
# ------------------------------------------------------------------------------------------------------------------------------------
# ------------------------------------------------------------------------------------------------------------------------------------
def syc(v):
    """the released network on the processor of 2022, and a network in front of other decoders (log 214 and 257, read in log 261)"""
    if "syc.d5.g3" not in v or "front.syc.d5.shot.ratio" not in v:
        return None
    a = lambda d, k: v["syc.d%d.%s" % (d, k)]                                                                       # noqa: E731
    f = lambda g, k: v["front.syc.%s.%s" % (g, k)]                                                                  # noqa: E731
    fewer = lambda g, k: f(g, k + ".p") < .01 and f(g, k + ".better") > f(g, k + ".worse")                          # noqa: E731
    more = lambda g, k: f(g, k + ".p") < .01 and f(g, k + ".better") < f(g, k + ".worse")                           # noqa: E731
    R = []
    R.append(row(r"Processor 2022, 1 to 25 rounds pooled. Fast against matching of one kind with the same weights: $d=3$; 5", [rng(a(3, "released/plain"), .85, .97, 3, better="low"), rng(a(5, "released/plain"), .92, 1.06, 3, better="low")]))
    R.append(row(r"Its error per round, $d=5$ over $d=3$", [rng(v["syc.d5/d3.rate"], 1.00, 1.15, 3)]))
    R.append(row(r"Fast in front of matching with weights of the shot, against this matching alone, $d=5$; a significant loss", [rng(f("d5", "shot.ratio"), .985, 1.005, 3, better="low"), says("no", "yes" if more("d5", "shot") else "no", not more("d5", "shot"))]))
    R.append(row(r"Fast in front of the published tensor network, $d=5$; upper end of the 95\,\% interval", [rng(f("d5", "tensor.ratio"), .995, 1.015, 3, better="low"), most(f("d5", "tensor.hi"), 1.03, 3)]))
    R.append(row(r"Fast in front of matching with weights of the shot, $d=3$", [rng(f("d3", "shot.ratio"), .995, 1.015, 3, better="low")]))
    R.append(row(r"Shots in which the network decides (\%): $d=5$, 3 rounds; 25 rounds; all together; $d=3$, all together",
                 [least(100 * f("d5_c03", "share_kept"), 60, 1), most(100 * f("d5_c25", "share_kept"), 15, 1), rng(100 * f("d5", "share_kept"), 15, 40, 1), rng(100 * f("d3", "share_kept"), 45, 75, 1)]))
    q = [f("d5_c%02d" % c, "minus_log_share_per_event") for c in range(5, 26, 2)]
    R.append(row(r"Minus the logarithm of this share, over the number of events, $d=5$, 5 to 25 rounds: largest over smallest value", [most(max(q) / min(q), 1.25, 2)]))
    R.append(row(r"Fast in front of matching of one kind, against this matching alone: $d=3$; 5; both significant", [most(f(g, "plain.ratio"), .99, 3) for g in ("d3", "d5")] + [yes(fewer("d3", "plain") and fewer("d5", "plain"))]))
    return "guess_syc", "Expected and found: the released network on the processor of 2022, and in front of other decoders (Sec.~\\ref{ssec:front})", R


def write(name, caption, rows):
    note = " Several values stand in the order of the first column; bold: outside of what was written; $\\dagger$: outside on the favorable side."
    t = ["\\begin{table}[tbp]", "\\caption{\\label{stab:%s}%s.%s}" % (name, caption, note), "\\footnotesize", "\\begin{ruledtabular}",
         "\\begin{tabular}{p{0.50\\textwidth}p{0.235\\textwidth}p{0.205\\textwidth}}", r"quantity & expected & found \\", r"\colrule"]
    cell = lambda x: r"{\raggedright " + x + r"\par}"                                                               # noqa: E731
    t += [" & ".join(cell(x) for x in r) + r" \\[1pt]" for r in rows]
    t += ["\\end{tabular}", "\\end{ruledtabular}", "\\end{table}", ""]
    with open(os.path.join(OUT, name + ".tex"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(t))


HEAD = """# What we expected, and what came

Before a measurement was read we wrote down what we expected of it: limits for the numbers, and what we would say if they were not met.
The tables compare these expectations with the results, for the quantities reported in the paper. Some were written after small trials or related results had been seen, none after the numbers
themselves. Predictions that follow from theorems and tables (Sec. S10 of the Supplemental Material) are not counted here. `paper/guesses.py` makes this page from the stored results.

Of %(all)d single statements %(held)d held and %(failed)d did not, %(good_side)d of them because the result was better than we had thought; %(open)d is undecided.
Several values stand in the order of the first column. **Bold**: outside of what was written; (+): outside on the favorable side.

Six of the failures changed what we did or what we say.

1. We thought that a better second decoder would win back a part of the loss on the path. At every distance examined it wins nothing. So the loss is in the first step, and we turned to what the first step can keep and hand on.
2. We thought that a network that fails on fewer pairs of faults than matching also makes fewer errors from pairs. Weighted by probability it makes more. Since then we do not compare counts of failing sets without their probabilities.
3. We thought that the advice of a released network would also help, by up to 30 %% at low noise, a matching that uses both kinds of detectors. It helped in no setting, and with more trust it did harm. Hence the use of the network for the work and not for advice.
4. We thought that the share of the events in the rounds around a doubt would hardly change with the length of the computation. From 13 to 50 cycles it grows by a third to a half. After 50 cycles it stays.
5. We thought that a threshold of 35 %% of D with four rounds on each side would do at every distance. From d = 17 on it does not.
6. We thought that the rule would also save time with a single matching as the strong decoder. With our first program, which calculated one matching for every round, it did not. So we looked for a way without these matchings; with it the rule needs less time than the matching alone.
"""


def plain(t):
    """a cell or caption of the tables as Markdown (formulas stay between dollar signs)"""
    inner = r"([^{}]*(?:\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}[^{}]*)*)"
    t = re.sub(r"\{\\boldmath\s*\\textbf\{" + inner + r"\}\}", r"**\1**", t)
    t = re.sub(r"\\textbf\{" + inner + r"\}", r"**\1**", t)
    t = re.sub(r"\\emph\{" + inner + r"\}", r"*\1*", t)
    t = re.sub(r"\$\^\{?\\dagger\}?\$", " (+)", t)
    t = re.sub(r"\\cite\{([a-z0-9]+)\}", r"[\1]", t)
    t = re.sub(r"(?:Table|Sec\.|Tables|Secs\.)~?\\ref\{[^{}]*\}", "the Supplemental Material", t)
    t = re.sub(r"~?\(?\\ref\{[^{}]*\}\)?", "", t)
    t = re.sub(r"\s*\((?:Table|Tables|Sec\.|Secs\.)[^()]*\\ref[^()]*\)", "", t)
    for a, b in ((r"$\dagger$", " (+)"), (r"\dagger", "(+)"), (r"\,\%", " %"), (r"\%", "%"), (r"\,", " "), ("~", " "), ("--", "\u2013"), ("|", "\\|")):
        t = t.replace(a, b)
    return t.strip()


def page(parts):
    out = [HEAD % COUNT]
    for name, caption, rows in parts:
        out += ["", "## " + plain(caption).replace("Expected and found: ", "").capitalize(), "", "| quantity | expected | found |", "|---|---|---|"]
        out += ["| " + " | ".join(plain(x) for x in r) + " |" for r in rows]
    with open(os.path.join(HERE, "expectations.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(out) + "\n")


def main():
    v = V.values()
    names, parts = [], []
    for part in (path, doubts, windows, coming, more, low, best, second, frame, syc):
        before = dict(COUNT)
        got = part(v)
        if got is None:
            continue
        name, caption, rows = got
        write(name, caption, rows)
        names.append(name)
        parts.append(got)
        print("%-13s %2d rows; %3d statements, %3d held, %2d outside on the favorable side, %2d open" % ((name, len(rows)) + tuple(COUNT[k] - before[k] for k in ("all", "held", "good_side", "open"))))
        for r in rows:
            print("    ", " | ".join(r))
    COUNT["failed"] = COUNT["all"] - COUNT["held"] - COUNT["open"]
    json.dump(COUNT, open(os.path.join(HERE, "..", "results", "guesses_summary.json"), "w", encoding="utf-8"), indent=1)
    page(parts)
    print(COUNT)


if __name__ == "__main__":
    main()
