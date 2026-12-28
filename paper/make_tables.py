#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_tables.py -- the tables of the Supplemental Material, written from the stored results (nothing is typed by hand).

    python -I -X utf8 -B make_tables.py          writes tables/*.tex
"""
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "results"))
import values as V  # noqa: E402

OUT = os.path.join(HERE, "tables")
j = V.j


def num(x):
    """1234567 -> 1\\,234\\,567; four figures stay together"""
    if x is None:
        return "--"
    s = "%d" % x
    if len(s) < 5:
        return s
    parts = []
    while s:
        parts.insert(0, s[-3:])
        s = s[:-3]
    return r"\,".join(parts)


def f(x, n=2):
    return "--" if x is None else "%.*f" % (n, x)


USED = {"doubts", "longruns", "front5", "time", "hand", "laws", "ties", "blind", "twins", "halves", "confirm", "others", "pairs", "threshold", "erased", "behind", "rules", "sims", "longsims", "lastcheck", "cross", "frontdoubt", "frame", "low", "tests", "best", "middle", "opinion", "front", "frontsyc"}


def table(name, caption, spec, head, rows, note=None, star=False, small=False, main=False, sep=None):
    """one table; rows are lists of ready strings, None is a rule; main: a table of the main text"""
    if name not in USED:
        return name + " (not used)"
    e = "table*" if star else "table"
    t = ["\\begin{%s}[%s]" % (e, "t" if main else "tbp"), "\\caption{\\label{%s:%s}%s}" % ("tab" if main else "stab", name, caption)] + (["\\footnotesize"] if small else []) + (["\\setlength{\\tabcolsep}{%s}" % sep] if sep else []) + ["\\begin{ruledtabular}", "\\begin{tabular}{%s}" % spec]
    t += [h + r" \\" for h in (head if isinstance(head, list) else [head])] + [r"\colrule"]
    for r in rows:
        t.append(r"\colrule" if r is None else " & ".join(r) + r" \\")
    t += ["\\end{tabular}", "\\end{ruledtabular}"] + ([note] if note else []) + ["\\end{%s}" % e, ""]
    open(os.path.join(OUT, name + ".tex"), "w", encoding="utf-8", newline="\n").write("\n".join(t))
    return name


def main():
    os.makedirs(OUT, exist_ok=True)
    v = V.values()
    g = lambda k: v.get(k)                                                              # noqa: E731
    late = "cl.accurate.d7.c50.runs" in v                                                # Accurate on all runs (log 443)
    large = ((5, 13), (7, 10), (7, 13), (7, 30), (7, 50), None) if late else ((5, 13), (7, 13), (7, 30), None)
    done = []

    # ------------------------------------------------------------ the supplement: long computations, and the processor of 2022 (called_read.py, new runs)
    def new_rows(prefix, first, table2=()):
        out = []
        for d, c in sorted({(int(k.split(".")[-3][1:]), int(k.split(".")[-2][1:])) for k in v if k.startswith(prefix + ".fast.d") and k.count(".") == prefix.count(".") + 4 and k.endswith(".runs")}):
            k = "%s.fast.d%d.c%d." % (prefix, d, c)
            if (d, c) in table2:                                                         # the runs of the table of the main text, decoded again (log 461)
                continue
            out.append([first if not out else "", "%d" % d, "%d" % c, num(v[k + "runs"]), num(v[k + "strong"]), f(100 * v[k + "left.share"], 1), f(v[k + "left.ratio"]), f(100 * v[k + "any.share"], 1),
                        f(100 * v[k + "doubt"], 1), f(100 * v[k + "share"], 1), "%.3f [%.3f, %.3f]" % (v[k + "ratio"], v[k + "lo"], v[k + "hi"]), f(100 * v[k + "check.share"], 1), f(v[k + "check.ratio"], 3)])
        return out
    a, b = new_rows("cln", "2024", ((3, 13), (5, 13), (7, 10), (7, 13), (7, 30), (7, 50))), new_rows("cln.s", "2022")
    if a or b:
        done.append(table("longruns", "Long computations on the processor of 2024, and the processor of 2022, with Fast and the rule of Table~\\ref{M-tab:doubts}; columns as there. These runs were decoded after the rule had been fixed.",
                          "lrrrrrrrrrrrr", ["& & & & errors, & \\multicolumn{2}{c}{leftovers} & whole & \\multicolumn{3}{c}{rounds around a doubt} & \\multicolumn{2}{c}{with the last check}",
                                            "processor & $d$ & cycles & runs & all & share & ratio & share & runs & share & ratio & share & ratio"], a + ([None] if a and b else []) + b, star=True))

    # ------------------------------------------------------------ the main text: what to pass on, on a processor
    rows = []
    for net, name, G in (("fast", "Fast", ((5, 13), (7, 10), (7, 13), (7, 30), (7, 50), None)), ("accurate", "Accurate", large)):
        for g0 in G:
            k = "cl.%s.%s" % (net, "d%d.c%d." % g0 if g0 else "")
            rows.append([name if g0 == G[0] else "", "%d" % g0[0] if g0 else "all", ("%d" % g0[1] + ("$^{a}$" if net == "accurate" and g0 == (7, 13) else "")) if g0 else "", num(v[k + "runs"]), num(v[k + "strong"]),
                         f(100 * v[k + "left.share"], 1), f(v[k + "left.ratio"]), f(100 * v[k + "any.share"], 1), f(v[k + "any.ratio"]),
                         f(100 * v[k + "doubt"], 1), f(100 * v[k + "share"], 1), num(v[k + "errors"]), "%.3f [%.3f, %.3f]" % (v[k + "ratio"], v[k + "lo"], v[k + "hi"]),
                         f(100 * v[k + "check.share"], 1), f(v[k + "check.ratio"], 3)])
        rows.append(None)
    done.append(table("doubts", "What a released network can pass on to correlated matching, on runs of a superconducting processor~\\cite{google2025belowdata}. \\emph{Errors, all}: errors of correlated matching on all events. "
                      "\\emph{Share}: events that it sees, in \\% of all events of the runs. \\emph{Ratio}: errors of the final answer in units of those of correlated matching on all events; 95\\,\\% intervals in brackets. "
                      "\\emph{Whole runs}: every run that has leftovers, or that fails the last check, is passed on as a whole; for whole runs with a round in doubt see the text. "
                      "A round is in doubt if $\\delta_t<10$ or $\\rho_t<D/2$; four rounds before and after it are marked. \\emph{Runs}: runs with a round in doubt, in \\%. "
                      "With the last check a run goes to the strong decoder once more if the margin of the final correction is below $d/2$ faults; events that it sees twice count twice.",
                      "lrrrrrrrrrrrrrr", ["& & & & errors, & \\multicolumn{2}{c}{leftovers} & \\multicolumn{2}{c}{whole runs} & \\multicolumn{4}{c}{rounds around a doubt} & \\multicolumn{2}{c}{with the last check}",
                                          "network & $d$ & cycles & runs & all & share & ratio & share & ratio & runs & share & errors & ratio & share & ratio"], rows[:-1], star=True, main=True,
                      note="$^{a}$ With the slightly wider definition of $\\delta_t$ described in Appendix~\\ref{app:methods}."))

    # ------------------------------------------------------------ behind the leftovers, and every rule for passing on
    rows = []
    w = lambda k: "%.3f [%.3f, %.3f]" % (v[k], v[k + ".lo"], v[k + ".hi"])                 # noqa: E731
    for net, name, G in (("fast", "Fast", ((3, 13), (5, 13), (7, 10), (7, 13), (7, 30), (7, 50), None)), ("accurate", "Accurate", ((3, 13),) + large)):
        for g0 in G:
            k = "bl.%s.%s" % (net, "d%d.c%d." % g0 if g0 else "")
            rows.append([name if g0 == G[0] else "", "%d" % g0[0] if g0 else "5, 7", "%d" % g0[1] if g0 else "all", num(v[k + "shots"]), num(v[k + "all.plain"]), num(v[k + "all.strong"]), w(k + "all"),
                         num(v[k + "left.plain"]), num(v[k + "left.strong"]), w(k + "left")])
        rows.append(None)
    done.append(table("behind", "Behind the leftovers the two decoders meet. Errors of plain and of correlated matching on the same runs of a superconducting processor~\\cite{google2025belowdata}, once on all events and once on what the released network leaves "
                      "(plain matching on the leftovers is the released pipeline). Ratio: correlated against plain matching, with its 95\\,\\% interval from the runs on which exactly one of the two is wrong.", "lrrrrrrrrr",
                      ["& & & & \\multicolumn{3}{c}{all events} & \\multicolumn{3}{c}{what the network leaves}", "network & $d$ & cycles & runs & plain & correlated & ratio & plain & correlated & ratio"], rows[:-1], star=True))
    rows = []
    w = lambda k: "%.3f [%.3f, %.3f]" % (v[k + "ratio"], v[k + "lo"], v[k + "hi"])         # noqa: E731
    for one in [("what the network leaves", "cl.%s.left.")] + [("with the corrections that touch it" if n == 0 else "with those within %d step%s of it" % (n, "" if n == 1 else "s"), "cl.%%s.box%d." % n) for n in range(5)] + [("what the network leaves, with the last check", "ca.%s."),
            None, ("rounds around a doubt, $G=6$", "cl.%s.safe6."), ("rounds around a doubt, $G=10$", "cl.%s."), ("rounds around a doubt, $G=15$", "cl.%s.safe15."), ("$G=10$, with the last check", "cl.%s.check."),
            None, ("only the sign $\\delta_t<10$", "sg.%s.delta."), ("only the sign $\\rho_t<D/2$", "sg.%s.room."),
            None, ("whole runs with a round in doubt", "cl.%s.whole."), ("whole runs with leftovers or without a proof", "cl.%s.any.")]:
        if one is None:
            rows.append(None)
            continue
        name, k = one
        rows.append([name] + [x for m in ("fast", "accurate") for x in (f(100 * v[k % m + "share"], 1), num(v[k % m + "errors"]), w(k % m))])
    done.append(table("rules", "Everything that was tried as input of the strong decoder, on the runs of Table~\\ref{M-tab:doubts} together (%s runs; correlated matching on all events makes %s errors). "
                      "\\emph{Share}: events that correlated matching sees, in \\%%. Four rounds are added on each side of a round in doubt." % (num(v["cl.fast.runs"]), num(v["cl.fast.strong"])),
                      "lrrrrrr", ["& \\multicolumn{3}{c}{Fast} & \\multicolumn{3}{c}{Accurate}", "passed on & share & errors & ratio & share & errors & ratio"], rows, star=True))
    rows = []
    for new in ("", "new"):
        S = "cs" if new else "cs0"
        cases = sorted({(int(k.split(".")[2][1:]), k.split(".p")[1].rsplit(".", 1)[0]) for k in v if k.startswith(S + ".fast.") and k.endswith(".runs") and k.count(".") == 5})
        for d, x in cases:
            k, q = "%s.fast.d%d.p%s." % (S, d, x), "%s.fast.d%d.p%s." % ("dsim" if new else "dsim0", d, x)
            if v[k + "runs"] < 5000:
                continue
            if not v.get(k + "strong"):                                                   # no error of the strong decoder: only the shares can be given
                rows.append(["%d" % d, x, num(v[k + "runs"]), "0", "--", "--", f(100 * v[k + "left.share"], 1), "--", f(100 * v[k + "safe35.share"], 2), "--", f(100 * v[k + "doubt"], 2), f(100 * v[k + "share"], 2), "--", f(100 * v[k + "whole.share"], 2), "--"])
                continue
            rows.append(["%d" % d, x, num(v[k + "runs"]), num(v[k + "strong"]), f(v[q + "gain.all"], 1), f(v[q + "gain.left"]), f(100 * v[k + "left.share"], 1), f(v[k + "left.ratio"], 1),
                         f(100 * v[k + "safe35.share"], 1), "%.2f [%.2f, %.2f]" % (v[k + "safe35.ratio"], v[k + "safe35.lo"], v[k + "safe35.hi"]),
                         f(100 * v[k + "doubt"], 1), f(100 * v[k + "share"], 1), "%.2f [%.2f, %.2f]" % (v[k + "ratio"], v[k + "lo"], v[k + "hi"]), f(100 * v[k + "whole.share"], 1), f(v[k + "whole.ratio"])])
        if rows and rows[-1] is not None:
            rows.append(None)
    done.append(table("sims", "Simulated circuit noise, Fast, $d$ rounds, both bases. \\emph{Errors, all}: errors of correlated matching on all events. \\emph{Gain}: errors of plain matching over those of correlated matching, on all events and on the leftovers. "
                      "Then, for everything that can be passed on, the share of the events that correlated matching sees (\\%) and its errors in units of those on all events. Rounds around a doubt: thresholds $G$ of 35 and 50\\,\\% of $D$, four rounds on each side. "
                      "The first threshold was fixed before these runs. The second was read on the runs of the upper part, and then fixed before those of the lower part. In the settings with a dash correlated matching made no error, and there only the shares are of use.", "rrrrrrrrrrrrrrr",
                      ["& & & errors, & \\multicolumn{2}{c}{gain on} & \\multicolumn{2}{c}{leftovers} & \\multicolumn{2}{c}{$G=0.35D$} & \\multicolumn{3}{c}{$G=0.5D$} & \\multicolumn{2}{c}{whole runs, $G=0.5D$}",
                       "$d$ & $p\\,(\\%)$ & runs & all & all & left & share & ratio & share & ratio & runs & share & ratio & share & ratio"], rows[:-1], star=True, small=True))

    rows = []
    for d, c in ((5, 13), (5, 30), (5, 50), (5, 110), (7, 10), (7, 13), (7, 30), (7, 50), (7, 110), (7, 250)) if "lc.d7.c110.runs" in v else ():
        k = "lc.d%d.c%d." % (d, c)
        rows.append(["%d" % d, "%d" % c, num(v[k + "runs"]), f(100 * v[k + "fails.part"], 1), f(100 * v[k + "never"] / v[k + "runs"], 1)] + [x for a in ("before", "whole", "local", "local0") for x in (f(100 * v[k + a + ".share"], 1), f(v[k + a + ".ratio"], 3))])
    if rows:
        done.append(table("lastcheck", "The last check on the processor, Fast, with $\\delta_t$ as in Eq.~(\\ref{M-eq:signs}). \\emph{Fails}: runs whose final correction has a margin below $d/2$ faults somewhere after step 3, in \\%%. "
                          "\\emph{Never}: runs in which this remains so even if correlated matching sees all events. Then, without the check, with whole runs passed on, with zones of at most eight rounds on each side and with zones of any size: "
                          "share of the events that correlated matching sees, each event counted once (\\%%), and errors in units of those that it makes on all events. At 250 cycles there are only %s errors." % num(v["lc.d7.c250.strong"]),
                          "rrrrrrrrrrrrr", ["& & & & & \\multicolumn{2}{c}{no check} & \\multicolumn{2}{c}{whole runs} & \\multicolumn{2}{c}{eight rounds} & \\multicolumn{2}{c}{any size}", "$d$ & cycles & runs & fails & never & share & ratio & share & ratio & share & ratio & share & ratio"], rows, star=True, small=True))
    ds = [d for d in (13, 17) if "ls.d%d.runs" % d in v]
    if ds:
        cell = lambda d, a: ([f(100 * v["ls.d%d.%s.share" % (d, a)], 1), "%.3f [%.3f, %.3f]" % tuple(v["ls.d%d.%s.%s" % (d, a, x)] for x in ("ratio", "lo", "hi"))] if a != "left"                # noqa: E731
                             else [f(100 * v["ls.d%d.left.share" % d], 1), "%.2f [%.2f, %.2f]" % tuple(v["ls.d%d.left.%s" % (d, x)] for x in ("ratio", "lo", "hi"))])
        rows = [["leftovers"] + sum((cell(d, "left") for d in ds), [])]
        for G, name in ((35, "$G=0.35D$"), (50, "$G=0.5D$")):
            rows += [None] + [[t] + sum((cell(d, "%s%d" % (a, G)) for d in ds), []) for a, t in (("r", name + ", four rounds on each side"), ("w", name + ", $(d-1)/2$ rounds on each side"), ("a", name + ", whole runs"))]
        done.append(table("longsims", "Simulated computations of $3d$ rounds, Fast, noise 0.5\\,\\%%: %s. For everything that can be passed on, the share of the events that correlated matching sees (\\%%) and the errors in units of those that it makes on all events."
                          % "; ".join("$d=%d$, %s runs, %s errors of correlated matching on all events" % (d, num(v["ls.d%d.runs" % d]), num(v["ls.d%d.strong" % d])) for d in ds),
                          "l" + "rr" * len(ds), [" & ".join([""] + ["\\multicolumn{2}{c}{$d=%d$, %d rounds}" % (d, v["ls.d%d.rounds" % d]) for d in ds]), " & ".join(["passed on"] + ["share", "ratio"] * len(ds))], rows))

    # ------------------------------------------------------------ where the errors cross, and the doubts in front of the best published decoders
    rows = []
    at = lambda k: "%.2f [%.2f, %.2f]" % (v[k], v[k + ".lo"], v[k + ".hi"]) if k in v and v[k] < 0.995 and v[k + ".hi"] < 0.995 else ("%s [%.2f, --]" % ("%.2f" % v[k] if v[k] < 0.995 else "--", v[k + ".lo"]) if k in v else "--")      # noqa: E731
    for name, k in (("processor, Fast, $d=7$; 10, 30, 50 cycles", "cr.fast7."), ("processor, Fast, all of Table~\\ref{M-tab:doubts}", "cr.fast."), ("processor, Accurate, $d=7$; 10, 30, 50 cycles", "cr.accurateL.") if late else ("processor, Accurate, $d=7$; 13, 30 cycles", "cr.accurate7."), ("processor, Accurate, all of Table~\\ref{M-tab:doubts}", "cr.accurate.")):
        rows.append([name, num(v[k + "runs"])] + [at(k + x) for x in ("library", "harmony", "libra")])
    rows.append(None)
    for d, p in ((9, "0.3"), (9, "0.4"), (9, "0.5"), (13, "0.2"), (13, "0.3"), (13, "0.4"), (13, "0.5"), (17, "0.5"), (17, "0.6"), (21, "0.5"), (21, "0.6")):
        k = "cr.fast.d%d.p%s" % (d, p)
        if k in v and v[k + ".lo"] > 0 and sum(v.get("%s.fast.d%d.p%s.all.strong" % (s, d, p)) or 0 for s in ("dsim0", "dsim")) >= 20:
            rows.append(["simulated, Fast, $d=%d$, noise %s\\,\\%%" % (d, p), num(v[k + ".runs"]), at(k), "--", "--"])
    rows.append(["simulated, Fast, all", num(v["cr.sim.runs"]), at("cr.sim"), "--", "--"])
    done.append(table("cross", "Where the errors cross. The runs are sorted by their least $\\delta_t$, in units of $D$; given is the value at which the released pipeline and the strong decoder are wrong equally often, with its 95\\,\\% interval, "
                      "from a regression on the runs in which exactly one of them is wrong. A dash as the upper end: the strong decoder may be ahead up to $\\delta_t=D$. Settings with fewer than 20 errors of the strong decoder are only in the last line.",
                      "lrrrr", "runs & number & correlated matching & Harmony & Libra", rows, star=True))
    rows = []
    longer = tuple(g0 for g0 in ((5, 30), (5, 50), (5, 110), (7, 110), (7, 250)) if "fd.fast.d%d.c%d.runs" % g0 in v)
    for net, name, G in (("fast", "Fast", ((5, 13), (7, 10), (7, 13), (7, 30), (7, 50), None)), ("fastL", "Fast, longer", longer + (None,) if longer else ()), ("accurate", "Accurate", large)):
        for g0 in G:
            k = "fd.%s.%s" % (net.replace("L", "") if g0 else net, "d%d.c%d." % g0 if g0 else "")
            row = [name if g0 == G[0] else "", "%d" % g0[0] if g0 else "all", "%d" % g0[1] if g0 else "", num(v[k + "runs"]), f(100 * v[k + "harmony.g10.handed"], 1), f(100 * v[k + "harmony.g15.handed"], 1)]
            for dec in ("harmony", "libra"):
                if k + dec + ".alone" in v:
                    row += [num(v[k + dec + ".alone"])] + ["%.3f [%.3f,\\,%.3f]" % tuple(v[k + dec + "." + g + a] for a in (".ratio", ".lo", ".hi")) for g in ("g10", "g15")]
                else:
                    row += ["--", "--", "--"]
            rows.append(row)
        if G:
            rows.append(None)
    done.append(table("frontdoubt", "The doubts in front of the two ensembles of matchings whose answers are deposited with the data of the processor~\\cite{google2025belowdata}. A run whose least $\\delta_t$ is below $G$, or whose margin is below $D/2$, is answered by the ensemble, every other run by the released pipeline. "
                      "\\emph{Runs passed on} in \\%. \\emph{Alone}: errors of the ensemble on all runs. Ratio: errors of the pair in these units. The rule with $G=10$ and its test were fixed before; $G=15$ was read on the same runs. For the longer computations both thresholds were fixed before. For Accurate $G=15$ was then tested on 500\\,000 runs that it had not decoded before (see the text).",
                      "lrrrrrrrrrrr", ["& & & & \\multicolumn{2}{c}{runs passed on} & \\multicolumn{3}{c}{Harmony} & \\multicolumn{3}{c}{Libra}",
                                       "network & $d$ & cycles & runs & $G=10$ & 15 & alone & $G=10$ & $G=15$ & alone & $G=10$ & $G=15$"], rows[:-1], star=True, small=True, sep="1.2pt"))

    # ------------------------------------------------------------ the main text: in front of five decoders, and the control with plain matching first
    ci = lambda k: "%.3f [%.3f, %.3f]" % (v[k + "ratio"], v[k + "lo"], v[k + "hi"])       # noqa: E731
    rows = []
    for net, name in (("fast", "Fast"), ("accurate", "Accurate")):
        first = True
        for dec, dname in (("library", "correlated matching, public library"), ("corr", "correlated matching, deposited"), ("own", "correlated matching, ours"), ("harmony", "Harmony, an ensemble"), ("libra", "Libra, an ensemble$^{a}$")):
            k = "fd.%s.%s." % (net + "7" if dec == "libra" else net, dec)
            if k + "alone" not in v:
                continue
            rows.append([name if first else "", "\\multicolumn{1}{l}{%s}" % dname, num(v[k + "alone"]), f(100 * v[k + "g10.handed"], 1), ci(k + "g10."), f(100 * v[k + "g15.handed"], 1), ci(k + "g15."), f(v[k + "first.same.ratio"], 3)])
            first = False
        rows.append(None)
    done.append(table("front5", "The doubts in front of five strong decoders, on the runs of Table~\\ref{tab:doubts}. A run with a round in doubt is passed on as a whole. The threshold $G=15$ was chosen on a part of these runs, among four; its test on other runs is in the text. \\emph{Alone}: errors of the strong decoder on all runs. "
                      "\\emph{Runs}: runs passed on, in \\%. \\emph{Ratio}: errors of the pair in units of those of the strong decoder alone, with 95\\,\\% intervals. "
                      "\\emph{Matching first}: the same ratio with plain matching in the place of the network, if it passes on as many runs as the network does with $G=10$, those in which its two answers are closest.",
                      "llrrrrrr", ["& & & \\multicolumn{2}{c}{$G=10$} & \\multicolumn{2}{c}{$G=15$} & matching",
                                   "network & \\multicolumn{1}{l}{strong decoder} & alone & runs & ratio & runs & ratio & first"], rows[:-1], star=True, main=True,
                      note="$^{a}$ Deposited for $d=7$ with 10, 30 and 50 cycles only, %s runs." % num(v["fd.fast7.runs"])))

    # ------------------------------------------------------------ what the rule costs behind the network
    if "te.runs" in v:
        rows, sim = [], "simulated, 0.%d\\,\\%%"
        for k, name, d in [("te.d7.c%d." % c, "processor, %d cycles" % c, 7) for c in (10, 30, 50)] + [("te.sim.d%d.%s" % (d, q), sim % p, d) for d, q, p in ((9, "", 5), (13, "p0.3.", 3), (13, "", 5), (17, "p0.3.", 3), (17, "", 5), (21, "p0.3.", 3), (21, "", 5))]:
            if k + "runs" in v:
                rows.append(["%d" % d, name, num(v[k + "runs"]), f(v[k + "events"], 0), "%.0f" % v[k + "micro"], f(100 * v[k + "doubt"], 0), f(v[k + "left"], 2), f(v[k + "signs"], 2), f(v[k + "again"], 2), f(v[k + "check"], 2), f(v[k + "all"], 2)])
        done.append(table("time", "What the rule costs behind the network Fast on one core of a cloud server. \\emph{Events}: per run. \\emph{Alone}: time of correlated matching of all events, in microseconds per run. \\emph{Runs}: runs with a round in doubt, in \\%. "
                          "The other columns are times in units of that of correlated matching: plain matching of the leftovers, the two signs, correlated matching of the runs in doubt, the last check of every run, and all this together. Four rounds on each side; $G=10$ on the processor, $G=D/2$ in the simulations.",
                          "rlrrrrrrrrr", ["& & & & & & \\multicolumn{5}{c}{in units of ``alone''}", "$d$ & runs from & number & events & alone & runs & leftovers & signs & second call & last check & together"], rows, star=True))

    # ------------------------------------------------------------ a first stage written by hand
    if "bh.pool.runs" in v:
        rows = []
        for k in sorted((k[:-5] for k in v if k.startswith("bh.d") and k.endswith(".runs")), key=lambda k: (int(k.split(".")[1][1:]), -float(k.split(".p")[1]))):
            z = lambda a, q=".": "%.3f\\,[%.3f, %.3f]" % (v[k + q + a], v[k + q + a + ".lo"], v[k + q + a + ".hi"])                 # noqa: E731
            rows.append([k.split(".")[1][1:], f(float(k.split(".p")[1]) / 10, 1), num(v[k + ".runs"]), num(v[k + ".strong"]), f(100 * v[k + ".left.share"], 0), z("left").replace(".000", ".000"),
                         f(100 * v[k + ".doubts.share"], 0), z("doubts"), num(v[k + ".other"])])
        done.append(table("hand", "A first stage written by hand, in simulated circuit noise: it clears every group of neighboring events that a single mechanism explains. \\emph{Alone}: errors of correlated matching on all events. "
                          "\\emph{Share}: events that it sees, in \\%. \\emph{Ratio}: errors in units of ``alone'', with 95\\,\\% interval. Rounds in doubt: $G=D/2$, four rounds on each side, last check. "
                          "Last column: runs in which the pair answers differently from correlated matching.",
                          "rrrrrrrrr", ["& & & & \\multicolumn{2}{c}{leftovers passed on} & \\multicolumn{2}{c}{doubts passed on} & other", "$d$ & $p$ (\\%) & runs & alone & share & ratio & share & ratio & answer"], rows))

    # ------------------------------------------------------------ faults on the path
    taus = ("2", "3/2", "4/3", "1", "2/3", "1/2")
    rows = []
    for d in (9, 11, 13, 15, 17, 19, 21, 25, 29, 33, 37, 41, 51, 61, 81, 101):
        rows.append(["%d" % d] + [num(g("law.fast.d%d.t%s" % (d, t))) for t in taus] + [num(g("law.accurate.d%d.t%s" % (d, t))) for t in taus]
                    + [num(g("careful.k2.d%d" % d)), num((d + 1) // 2)])
    done.append(table("laws", "Fewest faults on a straight logical path (basis $X$, one round) that defeat the final answer, for both networks and six levels of trust; "
                      "$\\tau=2$ is the released use. The careful rule has the view of Fast (Sec.~\\ref{ssec:tables}). For $d\\le17$ the numbers were measured on the complete lists of fault sets, "
                      "beyond that they follow from the tables; a dash marks what was not calculated, or a distance at which the view still sees both corners.",
                      "r" + "r" * 6 + "r" * 6 + "rr", ["& \\multicolumn{6}{c}{Fast, $\\tau=$} & \\multicolumn{6}{c}{Accurate, $\\tau=$} & careful & matching",
                                                      "$d$ & " + " & ".join("$%s$" % t for t in taus) + " & " + " & ".join("$%s$" % t for t in taus) + " & rule & alone"], rows, star=True))

    # ------------------------------------------------------------ what the view forces
    rows = []
    for net, W, name in (("fast", 9, "Fast"), ("accurate", 13, "Accurate")):
        x = j("theory", "tie_test_out", "tables_%s.json" % net)
        rows.append([name, "%d" % W, num(x["windows"]), num(x["ties"]), num(x["ties_corrected_by_table"]), num(x["abstentions"]), num(x["false_corrections"]),
                     "$%s$" % x["rho"], "$%s$" % x["floor"], f(v["kept.%s" % net]), f(v["kept.%s.floor" % net])])
    done.append(table("ties", "The trained tables against the smaller explanation, on all complete views of the path. A tie is a view whose two explanations have equally many faults. "
                      "$\\rho$ is the number of edges left per fault in the worst long pattern, $1/\\rho$ the fraction of the guarantee of matching that is kept. "
                      "Changing only the ties, the best choice reaches the limit in both tables (integer program, bounds met).",
                      "lrrrrrrrrrr", ["& & & & corrected & does & corrects & & limit & kept & kept at", "network & $W$ & views & ties & ties & nothing & wrongly & $\\rho$ & of $\\rho$ & $1/\\rho$ & the limit"], rows, star=True))

    # ------------------------------------------------------------ the answers fixed in advance
    L = j("processors", "blind_ledger_results.json")
    text = {"1": "Fast, chosen sets, $d=25$, 41; five levels of trust below 2", "2": "Accurate, chosen sets, $d=33$, 41; the same levels",
            "3": "Fast, all sets of up to $(d-1)/2$ faults, $d=9$ to 17; the same levels", "4": "Fast, the same lists, $d=9$ to 15; trust $1/4$ and $1/10$",
            "5": "Accurate, all sets of up to $(d-1)/2$ faults, $d=9$ to 17; five levels", "6": "both released pipelines, 118 constructed sets, $d=41$",
            "7": "failing sets of Ref.~\\cite{bonilla2026certifiedtests} on a diagonal path, both bases, $d=9$ to 21; seven levels"}
    rows = [[text[k[0]], num(x.get("sets_in")), num(x.get("sets_out")), num(x.get("ties", 0)), num(x["blind"]), num(x["blind_missed"])] for k, x in L["rows"].items()]
    rows += [None, ["different answers in all (519 stand in two rows)", "", "", "", num(L["distinct_blind_answers"]), num(L["distinct_blind_missed"])]]
    done.append(table("blind", "Answers written down before the networks were run on the sets. \\emph{Left out}: sets for which the network lists an edge that is not on the path (a condition fixed in advance). \\emph{Compared}: the other sets. "
                      "\\emph{Near ties}: answers that a rounding could change, set apart in advance. Answers that were known when the prediction was written are not counted.",
                      "lrrrrr", "test & compared & left out & near ties & answers & wrong", rows, star=True))

    # ------------------------------------------------------------ twins and halves
    rows = []
    for net, name in (("fast", "Fast"), ("accurate", "Accurate")):
        for k, x in j("processors", "twins_run_read_results_%s.json" % net)["by_distance"].items():
            rows.append([name, k.split("_d")[1], num(x["pairs"]), num(x["same_residual"]), num(x["wrong_on_the_named_one"]), num(x["all_three"]), num(x["smallest_twins_announced"])])
    done.append(table("twins", "Twins announced from the tables: two sets of at most $(d-1)/2$ faults each on the path that need opposite answers and should leave the same events. "
                      "The last column is the size of the larger set in the smallest pair announced.", "lrrrrrr",
                      ["& & & same events & pipeline wrong & as & smallest", "network & $d$ & pairs & left & on the named one & announced & pair"], rows))
    h = j("processors", "halves_read_fast.json")["by_distance_and_basis"]
    ds = sorted({int(k[1:].split("_")[0]) for k in h})
    rows = [["%d" % d] + [y for b in "XZ" for x in (h["d%d_%s" % (d, b)],) for y in (num(x["sides"]), num(x["twins"]), num(x["released_wrong_A"]), num(x["plain_wrong_A"]))] for d in ds]
    done.append(table("halves", "Shortest logical paths drawn at random through the whole circuit, cut as in Theorem~1 of the main text with one end fault for $E$; Fast network run on both halves. "
                      "\\emph{Twins}: the network leaves the same events on $A$ as on $B$. The released pipeline is then wrong on exactly one of the two; the table counts $A$, and it is $B$ for one pair in each basis at $d=31$. The last columns count the $A$ on which matching alone is wrong as well: "
                      "with the weights of the noise it does not correct every set of $(d-1)/2$ faults, with equal weights it was right on all halves.",
                      "rrrrrrrrr", ["& \\multicolumn{4}{c}{basis $X$} & \\multicolumn{4}{c}{basis $Z$}", "$d$ & pairs & twins & pipeline & matching & pairs & twins & pipeline & matching"], rows, star=True))

    # ------------------------------------------------------------ the released pipelines at distances at which no table had been read
    rows, total = [], 0
    for net, basis, f0 in (("Fast", "X", ("theory", "pilot", "b_result.json")), ("Fast", "Z", ("runs", "output", "law-fastz-confirm", "fastz_confirm_result.json")),
                           ("Accurate", "X", ("runs", "output", "law-acc-confirm", "acc_confirm_result.json")), ("Accurate", "Z", ("runs", "output", "law-accz-confirm", "accz_confirm_result.json"))):
        r = j(*f0)
        r = r["cases"][0]["distances"] if "cases" in r else r.get("distances", r)
        for d, x in r.items():
            a, b, c = (x["tally"][k] for k in ("smallest failing, whole path", "near miss, whole path", "random"))
            assert a["wrong"] == a["n"] and b["wrong"] == 0 and all(y["residual_as_predicted"] == y["n"] for y in (a, b, c))
            total += a["n"] + b["n"] + c["n"]
            rows.append([net, "$%s$" % basis, d, num(x["w_min_path_predicted"]), "%d of %d" % (a["wrong"], a["n"]), "%d of %d" % (b["wrong"], b["n"]), "%d of %d" % (c["residual_as_predicted"], c["n"])])
    done.append(table("confirm", "The released pipelines at distances at which no table had been read, $d$ rounds. The sets and the predictions were fixed before the run. \\emph{Smallest}: number of faults that the tables call sufficient. "
                      "Sets of this size chosen from the tables all fail; sets with one fault less do not; on sets drawn at random the network leaves the announced events. "
                      "The events left were as announced on all %d sets, and so was the answer on the %d for which one had been announced; on the other %d the network was expected to list an edge off the path, and did."
                      % (total, v["confirm.outcomes"], total - v["confirm.outcomes"]),
                      "llrrrrr", ["& & & & \\multicolumn{2}{c}{pipeline wrong on} & random sets", "network & basis & $d$ & smallest & sets of this size & one fault less & as predicted"], rows))

    # ------------------------------------------------------------ all pairs at d = 5
    rows = []
    for t in ("2", "1.5", "1.3333", "1", "0.6667", "0.5", "0.25", "0.1", "0"):
        name = {"2": "2 (released)", "1.5": "3/2", "1.3333": "4/3", "0.6667": "2/3", "0.5": "1/2", "0.25": "1/4", "0.1": "1/10", "0": "0 (matching)"}.get(t, t)
        r = [name]
        for net in ("fast", "accurate"):
            r += [num(v["pairs.%s.t%s" % (net, t)]), num(v["pairs.%s.t%s.ties" % (net, t)]), f(v["pairsw.%s.t%s/plain" % (net, t)])]
        rows.append(r)
    done.append(table("pairs", "All %s pairs of faults at $d=5$ (five rounds, basis $Z$, weights and probabilities of $p=0.3\\,\\%%$). \\emph{Wrong} and \\emph{tie}: number of pairs. "
                      "\\emph{Weighted}: probability of the wrong ones, relative to matching alone. For Accurate at trust 2 the tie is a pair that the released program answers wrongly." % num(v["pairs.n"]),
                      "lrrrrrr", ["& \\multicolumn{3}{c}{Fast} & \\multicolumn{3}{c}{Accurate}", "trust $\\tau$ & wrong & tie & weighted & wrong & tie & weighted"], rows))

    rows = []
    for t in ("2", "1.5", "1", "0.5", "0.25", "0.1"):
        r = [{"2": "2 (pipeline)", "1.5": "3/2", "0.5": "1/2", "0.25": "1/4", "0.1": "1/10"}.get(t, t)]
        for th in ("m2", "m1", "", "1", "2", "5"):
            x = j("processors", "pairs_weighted_fast_d5%s.json" % ("_thr" + th if th else ""))["levels"]
            y = [z for k, z in x.items() if abs(float(k) - float(t)) < 1e-6][0]
            w = [z for k, z in j("processors", "pairs_read_fast_d5%s.json" % ("_thr" + th if th else ""))["table"].items() if abs(float(k) - float(t)) < 1e-6][0]
            r.append(f(y["ratio_to_plain"]) + ("$^*$" if w["ties"] > 50 else ""))
        rows.append(r)
    done.append(table("threshold", "The same pairs if Fast lists a correction only above a threshold of its output (a logit; 0 is the released choice, 2 a probability of 0.88, 5 of 0.993). Probability of the wrong pairs relative to matching alone. "
                      "A star marks entries with many ties, which are not counted (up to %s pairs)." % num(max(w["ties"] for th in ("m2", "m1", "", "1", "2", "5") for w in j("processors", "pairs_read_fast_d5%s.json" % ("_thr" + th if th else ""))["table"].values())),
                      "lrrrrrr", "trust $\\tau$ & $-2$ & $-1$ & 0 & 1 & 2 & 5", rows))
    rows = []
    e6 = lambda x: "0" if x == 0 else "%.2f" % (1e6 * x)                                # noqa: E731
    for k, name in (("plain_matching", "matching of all events"), ("released", "released pipeline"), ("best_second_decoder", "best second decoder"), ("best_second_decoder_told_the_flip", "best second decoder with one more bit"),
                    ("best_raw", "best second decoder with the list")):
        rows.append([name] + [y for net in ("fast", "accurate") for p in (j("processors", "info_price_%s.json" % net)["probability"],) for y in (e6(p[k]), f(p[k] / p["released"]))])
    done.append(table("erased", "All events of at most two faults at $d=5$ (five rounds, basis $Z$, $p=0.3\\,\\%$): probability of a wrong answer from these events, in units of $10^{-6}$, and relative to the released pipeline. "
                      "The best second decoder is a table made for these events. The bit says whether the network flipped the logical answer.", "lrrrr",
                      ["& \\multicolumn{2}{c}{Fast} & \\multicolumn{2}{c}{Accurate}", "decoder & probability & ratio & probability & ratio"], rows))

    # ------------------------------------------------------------ low noise
    names = (("plain", "matching alone"), ("released", "released use, $\\tau=2$"), ("t1", "advice, $\\tau=1$"), ("t23", "advice, $\\tau=2/3$"), ("t12", "advice, $\\tau=1/2$"), ("t14", "advice, $\\tau=1/4$"),
             ("thr2", "released, threshold 2"), ("thr5", "released, threshold 5"))
    cells = [(9, "003"), (9, "002"), (9, "0015"), (9, "001"), (11, "0015")]
    rows = [["shots"] + [num(v["low.d%d.p%s.shots" % c]) for c in cells], None]
    for a, b in names:
        r = [b]
        for d, p in cells:
            k = "low.d%d.p%s.%s" % (d, p, a)
            r.append(num(v[k]) if a == "plain" else "%s; %s (%s, %s)" % (num(v[k]), f(v[k + "/plain"]), f(v[k + ".lo"]), f(v[k + ".hi"])))
        rows.append(r)
    done.append(table("low", "Fast at low noise, all decoders on the same shots (surface-code memory, $d$ rounds, both bases together): wrong answers; ratio to matching alone with its 95\\,\\% interval. "
                      "Matching uses the detectors of one kind.", "lrrrrr", ["& \\multicolumn{4}{c}{$d=9$} & $d=11$", "decoder & $p=0.3\\,\\%$ & $0.2\\,\\%$ & $0.15\\,\\%$ & $0.1\\,\\%$ & $0.15\\,\\%$"], rows, star=True, small=True))

    rows = []
    for d, fn, level in ((9, "read_d9_pooled.txt", "0.00625"), (11, "read_d11.txt", "0.0125")):
        text = open(os.path.join(V.ROOT, "processors", "low_noise", fn), encoding="utf-8").read()
        text = text[text.index("3  THE SENTENCES"):text.index("4  EVERY DECODER")]
        for line in text.splitlines():
            m = re.match(r"  ([RA]\.0\d): .*?p = ([0-9.]+), d = %d[,:] (.*)" % d, line)
            if not m:
                continue
            code, p, rest = m.groups()
            t = re.search(r"trust ([0-9.]+)", rest)
            who = "released" if code[0] == "R" else "advice, $\\tau=%s$" % {"1.0000": "1", "0.5000": "\\frac12"}[t.group(1)]
            other = "matching" if "plain matching" in rest else "released"
            a, b = re.search(r"(\d+) against (\d+) in", rest).groups()
            q = re.search(r"ratio ([0-9.]+) \((?:95 % conditional interval )?([0-9.]+) to ([0-9.]+)\)", rest).groups()
            pv = float(re.search(r"p-value ([0-9.e+-]+?)[.,]?(?: |$)", rest).group(1).rstrip("."))
            e = int(math.floor(math.log10(pv)))
            lev = level if code[0] == "A" else {9: "0.025", 11: "0.05"}[d]
            rows.append(["%d" % d, f(100 * float(p), 2), who, other, a, b, "%s (%s, %s)" % tuple(f(float(z)) for z in q), "$%s$" % (("%.1f\\times10^{%d}" % (pv / 10 ** e, e)) if e < -3 else "%.2g" % pv), lev,
                         "yes" if pv < float(lev) else "no"])
        rows.append(None)
    done.append(table("tests", "The comparisons at low noise that were fixed in advance: exact two-sided sign tests on the shots where exactly one of the two decoders is wrong.", "rrllrrrrrl",
                      ["& & & & \\multicolumn{2}{c}{wrong answers} & & & &", "$d$ & $p\\,(\\%)$ & decoder & against & decoder & other & ratio & $p$-value & level & significant"], rows[:-1], star=True))

    if "front.fast.d7_c13.shots" in v:                                                  # a network in front of other decoders, processor of 2024
        rows = []
        for net, title in (("fast", "Fast"), ("acc", "Accurate")):
            for g in ("d3_c13", "d5_c13", "d7_c10", "d7_c13", "d7_c30", "d7_c50"):
                k = "front.%s.%s." % (net, g)
                if k + "shots" not in v:
                    continue
                pair = lambda a: ["--", "--"] if k + a + ".errors" not in v else [num(v[k + a + ".errors"]), num(v[k + a + ".front"]) + ("" if v[k + a + ".p"] >= .01 else "$^{%s}$" % ("+" if v[k + a + ".worse"] > v[k + a + ".better"] else "-"))]     # noqa: E731
                rows.append([title, g[1], g.split("_c")[1], num(v[k + "shots"]), f(100 * v[k + "share_kept"], 1), f(100 * v[k + "work"], 1), num(v[k + "network"])] + pair("plain") + pair("shot") + pair("harmony_rl") + pair("libra_rl"))
            rows.append(None)
        done.append(table("front", "A released network in front of other decoders, data of the processor. The correction of the released pipeline is kept if nothing is left behind the network and it has a proof in numbers of faults; in "
                          "every other shot the second decoder answers alone. \\emph{Kept}: shots in which the network decides (\\%); \\emph{work}: events of the other shots, in \\% of all events. Then the logical errors of each second decoder alone, and "
                          "with the network in front of it; $+$ and $-$ mark more and fewer errors, sign test, level 0.01. Harmony and Libra are the ensembles whose answers are published with the data.", "lrrrrrrrrrrrrrr",
                          ["& & & & & & & \\multicolumn{2}{c}{matching} & \\multicolumn{2}{c}{weights of the shot} & \\multicolumn{2}{c}{Harmony} & \\multicolumn{2}{c}{Libra}",
                           "network & $d$ & cycles & shots & kept & work & alone " + "& alone & front " * 4], rows[:-1], star=True, small=True))

    if "front.syc.d5.shots" in v:                                                       # the same on the processor of 2022
        rows = []
        for g, d, c in [("d3", 3, "1--25")] + [("d5_c%02d" % c, 5, "%d" % c) for c in (1, 3, 5, 9, 13, 17, 21, 25)] + [("d5", 5, "1--25")]:
            k = "front.syc.%s." % g
            pair = lambda a: [num(v[k + a + ".errors"]), num(v[k + a + ".front"]) + ("" if v[k + a + ".p"] >= .01 else "$^{%s}$" % ("+" if v[k + a + ".worse"] > v[k + a + ".better"] else "-"))]     # noqa: E731
            rows.append(["%d" % d, c, num(v[k + "shots"]), f(100 * v[k + "share_kept"], 1), f(100 * v[k + "work"], 1), num(v[k + "network"])] + pair("plain") + pair("shot") + pair("belief") + pair("tensor"))
            if g == "d3":
                rows.append(None)
        done.append(table("frontsyc", "The same on the processor of 2022~\\cite{google2022data}, with the released Fast network. The rule and what would count against it were fixed before the results of the network on this record were opened. Belief matching and the "
                          "tensor network are the two most accurate decoders whose answers are published with the data. Signs as in Table~\\ref{stab:front}.", "rrrrrrrrrrrrrr",
                          ["& & & & & & \\multicolumn{2}{c}{matching} & \\multicolumn{2}{c}{weights of the shot} & \\multicolumn{2}{c}{belief matching} & \\multicolumn{2}{c}{tensor network}",
                           "$d$ & rounds & shots & kept & work & alone " + "& alone & front " * 4], rows, star=True, small=True))

    if "lvl.shots" in v:                                                                # the certificate at other shares of the distance
        rows = []
        for d, p, x in ((9, "003", 0.3), (9, "002", 0.2), (9, "0015", 0.15), (9, "001", 0.1), (11, "0015", 0.15)):
            k = "lvl.d%d.p%s." % (d, p)
            rows.append(["%d" % d, "%g" % x, num(v[k + "plain"])] + sum([[num(v[k + "t%d" % t])] + ([] if not t else [f(100 * v[k + "t%d.accepted" % t], 1 if t > 60 else 2)]) for t in (0, 50, 60, 75, 100)], []))
        done.append(table("levels", "How much of the distance to ask for. The answer with the listed edges for free is kept if the certificate of Theorem~\\ref{thm:cert} reaches the share $\\theta$ of $D$, otherwise matching of the original "
                          "events answers: errors on the shots of Table~\\ref{stab:low}, and share of the shots with the certificate in \\% (the first 32\\,768 shots of each setting, 65\\,536 at 0.1\\,\\%). $\\theta=0$: no certificate is asked for.", "rrrrrrrrrrrr",
                          ["& & & $\\theta=0$ & \\multicolumn{2}{c}{$\\theta=\\frac12$} & \\multicolumn{2}{c}{$\\theta=0.6$} & \\multicolumn{2}{c}{$\\theta=\\frac34$} & \\multicolumn{2}{c}{$\\theta=1$}",
                           "$d$ & $p\\,(\\%)$ & matching & errors " + "& errors & kept " * 4], rows, star=True))

    # ------------------------------------------------------------ 0.3 to 0.6 per cent
    rows = []
    for c in sorted(j("processors", "blend_read_shots.json"), key=lambda c: (c["d"], -c["p"])):
        k = "mid.d%d.p%s." % (c["d"], ("%g" % c["p"]).replace("0.", ""))
        rows.append(["%d" % c["d"], f(100 * c["p"], 1), num(v[k + "shots"])] + [num(v[k + a]) for a in ("plain", "released", "t1", "t12", "t14", "odds")] + [f(v[k + "odds/plain"])])
    done.append(table("middle", "Fast between 0.3\\,\\% and 0.6\\,\\% noise, basis $X$, wrong answers on the same shots. In the last decoder every mechanism is weighted with the odds that the network gives it, "
                      "in the manner of Ref.~\\cite{bao2026syndrome}. Exploratory: no comparison was fixed in advance.", "rrrrrrrrrr",
                      "$d$ & $p\\,(\\%)$ & shots & matching & released & $\\tau=1$ & $\\tau=\\frac12$ & $\\tau=\\frac14$ & odds & odds/matching", rows, star=True))

    # ------------------------------------------------------------ networks of other groups
    o = j("processors", "others_table.json")
    ds = ("7", "9", "11", "13", "15", "17")
    def entry(net, d):                                                                 # noqa: E306
        if d not in o["fewest"][net]:
            return "--"
        x, w = o["fewest"][net][d], sum(o["wrong_by_size"][net][d])
        assert (x is None) == (w == 0)
        return "none" if x is None else "%d\\ (%s)" % (x, num(w))
    rows = [["matching alone", "--"] + ["%d" % ((int(d) + 1) // 2) for d in ds], None]
    for net, name, stage in (("fast", "Fast~\\cite{nvidia2026isingfast}", "first stage"), ("accurate", "Accurate~\\cite{nvidia2026isingaccurate}", "first stage"),
                             ("quantispect", "convolutions, global gate~\\cite{gao2026quantispect}", "first stage"),
                             ("codecoder alone", "one network per distance~\\cite{guang2026codecoder}, alone", "whole decoder"),
                             ("codecoder as published", "the same, unsure shots to matching", "whole decoder"),
                             ("graph network", "graph network~\\cite{lange2025data}", "whole decoder")):
        rows.append([name, stage] + [entry(net, d) for d in ds])
    done.append(table("others", "Fewest faults on a lightest straight path that make the final answer wrong, and in brackets the number of wrong sets among all sets of one to $(d-1)/2$ faults "
                      "(" + ", ".join(num(2 ** (int(d) - 1) - 1) for d in ds[:-1]) + " and " + num(2 ** 16 - 1) + " sets). \\emph{None}: no set of up to $(d-1)/2$ faults is wrong. Matching alone is right on all of them. "
                      "The last network was released up to $d=9$; a dash marks what does not exist.",
                      "ll" + "r" * len(ds), "network & role & " + " & ".join("$d=%s$" % d for d in ds), rows, star=True))
    rows = []
    for c in ((5, 50, "003"), (5, 50, "005"), (7, 50, "003"), (7, 50, "005"), (9, 50, "003"), (9, 50, "004"), (9, 50, "005"), None, (7, 5, "005"), (9, 10, "005"), (9, 5, "003"), (9, 5, "004"), (9, 5, "005")):
        if c is None:
            rows.append(None)
            continue
        k = "gen.d%d.T%d.p%s." % c
        rows.append(["%d" % c[0], "%d" % c[1], "%.1f" % (int(c[2]) / 10.0), num(v[k + "shots"])] + [num(v[k + a]) for a in ("network", "plain", "library_correlated", "matching", "rule", "second", "worst")])
    done.append(table("own", "Three networks of another group ($d=5$, 7 and 9)~\\cite{lange2026modular} in the simulated setting they were trained for (50 rounds, upper part) and in shorter experiments. Wrong answers on the same shots. "
                      "\\emph{Matching}: of one kind of detectors, correlated (both with the public program), and with weights that depend on the shot. \\emph{Check}: the network behind the check with proof and margin 3. "
                      "\\emph{Second opinion}: matching with these weights, where a differing answer of the network is taken if it passes the check with margin 1. \\emph{Worst}: what the check with margin 3 lets a decoder do that knows the truth and lies.",
                      "rrrrrrrrrrr", ["& & & & & \\multicolumn{3}{c}{matching} & network & second & worst", "$d$ & rounds & $p\\,(\\%)$ & shots & network & one kind & correlated & shot & + check & opinion & possible"], rows, star=True))
    rows = []
    def line(k, data, net):                                                             # noqa: E306
        r = lambda a: f(v[k + a + "/matching"], 3)                                      # noqa: E731
        p = v[k + "network.p"]
        e = int(math.floor(math.log10(p)))
        return [data, net, num(v[k + "shots"]), num(v[k + "matching"]), num(v[k + "network.alone"]), num(v[k + "network"]), r("network"), "%s/%s" % (num(v[k + "network.repaired"]), num(v[k + "network.spoiled"])),
                f(p, 2) if p > 0.01 else "$%.0f\\times10^{%d}$" % (p / 10.0 ** e, e), r("plain"), r("correlated"), r("coin")]
    for d in (3, 5, 7):
        rows.append(line("op.known.d%d." % d, "2024, $d=%d$, 13" % d, "Fast$^a$"))
    rows.append(None)
    for k, data, net in (("op.C1.all.", "2024, $d=7$, 10, 30, 50", "Fast$^b$"), ("op.C2.all.", "2022, $d=5$, 1 to 25", "Fast$^b$"), ("op.C3.all.", "simulated, $d=9$ to 21, $d$", "Fast$^b$"),
                         ("op.C4.all.", "2024, $d=7$, 13", "Accurate$^b$"), ("op.C5.all.", "2024, $d=5$, 13", "Accurate$^b$")):
        if k + "network" in v:
            rows.append(line(k, data, net))
    rows.append(line("op.extra: Willow, d = 3, 13 cycles, Accurate.all.", "2024, $d=3$, 13", "Accurate"))
    rows.append(None)
    rows.append(line("op.gen.all.", "simulated, $d=5$ to 9, 5 to 50", "Ref.~\\cite{lange2026modular}$^c$"))
    done.append(table("opinion", "A network as a second opinion: the answer of matching with weights that depend on the shot, but the answer of the network where the two differ, both have a proof and the lightest explanations differ by at most 1. "
                      "Data of the processors of 2024~\\cite{google2025belowdata} and 2022~\\cite{google2023suppressing} and of simulations. Wrong answers; \\emph{ratio}: to matching alone; repaired and spoiled answers; exact two-sided sign test. Last columns: the ratio if the second opinion comes from matching of one kind of detectors, from correlated matching, or from a coin. "
                      "$^a$The margin 1 was picked on these data. $^b$One of the five tests fixed in advance. $^c$Twelve settings of the circuits for which the networks of that reference were trained.", "llrrrrrrrrrr",
                      ["& & & \\multicolumn{2}{c}{alone} & \\multicolumn{4}{c}{second opinion: the network} & \\multicolumn{3}{c}{or, ratio}", "data, $d$, cycles & network & shots & matching & network & errors & ratio & rep./sp. & $p$ & one kind & corr. & coin"], rows, star=True, small=True, sep="1.2pt"))
    rows = []
    K = j("processors", "what_networks_know.json")
    for d in (3, 5, 7):
        for i, (lo, hi) in enumerate(K["bins"]):
            k = "know.d%d.%d." % (d, i)
            rows.append(["%d" % d, "%s--%s" % (f(lo, 1), f(hi, 1)), f(100 * v[k + "calibrated"], 1), "%s (%s)" % (f(100 * v[k + "all"], 1), num(v[k + "all.n"]))] + ["%s (%s)" % (f(100 * v[k + a], 1), num(v[k + a + ".n"])) for a in ("none", "fast", "accurate", "both")])
        rows.append(None)
    done.append(table("votes", "How often matching with weights that depend on the shot is wrong (in \\%, in brackets the number of shots), by the difference $g$ of the weights of its two lightest explanations and by the votes of the two released networks. "
                      "Shots of the processor with 13 cycles in which both answers have a proof. \\emph{Promised}: the mean of $1/(1+e^{g})$.", "rrrrrrrr",
                      ["& & & & \\multicolumn{4}{c}{networks that contradict matching}", "$d$ & $g$ & promised & all & none & only Fast & only Accurate & both"], rows[:-1], star=True))
    sets = [(9, "003", 0.3), (9, "002", 0.2), (9, "0015", 0.15), (9, "001", 0.1), (11, "0015", 0.15)]
    if "best.d9.p003.shot" in v:
        rows = []
        for d, p, x in sets:
            k = "best.d%d.p%s." % (d, p)
            star = lambda a: "$^*$" if v[k + a + "/shot.p"] < 0.005 else ""                                                         # noqa: E731
            rows.append(["%d" % d, "%g" % x, f(v[k + "shots/1e6"], 2)] + [num(v[k + a]) for a in ("plain", "t14", "corr", "shot")] + [num(v[k + a]) + star(a) for a in ("shot14", "shot12")] +
                        [num(v[k + a]) for a in ("shot1", "released")])
        done.append(table("best", "Low noise, with both kinds of detectors. Logical errors on the shots of Table~\\ref{stab:low}: matching with one kind of detectors alone and with the advice of Fast at trust $1/4$; "
                          "correlated matching of PyMatching; matching with weights that depend on the shot (Sec.~\\ref{ssec:device}), alone and with the advice at trust $1/4$, $1/2$ and 1; and the released pipeline. "
                          "A star marks a significant difference from matching with weights of the shot (ten tests fixed in advance, level 0.005 each).", "rrrrrrrrrrr",
                          ["& & & \\multicolumn{2}{c}{one kind} & & \\multicolumn{4}{c}{weights of the shot} & ",
                           "$d$ & $p\\,(\\%)$ & shots$/10^6$ & alone & $\\tau=\\frac14$ & correlated & alone & $\\tau=\\frac14$ & $\\tau=\\frac12$ & $\\tau=1$ & released"], rows, star=True))
        rows = []
        for d, p, x in sets:
            k = "best.d%d.p%s." % (d, p)
            rows.append(["%d" % d, "%g" % x, num(v[k + "released"])] + sum([[f(100 * v[k + r + ".accepted"], 2), num(v[k + r + ".wrong"]), num(v[k + r + "->corr"]), num(v[k + r + "->shot"])] for r in ("left", "clean", "proof")], []) +
                        [num(v[k + "corr"]), num(v[k + "shot"])])
        done.append(table("recipe", "Commit, prove, fall back. The correction of the released pipeline is kept if nothing is left behind the network, if in addition it has a proof in numbers of faults, or if it has such a proof, "
                          "whatever was left; otherwise a matching of the original events answers. \\emph{Kept}: share of the shots in \\%; \\emph{wrong}: errors among them; then all errors if correlated matching (corr.) or matching "
                          "with weights of the shot (shot) answers the others. Same shots as in Table~\\ref{stab:best}.", "rrrrrrrrrrrrrrrrr",
                          ["& & & \\multicolumn{4}{c}{nothing left} & \\multicolumn{4}{c}{nothing left, and a proof} & \\multicolumn{4}{c}{a proof} & \\multicolumn{2}{c}{alone}",
                           "$d$ & $p\\,(\\%)$ & released " + "& kept & wrong & corr. & shot " * 3 + "& corr. & shot"], rows, star=True, small=True))
    cyc = {7: (10, 13, 30, 50, 110, 250), 5: (13, 30, 50, 110)}
    if any(k.startswith("pl.d") for k in v):
        rows = []
        for d in (5, 7):
            for T in cyc[d]:
                k = "pl.d%d.c%d." % (d, T)
                if k + "shots" not in v:
                    continue
                rate = lambda a: f(v[k + a + ".rate/matching"], 3)                                                                   # noqa: E731
                rows.append(["%d" % d, "%d" % T, num(v[k + "shots"]), num(v[k + "matching"]), num(v[k + "released"]), num(v[k + "released.bit1"]), num(v[k + "released.pl1"]), rate("released.bit1"), rate("released.pl1"),
                             rate("adv0.25"), num(v[k + "late"]), num(v[k + "late.bit3"]), num(v[k + "late.pl3"]), num(v[k + "other"]), num(v[k + "other.bit3"]), num(v[k + "other.pl3"])])
            rows.append(None)
        done.append(table("places", "One bit for the whole run, and place by place. Errors on data of the processor; matching and the check use weights that depend on the shot. \\emph{Second opinion}: the released Fast network with margin 1, "
                          "judged by the answer of the run (bit) or in every place where its correction differs (places); then the error per cycle relative to matching alone, also for the list of the network as advice at trust $1/4$. "
                          "\\emph{Guard}: margin 3, for two broken decoders, the corrections of the network one cycle late and those of another shot.", "rrrrrrrrrrrrrrrr",
                          ["& & & & & \\multicolumn{2}{c}{second opinion} & \\multicolumn{3}{c}{per cycle, relative} & \\multicolumn{3}{c}{guard: one cycle late} & \\multicolumn{3}{c}{guard: other shot}",
                           "$d$ & cycles & shots & matching & Fast & bit & places & bit & places & advice & alone & bit & places & alone & bit & places"], rows[:-1], star=True, small=True))
    DEC = {"matching": "matching", "correlated": "correlated matching", "belief": "belief matching", "tensor": "tensor network", "corr_rl": "correlated, rl", "corr_si": "correlated, si",
           "harmony_rl": "harmony, rl", "harmony_si": "harmony, si", "libra_rl": "synthesis, rl", "their_matching": "matching of the authors", "released": "released Fast", "broken_fast": "Fast, layer missing",
           "broken_accurate": "Accurate, layer missing"}
    if "mar.cells" in v:
        rows = []
        for rec, name in (("willow", "Processor of 2024, other numbers of cycles"), ("syc", "Processor of 2022, 1 to 25 rounds"), ("dyn", "Dynamic circuits, processor of 2024"), ("ibm", "Processor of another maker, 5 to 50 rounds"),
                          ("ibm_stability", "The same processor, stability experiments")):
            if any("mar.%s.d%d.shots" % (rec, d) in v for d in (3, 5, 7)):
                rows.append(["\\multicolumn{11}{l}{\\emph{%s}}" % name])
            for d in (3, 5, 7):
                k = "mar.%s.d%d." % (rec, d)
                if k + "shots" not in v:
                    continue
                first = ["%d" % d, f(v[k + "shots"] / 1e6, 2), num(v[k + "matching"]), f(100 * v[k + "both"], 1), f(v[k + "worst/matching"], 2)]
                for a in ("harmony_rl", "libra_rl", "tensor", "harmony_si", "corr_rl", "corr_si", "belief", "correlated", "their_matching", "released", "broken_fast", "broken_accurate"):
                    if k + a + ".g3" in v:
                        part = "" if v[k + a + ".shots"] == v[k + "shots"] else "$^a$"
                        rows.append(first + [DEC[a] + part, num(v[k + a]), num(v[k + a + ".proof"]), num(v[k + a + ".g3"]), "%s(%d)" % (f(v[k + a + ".g3/alone"], 3), max(1, round(1000 * v[k + a + ".g3.half"] / 1.96))), f(100 * v[k + a + ".g3.kept"], 2)])
                        first = [""] * 5
                rows.append(None)
        done.append(table("records", "The rule with proof and margin 3 on records that had not been looked at when the margin was fixed: the processor of 2024 with other numbers of cycles~\\cite{google2025belowdata}, that of 2022~\\cite{google2022data}, "
                          "dynamic circuits~\\cite{google2024dynamicdata}, and a processor of another maker~\\cite{lange2026data}. Errors of matching with weights that depend on the shot, to which the check falls back; share of the shots in which "
                          "both answers have a proof; errors of the worst decoder conceivable behind the check, in units of those of matching; then published decoders as they are, with a proof required, and with proof and margin 3, with the "
                          "ratio of the last to the first (standard error of the last digits in parentheses) and the share of their answers that is kept.", "rrrrrlrrrrr",
                          ["& shots & & both & worst/ & & & & proof and & & kept", "$d$ & $/10^6$ & matching & (\\%) & matching & decoder & as it is & proof & margin 3 & ratio & (\\%)"], rows[:-1],
                          note="$^a$ Only a part of these shots." if any("$^a$" in " ".join(r) for r in rows if r) else None, star=True, small=True))
    if "syc.d5.g3" in v:
        rows = []
        for a, name in (("plain", "matching, one kind of detectors"), ("released", "released Fast pipeline"), ("list", "Fast, list at trust 1"), ("own", "Fast behind its own proof (numbers of faults)"),
                        ("shot", "matching, weights of the shot"), ("guard", "Fast behind a proof"), ("g3", "Fast behind proof and margin 3"), ("pub_matching", "authors: matching"), ("pub_correlated", "authors: correlated matching"),
                        ("pub_belief", "authors: belief matching"), ("pub_tensor", "authors: tensor network")):
            if "syc.d5." + a in v:
                rows.append([name] + sum([[num(v["syc.d%d.%s" % (d, a)]), f(v["syc.d%d.%s" % (d, a)] / v["syc.d%d.plain" % d], 3), f(v.get("syc.d%d.%s.rate" % (d, a)), 3)] for d in (3, 5)], []))
        done.append(table("syc", "The released Fast network on the processor of 2022~\\cite{google2022data}, 1 to 25 rounds pooled, " + "%s shots at $d=3$ and %s at $d=5$." % (num(v["syc.d3.shots"]), num(v["syc.d5.shots"])) + " Errors, their ratio to those of "
                          "matching with one kind of detectors, and the error per round from the decay over the rounds.", "lrrrrrr",
                          ["& \\multicolumn{3}{c}{$d=3$} & \\multicolumn{3}{c}{$d=5$}", "Decoder & errors & ratio & per round (\\%) & errors & ratio & per round (\\%)"], rows, star=True))
    if "dist.d9.shots" in v:
        rows = []
        for d in (9, 13, 17, 21):
            k = "dist.d%d." % d
            if k + "shots" not in v:
                continue
            r = lambda a: "%s [%s, %s]" % (f(v[k + a + "/released"], 2), f(v[k + a + "/released.lo"], 2), f(v[k + a + "/released.hi"], 2)) if k + a + "/released" in v else "--"                      # noqa: E731
            rows.append(["%d" % d, num(v[k + "shots"]), num(v[k + "plain"]), num(v[k + "released"]), num(v[k + "own"]), r("own"), num(v.get(k + "w.shots")), num(v.get(k + "w.released")), num(v.get(k + "w.shot")), num(v.get(k + "w.g3")), r("w.g3"),
                         f(100 * v[k + "w.both"], 1) if k + "w.both" in v else "--"])
        done.append(table("dist", "Uniform circuit noise of 0.6\\,\\%, $d$ rounds, basis $X$, larger distances. Errors of matching with one kind of detectors, of the released Fast pipeline, and of the pipeline whose correction is kept only if it has a proof in "
                          "numbers of faults (else matching), with its ratio to the released one and 95\\,\\% intervals. Right part: the same with weights that depend on the shot, where matching by itself uses both kinds of detectors; proof and margin 3; share of the "
                          "shots in which both answers have a proof.", "rrrrrrrrrrrr",
                          ["& & & & \\multicolumn{2}{c}{own proof} & \\multicolumn{6}{c}{weights that depend on the shot}", "$d$ & shots & matching & Fast & errors & /Fast & shots & Fast & matching & checked & /Fast & both (\\%)"], rows, star=True, small=True))
    if "tr.willow.own.d5.shots" in v:
        rows = []
        for k0, name in (("tr.willow.own.d%d.", "2024, own patch"), ("tr.willow.moved.d%d.", "2024, another patch"), ("tr.ibm.own.d%d.", "another maker, own patch"), ("tr.ibm.moved.d%d.", "another maker, another patch")):
            for d in (3, 5, 7):
                k = k0 % d
                if k + "shots" in v:
                    rows.append([name, "%d" % d, num(v[k + "runs"]), num(v[k + "shots"]), num(v[k + "matching"]), num(v[k + "network"]), f(v[k + "network/matching"], 3), num(v[k + "proof"]), num(v[k + "g3"]),
                                 "%s [%s, %s]" % (f(v[k + "g3/alone"], 3), f(v[k + "g3/alone.lo"], 3), f(v[k + "g3/alone.hi"], 3)), f(v[k + "g3/matching"], 3)])
                    name = ""
        done.append(table("trained", "Networks that another group trained on data of the processors~\\cite{lange2026modular}, on shots that were held out of the training (own patch) or on another patch of the same size. Errors of matching with weights that "
                          "depend on the shot, of the networks, and of the networks behind a proof and behind proof and margin 3, with the ratio to the network alone (95\\,\\% interval) and to matching.", "lrrrrrrrrrr",
                          "Data & $d$ & runs & shots & matching & network & /matching & proof & margin 3 & /network & /matching", rows, star=True, small=True))
    if "pass.d7.c13.acc.second" in v:
        C = [(d, c, net, name) for d, c in ((7, 13), (7, 10), (7, 30), (5, 13)) for net, name in (("acc", "Accurate"), ("fast", "Fast")) if "pass.d%d.c%d.%s.second" % (d, c, net) in v]
        K = ["pass.d%d.c%d.%s." % x[:3] for x in C]
        se = lambda k, a: "%s(%d)" % (f(v[k + a], 2).replace("-", "$-$"), max(1, round(100 * v[k + a + ".se"]))) if k + a in v else "--"                                   # noqa: E731
        rows = [["shots"] + [num(v[k + "shots"]) for k in K], ["matching"] + [num(v[k + "matching"]) for k in K], None]
        rows += [["ensemble of %s" % ("one member" if s == 1 else s)] + [f(v[k + "e%d" % s], 0) if k + "e%d" % s in v else "--" for k in K] for s in (1, 3, 5, 9, 17, 33, 65)]
        rows += [["harmony (rl), published"] + [num(v[k + "harmony"]) for k in K], None, ["network alone"] + [num(v[k + "alone"]) for k in K], ["matching, network second"] + [num(v[k + "second"]) for k in K],
                 ["\\quad as good as an ensemble of"] + [str(v[k + "worth"]).replace("> ", "$>$") for k in K], ["whole ensemble"] + [num(v[k + "ensemble"]) for k in K], ["whole ensemble, network second"] + [num(v[k + "both"]) for k in K],
                 ["\\quad ratio"] + [f(v[k + "both.ratio"], 3) for k in K], None, ["vote beyond matching"] + [se(k, "vote.matching") for k in K], ["vote beyond the ensemble"] + [se(k, "vote.ensemble") for k in K]]
        done.append(table("pass", "What one pass of a network is worth, on data of the processor. Errors of matching with weights that depend on the shot; of ensembles of such matchings with randomly perturbed probabilities (mean over random subsets of the "
                          "members); of the published ensemble harmony (rl); and of combinations in which the network is asked as a second opinion at margin 1. \\emph{As good as}: the smallest of the sizes 1, 3, 5, 7, 9, 13, 17, 25, 33, 49 and 65 that makes no more "
                          "errors than matching with the network as its second opinion. Vote: weight of the answer of the network in units of log-odds when it is added to the difference of weights of matching, or to the mean difference of the ensemble "
                          "(logistic regression; standard error of the last digits in parentheses).",
                          "l" + "r" * len(C), [" & ".join(["distance, cycles"] + ["%d, %d" % x[:2] for x in C]), " & ".join(["network"] + [x[3] for x in C])], rows, star=True))
    if "frame.d7.c13.published" in v:
        rows = []
        for d in (3, 5, 7):
            for c in (10, 13, 30, 50, 70):
                k = "frame.d%d.c%d." % (d, c)
                if k + "shots" in v:
                    rows.append(["%d" % d, "%d" % c, num(v[k + "shots"]), num(v.get(k + "published")), num(v[k + "released_c"]), num(v.get(k + "different")), num(v[k + "plain_c"]), num(v[k + "released_c1"]), num(v[k + "plain_c1"])])
        done.append(table("frame", "An experiment of $c$ cycles has $c+1$ layers of events. Errors of Fast published in Ref.~\\cite{manor2026sim}, and ours on the same shots if the network receives only the first $c$ layers; number of shots in which these two "
                          "have different outcomes; matching with $c$ layers; Fast and matching with all layers. Weights are uniform here, as in the published evaluation.", "rrrrrrrrr",
                          ["& & & & \\multicolumn{3}{c}{$c$ layers} & \\multicolumn{2}{c}{$c+1$ layers}", "$d$ & cycles & shots & published & Fast & different & matching & Fast & matching"], rows))
    if "col.cal.d5.all.lightest" in v:
        rows = []
        for d in (3, 5):
            for r in ["r%02d" % c for c in (3, 5, 9, 13, 20, 29)] + ["all"]:
                k = "col.cal.d%d.%s." % (d, r)
                if k + "lightest" not in v:
                    continue
                p, n = v[k + "network.opinion_p"], v[k + "shots"]
                pc = lambda a: f(100 * v[k + a] / n, 2)                                                                              # noqa: E731
                rows.append(["%d" % d, "3--29" if r == "all" else str(int(r[1:])), f(n / 1e6, 1), pc("lightest")] +
                            sum([[pc(a + ".alone"), pc(a + ".guarded"), f(v[k + a + ".guarded/alone"], 3)] for a in ("chromobius_rl", "integer_cal", "network")], []) +
                            [pc("worst"), pc("network.opinion"), f(v[k + "network.opinion/lightest"], 3), "$<10^{-300}$" if p == 0 else ("$10^{%d}$" % math.floor(math.log10(p)) if p < 1e-3 else f(p, 3))])
            rows.append(None)
        done.append(table("colour", "A color code on a superconducting processor~\\cite{google2024colordata}, where no decoding graph exists. Wrong answers in \\% of all shots of the record: \\emph{lightest}, our exact search for the lightest explanation "
                          "with weights that depend on the shot, to which the check falls back; the published answers of the decoder built on matching~\\cite{gidney2023new} (model optimized on the device), of the integer program (calibrated model) and of the "
                          "recurrent neural network~\\cite{lacroix2025scaling}, as they are, behind the check with a proof and margin 3, and the ratio of the two; the worst decoder behind this check; the network as a second opinion with margin 1, with the ratio "
                          "to the lightest explanation alone and the order of magnitude of $p$ in the exact two-sided sign test. All margins were fixed on the surface code.", "rrrrrrrrrrrrrrrrr",
                          ["& & & & \\multicolumn{3}{c}{matching} & \\multicolumn{3}{c}{integer program} & \\multicolumn{3}{c}{network} & worst & \\multicolumn{3}{c}{second opinion}",
                           "$d$ & cycles & shots$/10^6$ & lightest & alone & checked & ratio & alone & checked & ratio & alone & checked & ratio & checked & network & ratio & $p$"], rows[:-1], star=True, small=True))
    if any(k.startswith("mend.d") for k in v):
        rows = []
        for d in (5, 7):
            for T in cyc[d]:
                k = "mend.d%d.c%d." % (d, T)
                if k + "released.shots" not in v:
                    continue
                a = lambda who: [num(v[k + who + "." + x]) for x in ("shots", "alone", "mended", "matching")]                         # noqa: E731
                rows.append(["%d" % d, "%d" % T] + a("released") + [f(v[k + "released.mended/alone"], 3), f(100 * v[k + "released.share_mended"], 1), f(v[k + "released.flips_per_mended_shot"], 2)] + a("other") +
                            [f(100 * v[k + "other.share_mended"], 1), f(v[k + "other.flips_per_mended_shot"], 2)])
            rows.append(None)
        done.append(table("mend", "Corrections mended along the paths on which the check fails, without a second decoder (Prop.~\\ref{prop:mend}; weights that depend on the shot, no margin): the released Fast pipeline on all shots of "
                          "Table~\\ref{stab:places}, and the corrections of another shot. Errors alone and mended, and those of matching on the same shots; share of the shots that were mended, and flips in each of them.", "rrrrrrrrrrrrrrr",
                          ["& & \\multicolumn{7}{c}{released Fast pipeline} & \\multicolumn{6}{c}{corrections of another shot}",
                           "$d$ & cycles & shots & alone & mended & matching & ratio & mended (\\%) & flips & shots & alone & mended & matching & mended (\\%) & flips"], rows[:-1], star=True, small=True))
    print(len(done), "tables:", ", ".join(done))


if __name__ == "__main__":
    main()
