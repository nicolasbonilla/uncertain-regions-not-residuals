#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
check_alone.py -- three numbers that the last critical reading of the paper on pre-decoders asked for (descriptions of stored runs, no test).

(1) The leftovers with the last check: the released pipeline answers, unless its correction leaves less room than d/2 faults; then the run goes to the strong decoder as a whole.  The
    guarantee is the same as for the doubts.  Runs of the main table (740,000 for each network); every look of the strong decoder is counted: the leftovers of all runs, and all events of the
    runs that fail the check.
(2) The runs that Accurate hands on to an ensemble at G = 10 and 15 on the 500,000 fresh runs of entry 443: their share of the runs and of the events.
(3) G = 0.35 D in simulated noise: all settings with d = 13 to 21 together (called_read.json), as rounds in doubt and as whole runs.

    python -I -X utf8 -B check_alone.py ../runs/output dev_packs check_alone.json
"""
import glob
import json
import math
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def functions(name):
    """a program of this folder as a module, without its last line, which starts it"""
    m = types.ModuleType(name)
    m.__file__ = os.path.join(HERE, name + ".py")
    text = open(m.__file__, encoding="utf-8").read()
    exec(compile(text[:text.rindex("\nmain(")] if "\nmain(" in text else text[:text.rindex("\nif __name__")], name + ".py", "exec"), m.__dict__)
    return m


AR = functions("acc_read")
FAST = {(5, 13): 50000, (7, 10): 50000, (7, 13): 50000, (7, 30): 50000, (7, 50): 20000}


class Sum:
    def __init__(self):
        self.x = dict.fromkeys(("runs", "events", "strong", "errors", "worse", "better", "fail", "looks", "once", "released", "left"), 0)

    def add(self, released, strong, proof, left, events):
        w = np.where(proof, released, strong)
        for k, a in (("runs", len(w)), ("events", events.sum()), ("strong", strong.sum()), ("errors", w.sum()), ("worse", (w & ~strong).sum()), ("better", (~w & strong).sum()), ("fail", (~proof).sum()),
                     ("looks", left.sum() + events[~proof].sum()), ("once", left[proof].sum() + events[~proof].sum()), ("released", released.sum()), ("left", left.sum())):
            self.x[k] += int(a)

    def out(self):
        x = self.x
        h, r = 1.96 * math.sqrt(x["worse"] + x["better"]) / x["strong"], x["errors"] / x["strong"]
        return {**x, "ratio": [r, r - h, r + h], "share": x["looks"] / x["events"], "share, each event once": x["once"] / x["events"], "runs that fail the check": x["fail"] / x["runs"], "ratio of the leftovers": x["released"] / x["strong"]}


def fast(root):
    S, by = Sum(), {}
    for j in ("law-redev-a", "law-redev-b"):
        for f in sorted(glob.glob(os.path.join(root, j, "*_reopen_device.json"))):
            x = json.load(open(f, encoding="utf-8"))
            for r in x["experiments"]:
                k = (int(r["d"]), int(r["T"]))
                if x["model"] != "fast" or r["source"].startswith("syc:") or k not in FAST:
                    continue
                z = np.load(os.path.join(root, j, r["name"] + ".npz"), allow_pickle=False)
                names, lv = z["names"].tolist(), z["levels"].tolist()
                wrong = np.unpackbits(z["ans"], axis=0, count=len(names))[:, :len(z["obs"])] != z["obs"][None]
                a = (wrong[names.index("released")], wrong[names.index("strong")], z["proof"][0] == 1, z["left"][lv.index("commit")].astype(np.int64), z["events"].astype(np.int64))
                S.add(*a)
                by.setdefault("d%d c%d" % k, Sum()).add(*a)
    return {"all": S.out(), **{k: v.out() for k, v in sorted(by.items())}}


def accurate(root, packs):
    S, by, old, hand = Sum(), {}, set(), {}
    part = {}
    for job in AR.OLD + AR.NEW:
        for f in sorted(glob.glob(os.path.join(root, job, "*_reopen_device.json"))):
            x = json.load(open(f, encoding="utf-8"))
            for r in x["experiments"]:
                k = (int(r["d"]), int(r["T"]))
                if k[0] == 3:
                    continue
                if job in AR.OLD and k != (7, 13):                                    # the new jobs hold these runs again
                    continue
                e, _ = AR.experiment(root, job, x["tag"], r, packs)
                n = AR.MAIN[k]
                a = tuple(e[q][:n] for q in ("released", "strong", "proof", "left:commit", "events"))
                S.add(*a)
                by.setdefault("d%d c%d" % k, Sum()).add(*a)
                if k in AR.FRESH and job in AR.NEW:
                    m = AR.FRESH[k]
                    for g in (10, 15):
                        for name in ("all", "libra") if k[0] == 7 and k[1] in (10, 30, 50) else ("all",):
                            h = hand.setdefault("%s g%d" % (name, g), [0, 0, 0, 0])
                            hot, ev = e["hot%d" % g][m:], e["events"][m:]
                            for i, v in enumerate((len(hot), hot.sum(), ev.sum(), ev[hot].sum())):
                                h[i] += int(v)
                    part[str(k)] = part.get(str(k), 0) + len(e["events"]) - m
    return {"all": S.out(), **{k: v.out() for k, v in sorted(by.items())}}, {k: {"runs": h[0], "handed on, runs": h[1] / h[0], "handed on, events": h[3] / h[2]} for k, h in hand.items()}, part


def larger():
    x = json.load(open(os.path.join(HERE, "called_read.json"), encoding="utf-8"))["simulated"]
    out = {}
    for rule in ("safe35_4", "safe50_4"):
        for name, get in (("rounds", lambda q: q), ("whole", lambda q: q["whole runs in doubt"])):
            q = [get(a[rule]) for k, a in x.items() if k.startswith("fast ") and int(k.split()[1][1:]) >= 13]
            n = [k for k in x if k.startswith("fast ") and int(k.split()[1][1:]) >= 13]
            e, s, w, b = (sum(p[c] for p in q) for c in ("errors", "strong", "worse", "better"))
            h = 1.96 * math.sqrt(w + b) / s
            out["%s %s" % (rule, name)] = {"errors": e, "strong": s, "ratio": [e / s, e / s - h, e / s + h], "settings": n}
    return out


def main(root, packs, dest):
    res = {"fast": fast(root)}
    res["accurate"], res["handed on"], res["fresh runs"] = accurate(root, packs)
    res["larger codes, first runs"] = larger()
    json.dump(res, open(dest, "w", encoding="utf-8", newline="\n"), indent=1)
    for m in ("fast", "accurate"):
        for k, q in res[m].items():
            print("%-9s %-7s runs %d strong %d leftovers %.3f | with the check %.3f [%.3f, %.3f] share %.3f fail %.4f" % (m, k, q["runs"], q["strong"], q["ratio of the leftovers"], *q["ratio"], q["share"], q["runs that fail the check"]))
    print(res["handed on"], res["fresh runs"])
    for k, q in res["larger codes, first runs"].items():
        print(k, q["errors"], q["strong"], [round(a, 3) for a in q["ratio"]], len(q["settings"]))


if __name__ == "__main__":
    main(*sys.argv[1:4])
