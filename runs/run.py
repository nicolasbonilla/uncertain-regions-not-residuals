#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run.py -- carries out one run of the paper

    python runs/run.py                       lists the runs
    python runs/run.py NAME [OUT]            carries one out; most take hours on four cores, some need a graphics card
    python runs/run.py NAME [OUT] --small    only its first setting with few samples: minutes, to see that everything works

The names and everything that belongs to a run stand in jobs.json; the outputs go to runs/output/NAME (small ones to runs/output/small/NAME), where the programs in
processors/ look for them.  Two things are not part of this folder and have to be fetched first:

    LAW_WEIGHTS_DIR     folder with the weight files of the released networks, from their makers
    LAW_DEVICE_DIR      folder with recorded runs of the processor, one file for every experiment:
                        python runs/device_pack.py FOLDER d7_at_q6_7:XZ:10,13,30     takes them out of the public record 10.5281/zenodo.13273331
"""
import importlib.util
import json
import multiprocessing
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def small(q):
    q = json.loads(json.dumps(q))
    q["tasks"], q["limit_s"] = q["tasks"][:1], 900
    t = q["tasks"][0]
    t["limit_s"] = 600
    if "workers" in t:
        t["workers"] = 2
    if t.get("sources"):
        t["sources"] = [re.sub(r"\*\d+$", "*100", t["sources"][0])]
    if isinstance(t.get("cases"), list):
        t["cases"] = t["cases"][:1]
    for x in [t] + [c for c in t.get("cases") or [] if isinstance(c, dict)]:
        for k, n in (("shots", 200), ("shots_per_basis", 200), ("control_shots", 200), ("block", 100), ("batch", 100), ("count", 64), ("paths", 8), ("replicas", 2), ("runs", 100)):
            if isinstance(x.get(k), int) and not isinstance(x[k], bool):
                x[k] = min(x[k], n)
    return q


def main(a):
    few, a = "--small" in a, [x for x in a if x != "--small"]
    jobs = json.load(open(os.path.join(HERE, "jobs.json"), encoding="utf-8"))
    if not a:
        for n, q in jobs.items():
            print("%-18s %-9s %s" % (n, q.get("model", ""), ", ".join(sorted({t["kind"] for t in q["tasks"]}))))
        return 0
    os.environ.setdefault("LAW_ZIPS", os.path.join(HERE, "output", "records"))
    import kjob
    q = small(jobs[a[0]]) if few else jobs[a[0]]
    if importlib.util.find_spec("torch") is None:
        print("PyTorch is not installed: the networks run in numpy, which gives the same decisions but takes much longer", flush=True)
        for t in q["tasks"]:
            t["torch"] = False
    if "fork" not in multiprocessing.get_all_start_methods():                        # Windows
        for t in q["tasks"]:
            t.setdefault("start", "spawn")
    return kjob.main(dict(q, name=a[0], out=a[1] if len(a) > 1 else os.path.join(HERE, "output", *(["small"] if few else []), a[0])))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
