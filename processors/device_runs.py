#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
device_runs.py -- which stored runs of the processor of 2024 stand in the tables (jobs law-redev-* and law-acc-new-*, program reopen_device.py)

Fast: jobs law-redev-a and -b.  Accurate: job law-redev-acc; as soon as law-acc-new-1 and law-acc-new-2 are there (log entry 443), d = 5 with 13 cycles and d = 7 with 10, 30 and 50 cycles
are taken from them, so that both networks stand on the same runs: all 50,000 of each experiment, at 50 cycles the first 20,000.
exact=True (log entry 461): Fast from law-redev-r1 and -r2, the same runs decoded again with the place of a doubt exactly as in Eq. (1) of the paper.  The answers of network and
matching, the least delta and the room are the same in both; only the rounds that are marked differ.
"""
import glob
import json
import os

import numpy as np

FAST, FIRST, NEW = ("law-redev-a", "law-redev-b"), "law-redev-acc", ("law-acc-new-1", "law-acc-new-2")
EXACT = ("law-redev-r1", "law-redev-r2")
SHORT = [(5, 13), (7, 13), (7, 30)]
FULL = [(5, 13), (7, 10), (7, 13), (7, 30), (7, 50)]
CUT = {(7, 50): 20000}


def files(root, job):
    return sorted(glob.glob(os.path.join(root, job, "*_reopen_device.json")))


def complete(root):
    return all(files(root, j) for j in NEW)


def main_sets(root):
    """network -> the pairs (distance, cycles) of the main table"""
    return {"fast": FULL, "accurate": FULL if complete(root) else SHORT}


def experiments(root, exact=False):
    """for every experiment: network, record of the experiment, its stored arrays (loaded, cut to the runs that are used)"""
    late = set(FULL) - {(7, 13)} if complete(root) else set()
    for job in (EXACT if exact else FAST) + (FIRST,) + (NEW if late else ()):
        for f in files(root, job):
            x = json.load(open(f, encoding="utf-8"))
            for r in x["experiments"]:
                k = int(r["d"]), int(r["T"])
                if job == FIRST and k in late:
                    continue
                with np.load(os.path.join(root, job, r["name"] + ".npz"), allow_pickle=False) as z:
                    a = {name: z[name] for name in z.files}
                n, m = len(a["obs"]), CUT.get(k, len(a["obs"]))
                if n > m:
                    a = {name: y[..., :m] if y.ndim and y.shape[-1] == n else y for name, y in a.items()}
                yield x["model"], r, a
