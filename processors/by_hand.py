#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
by_hand.py -- the same question without any network: a first stage written by hand that clears every group of neighboring events which a single mechanism explains (doubts/first.py),
correlated matching as the strong decoder, circuit noise.  What is left handed on, or the rounds in doubt with all their events (G = D/2, four rounds on each side, last check on every run).
It uses the reference program of the repository (folder doubts/), which shares no code with the programs of the stored runs except the search for the signs (doubts.py).
    python -B by_hand.py OUT.json D NOISE RUNS SEED
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "examples")]
from importlib import import_module

memory = import_module("01_leftovers_or_doubts").memory
from doubts import Isolated, Pair

if __name__ == "__main__":
    dest, d, p, runs, seed = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    circuit, dem, layer = memory(d, p)
    pair, sampler = Pair(dem, Isolated(dem), layer), circuit.compile_detector_sampler(seed=seed)
    n = {k: 0 for k in ("runs", "strong", "left", "doubts", "left only", "strong not left", "doubts only", "strong not doubts", "asked", "failed check", "other answer than the strong decoder")}
    seen, t0, done = {"left": 0.0, "doubts": 0.0}, time.time(), 0
    while done < runs:
        ev, bit = sampler.sample(min(5000, runs - done), separate_observables=True)
        ev, bit = ev.astype(np.uint8), bit[:, 0].astype(np.uint8)
        s, x, y = pair.strong.answers(ev) != bit, pair(ev, "leftovers"), pair(ev)
        a, b, k = x.answer != bit, y.answer != bit, int(ev.sum())
        for name, v in (("runs", len(ev)), ("strong", s.sum()), ("left", a.sum()), ("doubts", b.sum()), ("left only", (a & ~s).sum()), ("strong not left", (s & ~a).sum()), ("doubts only", (b & ~s).sum()),
                        ("strong not doubts", (s & ~b).sum()), ("asked", y.asked.sum()), ("failed check", len(y.failed_check)), ("other answer than the strong decoder", (b != s).sum())):
            n[name] += int(v)
        seen["left"] += x.share * k
        seen["doubts"] += y.share * k
        seen["events"] = seen.get("events", 0) + k
        done += len(ev)
        with open(dest, "w", encoding="utf-8", newline="\n") as fh:
            json.dump({"d": d, "p": p, "seed": seed, "z": pair.z, "G/D": pair.G / pair.signs.D, "counts": n, "events": seen, "seconds": time.time() - t0}, fh, indent=1)
    print(d, p, n, {k: round(v / seen["events"], 4) for k, v in seen.items()}, "%.0f s" % (time.time() - t0))
