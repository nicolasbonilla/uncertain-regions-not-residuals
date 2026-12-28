#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scan.py -- evaluate lists of fault strings on the diagonal path and keep one JSON line per string.

Syndrome picture.  The network sees only the detection events.  For faults F on the path, detector k (cell (k, k),
round 1, k = 0..d-2) has event s_k = F_k xor F_{k+1}.  The pre-decoder's change of detector k is
delta_k = residual_k xor s_k.  Hypothesis H1 in this picture: for bulk detectors (5 <= k <= d-7) delta_k is one
function of the window s[k-4 .. k+5], the same at every bulk position and every distance.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

import common as K
import probe as PR

WIN_LO, WIN_HI = 4, 5            # window of detector k: s[k-4 .. k+5]


def bulk_range(d):
    return 5, d - 7              # inclusive


def faults_from_syndrome(sig, f0=0):
    """F (length d) with F_0 = f0 and F_k xor F_{k+1} = sig_k."""
    F = [int(f0)]
    for v in sig:
        F.append(F[-1] ^ int(v))
    return F


def syndrome_of(F):
    return [int(F[k]) ^ int(F[k + 1]) for k in range(len(F) - 1)]


def evaluate(d, strings, out_path, net=None, tag="", T=None, chunk=64, log=print, rnd=1, p=0.006,
             model="fast", forward=None, batch=None, basis="X"):
    """strings: list of 0/1 lists of length d (faults on path edges).  Appends JSON lines to out_path."""
    t0 = time.time()
    dg = PR.Diag(d, p=p, T=T, check_min_path=True, rnd=rnd, basis=basis)
    if net is None:
        net = K.load_net(model)
    if forward is not None:
        dg.forward = forward
    head = {"header": True, "tag": tag, "model": model, "basis": dg.basis, "d": d, "T": dg.T, "p": dg.p, "round": dg.rnd,
            "n": len(strings), "edge_observable": dg.mech_obs,
            "edge_weights": [float(x) for x in dg.edge_w], "min_path": dg.min_path, "world_seconds": time.time() - t0}
    with open(out_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(head) + "\n")
        done = 0
        t1 = time.time()
        for s in range(0, len(strings), chunk):
            part = strings[s:s + chunk]
            recs = dg.run(net, [[n for n in range(d) if F[n]] for F in part], batch=batch)
            for F, r in zip(part, recs):
                sig = syndrome_of(F)
                row = {"d": d, "tag": tag, "F": "".join(str(int(v)) for v in F), "s": "".join(str(v) for v in sig),
                       "res": "".join(str(v) for v in r["res_path"]), "c": "".join(str(v) for v in r["c_path"]),
                       "cx": "".join(str(v) for v in r["c_exact"]),
                       "pre_L": r["pre_L"], "obs": r["obs"], "path_only": r["path_only"], "off_path": r["off_path"],
                       "z_not_on_path": r["z_not_on_path"], "n_x": r["n_x"], "n_sx": r["n_sx"], "n_sz": r["n_sz"],
                       "R": "".join("1" if n in set(r["R"]) else "0" for n in range(d)),
                       "wrong": r["wrong"], "lemma_wrong": r["lemma_wrong"], "wR": r["wR"], "half_wP": r["half_wP"],
                       "margin": r["margin"]}
                fh.write(json.dumps(row) + "\n")
            fh.flush()
            done += len(part)
            log("  d=%d %s: %d of %d strings, %.1f s" % (d, tag, done, len(strings), time.time() - t1))
    return head


def load(paths):
    rows, heads = [], []
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                o = json.loads(line)
                (heads if o.get("header") else rows).append(o)
    return heads, rows


def bulk_readings(rows):
    """{window string: {(delta): [(d, k, tag), ...]}} over all bulk detectors of all rows."""
    table = {}
    for o in rows:
        d = o["d"]
        lo, hi = bulk_range(d)
        s, res = o["s"], o["res"]
        for k in range(lo, hi + 1):
            win = s[k - WIN_LO:k + WIN_HI + 1]
            delta = int(res[k]) ^ int(s[k])
            table.setdefault(win, {}).setdefault(delta, []).append((d, k, o["tag"]))
    return table


def summarize(rows, log=print):
    table = bulk_readings(rows)
    multi = sum(1 for w in table if sum(len(v) for v in table[w].values()) >= 2)
    clash = [w for w in table if len(table[w]) > 1]
    n_read = sum(len(v) for w in table for v in table[w].values())
    log("bulk readings %d; distinct windows %d of 1024; windows read at least twice %d; windows with two different answers %d"
        % (n_read, len(table), multi, len(clash)))
    dists = sorted(set(o["d"] for o in rows))
    for d in dists:
        sub = [o for o in rows if o["d"] == d]
        log("  d=%d: %d strings; residual off the path in %d; Z corrections not on a path edge of round 1 in %d; "
            "X or measurement corrections in %d; lemma = pipeline in %d of %d with residual on the path; smallest |logit| %.3g"
            % (d, len(sub), sum(1 for o in sub if not o["path_only"]), sum(1 for o in sub if o["z_not_on_path"]),
               sum(1 for o in sub if o["n_x"] + o["n_sx"] + o["n_sz"]),
               sum(1 for o in sub if o["path_only"] and o["lemma_wrong"] == o["wrong"]), sum(1 for o in sub if o["path_only"]),
               min(o["margin"] for o in sub)))
    return table, clash
