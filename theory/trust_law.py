#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
trust_law.py -- the law in d when the matcher takes the pre-decoder's corrections as advice of strength tau.

From the finite tables alone (law_r.Tables: bulk, top corner, bottom corner; no network pass).  One sweep along the
path keeps, for every state and every number of faults k, the LONGEST string left; at each distance d the bottom
corner closes the sweep.  With equal weights the advice pipeline is wrong exactly when

        tau * (string edges) + (2 - tau) * (faults)  >  d            (tau = 2: string of at least (d + 1) / 2 edges)

so  f_tau(d) = smallest k with  tau * longest_d(k) + (2 - tau) * k > d.   tau = 2 must give the law of law_r.py.

    python trust_law.py law  fast|accurate [d_max]          laws for odd d up to d_max, several tau; check of tau = 2
    python trust_law.py sets fast|accurate d [d ...]        examples of smallest failing sets and near misses
"""
from __future__ import annotations

import json
import os
import sys
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import law_r as L  # noqa: E402
from analyse import load, accurate_paths, PILOT  # noqa: E402

TAUS = (Fraction(2), Fraction(3, 2), Fraction(4, 3), Fraction(1), Fraction(2, 3), Fraction(1, 2))


def tables(model):
    if model == "fast":
        rows = load([os.path.join(PILOT, nm) for nm in ("a1_records.jsonl", "a2_records.jsonl", "a3_records.jsonl")])[1]
        return L.Tables(rows, 4, log=lambda *_a: None)
    rows = load(accurate_paths())[1]
    return L.Tables(rows, 6, log=lambda *_a: None)


class Sweep(object):
    def __init__(self, t, d_max, keep_layers=False):
        self.t = t
        r, nb, te = t.r, t.nb, t.te
        self.d_max = d_max
        self.K = K = (d_max - 1) // 2
        NS, Lh = 1 << nb, 1 << (nb - 1)
        self.NS, self.Lh = NS, Lh
        mc = np.full((NS, 2, K + 1), -1, dtype=np.int16)
        for w in range(1 << (nb + 1 + te)):
            e = t._top_entry(w, False)
            if e is None:
                continue
            R, cnt, cost = e
            if cost <= K:
                st = w & (NS - 1)
                if cnt > mc[st, R, cost]:
                    mc[st, R, cost] = cnt
        # bottom corner: string edges added by the last r + 1 detectors, per (state, string bit); -1 = not valid
        add = np.full((NS, 2), -1, dtype=np.int16)
        for st in range(NS):
            fl = t._bottom_entry(st, False)
            if fl is None:
                continue
            for Rb in (0, 1):
                R, a = Rb, 0
                for x in fl:
                    R ^= x
                    a += R
                add[st, Rb] = a
        self.add = add
        self.first_m = nb + 1 + te                      # the sweep has read F_0 .. F_{first_m - 1}
        self.mc = mc
        self.m = self.first_m
        self.layers = [mc.copy()] if keep_layers else None
        self.low = np.arange(Lh)

    def step(self):
        """read F_m (m = self.m)."""
        t, NS, Lh, K = self.t, self.NS, self.Lh, self.K
        mc4 = self.mc.reshape(2, Lh, 2, K + 1)
        new4 = np.full((Lh, 2, 2, K + 1), -1, dtype=np.int16)
        for b in (0, 1):
            for hi in (0, 1):
                w = (((hi * Lh) + self.low) << 1) | b
                flip = (t.S[w] ^ t.D[w]).astype(np.int64)
                for Rb in (0, 1):
                    src = mc4[hi, :, Rb, :]
                    if b:
                        sh = np.full_like(src, -1)
                        sh[:, 1:] = src[:, :-1]
                    else:
                        sh = src
                    rn = (Rb ^ flip)
                    cand = np.where(sh >= 0, sh + rn[:, None].astype(np.int16), -1).astype(np.int16)
                    m0 = (rn == 0)[:, None]
                    np.maximum(new4[:, b, 0, :], np.where(m0, cand, -1), out=new4[:, b, 0, :])
                    np.maximum(new4[:, b, 1, :], np.where(~m0, cand, -1), out=new4[:, b, 1, :])
        self.mc = new4.reshape(NS, 2, K + 1)
        self.m += 1
        if self.layers is not None:
            self.layers.append(self.mc.copy())

    def advance_to(self, d):
        while self.m < d:
            self.step()

    def longest(self):
        """longest string for every number of faults k at the distance d = self.m (after the bottom corner)."""
        tot = np.where((self.mc >= 0) & (self.add[:, :, None] >= 0), self.mc + self.add[:, :, None], -1)
        return tot.reshape(-1, self.K + 1).max(axis=0)

    def examples(self, k, target, max_sets=12):
        """fault strings of the distance d = self.m with exactly k faults and a string of exactly `target` edges."""
        assert self.layers is not None
        t, NS, nb, te = self.t, self.NS, self.t.nb, self.t.te
        d = self.m
        found, seen = [], set()
        last = self.layers[-1]
        starts = [(st, Rb) for st in range(NS) for Rb in (0, 1)
                  if self.add[st, Rb] >= 0 and last[st, Rb, k] >= 0 and last[st, Rb, k] + self.add[st, Rb] == target]
        for (st, Rb) in starts:
            stack = [(len(self.layers) - 1, st, Rb, k, int(last[st, Rb, k]), [])]
            while stack and len(found) < max_sets:
                li, s, R, kk, val, tl = stack.pop()
                if li == 0:
                    for hi in range(1 << (1 + te)):
                        w = (hi << nb) | s
                        e = t._top_entry(w, False)
                        if e is None or e[2] != kk or e[0] != R or e[1] != val:
                            continue
                        full = [(w >> (nb + te - i)) & 1 for i in range(nb + 1 + te)] + tl
                        key = "".join(str(x) for x in full)
                        if key not in seen:
                            seen.add(key)
                            found.append(key)
                    continue
                b = s & 1
                prev = self.layers[li - 1]
                for hi in (0, 1):
                    ps = (s >> 1) | (hi << (nb - 1))
                    w = (ps << 1) | b
                    pR = R ^ int(t.S[w] ^ t.D[w])
                    if kk - b >= 0 and prev[ps, pR, kk - b] >= 0 and int(prev[ps, pR, kk - b]) + R == val:
                        stack.append((li - 1, ps, pR, kk - b, val - R, [b] + tl))
            if len(found) >= max_sets:
                break
        assert all(len(F) == d for F in found)
        return found


def f_tau(longest, d, tau):
    """smallest k <= (d-1)/2 with tau * longest[k] + (2 - tau) * k > d; None if none."""
    for k in range(0, (d - 1) // 2 + 1):
        if longest[k] >= 0 and tau * int(longest[k]) + (2 - tau) * k > d:
            return k
    return None


def cmd_law(model, d_max):
    t = tables(model)
    d0 = 4 * t.r + 3 + t.te
    sw = Sweep(t, d_max)
    out = {"model": model, "reach": t.r, "taus": [str(x) for x in TAUS], "by_d": {}}
    ref_bad = 0
    for d in range(d0 if d0 % 2 else d0 + 1, d_max + 1, 2):
        sw.advance_to(d)
        lg = sw.longest()
        row = {str(tau): f_tau(lg, d, tau) for tau in TAUS}
        out["by_d"][str(d)] = row
        if d in (21, 25, 27, 29, 31, 33, 41, 61, 101):
            ref = t.min_failing(d, max_sets=0)["w_min"]
            ref_bad += int(ref != row["2"])
            print("d=%3d: %s | law_r.py for tau = 2: %s %s" % (d, "  ".join("tau=%s: %s" % (k, v) for k, v in row.items()), ref,
                                                             "same" if ref == row["2"] else "DIFFERENT"), flush=True)
    ds = sorted(int(x) for x in out["by_d"])
    top = ds[-1]
    print("%s: at d = %d: %s" % (model, top, "  ".join("tau=%s: %s (%.4f d)" % (k, v, (v or 0) / top) for k, v in out["by_d"][str(top)].items())))
    # periodicity of each law in d
    per = {}
    for tau in TAUS:
        vals = {d: out["by_d"][str(d)][str(tau)] for d in ds}
        best = None
        for period in range(2, 80, 2):                       # smallest start from which f(d + period) - f(d) is one constant
            start, inc = None, None
            for d in reversed(ds):
                if d + period > top:
                    continue
                step_ = vals[d + period] - vals[d]
                if inc is None:
                    inc = step_
                if step_ != inc:
                    break
                start = d
            if start is None or top - start < 3 * period + 20:
                continue
            if best is None or start < best[2]:
                best = (period, inc, start)
        per[str(tau)] = best
        print("   tau=%s: f(d + %s) = f(d) + %s for every odd d from %s to %d" % ((tau,) + (best if best else ("?", "?", "?")) + (top,))
              if best else "   tau=%s: no period found up to %d" % (tau, top))
    out["periodicity"] = per
    out["differences_from_law_r"] = ref_bad
    path = os.path.join(HERE, "trust_law_results.json")
    old = json.load(open(path, encoding="utf-8")) if os.path.isfile(path) else {}
    old[model] = out
    json.dump(old, open(path, "w", encoding="utf-8"), indent=1)
    return 1 if ref_bad else 0


def path_weights(d):
    """Weights of the path edges in the matcher's graph at p = 0.006, round 1 (the same at every distance scanned so
    far: two lighter end edges; the run's header gives the real ones and the reader uses those)."""
    import glob
    ref = None
    for p in sorted(glob.glob(os.path.join(HERE, "..", "runs", "output", "law-x-fast-*", "xfast_d17_r1_records.jsonl"))):
        with open(p, encoding="utf-8") as fh:
            ref = json.loads(fh.readline())["edge_weights"]
        break
    assert ref is not None and len(ref) == 17
    mid = ref[1:-2]
    assert max(mid) - min(mid) < 1e-9, "interior weights are not all equal"
    return [ref[0]] + [mid[0]] * (d - 3) + [ref[-2], ref[-1]]


def rule(F, R, w, tau):
    """(wrong, cost gap) of the advice pipeline by the path picture, real weights."""
    f = np.frombuffer(F.encode(), np.uint8) == 49
    r = np.frombuffer(R.encode(), np.uint8) == 49
    P = f ^ r
    lam = 1.0 - float(tau)
    cF = w[f & ~P].sum() + lam * w[f & P].sum()
    cR = w[~f & ~P].sum() + lam * w[~f & P].sum()
    return bool(cR < cF), float(abs(cR - cF))


def cmd_sets(model, ds):
    import hashlib
    t = tables(model)
    old_file = os.path.join(HERE, "..", "theory", "pilot", "predictions_B.json") if model == "fast" else os.path.join(HERE, "predictions_accurate.json")
    old = json.load(open(old_file, encoding="utf-8"))["distances"]
    test_taus = (Fraction(4, 3), Fraction(1), Fraction(2, 3))
    out = {"written_before": "any advice-pipeline run at these distances", "model": model,
           "rule": "wrong iff cost(rest) < cost(F), cost = weight of unpredicted edges + (1 - tau) * weight of predicted edges; "
                   "string left taken from the tables alone (law_r.Tables.predict)",
           "near_tie": "cost gap of 0.001 or less: not predicted", "distances": {}}
    for d in ds:
        w = np.asarray(path_weights(d), dtype=np.float64)
        sw = Sweep(t, d, keep_layers=True)
        sw.advance_to(d)
        lg = sw.longest()
        items, seen = [], set()

        def add(F, kind):
            if F in seen:
                return
            pr = t.predict([int(c) for c in F])
            if pr is None or not pr["path_only"]:
                return
            seen.add(F)
            row = {"F": F, "faults": F.count("1"), "kind": kind, "string": pr["n_R"], "pred": {}}
            for tau in TAUS:
                wrong, gap = rule(F, pr["R"], w, tau)
                row["pred"][str(tau)] = {"wrong": wrong, "gap": round(gap, 6), "near_tie": bool(gap <= 1e-3)}
            items.append(row)

        for it in old[str(d)]["items"]:
            if it.get("pred_path_only"):
                add(it["F"], "list of the released pipeline: " + it["kind"])
        laws = {}
        for tau in test_taus:
            k = f_tau(lg, d, tau)
            laws[str(tau)] = k
            for F in sw.examples(k, int(lg[k]), max_sets=12):
                add(F, "smallest failing at tau = %s" % tau)
            for F in sw.examples(k - 1, int(lg[k - 1]), max_sets=6):
                add(F, "near miss at tau = %s" % tau)
        laws["2"] = f_tau(lg, d, Fraction(2))
        out["distances"][str(d)] = {"weights_assumed": [float(x) for x in w], "law": laws,
                                    "longest_string_by_faults": {str(k): int(v) for k, v in enumerate(lg) if v >= 0}, "items": items}
        with open(os.path.join(HERE, "..", "runs", "strings_trust_%s_d%d.txt" % (model, d)), "w", encoding="utf-8",
                  newline="\n") as fh:
            fh.write("\n".join(it["F"] for it in items) + "\n")
        kinds = {}
        for it in items:
            kk = it["kind"].split(":")[0]
            kinds[kk] = kinds.get(kk, 0) + 1
        print("%s d=%d: law %s | %d sets: %s" % (model, d, laws, len(items), kinds))
        for tau in (Fraction(2),) + test_taus:
            sub = [it for it in items if not it["pred"][str(tau)]["near_tie"]]
            wr = [it for it in sub if it["pred"][str(tau)]["wrong"]]
            print("   tau=%s: predicted wrong %d of %d (near ties %d); fewest faults among them %s"
                  % (tau, len(wr), len(sub), len(items) - len(sub), min([it["faults"] for it in wr] or [None])))
    txt = json.dumps(out, indent=0, sort_keys=True)
    path = os.path.join(HERE, "predictions_trust_%s.json" % model)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(txt)
    print("SHA-256 of %s: %s" % (os.path.basename(path), hashlib.sha256(txt.encode("utf-8")).hexdigest()))
    return 0


def main(argv):
    if argv[0] == "law":
        return cmd_law(argv[1], int(argv[2]) if len(argv) > 2 else 101)
    if argv[0] == "sets":
        return cmd_sets(argv[1], [int(x) for x in argv[2:]])
    raise SystemExit("unknown command")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
