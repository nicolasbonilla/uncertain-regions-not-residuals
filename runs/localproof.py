#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
localproof.py -- a proof that a decoder's answer is right, checked by comparing every check with its neighbours only.

SETTING.  G = the component of the decoding graph that carries the observable, S0 and S1 its two sides, R = the FINAL correction
(any set of edges with the observed events, from any decoder), F = the faults that happened.

THE PROOF.  Write a number phi on every check, 0 on S0 and d on S1, such that
      phi(u) = phi(v)              across every edge of the correction R,
      |phi(u) - phi(v)| <= 2       across every other edge.
If such numbers exist, the answer of R is right for every fault set of at most (d - 1)/2 faults, and a wrong answer needs at least
d/2 faults on ONE logical path.  [If F explains the same events with the other answer, F xor R holds a path from S0 to S1; the
numbers climb by d along it, and they climb only on edges of F, by at most 2 on each.]
Without corrections phi = the column number (the number of edges to S0) is such a set of numbers.  The numbers exist if and only
if the shortest path between the sides, with the edges of R free, has at least d/2 other edges.
CHECKING takes one round of comparisons between neighbours; the numbers may come from anywhere, they need not be trusted.

HOW FAR FROM THE CORRECTIONS THE NUMBERS HAVE TO MOVE: repair of radius rho = keep the column number on every check that is more
than rho steps away from a correction that crosses columns, flood the rest from there (phi(u) = min over neighbours of phi(v) + 2,
or + 0 across R), check.  LEMMA: if it fails, some path with more than 2 rho edges has more than half of its edges in R.

Measured here for the plain matching, for the released pipeline and for the network with its list (trust 1): how often the numbers
exist, how often a repair of radius 0, 1, 2, ... finds them, and how often the answers are wrong.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pymatching

import common as K
from common import E, M, P

import certified as CT

BIG = 10 ** 6
RADII = (0, 1, 2, 3, 4, 6, 8)


class Field(object):
    """Neighbour tables of the component, column numbers, and the numbers phi for a batch of corrections."""

    def __init__(self, bench):
        fx = bench.fx
        g, c = fx.adv.g, bench.cw
        pos = np.full(fx.nd, -1, dtype=np.int64)
        pos[c.dets] = np.arange(c.n)
        self.n, self.edges = c.n, c.edges
        self.S0, self.S1 = c.n, c.n + 1
        u = pos[np.asarray(g.u)[c.edges]]
        v = np.asarray(g.v)[c.edges]
        side = np.asarray(fx.col)[np.asarray(g.u)[c.edges]].astype(np.int64) ^ np.asarray(g.par)[c.edges].astype(np.int64)
        self.a = u
        self.b = np.where(v >= 0, pos[np.maximum(v, 0)], np.where(side == 1, self.S1, self.S0))
        self.w = np.asarray(g.w, dtype=np.float64)[c.edges]
        self.par = np.asarray(g.par, dtype=np.uint8)[c.edges]
        self.m = len(self.edges)
        self.edge_index = np.full(g.n_edges, -1, dtype=np.int64)
        self.edge_index[self.edges] = np.arange(self.m)
        # neighbour table of the checks (the sides have none: their numbers are fixed)
        inc = [[] for _ in range(self.n + 2)]
        for e in range(self.m):
            inc[int(self.a[e])].append((int(self.b[e]), e))
            inc[int(self.b[e])].append((int(self.a[e]), e))
        deg = max(len(x) for x in inc[:self.n])
        self.nb = np.full((self.n, deg), self.S0, dtype=np.int64)
        self.ed = np.full((self.n, deg), self.m, dtype=np.int64)         # edge m = padding with an infinite cost
        for i in range(self.n):
            for k, (j, e) in enumerate(inc[i]):
                self.nb[i, k], self.ed[i, k] = j, e
        self.deg = deg
        self.e1 = np.asarray([e for _j, e in inc[self.S1]], dtype=np.int64)
        self.n1 = np.asarray([j for j, _e in inc[self.S1]], dtype=np.int64)
        self.col = self.flood(np.zeros((1, self.m), dtype=np.uint8), unit=True)[0][0].astype(np.int64)   # edges to S0
        self.d = int(self.col[self.S1])
        self.cross = self.col[self.a] != self.col[self.b]
        if int(np.abs(self.col[self.a] - self.col[self.b]).max()) > 1:
            raise SystemExit("an edge moves by more than one column: stop")
        # matcher of this component that returns its edges
        self.match = pymatching.Matching()
        for e in range(self.m):
            if self.b[e] >= self.n:
                self.match.add_boundary_edge(int(self.a[e]), fault_ids={e}, weight=float(self.w[e]), merge_strategy="smallest-weight")
            else:
                self.match.add_edge(int(self.a[e]), int(self.b[e]), fault_ids={e}, weight=float(self.w[e]), merge_strategy="smallest-weight")

    # ---------------------------------------------------------------- distances from S0 with the edges of R free
    def flood(self, R, unit=True, rounds=100000):
        """(numbers of all nodes, rounds used): least cost from S0, edges of R free; the last two columns are S0 and S1"""
        B = len(R)
        cost = np.where(R > 0, 0.0, 1.0 if unit else self.w[None, :]).astype(np.float32)
        cost = np.concatenate([cost, np.full((B, 1), BIG, dtype=np.float32)], axis=1)
        C = cost[:, self.ed]                                               # (B, n, deg)
        phi = np.full((B, self.n + 2), BIG, dtype=np.float32)
        phi[:, self.S0] = 0.0
        k = 0
        while k < rounds:
            new = np.minimum(phi[:, :self.n], (phi[:, self.nb] + C).min(axis=2))
            k += 1
            if np.array_equal(new, phi[:, :self.n]):
                break
            phi[:, :self.n] = new
        phi[:, self.S1] = (phi[:, self.n1] + cost[:, self.e1]).min(axis=1)
        return phi, k

    def explains(self, R, ev):
        """does R have exactly the events ev (B, n)?"""
        x = np.zeros((len(R), self.n + 2), dtype=np.int64)
        for ends in (self.a, self.b):
            np.add.at(x.T, ends, R.T.astype(np.int64))
        return ((x[:, :self.n] & 1) == ev).all(axis=1)

    def check(self, phi, R, top):
        """ONE round: the numbers phi (B, n + 2) against the rules; True where every comparison holds"""
        dif = np.abs(phi[:, self.a] - phi[:, self.b])
        ok = np.where(R > 0, dif == 0, dif <= 2).all(axis=1)
        return ok & (phi[:, self.S0] == 0) & (phi[:, self.S1] == top)

    def repair(self, R, rho, rounds=64):
        """numbers after a repair of radius rho; (phi, rounds used)"""
        B = len(R)
        free = np.zeros((B, self.n + 2), dtype=bool)
        hit = (R > 0) & self.cross[None, :]
        r_, e_ = np.nonzero(hit)
        free[r_, self.a[e_]] = True
        free[r_, self.b[e_]] = True
        # the numbers are equal along a connected piece of the correction: free the whole piece
        rr, ee = np.nonzero(R)
        for _k in range(rounds):
            before = int(free.sum())
            x = free[rr, self.a[ee]] | free[rr, self.b[ee]]
            free[rr[x], self.a[ee[x]]] = True
            free[rr[x], self.b[ee[x]]] = True
            free[:, self.S0] = free[:, self.S1] = False
            if int(free.sum()) == before:
                break
        for _k in range(rho):
            grow = free[:, self.a] | free[:, self.b]
            r_, e_ = np.nonzero(grow)
            nxt = free.copy()
            nxt[r_, self.a[e_]] = True
            nxt[r_, self.b[e_]] = True
            nxt[:, self.S0] = nxt[:, self.S1] = False
            free = nxt
        free[:, self.S0] = free[:, self.S1] = False
        base = np.broadcast_to(self.col, (B, self.n + 2))
        phi = np.where(free, BIG, base).astype(np.int64)
        cost = np.concatenate([np.where(R > 0, 0, 2), np.full((B, 1), BIG)], axis=1).astype(np.int64)
        C = cost[:, self.ed]
        k = 0
        while k < rounds:
            cand = (phi[:, self.nb] + C).min(axis=2)
            new = np.where(free[:, :self.n], np.minimum(phi[:, :self.n], cand), phi[:, :self.n])
            if np.array_equal(new, phi[:, :self.n]):
                break
            phi[:, :self.n] = new
            k += 1
        return phi, k, free[:, :self.n].mean()

    def correction(self, ev):
        """the edges of a lightest explanation of the events ev (B, n)"""
        k = self.match.num_detectors                                       # the checks behind k have no edge and never fire
        if k < self.n and ev[:, k:].any():
            raise SystemExit("an event on a check without edges: stop")
        R = np.asarray(self.match.decode_batch(np.ascontiguousarray(ev[:, :k].astype(np.uint8))), dtype=np.uint8)
        if R.shape[1] < self.m:
            R = np.concatenate([R, np.zeros((len(R), self.m - R.shape[1]), dtype=np.uint8)], axis=1)
        return R

    def answer(self, R):
        return (R.astype(np.int64) @ self.par.astype(np.int64) & 1).astype(np.uint8)

    def study(self, R, radii=RADII):
        """per shot: least number of other edges on a path between the sides; same with weights; smallest radius that works"""
        phi, k = self.flood(R, unit=True)
        out = {"other_edges": phi[:, self.S1].astype(np.int32), "corrected": R.sum(axis=1).astype(np.int32)}
        out["rho"] = np.full(len(R), 99, dtype=np.int32)
        rounds, freed = {}, {}
        for rho in radii:
            todo = np.flatnonzero(out["rho"] == 99)
            if not len(todo):
                break
            q, kk, fr = self.repair(R[todo], rho)
            ok = self.check(q, R[todo], self.d)
            out["rho"][todo[ok]] = rho
            rounds[rho], freed[rho] = int(kk), float(fr)
        # the repaired numbers are a proof only if the exact criterion agrees: 2 * other edges >= d
        if int(((out["rho"] < 99) & (2 * out["other_edges"] < self.d)).sum()):
            raise SystemExit("a repaired field was accepted where no field exists: the program is wrong: stop")
        return out, {"rounds_of_the_flood": int(k), "rounds_of_the_repair": rounds, "share_of_checks_freed": freed}


class Pipe(object):
    """The three final corrections of a batch: plain matching, released pipeline, network with its list (trust 1)."""

    def __init__(self, bench):
        self.b, self.f = bench, Field(bench)
        fx, f = bench.fx, self.f
        cols = bench.cw.cols                                               # decisions of the network that are edges of this component
        self.cols, self.ce = cols, f.edge_index[fx.sub[cols]]
        if (self.ce < 0).any():
            raise SystemExit("a listed edge is outside the component: stop")
        # matching with listed edges free, returning edges: a listed edge is cut in three (see pairs_census.py, trust 1); the
        # original edge is used exactly when its first piece is used
        cut = np.full(f.m, -1, dtype=np.int64)
        cut[self.ce] = np.arange(len(self.ce))
        self.K = len(self.ce)
        m = pymatching.Matching()

        def add(a, c, w, fid):
            if c >= f.n and c in (f.S0, f.S1):
                m.add_boundary_edge(int(a), fault_ids=fid, weight=float(w), merge_strategy="smallest-weight")
            else:
                m.add_edge(int(a), int(c), fault_ids=fid, weight=float(w), merge_strategy="smallest-weight")
        off = f.n + 2                                                      # the numbers n, n + 1 stay reserved for the sides
        for e in range(f.m):
            a, c, w, k = int(f.a[e]), int(f.b[e]), float(f.w[e]), int(cut[e])
            if k < 0:
                add(a, c, w, {e})
            else:
                x, y = off + 2 * k, off + 2 * k + 1
                add(a, x, w / 4.0, {e})
                m.add_edge(x, y, fault_ids=set(), weight=w / 2.0, merge_strategy="smallest-weight")
                add(y, c, w / 4.0, set())
        self.free = m
        self.n_free = off + 2 * self.K

    def parity(self, R):
        x = np.zeros((self.f.n + 2, len(R)), dtype=np.int64)
        for ends in (self.f.a, self.f.b):
            np.add.at(x, ends, R.T.astype(np.int64))
        return (x[:self.f.n].T & 1).astype(np.uint8)

    def corrections(self, dets, dec):
        b, f, fx = self.b, self.f, self.b.fx
        B = len(dets)
        own = b.cw.dets
        ev = dets[:, own].astype(np.uint8)
        pre, res = P.postprocess(dets, dec, b.d, b.T, b.basis)
        P_sub, flips, _flag, _n_other = fx.proposals(dec.reshape(B, -1))
        PE = np.zeros((B, f.m), dtype=np.uint8)
        PE[:, self.ce] = P_sub[:, self.cols]
        strange = flips[:, own].any(axis=1)                                # a decision on this kind of checks that is no edge
        left = ev ^ self.parity(PE)
        dif = (left != res[:, own]).any(axis=1) & ~strange
        if dif.any():
            raise SystemExit("the events left by the listed edges are not the ones of the runner on %d shots: stop" % int(dif.sum()))
        R = {"plain": f.correction(ev), "released": PE ^ f.correction(left)}
        S = np.zeros((B, self.n_free), dtype=np.uint8)
        S[:, :f.n] = ev
        S[:, f.n + 2::2] = P_sub[:, self.cols]
        S[:, f.n + 3::2] = P_sub[:, self.cols]
        X = np.asarray(self.free.decode_batch(S[:, :self.free.num_detectors]), dtype=np.uint8)
        if X.shape[1] < f.m:
            X = np.concatenate([X, np.zeros((B, f.m - X.shape[1]), dtype=np.uint8)], axis=1)
        R["list"] = X
        for k, r in R.items():
            if not f.explains(r, ev).all():
                raise SystemExit("the correction %r does not have the observed events: stop" % k)
        out = {"ev_raw": ev.sum(axis=1).astype(np.int32), "ev_left": left.sum(axis=1).astype(np.int32), "listed": PE.sum(axis=1).astype(np.int32), "no_edge": strange,
               "plain": np.asarray(P.pm_decode(b.w.matcher, dets)).astype(np.uint8), "released": (pre ^ P.pm_decode(b.w.matcher, res)).astype(np.uint8)}
        return R, out

    def measure(self, dets, obs, dec, radii=RADII, weights=True):
        R, out = self.corrections(dets, dec)
        out["obs"] = np.asarray(obs, dtype=np.uint8)
        info = {}
        for k, r in R.items():
            a, info[k] = self.f.study(r, radii)
            out["ans_" + k] = self.f.answer(r)
            for q, v in a.items():
                out["%s_%s" % (q, k)] = v
            if weights:
                out["other_weight_" + k] = self.f.flood(r, unit=False)[0][:, self.f.S1].astype(np.float32)
        # matching with unit weights: the last step of the cascade, right on every set of at most t faults
        if not hasattr(self, "unit"):
            f, m = self.f, pymatching.Matching()
            for e in range(f.m):
                if f.b[e] >= f.n:
                    m.add_boundary_edge(int(f.a[e]), fault_ids={0} if f.par[e] else set(), weight=1.0, merge_strategy="smallest-weight")
                else:
                    m.add_edge(int(f.a[e]), int(f.b[e]), fault_ids={0} if f.par[e] else set(), weight=1.0, merge_strategy="smallest-weight")
            self.unit = m
        ev = dets[:, self.b.cw.dets].astype(np.uint8)[:, :self.unit.num_detectors]
        out["ans_unit"] = np.asarray(self.unit.decode_batch(np.ascontiguousarray(ev))).reshape(len(dets), -1)[:, 0].astype(np.uint8)
        return out, info


def cascade(a, d, first, rho=None):
    """answer 'first' if its correction is proven (with a repair of radius <= rho if given), else plain if proven, else unit weights"""
    def ok(k):
        x = 2 * a["other_edges_" + k] >= d
        if rho is not None:
            x = a["rho_" + k] <= rho
        if k == "released":
            x = x & ~a["no_edge"]
        return x
    one, two = ok(first), 2 * a["other_edges_plain"] >= d
    ans = np.where(one, a["ans_" + first], np.where(two, a["ans_plain"], a["ans_unit"]))
    return ans, one, two


def tables(a, d):
    obs = a["obs"]
    n = len(obs)
    out = {"shots": n, "errors": {k: int((a["ans_" + k] != obs).sum()) for k in ("plain", "released", "list", "unit")},
           "answers_that_differ_from_the_pipeline": {k: int((a["ans_" + k] != a[k]).sum()) for k in ("plain", "released")},
           "no_edge": int(a["no_edge"].sum()), "nothing_left": int((a["ev_left"] == 0).sum()), "rules": {}}
    for k in ("plain", "released", "list"):
        ans, one, two = cascade(a, d, k)
        rec = {"proven": int(one.sum()), "wrong_among_proven": int((one & (a["ans_" + k] != obs)).sum()), "errors_of_the_cascade": int((ans != obs).sum()),
               "not_proven_then_plain_proven": int((~one & two).sum()), "not_proven_then_unit": int((~one & ~two).sum()),
               "proven_with_radius": {str(r): int((a["rho_" + k] <= r).sum()) for r in RADII},
               "proven_and_nothing_left": int((one & (a["ev_left"] == 0)).sum())}
        hist = np.bincount(np.minimum(a["other_edges_" + k], d), minlength=d + 1)
        wrong = np.bincount(np.minimum(a["other_edges_" + k], d)[a["ans_" + k] != obs], minlength=d + 1)
        rec["shots_by_other_edges"], rec["wrong_by_other_edges"] = [int(v) for v in hist], [int(v) for v in wrong]
        out["rules"][k] = rec
    return out


def run(job, task, out_dir, log=print):
    mode, tag = task["mode"], task["tag"]
    model = task.get("model", job["model"])
    net = K.load_net(model)
    limit = min(float(job.get("limit_s", 3e4)), float(task.get("limit_s", 3e4)))
    out = {"tag": tag, "mode": mode, "model": model, "net_sha256": getattr(net, "sha256", None), "radii": list(RADII), "cases": [],
           "versions": {"pymatching": pymatching.__version__, "numpy": np.__version__}}

    def dump():
        with open(os.path.join(out_dir, "%s_localproof.json" % tag), "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)

    def join(parts):
        return {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}

    def finish(name, pipe, a, extra, t0, info, seconds):
        d = pipe.f.d
        tab = tables(a, d)
        rec = dict(extra, name=name, faults=pipe.b.faults, checks=pipe.f.n, edges=pipe.f.m, neighbours_at_most=pipe.f.deg, column_numbers_up_to=d, D=pipe.b.D,
                   seconds=time.time() - t0, stage_seconds=seconds, info_of_the_last_batch=info, table=tab,
                   means={k: float(a[k].mean()) for k in ("ev_raw", "ev_left", "listed", "corrected_plain", "corrected_released", "corrected_list")})
        out["cases"].append(rec)
        np.savez_compressed(os.path.join(out_dir, "%s_%s.npz" % (tag, name)), d=d, D=pipe.b.D, **a)
        dump()
        r = tab["rules"]["released"]
        log("%s %s: %d shots; errors plain %d, released %d, list %d; released proven %d (%.3f %%), radius 0/1/2: %s; cascade errors %d (released), %d (list); %.0f s"
            % (tag, name, tab["shots"], tab["errors"]["plain"], tab["errors"]["released"], tab["errors"]["list"], r["proven"], 100.0 * r["proven"] / tab["shots"],
               [r["proven_with_radius"][k] for k in ("0", "1", "2")], r["errors_of_the_cascade"], tab["rules"]["list"]["errors_of_the_cascade"], rec["seconds"]))
        return rec

    here = os.path.dirname(os.path.abspath(__file__))
    if mode == "sampled":
        for c in task["cases"]:
            if time.time() - CT._t0() > limit:
                log("time limit reached before %r" % (c,))
                break
            t0 = time.time()
            d, T, basis, p = int(c["d"]), int(c.get("T") or c["d"]), str(c.get("basis", "X")).upper(), float(c["p"])
            pipe = Pipe(CT.Bench(d, T, basis, p, log=log))
            fwd, _exact, finfo = CT._forward(task, net, d, log)
            sampler = pipe.b.w.circuit.compile_detector_sampler(seed=int(c["seed"]))
            step, n, parts, sec, done, info = int(c.get("batch", 500)), int(c["shots"]), [], {"network": 0.0, "proof": 0.0}, 0, None
            while done < n:
                if time.time() - CT._t0() > limit:
                    log("%s d=%d p=%g cut by the clock after %d of %d shots" % (tag, d, p, done, n))
                    break
                dets, obs = sampler.sample(step, separate_observables=True)
                dets, obs = np.asarray(dets, dtype=np.uint8), np.asarray(obs, dtype=np.uint8).reshape(step, -1)[:, 0]
                t1 = time.time()
                dec = fwd(E.encode(dets, d, T, basis))[0]
                if not parts:
                    ref = P.threshold(M.forward(net, E.encode(dets[:3], d, T, basis)))
                    if int((ref != dec[:3]).sum()):
                        raise SystemExit("the pass of the run does not reproduce the numpy pass: stop")
                t2 = time.time()
                a, info = pipe.measure(dets, obs, dec)
                sec["network"] += t2 - t1
                sec["proof"] += time.time() - t2
                parts.append(a)
                done += step
            if parts:
                finish("d%d_p%s_%s" % (d, ("%g" % p).replace("0.", ""), basis.lower()), pipe, join(parts),
                       {"d": d, "T": T, "basis": basis, "p": p, "seed": int(c["seed"]), "batch": step, "forward": finfo}, t0, info, sec)
    elif mode == "lists":
        import kjob as KJ
        import probe as PR
        for c in task["cases"]:
            if time.time() - CT._t0() > limit:
                log("time limit reached before %r" % (c,))
                break
            t0 = time.time()
            d, T, basis, p = int(c["d"]), int(c.get("T") or c["d"]), str(c.get("basis", "X")).upper(), float(c.get("p", 0.006))
            pipe = Pipe(CT.Bench(d, T, basis, p, log=log))
            fwd, _exact, finfo = CT._forward(task, net, d, log)
            dg = PR.Diag(d, p=p, T=T, rnd=int(c.get("round", 1)), basis=basis)
            rows = KJ.read_strings(os.path.join(here, c["strings"]), int(c.get("first", 0)), c.get("count"))
            step, parts, sec, info = int(c.get("batch", 512)), [], {"network": 0.0, "proof": 0.0}, None
            used = 0
            for s in range(0, len(rows), step):
                if time.time() - CT._t0() > limit:
                    log("%s d=%d cut by the clock after %d of %d sets" % (tag, d, s, len(rows)))
                    break
                part = rows[s:s + step]
                dets, obs = dg.events([[k for k in range(d) if int(F[k]) == 1] for F in part])
                dets, obs = np.asarray(dets, dtype=np.uint8), np.asarray(obs, dtype=np.uint8).reshape(-1)
                t1 = time.time()
                dec = fwd(E.encode(dets, d, T, basis))[0]
                t2 = time.time()
                a, info = pipe.measure(dets, obs, dec)
                sec["network"] += t2 - t1
                sec["proof"] += time.time() - t2
                parts.append(a)
                used += len(part)
            a = join(parts)
            size = np.asarray([sum(int(ch) for ch in F) for F in rows[:used]], dtype=np.int32)
            a["n_set"] = size
            few = size <= (d - 1) // 2
            bad = {}
            for k in ("plain", "released", "list"):
                ans, one, _two = cascade(a, d, k)
                bad[k] = {"answer_wrong": int((few & (a["ans_" + k] != a["obs"])).sum()), "proven_and_wrong": int((few & one & (a["ans_" + k] != a["obs"])).sum()),
                          "cascade_wrong": int((few & (ans != a["obs"])).sum()), "right_and_proven": int((few & one & (a["ans_" + k] == a["obs"])).sum()),
                          "right": int((few & (a["ans_" + k] == a["obs"])).sum())}
            finish("lists_d%d" % d, pipe, a, {"d": d, "T": T, "basis": basis, "p": p, "strings": c["strings"], "sets": used, "sets_of_at_most_t_faults": int(few.sum()),
                                              "on_those": bad, "forward": finfo}, t0, info, sec)
            log("%s d=%d: sets of at most %d faults: %r" % (tag, d, (d - 1) // 2, bad))
            if any(v["proven_and_wrong"] or v["cascade_wrong"] for v in bad.values()):
                raise SystemExit("a proven answer was wrong on a set of few faults: the statement or the program is wrong: stop")
    elif mode == "pairs":
        from common import C
        src = json.load(open(os.path.join(here, task["file"]), encoding="utf-8"))
        for c in src["cases"]:
            if c["model"] != model:
                continue
            t0 = time.time()
            d, T, basis, p = int(c["d"]), int(c["T"]), c["basis"], float(c["p"])
            pipe = Pipe(CT.Bench(d, T, basis, p, log=log))
            fwd, _exact, finfo = CT._forward(task, net, d, log)
            mech = C.mechanisms_from_dem(pipe.b.w.circuit.detector_error_model(decompose_errors=False, approximate_disjoint_errors=True))
            seen, first = set(), []
            for i, key in enumerate(mech.keys()):
                if key not in seen:
                    seen.add(key)
                    first.append(i)
            if mech.n != int(c["mechanisms"]) or len(first) != int(c["distinct_symptoms"]):
                raise SystemExit("the list of single faults is not the one of the census: stop")
            H, Lo = mech.dense_dets(first).astype(np.uint8), mech.dense_obs(first).astype(np.uint8)[:, 0]
            Q = np.asarray([r[:2] for r in c["rows"]], dtype=np.int64)
            dets, obs = H[Q[:, 0]] ^ H[Q[:, 1]], Lo[Q[:, 0]] ^ Lo[Q[:, 1]]
            parts, step, sec, info = [], int(task.get("batch", 256)), {"network": 0.0, "proof": 0.0}, None
            for s in range(0, len(dets), step):
                t1 = time.time()
                dec = fwd(E.encode(dets[s:s + step], d, T, basis))[0]
                t2 = time.time()
                a, info = pipe.measure(dets[s:s + step], obs[s:s + step], dec)
                sec["network"] += t2 - t1
                sec["proof"] += time.time() - t2
                parts.append(a)
            a = join(parts)
            m = np.asarray([r[2] for r in c["rows"]], dtype=np.int64)
            for j, k in ((3, "released"), (4, "plain")):                    # control: the answers stored by the census
                dif = int((a[k] != np.asarray([r[j] for r in c["rows"]], dtype=np.uint8)).sum())
                log("%s: %s differs from the answer stored by the census on %d of %d pairs" % (tag, k, dif, len(Q)))
                if dif:
                    raise SystemExit("an answer stored by the census did not come back: stop")
            wrong = {k: int(m[a["ans_" + k] != a["obs"]].sum()) for k in ("plain", "released", "list", "unit")}
            for k in ("plain", "released", "list"):
                wrong["cascade_" + k] = int(m[cascade(a, d, k)[0] != a["obs"]].sum())
                wrong["not_proven_" + k] = int(m[~cascade(a, d, k)[1]].sum())
            finish("pairs_d%d" % d, pipe, a, {"d": d, "T": T, "basis": basis, "p": p, "stored_pairs": len(Q), "published_pairs_wrong": wrong, "forward": finfo}, t0, info, sec)
            log("%s: published pairs: %r" % (tag, wrong))
            if any(wrong["cascade_" + k] for k in ("plain", "released", "list")) and (d - 1) // 2 >= 2:
                raise SystemExit("the cascade failed on a pair: the statement or the program is wrong: stop")
    elif mode == "rows":
        src = json.load(open(os.path.join(here, task["file"]), encoding="utf-8"))
        for c in src["cases"]:
            name = "%s_p%s_%s" % (c["tag"], ("%g" % c["p"]).replace("0.", ""), c["basis"].lower())
            if task.get("cases") and name not in task["cases"]:
                continue
            if time.time() - CT._t0() > limit:
                log("time limit reached before %s" % name)
                break
            t0 = time.time()
            d, T, basis, p, B = int(c["d"]), int(c["T"]), c["basis"], float(c["p"]), int(c["block"])
            pipe = Pipe(CT.Bench(d, T, basis, p, log=log))
            fwd, _exact, finfo = CT._forward(task, net, d, log)
            sampler = pipe.b.w.circuit.compile_detector_sampler(seed=int(c["seed"]))
            by = {}
            for blk, idx, mask in c["rows"]:
                by.setdefault(int(blk), []).append((int(idx), int(mask)))
            keep_d, keep_o, masks = [], [], []
            for blk in range(int(c["blocks"])):
                dets, obs = sampler.sample(B, separate_observables=True)
                if blk in by:
                    ix = [i for i, _m in by[blk]]
                    keep_d.append(np.asarray(dets[ix], dtype=np.uint8))
                    keep_o.append(np.asarray(obs, dtype=np.uint8).reshape(B, -1)[ix, 0])
                    masks += [mm for _i, mm in by[blk]]
            dets, obs, masks = np.concatenate(keep_d), np.concatenate(keep_o), np.asarray(masks, dtype=np.int64)
            names = c["decoders"]
            bit = {k: (masks >> i) & 1 for i, k in enumerate(names)}
            back = (np.asarray(P.pm_decode(pipe.b.w.matcher, dets)).astype(np.uint8) != obs).astype(np.int64)
            if int((back != bit["plain"]).sum()):
                raise SystemExit("the shots of the run were not reproduced: stop")
            parts, step, sec, info = [], int(task.get("batch", 512)), {"network": 0.0, "proof": 0.0}, None
            for s in range(0, len(dets), step):
                t1 = time.time()
                dec = fwd(E.encode(dets[s:s + step], d, T, basis))[0]
                t2 = time.time()
                a, info = pipe.measure(dets[s:s + step], obs[s:s + step], dec)
                sec["network"] += t2 - t1
                sec["proof"] += time.time() - t2
                parts.append(a)
            a = join(parts)
            dr = int((((a["released"] != a["obs"]).astype(np.int64)) != bit["hard"]).sum())
            a["mask"] = masks
            finish(name, pipe, a, {"d": d, "T": T, "basis": basis, "p": p, "seed": int(c["seed"]), "source_tag": c["tag"], "shots_of_the_run": int(c["shots"]),
                                   "only_shots_with_a_wrong_decoder": True, "stored_failures": c["failures"], "control_released_differs": dr, "forward": finfo}, t0, info, sec)
            if dr:
                raise SystemExit("an answer stored by the run did not come back: stop")
    else:
        raise SystemExit("unknown mode %r" % mode)
    dump()
    return {"tag": tag, "mode": mode, "cases": len(out["cases"])}
