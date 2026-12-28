#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
halves.py -- the two halves of a shortest logical fault path, anywhere in the volume, through a released pre-decoder.

Statement tested.  Let e_0 .. e_2t be the d = 2t + 1 faults of a logical set with the fewest possible faults, in the order
in which the path runs from one boundary to the other, and D_j the detector between e_j and e_(j+1).  The two halves
        A = e_1 .. e_t        (detection events D_0 and D_t)
        B = e_(t+1) .. e_2t   (detection event D_t only)
have t faults each.  Any two sets of at most t faults with the same events have the same class when the circuit's fault
distance is d, so a decoder that looks for the fewest faults corrects both.
If no decision of the network sees both D_0 and D_t, its answer to A is its answer to D_0 alone plus its answer to D_t
alone.  If it also clears D_0 alone with the single fault e_0 (nothing left over, right flag), then the residual syndromes
of A and of B are THE SAME in every detector of the circuit and the right answers are opposite: whatever decoder comes
next, it is wrong on one of the two.  A decision sees r cells to each side (Fast r = 4, Accurate r = 6), so 'no decision
sees both' holds when the two detectors are more than 2r cells apart in some direction.  A path from boundary to boundary
advances one cell per fault, so this is forced for every such path from t = 2r + 1 on: d >= 4r + 3 (Fast 19, Accurate 27).

Per path, both directions (the mirror image exchanges the two ends): the residuals of {e_0}, A and B through the audit's
public pipeline, and the answers of the released pipeline and of plain matching.  Paths are drawn at random: unit weight
per fault plus a random part that adds up to less than half a fault, one draw per path, shortest route by Dijkstra on the
doubled graph (detector, parity of the observable).

Task fields: d, T, basis, p, paths, seed, reach, tag, torch, batch.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph

import common as K
from common import E, M, P


class Router(object):
    """Shortest logical fault paths of one memory experiment, by number of faults."""

    def __init__(self, w):
        lay = w.layout
        kind = 0 if w.basis == "X" else 1
        rel = lay["kind"] == kind
        nd = int(w.mechs.num_detectors)
        eu, ev, eo, em = [], [], [], []
        pu, pv, po = [], [], []                                      # every mechanism seen by the checks of this kind only
        for i in range(w.mechs.n):
            ds = w.mechs.dets[i]
            o = 1 if w.mechs.obs[i] else 0
            mine = [k for k in ds if rel[k]]
            if len(mine) > 2:
                raise AssertionError("a mechanism flips %d detectors of one kind" % len(mine))
            if mine or o:
                if not mine:
                    raise AssertionError("a mechanism flips the observable and no detector of its kind")
                pu.append(mine[0]); pv.append(mine[1] if len(mine) == 2 else -1); po.append(o)
            if len(mine) == len(ds) and mine:                        # flips detectors of this kind only
                eu.append(mine[0]); ev.append(mine[1] if len(mine) == 2 else -1); eo.append(o); em.append(i)
        self.nd, self.S, self.X = nd, 2 * nd, 2 * nd + 1
        self.mech = np.array(em, dtype=np.int64)
        self.eu, self.ev, self.eo = (np.array(a, dtype=np.int64) for a in (eu, ev, eo))
        self.fault_distance = self._distance(np.array(pu), np.array(pv), np.array(po))
        r, c, q = self._arcs(self.eu, self.ev, self.eo)
        n = 2 * nd + 2
        m = sparse.coo_matrix((q + 1, (r, c)), shape=(n, n)).tocsr()
        if m.nnz != len(q):
            raise AssertionError("two mechanisms share the same detectors and observable")
        self.csr, self.which = m, m.data.astype(np.int64) - 1        # which[k] = edge of the k-th stored arc

    def _arcs(self, u, v, o):
        nd, S, X = self.nd, self.S, self.X
        idx = np.arange(len(u))
        inner, end = idx[v >= 0], idx[v < 0]
        r, c, q = [], [], []
        for par in (0, 1):
            a = u[inner] + par * nd
            b = v[inner] + (par ^ o[inner]) * nd
            r += [a, b]; c += [b, a]; q += [inner, inner]
        r.append(np.full(len(end), S)); c.append(u[end] + o[end] * nd); q.append(end)
        r.append(u[end] + (1 ^ o[end]) * nd); c.append(np.full(len(end), X)); q.append(end)
        return np.concatenate(r), np.concatenate(c), np.concatenate(q)

    def _distance(self, u, v, o):
        r, c, _q = self._arcs(u, v, o)
        n = 2 * self.nd + 2
        m = sparse.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)).tocsr()
        m.data[:] = 1.0
        return int(round(float(csgraph.dijkstra(m, directed=True, indices=self.S)[self.X])))

    def draw(self, rng, length):
        w = 1.0 + rng.random(len(self.eu)) / (2.0 * length)
        m = sparse.csr_matrix((w[self.which], self.csr.indices, self.csr.indptr), shape=self.csr.shape)
        dist, pred = csgraph.dijkstra(m, directed=True, indices=self.S, return_predecessors=True)
        node, edges = self.X, []
        while node != self.S:
            a = int(pred[node])
            lo, hi = m.indptr[a], m.indptr[a + 1]
            k = lo + int(np.flatnonzero(m.indices[lo:hi] == node)[0])
            edges.append(int(self.which[k]))
            node = a
        return edges[::-1], float(dist[self.X])

    def joints(self, edges):
        """detector between consecutive faults of the path"""
        out = []
        for a, b in zip(edges, edges[1:]):
            sa = {int(self.eu[a]), int(self.ev[a])} - {-1}
            sb = {int(self.eu[b]), int(self.ev[b])} - {-1}
            both = sa & sb
            if len(both) != 1:
                raise AssertionError("consecutive faults of the path do not share one detector")
            out.append(both.pop())
        return out


def run(job, task, out_dir, log=print):
    d, T = int(task["d"]), int(task.get("T") or task["d"])
    basis, p = str(task.get("basis", "X")).upper(), float(task.get("p", 0.006))
    model = task.get("model", job["model"])
    n_paths, seed, reach = int(task["paths"]), int(task["seed"]), int(task["reach"])
    limit = float(job.get("limit_s", 3e4))
    t = (d - 1) // 2
    t0 = time.time()
    net = K.load_net(model)
    w = K.World(d, basis, p, T=T, with_matcher=True)
    lay = w.layout
    R = Router(w)
    fwd, info = None, {"pass": "numpy float64"}
    if task.get("torch", True):
        import kjob
        fwd, dev, name = kjob.torch_forward_factory(net)
        info = {"pass": "torch float64", "device": dev, "device_name": name}
    forward = fwd or M.forward
    log("%s: d=%d T=%d basis %s: %d mechanisms of one kind, fault distance %d, set-up %.0f s"
        % (task["tag"], d, T, basis, len(R.mech), R.fault_distance, time.time() - t0))
    if R.fault_distance != d:
        raise SystemExit("the fault distance is %d, not %d: stop" % (R.fault_distance, d))
    rng = np.random.default_rng(seed)
    batch = int(task.get("batch") or M.auto_batch(T, d, 128))
    path_file = os.path.join(out_dir, "%s_records.jsonl" % task["tag"])
    cell = np.stack([lay["x"] // 2, lay["y"] // 2, lay["round"]], axis=1).astype(np.int64)
    tot = {k: 0 for k in ("paths", "sides", "far_apart", "single_cleared", "additive", "additive_far", "same_residual", "twins",
                          "twins_far", "twins_far_and_cleared", "far_and_cleared", "released_wrong_A", "released_wrong_B",
                          "released_wrong_on_exactly_one", "plain_wrong_A", "plain_wrong_B")}
    checked = False
    group = max(1, int(task.get("group", 8)))
    done = 0
    with open(path_file, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"header": True, "tag": task["tag"], "model": model, "d": d, "T": T, "basis": basis, "p": p, "paths": n_paths,
                             "seed": seed, "reach": reach, "fault_distance": R.fault_distance, "pass": info}) + "\n")
        while done < n_paths:
            if time.time() - job.get("t0", t0) > limit:
                log("%s: time limit reached after %d paths" % (task["tag"], done))
                break
            k = min(group, n_paths - done)
            sets, meta = [], []
            for _ in range(k):
                edges, cost = R.draw(rng, d)
                if len(edges) != d:
                    raise AssertionError("a drawn path has %d faults" % len(edges))
                for side in (0, 1):
                    q = edges if side == 0 else edges[::-1]
                    J = R.joints(q)
                    sets += [[q[0]], q[1:t + 1], q[t + 1:]]
                    meta.append({"side": side, "edges": [int(R.mech[e]) for e in q], "D0": int(J[0]), "Dt": int(J[t])})
            dets = np.zeros((len(sets), R.nd), dtype=np.uint8)
            obs = np.zeros(len(sets), dtype=np.uint8)
            for r, s in enumerate(sets):
                dets[r], obs[r] = w.symptom([int(R.mech[e]) for e in s])
            res = np.zeros_like(dets)
            pre = np.zeros(len(sets), dtype=np.uint8)
            for s in range(0, len(sets), batch):
                x = E.encode(dets[s:s + batch], d, T, basis)
                lg = forward(net, x)
                if not checked and fwd is not None:
                    ref = M.forward(net, x[:3])
                    gap = float(np.abs(ref - lg[:3]).max())
                    bad = int((P.threshold(ref) != P.threshold(lg[:3])).sum())
                    log("%s: numpy pass against the torch pass on %d sets: max |logit difference| %.3g, decisions that differ %d" % (task["tag"], len(ref), gap, bad))
                    if bad or gap > 1e-9:
                        raise SystemExit("the torch pass does not reproduce the numpy pass: stop")
                    checked = True
                a, b = P.postprocess(dets[s:s + batch], P.threshold(lg), d, T, basis)
                pre[s:s + batch], res[s:s + batch] = a, b
            hard = pre ^ P.pm_decode(w.matcher, res)
            plain = P.pm_decode(w.matcher, dets)
            for i, m in enumerate(meta):
                e, a, b = 3 * i, 3 * i + 1, 3 * i + 2
                ev = [int(v) for v in np.flatnonzero(dets[a])]
                if ev != sorted([m["D0"], m["Dt"]]) or [int(v) for v in np.flatnonzero(dets[b])] != [m["Dt"]] \
                        or [int(v) for v in np.flatnonzero(dets[e])] != [m["D0"]] or (int(obs[e]) ^ int(obs[a]) ^ int(obs[b])) != 1:
                    raise AssertionError("the halves do not have the events they should have")
                gap = int(np.abs(cell[m["D0"]] - cell[m["Dt"]]).max())
                far = gap > 2 * reach
                cleared = bool(not res[e].any() and int(pre[e]) == int(obs[e]))
                same = bool(np.array_equal(res[a], res[b]))
                opposite = (int(obs[a]) ^ int(pre[a])) != (int(obs[b]) ^ int(pre[b]))
                add = bool(np.array_equal(res[a], res[b] ^ res[e]) and int(pre[a]) == (int(pre[b]) ^ int(pre[e])))
                wa, wb = int(hard[a] != obs[a]), int(hard[b] != obs[b])
                pa, pb = int(plain[a] != obs[a]), int(plain[b] != obs[b])
                rec = {"path": done + i // 2, "side": m["side"], "mechanisms": m["edges"], "cells_apart": gap, "far": far,
                       "D0": [int(v) for v in cell[m["D0"]]], "Dt": [int(v) for v in cell[m["Dt"]]],
                       "rounds": [int(cell[m["D0"]][2]), int(cell[m["Dt"]][2])], "single_cleared": cleared, "same_residual": same,
                       "opposite_answers": bool(opposite), "additive": add, "residual_events_A": int(res[a].sum()),
                       "residual_events_B": int(res[b].sum()), "residual_events_single": int(res[e].sum()),
                       "released_wrong": [wa, wb], "plain_wrong": [pa, pb]}
                fh.write(json.dumps(rec) + "\n")
                tw = same and opposite
                for key, val in (("sides", 1), ("far_apart", far), ("single_cleared", cleared), ("additive", add), ("additive_far", add and far),
                                 ("same_residual", same), ("twins", tw), ("twins_far", tw and far), ("far_and_cleared", far and cleared),
                                 ("twins_far_and_cleared", tw and far and cleared), ("released_wrong_A", wa), ("released_wrong_B", wb),
                                 ("released_wrong_on_exactly_one", wa + wb == 1), ("plain_wrong_A", pa), ("plain_wrong_B", pb)):
                    tot[key] += int(val)
            fh.flush()
            done += k
            tot["paths"] = done
    log("%s: %d paths, %r, %.0f s" % (task["tag"], done, tot, time.time() - t0))
    return dict({"tag": task["tag"], "model": model, "d": d, "T": T, "basis": basis, "reach": reach, "seconds": time.time() - t0, "pass": info}, **tot)
