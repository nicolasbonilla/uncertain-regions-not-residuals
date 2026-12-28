#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
doubts.py -- the two signs of doubt behind a first stage, by compiled searches on tables of distances.

A decoding graph has checks 0 ... n-1, each in a round, and two sides S0 and S1.  A first stage lists corrections L (edges); R is a lightest explanation of what is left, given as pairs of
events, or an event and a side; A = L + R is the whole correction.  For every round t
    delta[t] = least w(P \\ R) - w(P & R)   over the paths P between the sides that end at S1 in round t,
    room[t]  = least w(P \\ A)              over the paths P between the sides through a check of round t        (never more than the room over the paths that end in round t).

delta: exchanging R along P goes from S1 to an event, back along R to its partner, on to another event, ..., to S0.  The least cost from every event on to S0 is found by going through the
events until nothing changes (h below), and then every round costs one look at every event.  A walk may use a pair twice where a path may not, so the result is never more than delta[t]: it
can only mark more rounds.  If the sweep does not end (a closed walk of negative cost, rare), the run is reported, and the rounds that could be below the limit get one matching each.
room: the corrections cost nothing.  One search from side to side says whether the room is below the limit at all; only then the rounds are searched.  With few corrections it goes over
their connected groups with the tables, with many it is a flood through the graph, whose cost grows only with the size of the graph.
Everything that does not depend on the run is a table: distances between all checks, to the sides, and the last edge on each way.
"""
import numpy as np
import numba as nb

INF = np.inf


@nb.njit(cache=True)
def _tables(first, to, edge, w, n):
    """distances between all checks on ways that do not touch the sides, and the last edge of each way"""
    dist, last = np.full((n, n), np.float32(np.inf), dtype=np.float32), np.full((n, n), -1, dtype=np.int32)
    hd, hv = np.empty(2 * len(edge) + 2), np.empty(2 * len(edge) + 2, dtype=np.int64)
    x = np.empty(n)
    for s in range(n):
        x[:] = np.inf
        x[s] = 0.0
        hd[0], hv[0], m = 0.0, s, 1
        while m:
            a, v = hd[0], hv[0]
            m -= 1
            y, u, i = hd[m], hv[m], 0
            while True:
                j = 2 * i + 1
                if j >= m:
                    break
                if j + 1 < m and hd[j + 1] < hd[j]:
                    j += 1
                if hd[j] >= y:
                    break
                hd[i], hv[i] = hd[j], hv[j]
                i = j
            hd[i], hv[i] = y, u
            if a > x[v]:
                continue
            for k in range(first[v], first[v + 1]):
                q = to[k]
                if q >= n:
                    continue
                z = a + w[edge[k]]
                if z < x[q] - 1e-9:
                    x[q], last[s, q] = z, edge[k]
                    i = m
                    m += 1
                    while i:
                        p = (i - 1) // 2
                        if hd[p] <= z:
                            break
                        hd[i], hv[i] = hd[p], hv[p]
                        i = p
                    hd[i], hv[i] = z, q
        for q in range(n):
            dist[s, q] = x[q]
    return dist, last


@nb.njit(cache=True)
def _deltas(off, pu, pv, limit, dist, to0, to1, gate1, side1, across, layer, D, out, hard):
    """out (runs, rounds); a run whose explanation weighs too little to come below `limit` is left at infinity"""
    T = len(across)
    kmax = 0
    for i in range(len(off) - 1):
        kmax = max(kmax, 2 * (off[i + 1] - off[i]))
    X, M, P, H = np.empty(kmax + 1, dtype=np.int64), np.empty(kmax + 1), np.empty(kmax + 1, dtype=np.int64), np.empty(kmax + 1)
    Sx, St, Sm = np.empty(kmax + 1, dtype=np.int64), np.empty(kmax + 1, dtype=np.int64), np.empty(kmax + 1)
    seen = 0
    for i in range(len(off) - 1):
        out[i, :] = np.inf
        hard[i] = False
        k, ns, total = 0, 0, 0.0
        for j in range(off[i], off[i + 1]):
            u, v = pu[j], pv[j]
            if v >= 0:
                m = dist[u, v]
                X[k], M[k], P[k] = u, m, k + 1
                X[k + 1], M[k + 1], P[k + 1] = v, m, k
                k += 2
            elif to0[u] <= side1[u]:
                m = to0[u]
                X[k], M[k], P[k] = u, m, -1
                k += 1
            else:                                                                    # joined to S1: this edge is kept in all rounds but its own
                m, a = side1[u], gate1[u]
                Sx[ns], St[ns], Sm[ns] = u, layer[a], m
                ns += 1
                if a != u:
                    X[k], M[k], P[k] = u, dist[u, a], k + 1
                    X[k + 1], M[k + 1], P[k + 1] = a, dist[u, a], k
                    k += 2
            total += m
        if D - 2 * total >= limit:
            continue
        seen += 1
        for j in range(k):
            H[j] = to0[X[j]]
        for sweep in range(k + 3):
            moved = False
            for j in range(k):
                b, row = H[j], dist[X[j]]
                for q in range(k):
                    if q != j:
                        z = row[X[q]] - M[q] + (H[P[q]] if P[q] >= 0 else 0.0)
                        if z < b - 1e-4:
                            b = z
                if b < H[j]:
                    H[j] = b
                    moved = True
            if not moved:
                break
        else:
            hard[i] = True
        for t in range(T):
            b, row = across[t], to1[t]
            for q in range(k):
                z = row[X[q]] - M[q] + (H[P[q]] if P[q] >= 0 else 0.0)
                if z < b:
                    b = z
            out[i, t] = b
        for q in range(ns):                                                          # an exchange that takes the edge to S1 away
            u = Sx[q]
            b, row = to0[u], dist[u]
            for j in range(k):
                if X[j] != u:
                    z = row[X[j]] - M[j] + (H[P[j]] if P[j] >= 0 else 0.0)
                    if z < b:
                        b = z
            if b - Sm[q] < out[i, St[q]]:
                out[i, St[q]] = b - Sm[q]
    return seen


@nb.njit(cache=True)
def _add_ways(off, pu, pv, last, ea, eb, gate0, gate1, to0, side1, e0, e1, loff, ledge, m, out, ooff):
    """A = L + R as lists of edges: the listed corrections and the ways between the pairs, an edge that occurs twice is dropped"""
    on = np.zeros(m, dtype=np.bool_)
    n = 0
    for i in range(len(off) - 1):
        s = n
        for j in range(loff[i], loff[i + 1]):
            e = ledge[j]
            if not on[e]:
                out[n] = e
                n += 1
            on[e] = not on[e]
        for j in range(off[i], off[i + 1]):
            u, v = pu[j], pv[j]
            e = -1
            if v < 0:
                if to0[u] <= side1[u]:
                    v, e = gate0[u], e0[gate0[u]]
                else:
                    v, e = gate1[u], e1[gate1[u]]
            while True:
                if e >= 0:
                    if not on[e]:
                        out[n] = e
                        n += 1
                    on[e] = not on[e]
                if v == u:
                    break
                e = last[u, v]
                v = ea[e] if eb[e] == v else eb[e]
        q = s
        for j in range(s, n):                                                        # keep what is on, once
            e = out[j]
            if on[e]:
                out[q] = e
                on[e] = False
                q += 1
        n = q
        ooff[i + 1] = n
    return n


@nb.njit(cache=True)
def _narrow(off, edges, ea, eb, dist, to0, side1, layer, reach, limit, n, out):
    """is there a path between the sides whose edges outside the correction weigh less than `limit`?"""
    S0, S1, L = n, n + 1, int(layer.max()) + 1
    comp, V, link = np.full(n, -1, dtype=np.int64), np.empty(n, dtype=np.int64), np.empty(n, dtype=np.int64)
    x, z, done = np.empty(n), np.empty(n), np.empty(n, dtype=np.bool_)
    head, nxt = np.empty(L, dtype=np.int64), np.empty(n, dtype=np.int64)
    for i in range(len(off) - 1):
        k = 0
        for j in range(off[i], off[i + 1]):                                          # the checks of the correction and their groups (union-find)
            for v in (ea[edges[j]], eb[edges[j]]):
                if v < n and comp[v] < 0:
                    comp[v], V[k], link[k] = k, v, k
                    x[k], z[k] = to0[v], side1[v]
                    k += 1
        for j in range(off[i], off[i + 1]):
            a, b = ea[edges[j]], eb[edges[j]]
            if a >= n:
                a, b = b, a
            p = comp[a]
            while link[p] != p:
                p = link[p]
            if b == S0:
                x[p] = 0.0
            elif b == S1:
                z[p] = 0.0
            else:
                q = comp[b]
                while link[q] != q:
                    q = link[q]
                if p != q:
                    link[q] = p
        for t in range(L):
            head[t] = -1
        for j in range(k):
            p = j
            while link[p] != p:
                p = link[p]
            comp[V[j]] = p
            t = layer[V[j]]
            nxt[j], head[t] = head[t], j
        for j in range(k):
            p = comp[V[j]]
            done[j] = False
            if x[j] < x[p]:
                x[p] = x[j]
            if z[j] < z[p]:
                z[p] = z[j]
        # members of each group, as a list
        out[i] = False
        while True:
            b, p = limit, -1
            for j in range(k):
                if link[j] == j and not done[j] and x[j] < b:
                    b, p = x[j], j
            if p < 0:
                break
            if b + z[p] < limit:
                out[i] = True
                break
            done[p] = True
            for j in range(k):
                if comp[V[j]] == p:
                    row, t = dist[V[j]], layer[V[j]]
                    for s in range(max(0, t - reach), min(L, t + reach + 1)):
                        q = head[s]
                        while q >= 0:
                            c = comp[V[q]]
                            y = b + row[V[q]]
                            if y < x[c]:
                                x[c] = y
                            q = nxt[q]
        for j in range(k):
            comp[V[j]] = -1


@nb.njit(cache=True)
def _flood(off, edges, first, to, w, at, S0, S1, top, out):
    """is there a path from S0 to S1 whose edges outside the correction weigh less than `top`?  One flood from S0 with a list for every distance below `top`.
    to, w: neighbor and weight (whole numbers) for every place of the list of neighbors; at: the two places of every edge.  The corrections of the run get weight zero and then theirs again"""
    nn, size = len(first) - 1, len(to)
    x, old = np.full(nn, top, dtype=np.int32), w.copy()
    head, nxt, node, touched = np.full(top, -1, dtype=np.int32), np.empty(size + 1, dtype=np.int32), np.empty(size + 1, dtype=np.int32), np.empty(nn, dtype=np.int32)
    for i in range(len(off) - 1):
        for j in range(off[i], off[i + 1]):
            w[at[edges[j], 0]] = 0
            w[at[edges[j], 1]] = 0
        x[S0], node[0], nxt[0], head[0], n, k = 0, S0, -1, 0, 1, 1
        touched[0] = S0
        hit, b = False, 0
        while b < top and not hit:
            c = head[b]
            if c < 0:
                b += 1
                continue
            head[b] = nxt[c]
            v = node[c]
            if x[v] != b:
                continue
            x[v] = b - 1                                                             # done: no later way is shorter, and a second entry of the list is passed over
            for q in range(first[v], first[v + 1]):
                y = b + w[q]
                u = to[q]
                if y < x[u]:
                    if u == S1:
                        hit = True
                        break
                    if x[u] == top:
                        touched[k] = u
                        k += 1
                    x[u], node[n], nxt[n] = y, u, head[y]
                    head[y] = n
                    n += 1
        while b < top:                                                               # empty the lists of a flood that was stopped
            head[b] = -1
            b += 1
        for j in range(k):
            x[touched[j]] = top
        for j in range(off[i], off[i + 1]):
            for q in at[edges[j]]:
                w[q] = old[q]
        out[i] = hit


@nb.njit(cache=True)
def _search(first, to, edge, w, free, source, other, top, dist, heap_d, heap_v):
    """distances from `source` with the edges in `free` at no cost, cut at `top`; `other` is never entered"""
    dist[:] = np.inf
    dist[source] = 0.0
    n = 1
    heap_d[0], heap_v[0] = 0.0, source
    while n:
        x, v = heap_d[0], heap_v[0]
        n -= 1
        y, u, i = heap_d[n], heap_v[n], 0
        while True:                                                                  # sift down
            j = 2 * i + 1
            if j >= n:
                break
            if j + 1 < n and heap_d[j + 1] < heap_d[j]:
                j += 1
            if heap_d[j] >= y:
                break
            heap_d[i], heap_v[i] = heap_d[j], heap_v[j]
            i = j
        heap_d[i], heap_v[i] = y, u
        if x > dist[v]:
            continue
        for k in range(first[v], first[v + 1]):
            q = to[k]
            if q == other or q == source:
                continue
            z = x + (0.0 if free[edge[k]] else w[edge[k]])
            if z < dist[q] and z < top:
                dist[q] = z
                i = n
                n += 1
                while i:                                                             # sift up
                    p = (i - 1) // 2
                    if heap_d[p] <= z:
                        break
                    heap_d[i], heap_v[i] = heap_d[p], heap_v[p]
                    i = p
                heap_d[i], heap_v[i] = z, q


@nb.njit(cache=True)
def _rooms(first, to, edge, w, R, S0, S1, top, layer, rounds, out):
    """out (runs, rounds): least weight outside the correction of a path between the sides through a check of the round, infinite if not below `top`"""
    n, m = len(first) - 1, len(edge)
    a, b, hd, hv = np.empty(n), np.empty(n), np.empty(2 * m + 2), np.empty(2 * m + 2, dtype=np.int64)
    out[:] = np.inf
    for i in range(len(R)):
        _search(first, to, edge, w, R[i], S0, S1, top, a, hd, hv)
        _search(first, to, edge, w, R[i], S1, S0, top, b, hd, hv)
        for v in range(len(layer)):
            x = a[v] + b[v]
            if x < top and x < out[i, layer[v]]:
                out[i, layer[v]] = x


class Signs(object):
    def __init__(self, a, b, w, n, layer, rounds):
        """edges (a, b, w); checks 0 ... n-1 with their rounds; b = n is the side S0 and b = n+1 the side S1"""
        self.a, self.b, self.w, self.n, self.m = np.asarray(a, np.int64), np.asarray(b, np.int64), np.asarray(w, np.float64), int(n), len(a)
        self.layer, self.rounds = np.asarray(layer, np.int64), int(rounds)
        src, dst, e = np.concatenate([self.a, self.b]), np.concatenate([self.b, self.a]), np.concatenate([np.arange(self.m)] * 2).astype(np.int64)
        o = np.argsort(src, kind="stable")
        self.first, self.to, self.edge = np.searchsorted(src[o], np.arange(n + 3)).astype(np.int64), dst[o], e[o]
        p = np.argsort(self.edge, kind="stable")
        self.to32, self.at = self.to.astype(np.int32), p.reshape(self.m, 2)                                              # the two places of every edge in the list of neighbors
        self.dist, self.last = _tables(self.first, self.to, self.edge, self.w, self.n)
        self.one = self._sides(self.w, self.dist)
        self.hop = _tables(self.first, self.to, self.edge, np.ones(self.m), self.n)[0]
        self.hops = self._sides(np.ones(self.m), self.hop)
        self.D, self.d, self.graphs = float(self.one["across"].min()), float(self.hops["across"].min()), {}
        inner = self.b < n
        step = np.abs(self.layer[self.a[inner]] - self.layer[self.b[inner]])
        self.fast = float((self.w[inner][step > 0] / step[step > 0]).min()) if (step > 0).any() else INF                # least weight of a step to the next round

    def _sides(self, w, dist):
        n, out = self.n, {}
        for k, S in (("0", n), ("1", n + 1)):
            e = np.flatnonzero(self.b == S)
            gate, best = np.full(n, -1, dtype=np.int64), np.full(n, INF)
            for i in e:
                if w[i] < best[self.a[i]]:
                    best[self.a[i]], gate[self.a[i]] = w[i], i
            out["w" + k], out["e" + k] = best, gate
        x = dist + out["w0"][None, :]
        out["to0"], out["gate0"] = x.min(axis=1).astype(np.float64), x.argmin(axis=1).astype(np.int64)
        y = dist + out["w1"][None, :]
        out["side1"], out["gate1"] = y.min(axis=1).astype(np.float64), y.argmin(axis=1).astype(np.int64)
        out["to1"] = np.stack([y[:, self.layer == t].min(axis=1) if (self.layer == t).any() else np.full(n, INF) for t in range(self.rounds)]).astype(np.float32)
        z = out["w1"] + out["to0"]
        out["across"] = np.array([z[self.layer == t].min() if (self.layer == t).any() else INF for t in range(self.rounds)])
        return out

    def deltas(self, off, pu, pv, limit, each=True):
        """pairs of the explanation R of every run (pv = -1: joined to the nearer side) -> delta (runs, rounds), runs whose sweep did not end.  each=False: such a run costs one matching at
        most, and all its rounds whose sums are below `limit` count as below it (the sums are never more than delta, so this can only mark more rounds)"""
        s, k = self.one, len(off) - 1
        out, hard = np.empty((k, self.rounds)), np.zeros(k, dtype=np.bool_)
        self.looked = _deltas(off, pu, pv, limit, self.dist, s["to0"], s["to1"], s["gate1"], s["side1"], s["across"], self.layer, self.D, out, hard)
        self.matchings = 0
        for i in np.flatnonzero(hard):
            self._by_matching(pu[off[i]:off[i + 1]], pv[off[i]:off[i + 1]], out[i], limit, each)
        return out, hard

    def _graph(self, t):
        """decoding graph in which the edges to S1 lead to the check n: those of round t, or all (t = -1); no other edge to S1"""
        if t not in self.graphs:
            import pymatching
            m, n = pymatching.Matching(), self.n
            for a, b, w in zip(self.a.tolist(), self.b.tolist(), self.w.tolist()):
                if b == n:
                    m.add_boundary_edge(a, weight=w, merge_strategy="smallest-weight")
                elif b < n or t < 0 or self.layer[a] == t:
                    m.add_edge(a, min(b, n), weight=w, merge_strategy="smallest-weight")
            self.graphs[t] = m
        return self.graphs[t]

    def _by_matching(self, u, v, out, limit, each=True):
        """the sweep did not end: `out` is still never more than delta.  One matching gives the least delta of all rounds.  Only if it is below `limit`, the rounds whose `out` is below `limit`
        get one matching each, in which the edges to S1 in the other rounds are kept (each=False: they stay as they are)"""
        s, n = self.one, self.n
        side = v < 0
        at1 = side & (s["to0"][u] > s["side1"][u])
        gate = s["gate1"][u[at1]]
        kept, base = s["w1"][gate], float(self.dist[u[~side], v[~side]].sum() + np.where(at1, s["side1"][u], s["to0"][u])[side].sum())
        low = np.flatnonzero(out < limit)
        if not len(low):
            return
        ev = np.zeros(n + 1, dtype=np.uint8)
        ev[u] = 1
        ev[v[~side]] = 1
        ev[n] = (len(gate) + 1) & 1
        self.matchings += 1
        least = self._graph(-1).decode(ev, return_weight=True)[1] - base
        np.maximum(out, least, out=out)
        if least >= limit or not each:
            return
        for t in low:
            y, here = ev.copy(), self.layer[gate] == t
            np.bitwise_xor.at(y, gate[~here], 1)
            y[n] = (int(here.sum()) + 1) & 1
            out[t] = self._graph(t).decode(y, return_weight=True)[1] + float(kept[~here].sum()) - base
            self.matchings += 1

    def whole(self, off, pu, pv, loff, ledge):
        """the whole correction A = L + R of every run as a list of edges -> offsets, edges"""
        s = self.one
        size = len(ledge) + int((off[-1]) * (self.n if self.n < 64 else 64 + self.rounds)) + 1
        out, ooff = np.empty(size, dtype=np.int64), np.zeros(len(off), dtype=np.int64)
        n = _add_ways(off, pu, pv, self.last, self.a, self.b, s["gate0"], s["gate1"], s["to0"], s["side1"], s["e0"], s["e1"], loff, ledge, self.m, out, ooff)
        return ooff, out[:n]

    def narrow(self, off, edges, limit, faults=False, way=None):
        """runs with a path between the sides whose edges outside the correction weigh less than `limit` (faults: every edge weighs one).  Two ways: over the groups of corrections with
        the tables (few corrections), or one flood through the graph from side to side (many).  In the flood the weights are rounded down to 1/2048 of the limit, so it can only find more"""
        runs = len(off) - 1
        out = np.empty(runs, dtype=np.bool_)
        k = 2.0 * len(edges) / max(1, runs)
        reach = int(np.ceil(limit / (1.0 if faults else self.fast)))
        if way is None:
            way = "groups" if 0.5 * k * k * min(1.0, (2 * reach + 1) / self.rounds) < self.m else "flood"
        if way == "groups":
            s = self.hops if faults else self.one
            _narrow(off, edges, self.a, self.b, self.hop if faults else self.dist, s["to0"], s["side1"], self.layer, reach, limit, self.n, out)
        else:
            w, top = (np.ones(self.m, dtype=np.int64), int(np.ceil(limit))) if faults else (np.floor(self.w * 2048 / limit).astype(np.int64), 2048)
            _flood(off, edges, self.first, self.to32, w[self.edge].astype(np.int32), self.at, self.n, self.n + 1, top, out)
        return out

    def rooms(self, off, edges, limit, which):
        """room by rounds, infinite where it is not below `limit`, for the runs `which` -> (len(which), rounds)"""
        free = np.zeros((len(which), self.m), dtype=np.bool_)
        for k, i in enumerate(which):
            free[k, edges[off[i]:off[i + 1]]] = True
        out = np.empty((len(which), self.rounds))
        _rooms(self.first, self.to, self.edge, self.w, free, self.n, self.n + 1, limit, self.layer, self.rounds, out)
        return out
