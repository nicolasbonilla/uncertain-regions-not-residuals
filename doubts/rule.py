"""The rule: a first stage does the work, its doubts go to a strong decoder, and a last check keeps the guarantee.

    pair = Pair(dem, first, rounds=...)          # dem: detector error model with decomposed errors; first: a first stage (see first.py)
    r = pair(events)                             # events: (runs, detectors), zeros and ones
    r.answer                                     # did the logical bit flip?
    r.asked, r.share                             # runs in which the strong decoder was asked; share of all events that it saw

1. The first stage corrects.  Plain matching explains what is left.
2. delta and margin are calculated for every round (signs.py).
3. Rounds with delta < G or margin < D/2 are in doubt.  There, and z rounds before and after, the corrections of the first stage are taken back, and the strong decoder answers with all
   events of these rounds and what is left elsewhere.
4. If the margin of the final correction, counted in faults, is below d/2 somewhere, the strong decoder gets the whole run.
"""
from types import SimpleNamespace

import numpy as np
import pymatching
import scipy.sparse as sp
import stim

from .graph import Graph
from .signs import Signs


class Strong:
    """correlated matching of the whole model; any object with the same two functions can take its place"""

    def __init__(self, dem):
        self.m = pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)
        self.n = self.m.num_detectors

    def answers(self, ev):
        return self.m.decode_batch(ev[:, :self.n], enable_correlations=True)[:, 0].astype(np.uint8)

    def edges(self, ev):
        """pairs of detectors (-1: the boundary) that it joins, for one run"""
        return self.m.decode_to_edges_array(ev[:self.n], enable_correlations=True)


class Pair:
    def __init__(self, dem, first, layer, G=None, z=None, strong=None, graph=None):
        """layer: the round of every detector of the model; G: threshold for delta in units of the weights (None: half of the weighted distance); z: rounds added on each side
        (None: half of the distance, (d - 1)/2, but at least four);
        graph: a Graph with weights of one's own"""
        self.dem = dem.flattened()
        self.first, self.strong = first, strong or Strong(self.dem)
        g = self.graph = graph or Graph(self.dem)
        self.layer = np.asarray(layer)
        self.rounds = int(self.layer.max()) + 1
        self.signs = Signs(g.u, g.v, g.w, g.n, self.layer[g.detectors], self.rounds)
        self.G = self.signs.D / 2 if G is None else G
        self.z = max(4, (int(round(self.signs.d)) - 1) // 2) if z is None else z
        self.half, self.few = self.signs.D / 2 - 1e-3, self.signs.d / 2 - 1e-3
        self.plain = pymatching.Matching()
        for a, b, w in zip(g.u.tolist(), g.v.tolist(), g.w.tolist()):
            if b < g.n:
                self.plain.add_edge(a, b, weight=w, merge_strategy="smallest-weight")
            else:
                self.plain.add_boundary_edge(a, weight=w, merge_strategy="smallest-weight")
        self.edge_of = {}                                                                   # the edge between two checks, or from a check to a side
        for e in np.argsort(-g.w):
            self.edge_of[(int(g.u[e]), int(min(g.v[e], g.n)))] = int(e)
        self.node = np.full(self.dem.num_detectors, -1)
        self.node[g.detectors] = np.arange(g.n)
        # what every correction of the first stage does: detectors, logical bit, edge of the graph.  Without a list of its own the corrections are the mechanisms of the model
        does = getattr(first, "corrections", None)
        if does is None:
            does = []
            for _p, pieces in g.mechanisms:
                dets = set()
                for d, _f in pieces:
                    dets ^= set(d)
                does.append((tuple(sorted(dets)), sum(f for _d, f in pieces) & 1, True))
        rows, cols = np.concatenate([x[0] for x in does]).astype(int), np.repeat(np.arange(len(does)), [len(x[0]) for x in does])
        self.flips, self.real = np.array([x[1] for x in does], dtype=np.uint8), np.array([x[2] for x in does], dtype=bool)
        self.H = sp.csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)), shape=(self.dem.num_detectors, len(does)))
        self.hidden = np.asarray(getattr(first, "hidden", []), dtype=int)                   # detectors that the first stage does not see and does not pass on
        on = []
        for k, (dets, _f, real) in enumerate(does):
            x = sorted(int(self.node[a]) for a in dets if self.node[a] >= 0)
            on.append(self.edge_of[(x[0], x[1] if len(x) == 2 else g.n)] if real and x else -1)
        on = np.array(on)
        k = np.flatnonzero(on >= 0)
        self.to_edge = sp.csr_matrix((np.ones(len(k), dtype=np.int32), (on[k], k)), shape=(g.m, len(does)))

    def events_of(self, c):
        return (self.H @ c.T.astype(np.int32) & 1).T.astype(np.uint8)

    def edges_of(self, c):
        return (self.to_edge @ c.T.astype(np.int32) & 1).T.astype(np.uint8)

    def flips_of_edges(self, A, ev):
        """the logical bit that a correction (edges) stands for: does it reach side 1 an odd number of times?"""
        g = self.graph
        return ((A[:, g.v == g.n + 1].sum(axis=1) + ev[:, g.detectors[g.parity == 1]].sum(axis=1)) & 1).astype(np.uint8)

    def explain(self, left):
        """plain matching of what is left: the pairs of every run"""
        x, off, p = left[:, self.graph.detectors], np.zeros(len(left) + 1, dtype=np.int64), []
        for i in np.flatnonzero(x.any(axis=1)):
            p.append(self.plain.decode_to_matched_dets_array(x[i]))
            off[i + 1] = len(p[-1])
        p = np.concatenate(p).astype(np.int64) if p else np.zeros((0, 2), dtype=np.int64)
        return np.cumsum(off), np.where(p[:, 0] < 0, p[:, 1], p[:, 0]), np.where(p[:, 0] < 0, p[:, 0], p[:, 1])

    def take_back(self, c, near):
        """drop the corrections that touch a marked round, or that are no fault of the circuit, with all corrections that hang together with them"""
        c = c.copy()
        for i in np.flatnonzero(near.any(axis=1) | (c[:, ~self.real] != 0).any(axis=1)):
            k = np.flatnonzero(c[i])
            if not len(k):
                continue
            h = self.H[:, k]
            _n, group = sp.csgraph.connected_components(h.T @ h, directed=False)
            touched = (np.asarray(h[near[i][self.layer]].sum(axis=0)).ravel() > 0) | ~self.real[k]
            c[i, k[np.isin(group, group[touched])]] = 0
        return c

    def __call__(self, events, what="doubts"):
        """what: 'doubts' (the rule; 'doubts, before the last check' stops after step 3), 'leftovers' (the strong decoder gets what is left, as is usual), 'first' (plain matching answers behind the first stage)"""
        ev = np.ascontiguousarray(events).astype(np.uint8)
        c = self.first(ev)
        if not self.real.all():
            c = self.take_back(c, np.zeros((len(ev), self.rounds), dtype=bool))
        left = ev ^ self.events_of(c)
        left[:, self.hidden] = 0
        some = left.any(axis=1)
        if what == "leftovers":
            answer = (c @ self.flips & 1).astype(np.uint8) ^ self.strong.answers(left)
            return SimpleNamespace(answer=answer, asked=some, share=left.sum() / max(1, ev.sum()), corrections=c, left=left)
        off, pu, pv = self.explain(left)
        L = self.edges_of(c)
        loff, ledge = _lists(L)
        aoff, aedge = self.signs.whole(off, pu, pv, loff, ledge)
        A = np.zeros((len(ev), self.graph.m), dtype=np.uint8)
        A[np.repeat(np.arange(len(ev)), np.diff(aoff)), aedge] = 1
        answer = self.flips_of_edges(A, ev)
        if what == "first":
            return SimpleNamespace(answer=answer, asked=np.zeros(len(ev), dtype=bool), share=0.0, corrections=c, left=left)
        delta, _open = self.signs.deltas(off, pu, pv, self.G)
        doubt = delta < self.G
        w = np.flatnonzero(self.signs.narrow(aoff, aedge, self.half))
        doubt[w] |= self.signs.margins(aoff, aedge, self.half, w) < self.half
        near = np.zeros_like(doubt)
        for t in range(self.rounds):
            near[:, max(0, t - self.z):t + self.z + 1] |= doubt[:, t:t + 1]
        asked, seen = doubt.any(axis=1), np.zeros(len(ev), dtype=np.int64)
        kept = self.take_back(c, near)
        given = ev ^ self.events_of(kept)
        given[:, self.hidden] *= near[:, self.layer[self.hidden]]
        for i in np.flatnonzero(asked):
            A[i], answer[i] = self._strong(given[i], kept[i:i + 1], ev[i:i + 1])
            seen[i] = given[i].sum()
        foff, fedge = _lists(A)
        whole = np.flatnonzero(self.signs.narrow(foff, fedge, self.few, faults=True))          # the last check
        if len(whole) and what == "doubts":
            answer[whole] = self.strong.answers(ev[whole])
            seen[whole] = ev[whole].sum(axis=1)
        return SimpleNamespace(answer=answer, asked=asked, share=seen.sum() / max(1, ev.sum()), corrections=c, left=left, delta=delta, doubt=doubt, failed_check=whole, correction=A, seen=seen)

    def _strong(self, given, kept, ev):
        """the strong decoder on one run -> the whole correction as edges, and its answer"""
        a = self.edges_of(kept)[0]
        for u, v in np.asarray(self.strong.edges(given)):
            u, v = (int(u), int(v)) if u >= 0 else (int(v), int(u))
            x, y = self.node[u], self.node[v] if v >= 0 else self.graph.n
            if x >= 0 and y >= 0:
                a[self.edge_of[(min(x, y), max(x, y))]] ^= 1
        return a, self.flips_of_edges(a[None], ev)[0]


def _lists(A):
    i, e = np.nonzero(A)
    return np.searchsorted(i, np.arange(len(A) + 1)).astype(np.int64), e.astype(np.int64)
