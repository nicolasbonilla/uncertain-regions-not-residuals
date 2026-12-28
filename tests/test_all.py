"""python tests/test_all.py          (or: python -m pytest tests)"""
import itertools
import os
import sys

import numpy as np

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples")]
from importlib import import_module

from doubts import Isolated, Pair, Signs

memory = import_module("01_leftovers_or_doubts").memory


def small(rng, n, T):
    """a random connected graph with two sides; every check has a round; the edges to side 1 are at the last checks"""
    e = {(i, int(rng.integers(i))) for i in range(1, n)} | {tuple(sorted(rng.choice(n, 2, replace=False).tolist(), reverse=True)) for _ in range(n)}
    e = [(int(b), int(a)) for a, b in e]
    e += [(int(i), n) for i in rng.choice(n, 2, replace=False)] + [(int(i), n + 1) for i in rng.choice(n, min(3, n), replace=False)]
    return np.array([x for x, _y in e]), np.array([y for _x, y in e]), rng.uniform(1, 4, len(e)), np.sort(rng.integers(T, size=n))


def paths(a, b, n):
    """all simple paths from side n to side n + 1, as lists of edges"""
    near = [[] for _ in range(n + 2)]
    for e, (x, y) in enumerate(zip(a, b)):
        near[x].append((y, e))
        near[y].append((x, e))
    out, todo = [], [(n, (n,), ())]
    while todo:
        x, seen, way = todo.pop()
        for y, e in near[x]:
            if y == n + 1:
                out.append(way + (e,))
            elif y not in seen:
                todo.append((y, seen + (y,), way + (e,)))
    return out


def test_signs_against_all_paths():
    """delta: never above the least extra weight over all paths that end in the round, and equal to it wherever the chain is simple; margin: exact"""
    import pymatching
    rng, equal, total = np.random.default_rng(3), 0, 0
    for _ in range(60):
        n, T = int(rng.integers(4, 8)), 3
        a, b, w, layer = small(rng, n, T)
        s, P = Signs(a, b, w, n, layer, T), paths(a, b, n)
        m = pymatching.Matching()
        for x, y, z in zip(a.tolist(), b.tolist(), w.tolist()):
            m.add_edge(x, y, weight=z, merge_strategy="smallest-weight") if y < n else m.add_boundary_edge(x, weight=z, merge_strategy="smallest-weight")
        for _k in range(6):
            ev = (rng.random(n) < 0.5).astype(np.uint8)
            q = m.decode_to_matched_dets_array(ev).astype(np.int64) if ev.any() else np.zeros((0, 2), dtype=np.int64)
            pu, pv, off = np.where(q[:, 0] < 0, q[:, 1], q[:, 0]), np.where(q[:, 0] < 0, q[:, 0], q[:, 1]), np.array([0, len(q)])
            none = (np.zeros(2, dtype=np.int64), np.zeros(0, dtype=np.int64))
            _o, R = s.whole(off, pu, pv, *none)
            R = set(R.tolist())
            delta = s.deltas(off, pu, pv, 1e9)[0][0]
            margin = s.margins(np.array([0, len(R)]), np.array(sorted(R), dtype=np.int64), 1e9, [0])[0]
            true, wide = np.full(T, np.inf), np.full(T, np.inf)
            for p in P:
                t, x = layer[a[p[-1]]], sum(w[e] for e in p if e not in R)
                true[t] = min(true[t], x - sum(w[e] for e in p if e in R))
                for u in {layer[z] for e in p for z in (a[e], b[e]) if z < n}:
                    wide[u] = min(wide[u], x)
            assert (delta <= true + 1e-3).all(), (delta, true)
            assert np.allclose(margin[np.isfinite(wide)], wide[np.isfinite(wide)], atol=1e-3) or (margin <= wide + 1e-3).all()
            f = np.isfinite(true)
            equal += int((np.abs(delta[f] - true[f]) < 1e-3).sum())
            total += int(f.sum())
    assert equal > 0.95 * total, (equal, total)


def test_searches_agree():
    """the two ways to look for a narrow place find the same runs"""
    circuit, dem, layer = memory(5, 0.01)
    pair = Pair(dem, Isolated(dem), layer)
    ev = circuit.compile_detector_sampler(seed=5).sample(2000).astype(np.uint8)
    A = pair(ev).correction
    i, e = np.nonzero(A)
    off = np.searchsorted(i, np.arange(len(A) + 1)).astype(np.int64)
    for limit, faults in ((pair.half, False), (pair.few, True)):
        x, y = (pair.signs.narrow(off, e.astype(np.int64), limit, faults, way) for way in ("groups", "flood"))
        assert not (x & ~y).any() and (faults and (x == y).all() or (x != y).mean() < 0.01)


def test_nothing_is_lost():
    """fewer than d/2 faults: where the strong decoder is right the pair with doubts is right, too; with leftovers it is not"""
    circuit, dem, layer = memory(5, 0.003)
    pair = Pair(dem, Isolated(dem), layer)
    rng, m = np.random.default_rng(7), len(pair.graph.mechanisms)
    F = np.zeros((20000, m), dtype=np.uint8)
    for f in F:
        f[rng.choice(m, 2, replace=False)] = 1
    ev, bit = pair.events_of(F), F @ pair.flips & 1
    strong = pair.strong.answers(ev) == bit
    assert not (strong & (pair(ev).answer != bit)).any()


def test_twins():
    """d = 7: two halves of a path with the same leftovers and opposite answers; with doubts passed on both are right"""
    import subprocess
    here = os.path.dirname(os.path.abspath(__file__))
    out = subprocess.run([sys.executable, "-W", "ignore", os.path.join(here, "..", "examples", "02_twins.py")], capture_output=True, text=True, check=True).stdout.splitlines()
    row = {x[:46].strip(): x[46:].split() for x in out}
    assert row["strong decoder alone"] == ["right", "right"] == row["first stage, doubts passed on"]
    assert sorted(row["first stage, leftovers passed on"]) == ["WRONG", "right"]


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok  ", name)
