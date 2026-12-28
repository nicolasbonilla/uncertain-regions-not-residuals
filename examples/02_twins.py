"""Why leftovers cannot be enough: two sets of faults, both correctable, that need opposite answers and leave the same events.

    python examples/02_twins.py [DISTANCE]          # 7: a few seconds

A shortest path from side to side is cut into one fault E and two halves A and B with fewer than d/2 faults each.  The events of A are those of B and those of E.  The first stage looks at a few places
only: on A it sees next to E exactly what E alone would show, and clears it.  What is left is then the same for A and for B, and the answers differ.  No second decoder can be right on both.
"""
import heapq
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from importlib import import_module

memory = import_module("01_leftovers_or_doubts").memory
from doubts import Isolated, Pair


def shortest_path(g):
    """edges of a path from side 0 to side 1 with the fewest faults"""
    near = [[] for _ in range(g.n + 2)]
    for e in range(g.m):
        near[g.u[e]].append((g.v[e], e))
        near[g.v[e]].append((g.u[e], e))
    best, todo = {g.n: (0, None, None)}, [(0, g.n)]
    while todo:
        x, a = heapq.heappop(todo)
        for b, e in near[a]:
            if b not in best or x + 1 < best[b][0]:
                best[b] = (x + 1, a, e)
                heapq.heappush(todo, (x + 1, b))
    path, a = [], g.n + 1
    while a != g.n:
        _x, b, e = best[a]
        path.append(e)
        a = b
    return path[::-1]


if __name__ == "__main__":
    d = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    circuit, dem, layer = memory(d, 0.003)
    pair = Pair(dem, Isolated(dem), layer)
    g, k = pair.graph, (d - 1) // 2
    path, likeliest = shortest_path(g), {}
    for m, e in enumerate(g.of_mechanism):                                                   # one mechanism for every edge of the path
        if e >= 0 and not g.rest[m] and (e not in likeliest or g.mechanisms[m][0] > g.mechanisms[likeliest[e]][0]):
            likeliest[e] = m
    path = [likeliest[e] for e in path]
    one = np.eye(len(g.mechanisms), dtype=np.uint8)
    for B in itertools.combinations(range(2, d), k):                                          # edge 2 belongs to A, so A shows the event of E, and B does not
        A = [i for i in range(1, d) if i not in B]
        F = np.stack([one[[path[i] for i in s]].sum(axis=0) for s in (A, B)]).astype(np.uint8)
        ev, bit = pair.events_of(F), F @ pair.flips & 1
        left = pair(ev, "leftovers")
        if (left.left[0] == left.left[1]).all() and (pair.strong.answers(ev) == bit).all():
            break
    else:
        raise SystemExit("no twins on this path")
    doubts = pair(ev)
    word = lambda x: "right" if x else "WRONG"                                               # noqa: E731
    print("distance %d; the path has %d edges, E is edge 1\n" % (d, len(path)))
    print("%-46s %-16s %-16s" % ("", "A", "B"))
    print("%-46s %-16s %-16s" % ("faults (edges of the path)", *[" ".join(str(i + 1) for i in s) for s in (A, B)]))
    print("%-46s %-16d %-16d" % ("events", *ev.sum(axis=1)))
    print("%-46s %-16d %-16d" % ("events that the first stage leaves", *left.left.sum(axis=1)))
    print("   the same ones: %s" % bool((left.left[0] == left.left[1]).all()))
    print("%-46s %-16s %-16s" % ("strong decoder alone", *[word(x) for x in pair.strong.answers(ev) == bit]))
    print("%-46s %-16s %-16s" % ("first stage, leftovers passed on", *[word(x) for x in left.answer == bit]))
    print("%-46s %-16s %-16s" % ("first stage, doubts passed on", *[word(x) for x in doubts.answer == bit]))
