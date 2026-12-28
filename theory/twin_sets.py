#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
twin_sets.py -- twins of the released networks at distances not evaluated so far, from the tables of the law, and the
list of predictions for the run on the real circuit (the plan was written down before).

Twins = two fault sets on the straight path that leave the same residual syndrome and need opposite answers from
whatever decoder comes next.  On the path the strings left by the network are then complementary.

For a given string left L, the fewest faults F with F xor c(F) = L is a dynamic programme over the last W faults; that is
cheap for both networks (window 9 and 13), so the pair states of best_second.py are not needed: every residual with ONE
detection event is tried (all places, both sides), which gives an upper bound of m*(d); the least failing size with
matching (trust_law_results.json, the logged law) is a lower bound.  Where the two agree, m*(d) is exact.

    python twin_sets.py bound                 the two bounds, both networks
    python twin_sets.py lists                 strings_twins_<model>_d<d>.txt and predictions_twins.json
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import finite_optimum as FO  # noqa: E402

CODE = os.path.join(os.path.dirname(HERE), "runs")
REACH = {"fast": (4, 5), "accurate": (6, 7)}
DIST = {"fast": (19, 21, 25, 31, 41), "accurate": (27, 29, 31, 33, 41)}
BIG = 10 ** 6
_TABLES = {}
W_END0, W_BULK, W_LAST, W_END1 = 2.9859518309789035, 3.871032602344246, 3.8710018521348526, 2.986078635206628


def rule(model, d):
    """decisions per class of windows, read ONLY from the corner keys whose decisions stay on the path; -1 = not known."""
    import law_r as L
    import repair  # noqa: F401  (puts the pilot folder on the path)
    from analyse import load, accurate_paths, PILOT
    a, b = REACH[model]
    if model not in _TABLES:
        if model == "fast":
            rows = load([os.path.join(PILOT, nm) for nm in ("a1_records.jsonl", "a2_records.jsonl", "a3_records.jsonl")])[1]
        else:
            rows = load(accurate_paths())[1]
        _TABLES[model] = L.Tables(rows, a, log=lambda *_a: None)
    t, r = _TABLES[model], a
    P = FO.Path(a, b, d)
    f = np.full(P.size, -1, dtype=np.int64)
    clash = 0

    def put(c, s, v):
        e = P.offset[c] + s
        bad = f[e] not in (-1, v)
        f[e] = v if f[e] == -1 else f[e]
        return int(bad)
    for key, v in t.cbulk.items():
        clash += put((0, 0), int(key, 2), int(v))
    for key, val in t.top.items():
        if not val[-1]:
            continue
        c = val[0]
        cs = [c]
        for k in range(r + 1):
            c ^= val[1 + k]
            cs.append(c)
        for n in range(0, r):
            clash += put((r - n, 0), int(key[0:n + r + 1], 2), cs[n])
    for key, val in t.bot.items():
        if not val[-1]:
            continue
        c = int(t.cbulk[key])
        for i in range(r + 1):
            c ^= val[i]
            clash += put((0, i + 1), int(key[i + 1:], 2), c)
    assert clash == 0, clash
    return P, f, t


def cost_to_go(P, f, L):
    """V[m][state] = fewest faults among F_m .. F_(d-1) such that every decision still open leaves L; state = last W bits."""
    b, d, W = P.b, P.d, P.W
    NS, mask = 1 << W, (1 << W) - 1
    V = [None] * (d + b + 1)
    V[d + b] = np.zeros(NS, dtype=np.int32)
    st = np.arange(NS)
    for m in range(d + b - 1, -1, -1):
        n = m - b
        best = np.full(NS, BIG, dtype=np.int32)
        for bit in ((0, 1) if m < d else (0,)):
            x = (st << 1) | bit
            c = V[m + 1][x & mask] + bit
            if n >= 0:
                v = f[P.idx[P.cls[n]][x]]
                bad = (v < 0) | ((P.Fc[x] ^ v) != L[n])
                c = np.where(bad, BIG, c)
            best = np.minimum(best, c)
        V[m] = np.minimum(best, BIG)
    return V


def solutions(P, f, L, V, budget, cap, rng):
    """up to cap strings F with at most budget faults that leave L, in random order (all of them if there are fewer)."""
    b, d, W = P.b, P.d, P.W
    mask = (1 << W) - 1
    out = []
    seen_nodes = [0]

    def go(m, s, used, F):
        if len(out) >= cap or seen_nodes[0] > 400000:
            return
        seen_nodes[0] += 1
        if m == d + b:
            out.append("".join(map(str, F)))
            return
        n = m - b
        bits = [0, 1] if m < d else [0]
        if len(bits) == 2 and rng.random() < 0.5:
            bits.reverse()
        for bit in bits:
            x = (s << 1) | bit
            v = int(f[P.idx[P.cls[n]][x]]) if n >= 0 else 0
            if n >= 0 and (v < 0 or (int(P.Fc[x]) ^ v) != L[n]):
                continue
            if used + bit + int(V[m + 1][x & mask]) > budget:
                continue
            go(m + 1, x & mask, used + bit, F + [bit] if m < d else F)
    if int(V[0][0]) <= budget:
        go(0, 0, 0, [])
    return out


def ends_ok(t, r, F):
    """True when the corner decisions of the tables stay on the path for this string."""
    d = len(F)
    s = "".join(str(int(F[k]) ^ int(F[k + 1])) for k in range(d - 1))
    kt, kb = s[:2 * r + 2], s[d - 2 * r - 2:]
    return bool(t.top[kt][-1]) and bool(t.bot[kb][-1]), kt in t.top and kb in t.bot


def one_event(d, j):
    return [1] * (j + 1) + [0] * (d - 1 - j)


def comp(L):
    return [1 - v for v in L]


def bound():
    law = json.load(open(os.path.join(HERE, "trust_law_results.json"), encoding="utf-8"))
    out = {}
    for model in ("fast", "accurate"):
        out[model] = {}
        lo = 19 if model == "fast" else 27
        for d in list(range(lo, 42, 2)) + [51, 61, 81, 101]:
            P, f, _t = rule(model, d)
            rows = []
            for j in range(d - 1):
                L = one_event(d, j)
                m1 = int(cost_to_go(P, f, L)[0][0])
                m0 = int(cost_to_go(P, f, comp(L))[0][0])
                rows.append((max(m0, m1), j, m0, m1))
            best = min(rows)
            w = law[model]["by_d"].get(str(d), {}).get("2")
            out[model][d] = {"twins_with_one_event_from": best[0], "event_after_edge": best[1], "sizes": [best[2], best[3]],
                             "least_failing_with_matching": w, "plain_matching_corrects_up_to": (d - 1) // 2}
            print("%-8s d = %3d: least failing size with matching %s; twins with one event from %d (event after edge %d, sizes %d and %d); plain matching corrects up to %d%s"
                  % (model, d, w, best[0], best[1], best[2], best[3], (d - 1) // 2,
                     "" if w is None else ("   EQUAL" if w == best[0] else "   not equal")), flush=True)
    json.dump(out, open(os.path.join(HERE, "twin_bounds.json"), "w", encoding="utf-8"), indent=1)


def weight(L):
    d = len(L)
    w = [W_END0] + [W_BULK] * (d - 3) + [W_LAST, W_END1]
    return sum(x for x, v in zip(w, L) if v), sum(w)


def lists(n_light=12, n_rand=12, seed=20261223):
    rng = np.random.default_rng(seed)
    pred = {"what": "twins on the straight path, basis X, round 1: predictions of the law tables", "seed": seed, "models": {}}
    for model in ("fast", "accurate"):
        r = REACH[model][0]
        pred["models"][model] = {}
        for d in DIST[model]:
            t = (d - 1) // 2
            P, f, tab = rule(model, d)
            pairs = []

            def add(kind, F, G):
                F, G = [int(v) for v in F], [int(v) for v in G]
                LF, LG = P.left(f, F), P.left(f, G)
                assert all(u ^ v for u, v in zip(LF, LG)), "not twins"
                assert max(sum(F), sum(G)) <= t
                pairs.append({"kind": kind, "F": "".join(map(str, F)), "G": "".join(map(str, G)),
                              "left_F": "".join(map(str, LF)), "left_G": "".join(map(str, LG)),
                              "corner_decisions_on_the_path": all(all(ends_ok(tab, r, x)) for x in (F, G))})

            A = [0] + [1] * t + [0] * t
            B = [0] * (t + 1) + [1] * t
            for x, y in ((A, B), (A[::-1], B[::-1])):
                if x[0] and not P.left(f, x)[0]:
                    pass
                add("halves", x, y)
            best = None
            for j in range(d - 1):
                L = one_event(d, j)
                V1, V0 = cost_to_go(P, f, L), cost_to_go(P, f, comp(L))
                M = max(int(V1[0][0]), int(V0[0][0]))
                if best is None or M < best[0]:
                    best = (M, [(L, V1, V0)])
                elif M == best[0]:
                    best[1].append((L, V1, V0))
            m_star, got = best[0], []
            for L, V1, V0 in best[1]:
                s1 = [x for x in solutions(P, f, L, V1, m_star, 400, rng) if all(ends_ok(tab, r, x))]
                s0 = [x for x in solutions(P, f, comp(L), V0, m_star, 400, rng) if all(ends_ok(tab, r, x))]
                rng.shuffle(s1)
                rng.shuffle(s0)
                got += [(x, y) for x, y in zip(s1 * (1 + len(s0) // max(1, len(s1))), s0 * (1 + len(s1) // max(1, len(s0))))][:max(len(s1), len(s0))] if s1 and s0 else []
            rng.shuffle(got)
            for x, y in got[:n_light]:
                add("lightest", x, y)
            tries = have = 0
            while have < n_rand and tries < 3000:
                tries += 1
                k = int(rng.integers(max(m_star, 3), t + 1))
                F = np.zeros(d, dtype=int)
                F[rng.choice(d, size=k, replace=False)] = 1
                F = [int(v) for v in F]
                if not all(ends_ok(tab, r, F)):
                    continue
                L = P.left(f, F)
                if sum(u ^ v for u, v in zip(L, L[1:])) < 3:
                    continue
                V = cost_to_go(P, f, comp(L))
                if int(V[0][0]) > t:
                    continue
                s = [x for x in solutions(P, f, comp(L), V, t, 50, rng) if all(ends_ok(tab, r, x))]
                if not s:
                    continue
                add("random residual", F, s[int(rng.integers(len(s)))])
                have += 1
            strings = []
            for q in pairs:
                for key in ("F", "G"):
                    if q[key] not in strings:
                        strings.append(q[key])
            name = "strings_twins_%s_d%d.txt" % (model, d)
            open(os.path.join(CODE, name), "w", encoding="utf-8", newline="\n").write("\n".join(strings) + "\n")
            for q in pairs:
                wF, D = weight([int(v) for v in q["left_F"]])
                q["wrong_with_matching"] = "F" if wF > D / 2 else "G"
                q["weight_left_F_minus_half"] = round(wF - D / 2, 6)
            pred["models"][model][str(d)] = {"file": name, "strings": len(strings), "smallest_twins": m_star,
                                             "sha256": hashlib.sha256(open(os.path.join(CODE, name), "rb").read()).hexdigest(), "pairs": pairs}
            cnt = {k: sum(1 for q in pairs if q["kind"] == k) for k in ("halves", "lightest", "random residual")}
            print("%-8s d = %d: %d strings, %r, smallest twins %d (plain matching corrects up to %d); halves with corner decisions on the path: %r"
                  % (model, d, len(strings), cnt, m_star, t, [q["corner_decisions_on_the_path"] for q in pairs if q["kind"] == "halves"]), flush=True)
    path = os.path.join(HERE, "predictions_twins.json")
    json.dump(pred, open(path, "w", encoding="utf-8"), indent=1)
    print("predictions_twins.json", hashlib.sha256(open(path, "rb").read()).hexdigest())


if __name__ == "__main__":
    if sys.argv[1:] == ["bound"]:
        bound()
    elif sys.argv[1:] == ["lists"]:
        lists()
    else:
        print(__doc__)
