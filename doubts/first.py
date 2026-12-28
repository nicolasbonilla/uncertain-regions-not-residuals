"""First stages.  A first stage looks at the events of a run and names mechanisms of the noise that it takes to have happened; it commits them.

`Isolated` is the smallest one that does its job: it clears every fault that stands alone.  It is a local rule and needs no training, so everything in this repository can be run with it.
A trained network goes in the same place: anything that turns the events (runs, detectors) into a table (runs, mechanisms) of zeros and ones.
"""
import numpy as np
import numba as nb


@nb.njit(cache=True)
def _isolated(ev, near_first, near, code_first, code_det, code_mech, out):
    runs, n = ev.shape
    label, stack = np.full(n, -1, dtype=np.int64), np.empty(n, dtype=np.int64)
    for i in range(runs):
        for a in range(n):
            if not ev[i, a] or label[a] == i:
                continue
            k, stack[0], size = 1, a, 0                                    # the group of events around a: neighbors are events that one mechanism can trigger together
            label[a] = i
            while size < k:
                b = stack[size]
                size += 1
                for q in range(near_first[b], near_first[b + 1]):
                    c = near[q]
                    if ev[i, c] and label[c] != i:
                        label[c] = i
                        stack[k] = c
                        k += 1
            low = stack[:k].min()                                          # is the group exactly what one mechanism triggers?  The mechanisms are listed by their first detector
            for q in range(code_first[low], code_first[low + 1]):
                m, ok = 0, True
                while code_det[q, m] >= 0:
                    if not (ev[i, code_det[q, m]] and label[code_det[q, m]] == i):
                        ok = False
                        break
                    m += 1
                if ok and m == k:
                    out[i, code_mech[q]] = 1
                    break


class Isolated:
    """clears every group of neighboring events that a single mechanism explains; of several such mechanisms the likeliest"""

    def __init__(self, dem):
        import stim
        dem = dem.flattened() if isinstance(dem, stim.DetectorErrorModel) else stim.DetectorErrorModel(dem).flattened()
        lines = [x for x in dem if x.type == "error"]
        n, sets, p = dem.num_detectors, [], []
        for x in lines:
            s = set()
            for t in x.targets_copy():
                if t.is_relative_detector_id():
                    s ^= {t.val}
            sets.append(tuple(sorted(s)))
            p.append(x.args_copy()[0])
        near = [set() for _ in range(n)]
        for s in sets:
            for a in s:
                near[a] |= set(s) - {a}
        self.near_first = np.cumsum([0] + [len(x) for x in near]).astype(np.int64)
        self.near = np.array([b for x in near for b in sorted(x)], dtype=np.int64)
        order = sorted((s[0], -p[k], k) for k, s in enumerate(sets) if s)
        self.mech = np.array([k for _a, _p, k in order], dtype=np.int64)
        self.first = np.searchsorted([a for a, _p, _k in order], np.arange(n + 1)).astype(np.int64)
        width = max(len(s) for s in sets) + 1
        self.det = np.full((len(order), width), -1, dtype=np.int64)
        for i, k in enumerate(self.mech):
            self.det[i, :len(sets[k])] = sets[k]
        self.mechanisms = len(lines)

    def __call__(self, events):
        ev = np.ascontiguousarray(events).astype(np.uint8)
        out = np.zeros((len(ev), self.mechanisms), dtype=np.uint8)
        _isolated(ev, self.near_first, self.near, self.first, self.det, self.mech, out)
        return out
