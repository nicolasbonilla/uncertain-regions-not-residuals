"""What should a fast first stage pass on: what is left over, or the rounds in which it is in doubt?

    python examples/01_leftovers_or_doubts.py [DISTANCE NOISE RUNS]          # 5 0.004 100000: about a minute

The first stage here is the smallest one that does its job: a local rule that clears every fault that stands alone.  The strong decoder is the correlated matching of PyMatching.
"""
import os
import sys
import time

import numpy as np
import stim

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from doubts import Isolated, Pair


def memory(d, p, rounds=None):
    c = stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=rounds or d, after_clifford_depolarization=p, before_round_data_depolarization=p,
                               before_measure_flip_probability=p, after_reset_flip_probability=p)
    dem = c.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True).flattened()
    at = c.get_detector_coordinates()
    return c, dem, np.array([int(at[k][-1]) for k in range(c.num_detectors)])


def compare(circuit, pair, runs, block=10000, seed=1):
    """errors of the strong decoder alone and behind the first stage, on the same runs -> {name: [errors, share of the events that the strong decoder sees]}"""
    sampler, seen, done = circuit.compile_detector_sampler(seed=seed), {}, 0
    while done < runs:
        ev, bit = sampler.sample(min(block, runs - done), separate_observables=True)
        ev, bit = ev.astype(np.uint8), bit[:, 0].astype(np.uint8)
        answers = {"strong decoder alone": (pair.strong.answers(ev), 1.0)}
        for name, what in (("first stage, leftovers passed on", "leftovers"), ("first stage, doubts passed on", "doubts")):
            r = pair(ev, what)
            answers[name] = r.answer, r.share
        for name, (a, share) in answers.items():
            x = seen.setdefault(name, [0, 0.0])
            x[0] += int((a != bit).sum())
            x[1] += share * len(ev) / runs
        done += len(ev)
    return seen


def show(seen):
    alone = max(1, seen["strong decoder alone"][0])
    print("%-36s %8s %8s %22s" % ("", "errors", "ratio", "strong decoder sees"))
    for name, (errors, share) in seen.items():
        print("%-36s %8d %8.3f %20.1f %%" % (name, errors, errors / alone, 100 * share))


if __name__ == "__main__":
    d, p, runs = (int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (5, 0.004, 100000)
    circuit, dem, layer = memory(d, p)
    t = time.time()
    seen = compare(circuit, Pair(dem, Isolated(dem), layer), runs)
    print("distance %d, noise %g, %d runs, %.0f s\n" % (d, p, runs, time.time() - t))
    show(seen)
