"""The same comparison with one of the two released networks as the first stage.

    python examples/03_released_network.py WEIGHTS.safetensors [DISTANCE NOISE RUNS]          # 7 0.005 20000

The weights are not part of this repository.  Download them from their makers (huggingface.co/nvidia, Ising-Decoder-SurfaceCode-1-Fast or -Accurate) and give the path of the file.
With torch installed the network runs several times faster.
"""
import os
import sys
import time

here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [here, os.path.join(here, ".."), os.path.join(here, "..", "released_network")]
from importlib import import_module

from doubts import Pair
from stage import Released, experiment

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    d, p, runs = (int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (7, 0.005, 20000)
    one, t = import_module("01_leftovers_or_doubts"), time.time()
    circuit, dem, layer = experiment(d, d, "Z", p)
    seen = one.compare(circuit, Pair(dem, Released(sys.argv[1], d, d, "Z"), layer), runs, block=1000)
    print("distance %d, noise %g, %d runs, %.0f s\n" % (d, p, runs, time.time() - t))
    one.show(seen)
