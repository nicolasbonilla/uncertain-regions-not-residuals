"""The two released networks as first stages.  The weights are not part of this repository: download them from their makers

    https://huggingface.co/nvidia/Ising-Decoder-SurfaceCode-1-Fast          (and ...-Accurate)

and give the path of the .safetensors file.  The other programs of this folder (circuit, encode, model, st_reader) read the file, build the circuit on which the networks were trained and run the network;
they are those of https://github.com/nicolasbonilla/certified-test-cases-qec-decoders, unchanged.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import circuit as C
import encode as E
import model as M


class Released:
    """events -> table (runs, corrections) of zeros and ones; `corrections`: what each of them does, as (detectors, flips the bit, is it a fault of the circuit?);
    `hidden`: the checks of the other kind in the last round, which the networks never saw in training; the released pipeline does not pass their events on"""

    def __init__(self, path, d, rounds, basis, batch=64):
        self.net, self.d, self.T, self.basis, self.batch = M.load_net(path), d, rounds, basis, batch
        try:                                                        # with torch if it is installed, else the slower program of model.py; both in single precision
            import torch
            W = [(torch.tensor(x.W, dtype=torch.float32), torch.tensor(x.b, dtype=torch.float32)) for x in self.net.layers]

            def forward(x):
                with torch.no_grad():
                    a = torch.from_numpy(np.asarray(x, dtype=np.float32))
                    for i, (w, b) in enumerate(W):
                        a = torch.nn.functional.conv3d(a, w, b, padding=1)
                        a = torch.nn.functional.gelu(a, approximate="tanh") if i + 1 < len(W) else a
                return a.numpy()
        except ImportError:
            forward = lambda x: M.forward(self.net, x, mode="f32")  # noqa: E731
        self.forward = forward
        g, T = C.geometry(d), rounds
        h, own = g.h, 0 if basis == "X" else 1

        def detector(side, t, k):                                   # number of the detector of check k of a kind in layer t; the other kind has none before the first round and at the end
            if side == own and t == 0:
                return k
            if side == own and t == T:
                return (2 * T - 1) * h + k
            return None if t in (0, T) else (2 * t - 1 + side) * h + k
        self.corrections, self.hidden = [], [detector(1 - own, T - 1, k) for k in range(h)]
        for side, H, L in ((0, g.hx, g.lx), (1, g.hz, g.lz)):      # a data qubit between two rounds
            for t in range(T):
                for q in range(d * d):
                    self.corrections.append((self._seen(detector(side, t, s) for s in np.flatnonzero(H[:, q])), int(L[q]) if side == own else 0, True))
        for side in (0, 1):                                         # a measurement: the same check in two rounds; in the last round it would leave a single event, and no fault does that
            for t in range(T):
                for s in range(h):
                    self.corrections.append((self._seen((detector(side, t, s), detector(side, t + 1, s) if t + 1 < T else None)), 0, t + 1 < T))

    @staticmethod
    def _seen(x):
        return tuple(int(k) for k in x if k is not None)

    def __call__(self, events):
        out = []
        for i in range(0, len(events), self.batch):
            y = self.forward(E.encode(events[i:i + self.batch], self.d, self.T, self.basis))
            c = E.corrections_from_decisions((np.asarray(y) >= 0).astype(np.uint8), self.d)
            out.append(np.concatenate([c[k].reshape(len(y), -1) for k in ("z_corr", "x_corr", "sx", "sz")], axis=1))
        return np.concatenate(out).astype(np.uint8)


def experiment(d, rounds, basis, p):
    """circuit, detector error model and round of every detector, in the numbering that the networks expect"""
    c = C.build_circuit(d, rounds, basis, p=p)
    h, T, own = C.geometry(d).h, rounds, 0 if basis == "X" else 1
    layer = np.zeros(2 * T * h, dtype=int)
    for t in range(1, T):
        layer[(2 * t - 1) * h:(2 * t + 1) * h] = t
    layer[(2 * T - 1) * h:] = T
    return c, c.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True).flattened(), layer
