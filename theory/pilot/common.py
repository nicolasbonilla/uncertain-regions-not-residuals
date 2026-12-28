#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
common.py -- shared helpers of the pattern pilot (2026-12-21).

Reads, and never changes, the public programs of the audit (the deposit's src/, release v1.0.0) and NVIDIA's
released weight files as downloaded by the author.  Nothing of NVIDIA's code is imported.
"""
from __future__ import annotations

import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
AUDIT = os.path.normpath(os.path.join(HERE, "..", "..", "L_decoder_audit"))
SRC = os.path.join(AUDIT, "release", "src")
WEIGHTS = {
    "fast": os.path.join(AUDIT, "downloads", "nvidia_weights", "fast",
                         "ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors"),
    "accurate": os.path.join(AUDIT, "downloads", "nvidia_weights", "accurate",
                             "ising_decoder_surface_code_1_accurate_r13_v1.0.86_fp16.safetensors"),
}
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import numpy as np  # noqa: E402

import circuit as C  # noqa: E402
import encode as E  # noqa: E402
import model as M  # noqa: E402
import pipeline as P  # noqa: E402


class World(object):
    """One memory experiment (d, T = d, basis, p): circuit, mechanisms, matcher, detector layout."""

    def __init__(self, d, basis, p, T=None, with_matcher=True):
        t0 = time.time()
        self.d, self.T, self.basis, self.p = int(d), int(T if T is not None else d), str(basis).upper(), float(p)
        self.circuit = C.build_circuit(self.d, self.T, self.basis, p=self.p)
        self.mechs = C.mechanisms_from_dem(C.dem_plain(self.circuit))
        self.layout = C.detector_layout(self.d, self.T, self.basis)
        self.matcher, self.dem = (P.build_matcher(self.circuit) if with_matcher else (None, None))
        self.seconds = time.time() - t0

    def symptom(self, members):
        """Detection events (uint8 vector) and observable flip of a set of mechanisms."""
        dets = np.zeros(self.mechs.num_detectors, dtype=np.uint8)
        obs = 0
        for i in members:
            for k in self.mechs.dets[i]:
                dets[k] ^= 1
            if self.mechs.obs[i]:
                obs ^= 1
        return dets, obs


def load_net(name):
    return M.load_net(WEIGHTS[name])
