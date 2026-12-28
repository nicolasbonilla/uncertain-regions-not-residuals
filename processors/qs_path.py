#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
qs_path.py -- a third pre-decoder of the same kind, from another group: QuantiSpect (Gao et al., arXiv:2607.18204;
model file and weights under the Apache-2.0 licence at huggingface.co/quantispect/QuantiSpect-V1).  Its authors
register it as model 6 of NVIDIA's public runner: same input and output tensors (B, 4, T, D, D) as NVIDIA's two
pre-decoders, receptive field 13, followed by PyMatching.

What runs here, in a private run only (the plan was written down before the run):

  * the authors' model file and weight file, unchanged and checked by SHA-256; the weight file is opened with
    weights_only=True (tensors only);
  * input encoding, threshold (logit >= 0), residual syndrome, PyMatching: our own programs of this folder, which
    replicate NVIDIA's runner in the orientation O1 = XV that QuantiSpect's configuration uses;
  * run_control: logical error rates on sampled shots against the authors' Table 8 (single precision, as theirs);
  * run_locality: how much the logits around one fault change with the size of the volume (the network has GroupNorm
    over the whole volume and a gate fed by a global average, so it is not a strictly local map);
  * net_and_forward: the double-precision pass used by the path lists (kjob.run_scan, model "quantispect").

    python qs_path.py read JOB [JOB ...]        read the control and the probe from ../runs/output/JOB/
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:                                       # our own folder (never a folder of downloaded files)
    sys.path.insert(0, HERE)

ARCHIVE = "quantispect_files.tar"
TOP = "QuantiSpect-V1"
MODEL_REL = TOP + "/code/model/predecoder_fasthyper_rf13_v1.py"
WEIGHT_REL = TOP + "/Quantispect_RF13_v1.0.10.pt"
SEED = 20270201
# the hyperparameters of the authors' conf/config_public.yaml (model block), which their factory passes on
HYPER = dict(input_channels=4, out_channels=4, hidden_dim=96, mid_dim=144, mix_groups=6, num_blocks=5,
             stem_kernel_size=3, dropout_p=0.02, gate_reduction=4)
# the authors' Table 8 (arXiv:2607.18204v2): logical error rate after pre-decoding at p = 0.5 %, T = d, average of the
# two bases, 50,000 shots per basis, plain PyMatching; rho = rate without pre-decoder / rate with it
TABLE8 = {"quantispect": {5: (2.15e-2, 1.01), 7: (1.20e-2, 1.50), 9: (8.19e-3, 1.64), 11: (5.71e-3, 1.69), 13: (3.90e-3, 1.85),
                          15: (2.90e-3, 1.84), 17: (2.07e-3, 1.71)},
          "accurate": {5: (1.53e-2, 1.46), 7: (1.11e-2, 1.62), 9: (7.79e-3, 1.70), 11: (6.24e-3, 1.54), 13: (4.46e-3, 1.62),
                       15: (3.01e-3, 1.75), 17: (2.03e-3, 1.82)},
          "fast": {5: (1.71e-2, 1.24), 7: (1.50e-2, 1.19), 9: (1.16e-2, 1.17), 11: (8.12e-3, 1.18), 13: (6.44e-3, 1.16),
                   15: (4.30e-3, 1.19), 17: (3.27e-3, 1.13)}}
TABLE8_SHOTS = 50000

T0 = time.time()
_CACHE = {}


def say(text):
    print("[%7.0f s] %s" % (time.time() - T0, text), flush=True)


# ------------------------------------------------------------------------------------------------ files
def unpack(search_root, dst):
    """The authors' files from the archive (or laid out by the host), checked one by one against quantispect_files.json."""
    import tarfile
    spec = json.load(open(os.path.join(HERE, "quantispect_files.json"), encoding="utf-8"))
    tar, laid_out = None, None
    for folder, _dirs, files in os.walk(search_root):
        if ARCHIVE in files:
            tar = os.path.join(folder, ARCHIVE)
        if os.path.isfile(os.path.join(folder, *MODEL_REL.split("/"))):
            laid_out = folder                                  # the host has already unpacked the archive
    if tar is not None:
        with tarfile.open(tar) as tf:
            names = [m.name for m in tf.getmembers() if m.isfile()]
            if sorted(names) != sorted(spec["files"]):
                raise SystemExit("the archive does not hold exactly the listed files")
            tf.extractall(dst)
    elif laid_out is not None:
        dst = laid_out                                         # read in place; every file is checked below
    else:
        raise SystemExit("%s is not among the inputs, packed or unpacked" % ARCHIVE)
    for rel, sha in sorted(spec["files"].items()):
        got = hashlib.sha256(open(os.path.join(dst, *rel.split("/")), "rb").read()).hexdigest()
        if got != sha:
            raise SystemExit("%s: SHA-256 %s is not the expected %s" % (rel, got, sha))
    return dst, spec


def load():
    """The authors' class with the released weights, in double and in single precision."""
    if "m" in _CACHE:
        return _CACHE["m"]
    import importlib.util
    import tempfile
    import torch
    root, spec = unpack("data", tempfile.mkdtemp(prefix="qs_"))
    sp = importlib.util.spec_from_file_location("qs_authors_model", os.path.join(root, *MODEL_REL.split("/")))
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)                                 # the authors' file, in the isolated run only
    raw = torch.load(os.path.join(root, *WEIGHT_REL.split("/")), map_location="cpu", weights_only=True)
    if not isinstance(raw, dict):
        raise SystemExit("unexpected checkpoint: %s" % type(raw).__name__)
    top = sorted(str(k) for k in raw.keys())[:8]
    sd = raw["model_state_dict"] if "model_state_dict" in raw else (raw["state_dict"] if "state_dict" in raw else raw)
    sd = {(k[len("module."):] if k.startswith("module.") else k): v for k, v in sd.items()}   # as the authors' loader
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {}
    for name, dt in (("f64", torch.float64), ("f32", torch.float32)):
        m = mod.PredecoderFastHyperRF13V1(**HYPER)
        m.load_state_dict(sd)                                  # strict: every tensor must fit
        m.eval()
        out[name] = m.to(device=dev, dtype=dt)
    stored = sorted(set(str(v.dtype) for v in sd.values()))
    out["info"] = {"repository": spec["repository"], "commit": spec["commit"], "licence": spec["licence"],
                   "article": spec["article"], "files_checked": len(spec["files"]),
                   "weight_sha256": spec["files"][WEIGHT_REL], "model_file_sha256": spec["files"][MODEL_REL],
                   "parameters": int(sum(p.numel() for p in out["f64"].parameters())), "tensors": len(sd),
                   "stored_dtypes": stored, "first_keys": top, "hyperparameters": HYPER,
                   "device": str(dev), "device_name": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
                   "torch": torch.__version__, "loaded_with": "weights_only=True"}
    say("QuantiSpect loaded: %d parameters in %d tensors (%s), on %s" % (out["info"]["parameters"], len(sd), stored,
                                                                         out["info"]["device_name"]))
    _CACHE["m"] = out
    return out


def forward_factory(model, precision):
    import torch
    dt = torch.float64 if precision == "f64" else torch.float32
    dev = next(model.parameters()).device

    def fwd(_net, x):
        with torch.no_grad():
            a = torch.as_tensor(np.asarray(x), dtype=dt, device=dev)
            out = model(a).to(torch.float64).cpu().numpy()
        if not np.isfinite(out).all():
            raise FloatingPointError("non-finite logit")
        return np.ascontiguousarray(out)

    return fwd


def net_and_forward():
    """For the path lists: ('quantispect', double-precision pass, single-precision pass, information)."""
    m = load()
    return "quantispect", forward_factory(m["f64"], "f64"), forward_factory(m["f32"], "f32"), dict(m["info"])


def precision_check(d, T, strings, fwd64, fwd32, rnd=1, basis="X"):
    """Single against double precision on fault strings of the path: decisions and logits."""
    import probe as PR
    from common import E, P
    dg = PR.Diag(d, T=T, with_matcher=False, rnd=rnd, basis=basis)
    dets, _obs = dg.events([[i for i in range(d) if F[i]] for F in strings])
    worst, differ, margin = 0.0, 0, float("inf")
    for s in range(0, len(strings), 16):
        x = E.encode(dets[s:s + 16], d, T, basis)
        a, b = fwd64(None, x), fwd32(None, x)
        worst = max(worst, float(np.abs(a - b).max()))
        margin = min(margin, float(np.abs(a).min()))
        differ += int((P.threshold(a) != P.threshold(b)).sum())
    return {"strings": len(strings), "max_abs_logit_difference": worst, "decisions_that_differ": differ,
            "smallest_abs_logit_double": margin}


# ------------------------------------------------------------------------------------------------ control
def run_control(job, task, out_dir):
    import common as K
    import kjob
    from common import E, P
    m = load()
    rec_path = os.path.join(out_dir, "%s_records.jsonl" % task["tag"])

    def emit(row):
        with open(rec_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

    emit(dict(m["info"], kind="files"))
    p, shots, bs = float(task.get("p", 0.005)), int(task.get("shots", 50000)), int(task.get("batch", 256))
    passes = [("quantispect", None, forward_factory(m["f32"], "f32"))]
    fwd64 = forward_factory(m["f64"], "f64")
    for name in task.get("nvidia", ["fast", "accurate"]):
        if K.weight_path(name):
            net = K.load_net(name)
            f, _dev, _name = kjob.torch_forward_factory(net)   # double precision over the released fp16 values
            passes.append((name, net, f))
        else:
            emit({"kind": "note", "text": "weight file of the %s model not among the inputs: left out of the control" % name})
    done = []
    for d in task["distances"]:
        for b, basis in enumerate(("X", "Z")):
            if time.time() - kjob.T0 > float(job.get("limit_s", 3e4)):
                say("time limit reached before d=%d basis %s" % (d, basis))
                return {"kind": "qs_control", "tag": task["tag"], "done": done, "stopped_by_time": True}
            w = K.World(d, basis, p, T=d)
            seed = SEED + 100 * d + b
            dets, obs = w.circuit.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
            dets = np.ascontiguousarray(dets, dtype=np.uint8)
            obs = np.asarray(obs, dtype=np.uint8).reshape(shots, -1)[:, 0]
            row = {"kind": "control", "d": d, "T": d, "basis": basis, "p": p, "shots": shots, "seed": seed,
                   "mean_detection_events": float(dets.sum(axis=1).mean()),
                   "fails_matching_alone": int((P.pm_decode(w.matcher, dets) != obs).sum())}
            for name, net, f in passes:
                t, fails, events = time.time(), 0, 0
                for s in range(0, shots, bs):
                    e = min(shots, s + bs)
                    dec = P.threshold(f(net, E.encode(dets[s:e], d, d, basis)))
                    pre_L, res = P.postprocess(dets[s:e], dec, d, d, basis)
                    fails += int(((pre_L ^ P.pm_decode(w.matcher, res)) != obs[s:e]).sum())
                    events += int(res.sum())
                row["fails_" + name] = fails
                row["residual_events_per_shot_" + name] = events / shots
                row["seconds_" + name] = time.time() - t
            n = min(shots, int(task.get("precision_shots", 2000)))   # single against double precision, QuantiSpect
            differ, finals = 0, 0
            for s in range(0, n, bs):
                e = min(n, s + bs)
                x = E.encode(dets[s:e], d, d, basis)
                d32, d64 = P.threshold(passes[0][2](None, x)), P.threshold(fwd64(None, x))
                differ += int((d32 != d64).sum())
                a = P.postprocess(dets[s:e], d32, d, d, basis)
                c = P.postprocess(dets[s:e], d64, d, d, basis)
                finals += int(((a[0] ^ P.pm_decode(w.matcher, a[1])) != (c[0] ^ P.pm_decode(w.matcher, c[1]))).sum())
            row["precision_check"] = {"shots": n, "decisions_that_differ": differ, "final_answers_that_differ": finals}
            say("control d=%d basis %s: %r" % (d, basis, {k: v for k, v in row.items() if k.startswith("fails")}))
            emit(row)
            done.append({"d": d, "basis": basis})
    return {"kind": "qs_control", "tag": task["tag"], "done": done, "stopped_by_time": False}


# ------------------------------------------------------------------------------------------------ locality probe
def run_locality(job, task, out_dir):
    """One fault on the central edge of the diagonal path (basis X, round 1): the logits in a 5 x 5 x 4 block around
    it, in volumes of growing size.  A strictly local map gives the same block in every volume once the borders are
    farther than its reach."""
    import common as K
    import kjob
    import probe as PR
    from common import E, P
    m = load()
    rec_path = os.path.join(out_dir, "%s_records.jsonl" % task["tag"])
    passes = [("quantispect", None, forward_factory(m["f64"], "f64"))]
    if K.weight_path("fast"):
        net = K.load_net("fast")
        passes.append(("fast", net, kjob.torch_forward_factory(net)[0]))
    rows = []
    for name, net, f in passes:
        ref = None
        for d, T in task["sizes"]:
            dg = PR.Diag(d, T=T, with_matcher=False)
            n = (d - 1) // 2
            dets, _obs = dg.events([[n], []])
            lg = f(net, E.encode(dets, d, T, "X"))
            block = lg[0][:, 0:4, n - 2:n + 3, n - 2:n + 3]        # channels x rounds 0..3 x 5 x 5 around qubit (n, n)
            empty_block = lg[1][:, 0:4, n - 2:n + 3, n - 2:n + 3]
            row = {"kind": "locality", "model": name, "d": d, "T": T, "edge": n,
                   "fault_logit_at_the_fault": float(lg[0][0, 1, n, n]),
                   "decision_at_the_fault": int(lg[0][0, 1, n, n] >= 0.0),
                   "decisions_on_in_block": int((block >= 0).sum()), "decisions_on_in_volume": int((lg[0] >= 0).sum()),
                   "smallest_abs_logit_in_block": float(np.abs(block).min()),
                   "empty_volume_largest_logit": float(lg[1].max()), "empty_volume_decisions_on": int((lg[1] >= 0).sum()),
                   "empty_block_mean": float(empty_block.mean())}
            if ref is None:
                ref = (block.copy(), empty_block.copy(), d, T)
            row["reference"] = [ref[2], ref[3]]
            row["max_abs_difference_to_reference_block"] = float(np.abs(block - ref[0]).max())
            row["max_abs_difference_to_reference_empty_block"] = float(np.abs(empty_block - ref[1]).max())
            row["decisions_in_block_that_differ_from_reference"] = int(((block >= 0) != (ref[0] >= 0)).sum())
            say("locality %s d=%d T=%d: %r" % (name, d, T, {k: row[k] for k in (
                "fault_logit_at_the_fault", "max_abs_difference_to_reference_block", "smallest_abs_logit_in_block",
                "empty_volume_largest_logit", "decisions_in_block_that_differ_from_reference")}))
            rows.append(row)
            with open(rec_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
    return {"kind": "qs_locality", "tag": task["tag"], "rows": len(rows)}


# ------------------------------------------------------------------------------------------------ reading
def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (0.0, 1.0)
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def read(jobs):
    res = os.path.join(HERE, "..", "runs", "output")
    rows = []
    for job in jobs:
        for name in sorted(os.listdir(os.path.join(res, job))):
            if name.endswith("_records.jsonl") and ("control" in name or "locality" in name):
                for ln in open(os.path.join(res, job, name), encoding="utf-8"):
                    rows.append(json.loads(ln))
    for r in rows:
        if r.get("kind") == "files":
            print("files: %s at commit %s, weight SHA-256 %s..., %d parameters, %s, loaded with %s, on %s"
                  % (r["repository"], r["commit"][:12], r["weight_sha256"][:16], r["parameters"], r["stored_dtypes"],
                     r["loaded_with"], r["device_name"]))
        if r.get("kind") == "note":
            print("note:", r["text"])
    ctrl = [r for r in rows if r.get("kind") == "control"]
    out = {"control": [], "locality": [r for r in rows if r.get("kind") == "locality"]}
    print("\nCONTROL against the authors' Table 8 (p = 0.5 %, T = d, average of the two bases)")
    for d in sorted(set(r["d"] for r in ctrl)):
        pair = {r["basis"]: r for r in ctrl if r["d"] == d}
        if set(pair) != {"X", "Z"}:
            print("  d=%d: only basis %s done" % (d, sorted(pair)))
            continue
        n = pair["X"]["shots"]
        line = {"d": d, "shots_per_basis": n}
        base = 0.5 * (pair["X"]["fails_matching_alone"] + pair["Z"]["fails_matching_alone"]) / n
        line["matching_alone"] = base
        txt = "  d=%2d  matching alone %.3e" % (d, base)
        for name in ("quantispect", "accurate", "fast"):
            if ("fails_" + name) not in pair["X"]:
                continue
            ours = 0.5 * (pair["X"]["fails_" + name] + pair["Z"]["fails_" + name]) / n
            se = 0.5 * math.sqrt(sum((pair[b]["fails_" + name] / n) * (1 - pair[b]["fails_" + name] / n) / n for b in "XZ"))
            theirs, rho = TABLE8[name].get(d, (None, None))
            line[name] = {"ours": ours, "standard_error": se, "theirs": theirs, "ours_rho": base / ours if ours else None,
                          "their_rho": rho}
            if theirs is not None:
                se_t = math.sqrt(theirs * (1 - theirs) / (2 * TABLE8_SHOTS))
                z = (ours - theirs) / math.sqrt(se * se + se_t * se_t)
                line[name]["z"] = z
                txt += " | %s %.3e (theirs %.3e, z %+.1f; rho %.2f, theirs %.2f)" % (name, ours, theirs, z, base / ours, rho)
            else:
                txt += " | %s %.3e" % (name, ours)
        pc = [pair[b]["precision_check"] for b in "XZ"]
        line["precision"] = pc
        txt += " | single vs double: %d decisions, %d final answers differ in %d shots" % (
            sum(x["decisions_that_differ"] for x in pc), sum(x["final_answers_that_differ"] for x in pc),
            sum(x["shots"] for x in pc))
        txt += " | residual events per shot: " + ", ".join("%s %.2f" % (k[len("residual_events_per_shot_"):], 0.5 * (pair["X"][k] + pair["Z"][k]))
                                                         for k in sorted(pair["X"]) if k.startswith("residual_events"))
        txt += " (raw %.2f)" % (0.5 * (pair["X"]["mean_detection_events"] + pair["Z"]["mean_detection_events"]))
        print(txt)
        out["control"].append(line)
    if out["locality"]:
        print("\nLOCALITY PROBE (one fault on the central path edge; block of 5 x 5 x 4 around it; reference = first size)")
        for r in out["locality"]:
            print("  %-11s d=%2d T=%2d: logit at the fault %+.4f (decision %d); largest change of the block %.3e; smallest "
                  "|logit| in the block %.3e; decisions that differ %d; empty volume: largest logit %+.3f, decisions on %d, "
                  "largest change of the empty block %.3e"
                  % (r["model"], r["d"], r["T"], r["fault_logit_at_the_fault"], r["decision_at_the_fault"],
                     r["max_abs_difference_to_reference_block"], r["smallest_abs_logit_in_block"],
                     r["decisions_in_block_that_differ_from_reference"], r["empty_volume_largest_logit"],
                     r["empty_volume_decisions_on"], r["max_abs_difference_to_reference_empty_block"]))
    json.dump(out, open(os.path.join(HERE, "quantispect_control_results.json"), "w", encoding="utf-8"), indent=1)
    return out


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "read":
        read(sys.argv[2:])
    else:
        print(__doc__)
