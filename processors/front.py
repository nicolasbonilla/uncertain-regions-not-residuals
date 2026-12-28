#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
front.py -- a released pre-decoder in FRONT of any other decoder, on the data of real processors.

THE RULE.  Keep the answer of the released pipeline when (a) its network leaves no event of the kind that decides the answer and
(b) its own correction has the proof in number of faults (2 * edges outside >= d on every logical path, `other_released`); in every other
shot the second decoder answers alone.  Nothing is chosen: no threshold, no parameter.

SECOND DECODERS: matching with weights of the shot (our own, gap files), plain matching, and every decoder whose answers are
published with the data.  Errors are counted on the same shots; exact two-sided sign test on the shots where exactly one of the two is
right.  "work" = events of the shots that reach the second decoder / all events.

Sets: `willow13` (Fast) and `willow13acc` (Accurate): 13 cycles, d = 3, 5, 7; `willowlong` (Fast): d = 7, 10, 30, 50 cycles;
`syc` (Fast): the processor of 2022, d = 3, 5, up to 25 rounds.
Record: the first three sets had been read before this rule was tried on them (exploratory); `syc` had not been opened when this file was
written, and the statements to be tested on it stand in the log.

usage: python -I -X utf8 -B front.py OUT.json SET [SET ...]
"""
import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "runs", "output")


def load(f):
    z = np.load(f, allow_pickle=False)
    return {k: z[k] for k in z.files}


def sign(b, c):
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    if n > 2000:
        return math.erfc(max(0.0, abs(b - c) - 1) / math.sqrt(2.0 * n))
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def files(which):
    """(group, name, network file, file with the weights of the shot)"""
    if which in ("willow13", "willow13acc"):
        for f in sorted(glob.glob(os.path.join(RES, *(("law-device-[ab]", "dev[ab]*_d*_13.npz") if which == "willow13" else ("law-device-acc", "devacc[357]_d*_13.npz"))))):
            name = os.path.basename(f).split("_", 1)[1][:-4]
            if "model_" not in f and "uniform" not in f:
                yield "d%s" % name[1], name, f, os.path.join(RES, "law-device-w", "devw_%s.npz" % name)
    elif which == "willowlong":
        for f in sorted(glob.glob(os.path.join(RES, "law-device-c", "devc*_d7_*.npz"))):
            name = os.path.basename(f).split("_", 1)[1][:-4]
            yield "d7_c%s" % name.split("_")[-1], name, f, os.path.join(RES, "law-margin-dev", "mdev7_%s.npz" % name)
    elif which == "syc":
        for f in sorted(x for k in ("", "2", "3") for x in glob.glob(os.path.join(RES, "law-syc-fast" + k, "syc[35]*_syc_*.npz"))):
            name = os.path.basename(f)[:-4].split("_syc_", 1)[1]                      # d5_5_5_X_11_even
            yield "%s_c%02d" % (name.split("_")[0], int(name.split("_")[4])), name, f, os.path.join(RES, "law-margin-rec", "msyc_syc_%s.npz" % name)
    else:
        raise SystemExit("no such set: %s" % which)


def main(argv):
    out = {}
    for which in argv[1:]:
        T, bad = {}, []
        for group, name, f, w in files(which):
            z, d = load(f), int(name[1])
            n = len(z["obs"])
            second = {k[4:]: z[k] for k in z if k.startswith("ans_their_")}
            second["plain"] = z["ans_plain"]
            if os.path.exists(w):
                y = load(w)
                m = min(n, len(y["obs"]))
                if (y["obs"][:m] != z["obs"][:m]).any():
                    bad.append(name + ": other shots in the file of the weights")
                elif m < n:
                    bad.append("%s: weights for %d of %d shots" % (name, m, n))
                    z, second, n = {k: v[:m] for k, v in z.items()}, {k: v[:m] for k, v in second.items()}, m
                if not bad or not bad[-1].startswith(name + ":") or "other shots" not in bad[-1]:
                    second["shot"] = y["a0_conditional"][:n]
                    second.update({k: y[k][:n] for k in y if k.startswith(("pub_", "library_"))})      # the processor of 2022: published answers and the library's matchings
            else:
                bad.append(name + ": no file with the weights of the shot")
            ob, net = z["obs"], z["ans_released"]
            keep = (z["left"] == 0) & (2 * z["other_released"].astype(int) >= d) & ~z["no_edge"].astype(bool)
            for g in (group, group.split("_")[0]) if "_" in group else (group,):
                r = T.setdefault(g, {"shots": 0, "kept": 0, "events": 0, "events_kept": 0, "network": 0, "network_in_kept": 0, "second": {}})
                r["shots"] += n
                r["kept"] += int(keep.sum())
                r["events"] += int(z["events"].sum())
                r["events_kept"] += int(z["events"][keep].sum())
                r["network"] += int((net != ob).sum())
                r["network_in_kept"] += int(((net != ob) & keep).sum())
                for k, a in second.items():
                    q = r["second"].setdefault(k, {"shots": 0, "errors": 0, "in_kept": 0, "worse": 0, "better": 0})
                    q["shots"] += n
                    q["errors"] += int((a != ob).sum())
                    q["in_kept"] += int(((a != ob) & keep).sum())
                    q["worse"] += int((keep & (net != ob) & (a == ob)).sum())
                    q["better"] += int((keep & (net == ob) & (a != ob)).sum())
        print("\n%s: %s" % (which, "controls passed" if not bad else "LOOK: %d, first %r" % (len(bad), bad[:3])))
        for g in sorted(T):
            r = T[g]
            r["share_kept"], r["work"], r["events_per_shot"] = r["kept"] / r["shots"], 1 - r["events_kept"] / r["events"], r["events"] / r["shots"]
            r["minus_log_share_per_event"] = -math.log(max(r["share_kept"], 1e-9)) / r["events_per_shot"]
            print("  %-8s %8d shots, %.1f events per shot; answer of the network kept in %.4f of them (-ln / events %.4f), work of the second decoder %.4f; released pipeline alone %d errors, %d in the kept shots"
                  % (g, r["shots"], r["events_per_shot"], r["share_kept"], r["minus_log_share_per_event"], r["work"], r["network"], r["network_in_kept"]))
            for k, q in sorted(r["second"].items(), key=lambda x: x[1]["errors"]):
                a, b, c = q["errors"], q["worse"], q["better"]
                h = 1.96 * math.sqrt(b + c) / max(a, 1)
                q.update(front=a + b - c, ratio=(a + b - c) / max(a, 1), lo=(a + b - c) / max(a, 1) - h, hi=(a + b - c) / max(a, 1) + h, p=sign(b, c))
                print("       %-20s alone %6d, with the network in front %6d = %.4f [%.4f, %.4f] (%d worse, %d better, p = %.2g)" % (k, a, q["front"], q["ratio"], q["lo"], q["hi"], b, c, q["p"]))
        out[which] = {"controls": bad, "groups": T}
    json.dump(out, open(argv[0], "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
