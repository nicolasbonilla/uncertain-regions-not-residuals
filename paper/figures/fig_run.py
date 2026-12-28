"""one recorded run of the processor (processors/one_run.json): all events, what the network leaves, the rounds around a doubt, and the two signs of doubt"""
import json
import os
from style import *

r = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "processors", "one_run.json"), encoding="utf-8"))
T = r["layers"] - 1
lay = r["layer_of"]
first = {}
for i, t in enumerate(lay):
    first.setdefault((t, r["own"][i]), []).append(i)
row = {i: k + (0 if own else 26) for (t, own), q in first.items() for k, i in enumerate(q)}
win = [t for t in range(T) if r["window"][t]]
lo, hi = min(win) - 0.5, max(win) + 0.5

fig = plt.figure(figsize=(3.72, 3.02))
H = [(0.800, 0.148), (0.585, 0.148), (0.370, 0.148), (0.128, 0.175)]
ax = [fig.add_axes((0.070, y, 0.865, h)) for y, h in H]
for x, key, col, name in ((ax[0], "events", INK, "all events"), (ax[1], "left", COMMIT, "left over by the network"), (ax[2], "handed", CHECK, "the rounds around a doubt, and what is left elsewhere")):
    q = r[key]
    x.plot([lay[i] for i in q], [row[i] for i in q], ls="", marker="o", ms=2.6 if key == "events" else 3.0, mec="white", mew=0.25, color=col, zorder=4, clip_on=False)
    x.set(xlim=(-0.8, T - 0.2), ylim=(-2.5, 52)); x.set_xticks([]); x.set_yticks([]); x.grid(False)
    for s in x.spines.values():
        s.set_visible(False)
    x.axhspan(-2.5, 52, color="#f3f3f1", zorder=0, lw=0)
    x.set_title("%s: %d" % (name, len(q)), loc="left", pad=2.0, fontsize=7.5)
for x in (ax[2], ax[3]):
    x.axvspan(lo, hi, color=CHECK, alpha=0.16, lw=0, zorder=1)
x, t = ax[3], range(T)
half = r["D"] / 2
x.plot(t, [r["delta"][k] for k in t], color=ADVICE, lw=1.3, zorder=4)
x.plot(t, [r["room"][k] for k in t], color=OTHER, lw=1.3, zorder=3)
x.axhline(r["G"], color=ADVICE, lw=0.8, ls=(0, (2, 2)), zorder=2); x.axhline(half, color=OTHER, lw=0.8, ls=(0, (2, 2)), zorder=2)
x.set(xlim=(-0.8, T - 0.2), ylim=(0, 31), xlabel="Round of error correction")
x.set_yticks([0, 10, 20, 30]); x.set_xticks([0, 10, 20, 30, 40, 50])
x.set_title("two signs of doubt, round by round", loc="left", pad=2.0, fontsize=7.5)
x.text(T + 0.2, r["G"] - 0.6, "$G$", color=ADVICE, fontsize=7.5, ha="left", va="center"); x.text(T + 0.2, half + 1.2, "$D/2$", color=OTHER, fontsize=7.5, ha="left", va="center")
x.text(33.0, 27.4, r"$\delta_t$", color=ADVICE, fontsize=8, ha="center", va="bottom"); x.text(27.8, 19.4, r"$\rho_t$", color=OTHER, fontsize=8, ha="center", va="top")
save(fig, "fig_run")
print({k: len(r[k]) for k in ("events", "left", "handed")}, "window", min(win), max(win), "least delta", min(q for q in r["delta"] if q is not None), "least room", min(q for q in r["room"] if q is not None))
