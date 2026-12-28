"""does a better second decoder help? on all events, and on what the network leaves (behind_leftovers.py, windows_read.py)"""
from style import *

v = values()
fig = plt.figure(figsize=(COL1, 2.2))
a = fig.add_axes((0.130, 0.180, 0.385, 0.665))
b = fig.add_axes((0.665, 0.180, 0.315, 0.665))
S = "bl.fast.shots"
for m, off, ls in (("fast", 0, "-"), ("accurate", 0, (0, (3, 2)))):
    n = v["bl.%s.shots" % m] / 1000.0
    for kind, col in (("plain", MATCH), ("strong", ADVICE)):
        y = [v["bl.%s.all.%s" % (m, kind)] / n, v["bl.%s.left.%s" % (m, kind)] / n]
        a.plot([0, 1], y, color=col, ls=ls, marker="o", mfc=col if m == "fast" else "white", mec=col if m == "accurate" else "white", mew=0.9 if m == "accurate" else 0.7,
               markevery=[0, 1] if m == "fast" else [1], zorder=(4 if kind == "strong" else 3) + (1 if m == "fast" else 0))
a.set(xlim=(-0.25, 1.25), ylim=(35, 75), ylabel="Errors per 1000 runs")
for m, dy, va in (("fast", 1.8, "bottom"), ("accurate", -1.8, "top")):
    a.text(1.0, v["bl.%s.left.strong" % m] / (v["bl.%s.shots" % m] / 1000.0) + dy, "behind\n%s" % m.capitalize(), ha="center", va=va, fontsize=7, linespacing=0.95)
a.set_xticks([0, 1], ["all events", "leftovers"]); a.set_yticks([40, 50, 60, 70])
a.grid(axis="x", visible=False)
D = [9, 13, 17, 21]


def get(d, k):
    for s in ("dsp",):                                                               # both sets of simulated runs together
        if "%s.fast.d%d.p0.5.%s" % (s, d, k) in v:
            return v["%s.fast.d%d.p0.5.%s" % (s, d, k)]


for k, col, name in (("gain.all", INK, "all events"), ("gain.left", COMMIT, "leftovers")):
    b.plot(D, [get(d, k) for d in D], color=col, marker="o", mec="white", mew=0.7, zorder=4)
b.axhline(1, color=INK2, lw=0.8, ls=(0, (5, 3)), zorder=2)
b.set(yscale="log", ylim=(0.8, 30), xlim=(7.6, 22.4), xlabel="Code distance $d$", ylabel="Gain of the better decoder")
b.set_xticks(D); b.set_yticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"]); b.set_yticks([], minor=True)
b.text(12.2, 8.0, "all events", fontsize=7, ha="center", va="bottom"); b.text(15, 1.12, "leftovers", fontsize=7, ha="center", va="bottom")
H = [plt.Line2D([], [], color=MATCH, marker="o", mec="white", mew=0.7), plt.Line2D([], [], color=ADVICE, marker="o", mec="white", mew=0.7)]
fig.legend(H, ["plain matching", "correlated matching"], loc="upper left", ncol=2, bbox_to_anchor=(0.10, 1.005), columnspacing=1.4, handletextpad=0.5, borderaxespad=0.1)
letter(a, "a", x=-0.12); letter(b, "b", x=-0.18)
save(fig, "fig_behind")
print({k: round(v[k], 4) for k in v if k.startswith("bl.fast.") and k.count(".") <= 3 and " d" not in k})
print([(d, round(get(d, "gain.all"), 2), round(get(d, "gain.left"), 3)) for d in D])
