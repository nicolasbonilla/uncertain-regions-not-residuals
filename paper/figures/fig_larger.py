"""simulated noise, larger codes: errors and share of the events if the leftovers or the doubts are passed on (called_read.py)"""
from style import *

v = values()
D = [9, 13, 17, 21]
LIGHT = "#8fdcbc"
fig = plt.figure(figsize=(COL1, 2.45))
a = fig.add_axes((0.125, 0.16, 0.345, 0.64))
b = fig.add_axes((0.625, 0.16, 0.345, 0.64))


def get(d, p, rule):
    """fresh runs (rule named before) if they exist, else the first runs"""
    for s in ("cs", "cs0"):
        k = "%s.fast.d%d.p%g.%s" % (s, d, p, rule)
        if k + "ratio" in v or k + "share" in v:
            return k
    return None


for rule, col, dx in (("left.", COMMIT, 0), ("whole.", LIGHT, 0.35), ("", CHECK, -0.15)):
    q = [(d, get(d, 0.5, rule)) for d in D]
    q = [(d, k) for d, k in q if k and k + "ratio" in v]
    if rule == "left.":                                                              # nothing was chosen here: both sets of runs together
        for d, k in q:
            for x, y in (("ratio", "left"), ("lo", "left.lo"), ("hi", "left.hi")):
                v[k + x] = v["dsp.fast.d%d.p0.5.%s" % (d, y)]
    a.errorbar([d + dx for d, k in q], [v[k + "ratio"] for d, k in q], yerr=[[v[k + "ratio"] - v[k + "lo"] for d, k in q], [v[k + "hi"] - v[k + "ratio"] for d, k in q]],
               color=col, marker="o", mec="white", mew=0.7, elinewidth=0.8, zorder=5 if rule == "" else 4)
a.axhline(1, color=INK2, lw=1.0, ls=(0, (5, 3)), zorder=2)
a.set(yscale="log", xlabel="Code distance $d$", ylabel="Errors / strong decoder", ylim=(0.7, 24), xlim=(8, 22.4))
a.set_xticks(D); a.set_yticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"]); a.set_yticks([], minor=True)
a.text(0.04, 0.97, "noise 0.5 %", transform=a.transAxes, ha="left", va="top", fontsize=6.8, color=INK2)
G = {0.5: "#0b6b49", 0.4: "#128d62", 0.3: "#1baf7a", 0.2: "#55c49a"}
for p in (0.5, 0.4, 0.3, 0.2):
    for rule, ls in (("whole.", "--"), ("", "-")):
        if rule and p != 0.5:
            continue
        q = [(d, get(d, p, rule)) for d in D]
        q = [(d, 100 * v[k + "share"]) for d, k in q if k]
        if q:
            e = [y * min(0.95, 1.96 / (v[get(d, p, "") + "doubt"] * v[get(d, p, "") + "runs"]) ** 0.5) for d, y in q]             # as many runs in doubt as there are
            b.errorbar([d for d, y in q], [y for d, y in q], yerr=e, color=LIGHT if rule else G[p], marker="o", mec="white", mew=0.7, elinewidth=0.8, zorder=3 if rule else 4)
            if not rule:
                b.text(q[-1][0] + 0.6, q[-1][1], "%g %%" % p, ha="left", va="center", fontsize=6.8)
b.set(yscale="log", xlabel="Code distance $d$", ylabel="Events that it sees (%)", ylim=(0.008, 45), xlim=(8.2, 24))
b.set_xticks(D); b.set_yticks([0.01, 0.1, 1, 10], ["0.01", "0.1", "1", "10"]); b.set_yticks([], minor=True)
H = [plt.Line2D([], [], color=c, marker="o", mec="white", mew=0.7) for c in (COMMIT, CHECK, LIGHT)]
fig.legend(H, ["leftovers", "rounds in doubt", "runs in doubt"], loc="upper center", ncol=3, bbox_to_anchor=(0.52, 1.005), columnspacing=1.1, handletextpad=0.4, handlelength=1.5, borderaxespad=0.1)
letter(a, "a", x=-0.16); letter(b, "b", x=-0.20)
save(fig, "fig_larger")
