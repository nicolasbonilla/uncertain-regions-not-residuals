"""what should a fast first stage pass on: its leftovers, its doubts, or whole runs?  recorded runs of a processor (called_read.py)"""
from style import *

v = values()
LEFT, DOUBT, WHOLE, LIGHT = COMMIT, CHECK, MATCH, "#8fdcbc"
fig = plt.figure(figsize=(COL2, 2.6))
a = fig.add_axes((0.070, 0.158, 0.272, 0.665))
b = fig.add_axes((0.374, 0.158, 0.272, 0.665), sharey=a)
c = fig.add_axes((0.735, 0.158, 0.257, 0.665))


def points(ax, keys, color, marker="o", ls="-", z=4, ms=4.5):
    x, y = [100 * v[k + "share"] for k in keys], [v[k + "ratio"] for k in keys]
    e = [[v[k + "ratio"] - v[k + "lo"] for k in keys], [v[k + "hi"] - v[k + "ratio"] for k in keys]]
    ax.errorbar(x, y, yerr=e, color=color, marker=marker, ms=ms, mec="white", mew=0.7, elinewidth=0.8, ls=ls, zorder=z)


for ax, m, name in ((a, "fast", "Fast (sees 9 sites)"), (b, "accurate", "Accurate (sees 13 sites)")):
    k = "cl.%s." % m
    ax.axhline(1, color=INK2, lw=1.0, ls=(0, (5, 3)), zorder=2)
    points(ax, [k + r for r in ("left.", "box0.", "box1.", "box2.", "box3.", "box4.")], LEFT)
    points(ax, [k + r for r in ("safe6.", "", "safe15.")], DOUBT)
    points(ax, [k], DOUBT, z=5, ms=7.5)
    points(ax, [k + "any."], WHOLE, marker="s", ms=5)
    ax.set(xscale="log", xlim=(2.7, 115), ylim=(0.87, 1.44), xlabel="Events that the strong decoder sees (%)")
    ax.set_xticks([3, 5, 10, 20, 50, 100], ["3", "5", "10", "20", "50", "100"]); ax.set_xticks([], minor=True)
    ax.text(0.03 if m == "accurate" else 0.97, 0.96, name, transform=ax.transAxes, ha="left" if m == "accurate" else "right", va="top")
a.set_ylabel("Errors / strong decoder on all events")
plt.setp(b.get_yticklabels(), visible=False)
a.text(2.85, 1.012, "strong decoder\non all events", color=INK2, ha="left", va="bottom", fontsize=6.8, linespacing=1.05)
a.annotate("nothing else", (100 * v["cl.fast.left.share"], v["cl.fast.left.ratio"]), xytext=(3.0, 1.245), fontsize=6.8, ha="left", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5, shrinkA=1, shrinkB=3))
a.text(23.5, 1.165, "with a zone\naround them", fontsize=6.8, ha="left", va="center", linespacing=1.05)

# the share against the length of the computation, d = 7
T = [10, 13, 30, 50, 110, 250]


def shares(m, rule):
    out = []
    for t in T:
        for s in ("cln", "cl"):
            k = "%s.%s.d7.c%d.%sshare" % (s, m, t, rule)
            if m == "fast" and rule == "" and s == "cl" and "lc.d7.c%d.before.share" % t in v:       # the place of a doubt as in Eq. (1), as in the longer runs
                k = "lc.d7.c%d.before.share" % t
            if k in v:
                out.append((t, 100 * v[k]))
                break
    return zip(*out)


for rule, col, mk in (("any.", WHOLE, "s"), ("whole.", LIGHT, "o"), ("", DOUBT, "o"), ("left.", LEFT, "o")):
    x, y = shares("fast", rule)
    c.plot(x, y, color=col, marker=mk, mec="white", mew=0.7, zorder=4)
    x, y = shares("accurate", rule)
    c.plot(x, y, color=col, marker=mk, mfc="white", mec=col, ls=(0, (2, 2)), lw=1.0, ms=4, zorder=3)
c.set(xscale="log", xlabel="Cycles of error correction, $d=7$", ylabel="Events that it sees (%)", ylim=(0, 104))
c.set_xticks([x for x in T if any("%s.fast.d7.c%d.share" % (s, x) in v for s in ("cl", "cln"))]); c.set_xticks([], minor=True)
c.set_xticklabels(["%d" % x for x in c.get_xticks()])
H = [plt.Line2D([], [], color=q, marker=m, ms=5 if m == "s" else 4.5, mec="white", mew=0.7) for q, m in ((LEFT, "o"), (DOUBT, "o"), (LIGHT, "o"), (WHOLE, "s"))]
fig.legend(H, ["leftovers", "rounds around a doubt", "whole runs with a doubt", "whole runs with leftovers"], loc="upper center", ncol=4, bbox_to_anchor=(0.53, 1.005), columnspacing=1.8, handletextpad=0.5, borderaxespad=0.1, fontsize=7.5)
letter(a, "a", x=-0.10); letter(b, "b", x=-0.03); letter(c, "c", x=-0.10)
save(fig, "fig_doubts")
