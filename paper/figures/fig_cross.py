"""who should answer, and who should go first?  (a), (b): the runs sorted by their least doubt delta / D; (c): runs passed on against errors, with the network and with plain matching as first stage
(cross_read.py)"""
from style import *

x, v = load("processors", "cross_read.json"), values()
fig = plt.figure(figsize=(COL2, 2.55))
a = fig.add_axes((0.058, 0.162, 0.245, 0.655))
b = fig.add_axes((0.392, 0.162, 0.215, 0.655))
c = fig.add_axes((0.715, 0.162, 0.278, 0.655))


def line(ax, bins, k, col, few, dx=0.0, **kw):
    q = [i for i in bins if i[k] >= few and i["released"] >= few]
    X = [min(i["mean"], 0.97) + dx for i in q]
    y = [i["released"] / i[k] for i in q]
    h = [1.96 * (i[k + " more"] + i[k + " less"]) ** 0.5 / i[k] for i in q]
    ax.errorbar(X, y, yerr=[[min(u, 0.9 * w) for u, w in zip(h, y)], h], color=col, marker="o", mec="white", mew=0.6, ms=3.8, lw=1.2, elinewidth=0.7, **kw)
    return X, y


DEC = (("library", ADVICE, "correlated matching"), ("harmony", OTHER, "Harmony"), ("libra", INK, "Libra"))
for i, (k, col, name) in enumerate(DEC):
    line(a, x["fast, libra"]["bins"], k, col, 20, dx=0.012 * (i - 1), zorder=5 - i)
a.set(yscale="log", ylim=(0.55, 3.4), xlim=(0, 1), xlabel=r"Least $\delta_t\,/\,D$ of the run", ylabel="Errors, network / strong decoder")
a.set_yticks([0.6, 1, 2, 3], ["0.6", "1", "2", "3"])
SHADE = {9: "#8fbbea", 13: "#5795dd", 17: "#2a66b4", 21: "#123a6b"}
for d in (9, 13, 17, 21):
    X, y = line(b, x["simulated"]["fast d%d p0.5" % d]["wide"], "library", SHADE[d], 2, zorder=3 + d / 10)
    b.text(X[0] - 0.035, y[0] * 1.02, "$d=%d$" % d if d == 21 else "%d" % d, ha="right", va="center", fontsize=6.8)
b.set(yscale="log", ylim=(0.2, 60), xlim=(-0.21, 1), xlabel=r"Least $\delta_t\,/\,D$ of the run")
b.set_yticks([0.3, 1, 3, 10, 30], ["0.3", "1", "3", "10", "30"])
for ax in (a, b):
    ax.set_yticks([], minor=True)
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])


def curve(p, start, steps):
    """share of the runs that is passed on (in per cent) and errors of the pair, first point: none is passed on"""
    k = [p + "g%g" % g for g in steps if p + "g%g.ratio" % g in v]
    return [0] + [100 * v[i + ".handed"] for i in k], [start] + [v[i + ".ratio"] for i in k]


MATCH1 = "#8a8a8a"
X, y = curve("cr.fast.first.library.", v["bl.fast.all.plain"] / v["bl.fast.all.strong"], [i / 2 for i in range(1, 14)])
c.plot(X, y, color=MATCH1, marker="s", ms=3.6, mec="white", mew=0.6, lw=1.2, zorder=3)
c.text(X[4] + 1.6, y[4] + 0.022, "plain matching first", color=INK2, fontsize=6.8, ha="left", va="bottom")
for net, kw, at, name in (("fast", dict(mec="white", mew=0.6, ls="-"), (31.8, 0.966), "Fast"), ("accurate", dict(mfc="white", mec=CHECK, mew=0.8, ls=(0, (2.2, 1.8))), (22.0, 0.912), "Accurate")):
    X, y = curve("cr.%s.rule.library." % net, v["cl.%s.left.ratio" % net], [0, 2, 4, 6, 8, 10, 12, 14, 16, 18])
    c.plot(X, y, color=CHECK, marker="o", ms=3.9, lw=1.2, zorder=5, **kw)
    c.text(at[0], at[1], name + " first", color="#0b6b49", fontsize=6.8, ha="left", va="center")
c.set(xlim=(-1.5, 52), ylim=(0.86, 1.62), xlabel="Runs passed on (%)", ylabel="Errors, pair / strong decoder")
c.set_yticks([0.9, 1.0, 1.2, 1.4, 1.6], ["0.9", "1", "1.2", "1.4", "1.6"])
for ax in (a, b, c):
    ax.axhline(1, color=INK2, lw=0.9, ls=(0, (5, 3)), zorder=2)
a.text(0.97, 0.96, "processor, $d=7$", transform=a.transAxes, ha="right", va="top", fontsize=6.8, color=INK2)
b.text(0.97, 0.96, "simulated, 0.5 %", transform=b.transAxes, ha="right", va="top", fontsize=6.8, color=INK2)
c.text(0.97, 0.96, "processor, all runs", transform=c.transAxes, ha="right", va="top", fontsize=6.8, color=INK2)
H = [plt.Line2D([], [], color=q, marker="o", mec="white", mew=0.7) for _k, q, _n in DEC]
fig.legend(H, ["strong decoder: " + DEC[0][2], DEC[1][2], DEC[2][2]], loc="upper left", ncol=3, bbox_to_anchor=(0.05, 1.005), columnspacing=1.2, handletextpad=0.4, handlelength=1.5, borderaxespad=0.1)
letter(a, "a", x=-0.12); letter(b, "b", x=-0.12); letter(c, "c", x=-0.12)
save(fig, "fig_cross")
