"""what a pre-decoder passes on decides whether it helps: errors of the pair against the strong decoder alone, and the share of the events that this decoder sees (called_read.py)"""
from style import *

v = values()
ROWS = [("leftovers", "cl.fast.left.", COMMIT), ("doubts", "cl.fast.check.", CHECK), ("leftovers", "cl.accurate.left.", COMMIT), ("doubts", "cl.accurate.check.", CHECK)]
Y = [3.55, 2.6, 1.15, 0.2]
NAME, WHAT, SEEN = -60.0, -25.0, 66.0                                                 # right ends of the columns of words, in the units of the bars
fig = plt.figure(figsize=(COL1, 1.50))
x = fig.add_axes((0.0, 0.0, 1.0, 1.0))
x.set(xlim=(NAME - 1, SEEN + 1), ylim=(-0.45, 5.45)); x.axis("off")
x.plot([0, 0], [-0.32, 4.1], color=INK, lw=0.8, zorder=5)
for (what, k, col), y in zip(ROWS, Y):
    r, lo, hi = (100 * (v[k + q] - 1) for q in ("ratio", "lo", "hi"))
    x.barh(y, r, height=0.64, color=col, zorder=3, lw=0)
    x.plot([lo, hi], [y, y], color=INK, lw=0.7, zorder=6, solid_capstyle="butt")
    x.text(hi + 1.4 if r > 0 else lo - 1.4, y - 0.03, ("%+.0f %%" % r).replace("-", "\u2212"), ha="left" if r > 0 else "right", va="center", fontsize=8.5, fontweight="bold")
    x.text(WHAT, y - 0.03, what, ha="right", va="center", fontsize=7.5)
    x.text(SEEN, y - 0.03, "%.0f %%" % (100 * v[k + "share"]), ha="right", va="center", fontsize=7.5)
for net, y in (("Fast", Y[0]), ("Accurate", Y[2])):
    x.text(NAME, y - 0.03, net, ha="left", va="center", fontsize=7.5, fontweight="bold")
x.text(NAME, 4.45, "network", ha="left", va="bottom", fontsize=7, color=INK2)
x.text(WHAT, 4.45, "passes on", ha="right", va="bottom", fontsize=7, color=INK2)
x.text(8, 4.45, "logical errors compared with\nthe strong decoder alone", ha="center", va="bottom", fontsize=7, color=INK2, linespacing=1.05)
x.text(SEEN, 4.45, "events that\nit sees", ha="right", va="bottom", fontsize=7, color=INK2, linespacing=1.05)
save(fig, "fig_outcome")
