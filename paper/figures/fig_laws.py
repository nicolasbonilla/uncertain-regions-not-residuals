"""the least number of faults on a straight logical path that defeats matching, and the two released networks with matching behind them"""
from style import *

v = values()
fig = plt.figure(figsize=(COL1, 2.35))
a = fig.add_axes((0.115, 0.165, 0.87, 0.815))

measured = {"fast": set((9, 11, 13, 15, 17)), "accurate": set((9, 11, 13, 15, 17))}         # complete lists of the sets on the path
for net in measured:
    for r in load("theory", "trust_read_%s.json" % net):                                     # fewest faults among the sets that were wrong, blind runs
        x = r["by_tau"].get("2")
        if x and x["wrong"] and x["fewest_faults_among_wrong"] == v.get("law.%s.d%d.t2" % (net, r["d"])):
            measured[net].add(r["d"])
for name, x in load("processors", "twins_run_read_results_fast.json")["by_distance"].items():
    measured["fast"].add(int(name.split("_d")[1]))

ds = list(range(9, 42, 2))
a.plot(ds, [(d + 1) // 2 for d in ds], color=MATCH)
for net, line, face, shift in (("accurate", (0, (3, 1.6)), "white", 0.0), ("fast", "-", COMMIT, 0.0)):
    for lo, hi in ((9, 17), (27, 41)) if net == "accurate" else ((9, 41),):
        q = [d for d in ds if lo <= d <= hi and "law.%s.d%d.t2" % (net, d) in v]
        a.plot(q, [v["law.%s.d%d.t2" % (net, d)] for d in q], color=COMMIT, ls=line)
    q = sorted(d for d in measured[net] if d <= 41)
    a.plot(q, [v["law.%s.d%d.t2" % (net, d)] for d in q], "o", color=face, mec=COMMIT if net == "accurate" else "white", mew=1.1 if net == "accurate" else 0.7, ms=6.6 if net == "accurate" else 4.6,
           zorder=4 if net == "accurate" else 5)
a.text(24.6, 14.6, "matching on all events", ha="right", va="center")
a.text(41.4, 6.6, "leftovers passed on", ha="right", va="center")
a.plot([], [], "-o", color=COMMIT, mec="white", mew=0.7, ms=4.6, label="Fast (sees 9 sites)")
a.plot([], [], ls=(0, (3, 1.6)), marker="o", color=COMMIT, mfc="white", mec=COMMIT, mew=1.1, ms=5.6, label="Accurate (sees 13 sites)")
a.set(xlim=(8, 42), ylim=(0, 22), xlabel="Code distance $d$", ylabel="Fewest faults that defeat it")
a.set_xticks([9, 17, 25, 33, 41])
a.set_yticks([0, 5, 10, 15, 20])
a.legend(loc="lower right", borderaxespad=0.3, labelspacing=0.35, handlelength=2.4)
save(fig, "fig_laws")
