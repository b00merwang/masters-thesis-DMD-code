import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"EDMD with random features": "#257de0", "EDMD with NN (EDMD-DL)": "#f47230",
       "Snapshot NN": "#00b894", "Persistence": "#999999"}
MK = {"EDMD with random features": "o", "EDMD with NN (EDMD-DL)": "s", "Snapshot NN": "^", "Persistence": "D"}
SHORT = {"EDMD with random features": "EDMD, random features", "EDMD with NN (EDMD-DL)": "EDMD with NN",
         "Snapshot NN": "Snapshot NN", "Persistence": "Persistence"}
ORDER = ["EDMD with random features", "EDMD with NN (EDMD-DL)", "Snapshot NN", "Persistence"]

plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.edgecolor": TXT2, "axes.labelcolor": TXT,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False})

def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)

# 1. error vs horizon, small multiples
H = list(csv.DictReader(open("horizon_table.csv")))
fig, axs = plt.subplots(1, 4, figsize=(11, 3.2), sharey=True)
t = [0.2, 1, 2, 4]
norig = {"3": 235, "4": 234, "6": 26, "7": 11}
for ax, run in zip(axs, ["3", "4", "6", "7"]):
    for m in ORDER:
        r = [x for x in H if x["run"] == run and x["model"] == m][0]
        y = [float(r[k]) for k in ["Q1", "Q5", "Q10", "Q20"]]
        ax.plot(t, y, color=COL[m], marker=MK[m], ms=6, lw=2, label=SHORT[m],
                ls="--" if m == "Persistence" else "-")
    ax.set_title(f"Run {run} ({norig[run]} origins)", fontsize=10, color=TXT)
    ax.set_xticks(t); ax.set_xticklabels(["0.2", "1", "2", "4"]); ax.set_xlabel("forecast time (time units)")
    style(ax)
axs[0].set_ylabel(r"field error $Q_h$")
axs[0].legend(loc="upper left", fontsize=8.5)
fig.tight_layout(); fig.savefig("fig1_error_vs_horizon.pdf"); fig.savefig("fig1_error_vs_horizon.png", dpi=200)

# 2. pairwise gains with 95% CIs (forest plot)
G = list(csv.DictReader(open("pairwise_gains.csv")))
comps = [("Random vs EDMD-DL", "EDMD, random features vs EDMD with NN"),
         ("Random vs snapshot NN", "EDMD, random features vs snapshot NN"),
         ("EDMD-DL vs snapshot NN", "EDMD with NN vs snapshot NN")]
runs = ["3", "4", "6", "7", "6+7"]
fig, axs = plt.subplots(1, 3, figsize=(11, 3.0), sharey=True)
for ax, (c, title) in zip(axs, comps):
    for i, run in enumerate(runs):
        r = [x for x in G if x["run"] == run and x["comparison"] == c][0]
        g, lo, hi = float(r["gain_pct"]), float(r["ci_lo"]), float(r["ci_hi"])
        y = len(runs) - 1 - i
        ax.plot([lo, hi], [y, y], color=TXT2, lw=2, solid_capstyle="round")
        ax.plot(g, y, "o", color="#257de0" if hi < 0 else "#666666", ms=8, mec="white", mew=1.5)
    ax.axvline(0, color=TXT, lw=0.8)
    ax.set_title(title, fontsize=9.5, color=TXT); ax.set_xlabel("difference in 20-step error (%)")
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
axs[0].set_yticks(range(len(runs))); axs[0].set_yticklabels([f"run {r}" for r in reversed(runs)])
fig.text(0.5, -0.02, "Negative = first model better. Bars: 95% block-bootstrap interval. Blue dot: interval entirely below 0.",
         ha="center", fontsize=8.5, color=TXT2)
fig.tight_layout(); fig.savefig("fig2_pairwise_differences.pdf", bbox_inches="tight"); fig.savefig("fig2_pairwise_differences.png", dpi=200, bbox_inches="tight")

# 3. dictionary size (run 3, 20-step error)
fig, ax = plt.subplots(figsize=(6, 3.6))
N = [200, 1000, 2000, 5000]; q = [0.460, 0.437, 0.428, 0.415]
ax.plot(N, q, color=COL["EDMD with random features"], marker="o", ms=7, lw=2, label="EDMD, random features")
ax.plot([200, 1000], [0.425, 0.426], color=COL["EDMD with NN (EDMD-DL)"], marker="s", ms=7, lw=2, label="EDMD with NN (20-step loss)")
ax.axhline(0.4246, color=COL["Snapshot NN"], lw=2, ls=":", label="Snapshot NN (no dictionary)")
for n, v in zip(N, q):
    ax.annotate(f"{v:.3f}", (n, v), textcoords="offset points", xytext=(6, 6), fontsize=8, color=TXT2)
ax.annotate("0.425", (200, 0.425), textcoords="offset points", xytext=(-8, -14), fontsize=8, color=TXT2)
ax.annotate("0.426", (1000, 0.426), textcoords="offset points", xytext=(6, 5), fontsize=8, color=TXT2)
ax.set_xscale("log"); ax.minorticks_off(); ax.set_xticks(N); ax.set_xticklabels(["200", "1,000", "2,000", "5,000"])
ax.set_xlabel("number of dictionary features $N$"); ax.set_ylabel(r"20-step error $Q_{20}$, run 3")
style(ax); ax.legend(fontsize=8.5, loc="upper right")
fig.tight_layout(); fig.savefig("fig3_dictionary_size.pdf"); fig.savefig("fig3_dictionary_size.png", dpi=200)
print("ok")
