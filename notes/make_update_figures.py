"""Two summary figures for the advisor update, from saved CSVs only (no reruns).

1. Irrational flow, Code 18 confirmation: field error at each of the 8 test
   origins for the state-input NN ensemble, persistence, the operator-history
   NN ensemble (Code 10) and frozen DMD.
2. Kolmogorov, Codes 58 and 60: 20-step field error by method on the
   validation record, with persistence as a reference line.
"""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
out = root / "notes" / "figures"
out.mkdir(parents=True, exist_ok=True)

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT})


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- figure 1
rows = read(root / "kinematic_irrational_long/confirm_18/origin_table.csv")
series = [
    ("State NN One-step: ensemble", "Network with state input (ensemble)", BLUE, "o"),
    ("Field persistence", "Persistence", ORANGE, "s"),
    ("Operator-history NN Recursive-5: ensemble (Code 10)", "Network on operator history", AQUA, "^"),
    ("Frozen sliding-window DMD", "Frozen DMD", YELLOW, "D"),
]
fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=200)
for key, label, color, marker in series:
    pts = sorted((float(r["origin_time"]), float(r["relative_field_error"]))
                 for r in rows if r["method"] == key)
    x, y = zip(*pts)
    ax.plot(x, y, color=color, lw=2, marker=marker, ms=7, label=label,
            markeredgecolor="white", markeredgewidth=1.2, zorder=3 if color == BLUE else 2)
ax.set_yscale("log")
ax.set_xticks([40, 42, 44, 46, 48, 50, 52, 54])
ax.set_xlabel("Forecast start time (8 untouched test origins)")
ax.set_ylabel("Field error over 59 steps (log scale)")
ax.set_title("Irrational flow: the state-input ensemble beats persistence at all 8 origins",
             loc="left", fontsize=11)
ax.grid(axis="y", color=GRID, lw=0.8, which="major")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=9)
fig.tight_layout()
fig.savefig(out / "irrational_confirmation.png")
plt.close(fig)

# ---------------------------------------------------------------- figure 2
k58 = {r["method"]: r for r in read(root / "kolmogorov_flow/innovation_58/summary_table.csv")}
k60 = {r["method"]: r for r in read(root / "kolmogorov_flow/rollout_quadratic_60/summary_table.csv")}
col = "standard_Q_operator_driven"
bars = [
    ("Frozen DMD", float(k58["Frozen DMD"][col])),
    ("Linear state model", float(next(v for k, v in k58.items() if k.startswith("Linear"))[col])),
    ("Quadratic state model", float(next(v for k, v in k58.items() if k.startswith("Quadratic"))[col])),
    ("Quadratic, multi-step trained",
     float(next(v for k, v in k60.items() if "rollout-trained" in k)[col])),
    ("Exact future operators (ideal)", float(k58["Measured future operators (diagnostic)"][col])),
]
persistence = float(k58["Frozen DMD"]["persistence_Q"])
fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=200)
labels = [b[0] for b in bars][::-1]
values = [b[1] for b in bars][::-1]
colors = [BLUE] * 4 + ["#b6d5f8"]
colors = colors[::-1]
ax.barh(labels, values, color=colors, height=0.6, zorder=2)
ax.set_ylim(-1.1, len(values) - 0.5)
for yv, v in enumerate(values):
    inside = v < persistence
    ax.text(v - 0.006 if inside else v + 0.006, yv, f"{v:.3f}", va="center",
            ha="right" if inside else "left", fontsize=9, color=TEXT)
ax.axvline(persistence, color=TEXT, ls="--", lw=1.2, zorder=3)
ax.text(persistence + 0.005, -0.75, f"persistence {persistence:.3f}", fontsize=9,
        color=TEXT, va="center", ha="left")
ax.set_xlim(0, 0.62)
ax.set_xlabel("20-step field error, Kolmogorov validation record (lower is better)")
ax.set_title("Kolmogorov: best operator forecasts get about halfway,\nbut not past persistence",
             loc="left", fontsize=11)
ax.grid(axis="x", color=GRID, lw=0.8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(out / "kolmogorov_operator_forecasts.png")
plt.close(fig)
print("saved", out)
