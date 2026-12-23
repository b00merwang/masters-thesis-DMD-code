import numpy as np, scipy.io as sio, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

m = sio.loadmat("phase_portraits.mat")
P3, xb = m["P3"], m["xb"].ravel(); i1, i2 = int(m["i1"].item()) - 1, int(m["i2"].item()) - 1
O = m["O"].ravel() - 1; F1, F2, D, d1 = m["F1"], m["F2"], m["D"], m["d1"]
TXT, TXT2, GRID, GRY = "#191919", "#666666", "#e6e6e6", "#cfcfcf"
cols = ["#257de0", "#f47230", "#00b894"]
names = ["EDMD, random features", "EDMD with NN", "Snapshot NN"]
plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.edgecolor": TXT2, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
pl = lambda X: (X[i1], X[i2])
cx, cy = xb[i1], xb[i2]

# Fig P1: 20-step forecasts, rows = models, columns = starts, zoomed
fig, axs = plt.subplots(3, 4, figsize=(13, 9.2))
for j, o in enumerate(O):
    T = P3[:, o:o + 21]
    for k in range(3):
        ax = axs[k, j]; X = F1[k, j]
        fx = np.r_[P3[0, o], X[i1]]; fy = np.r_[P3[1, o], X[i2]]
        allx, ally = np.r_[T[0], fx], np.r_[T[1], fy]; pad = 0.15 * max(np.ptp(allx), np.ptp(ally))
        ax.scatter(P3[0], P3[1], s=3, color=GRY, lw=0)
        ax.plot(T[0], T[1], color=TXT, lw=1.6, label="true path")
        ax.plot(fx, fy, color=cols[k], lw=2.4, label="forecast")
        ax.plot(T[0, -1], T[1, -1], "s", color=TXT, ms=6); ax.plot(fx[-1], fy[-1], "s", color=cols[k], ms=7)
        ax.plot(P3[0, o], P3[1, o], "o", mfc="white", mec=TXT, ms=7)
        ax.set_xlim(allx.min() - pad, allx.max() + pad); ax.set_ylim(ally.min() - pad, ally.max() + pad)
        if k == 0: ax.set_title(f"start at t = {0.2 * o:.0f}", fontsize=10, color=TXT)
        if j == 0: ax.set_ylabel(f"{names[k]}\n\ncoordinate {i2 + 1}", color=TXT)
        if k == 2: ax.set_xlabel(f"POD coordinate {i1 + 1}", color=TXT)
fig.suptitle("Run 3: 20-step forecasts (4 time units) in the plane of the two most energetic POD coordinates\n"
             "black: true path; colour: forecast; circle: start; squares: end after 4 time units; grey: all run-3 states",
             fontsize=10.5, color=TXT)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig("phase_forecasts_20step.pdf"); fig.savefig("phase_forecasts_20step.png", dpi=180)

# Fig P2: 250-step rollouts
o = 2010; T = P3[:, o:o + 251]
fig, axs = plt.subplots(1, 3, figsize=(13, 4.6), sharex=True, sharey=True)
for k, ax in enumerate(axs):
    X = F2[k, 0]
    ax.scatter(P3[0], P3[1], s=3, color=GRY, lw=0)
    ax.plot(T[0], T[1], color=TXT, lw=1.0, label="true path")
    ax.plot(np.r_[P3[0, o], X[i1]], np.r_[P3[1, o], X[i2]], color=cols[k], lw=2.4, label=names[k])
    ax.plot(P3[0, o], P3[1, o], "o", mfc="white", mec=TXT, ms=7)
    ax.plot(cx, cy, "+", color=TXT, ms=12, mew=1.8)
    ax.annotate("mean state", (cx, cy), textcoords="offset points", xytext=(-30, 10), fontsize=8.5, color=TXT2)
    ax.set_title(names[k], fontsize=10, color=TXT); ax.set_xlabel(f"POD coordinate {i1 + 1}", color=TXT)
axs[0].set_ylabel(f"POD coordinate {i2 + 1}", color=TXT)
fig.suptitle("Run 3: free rollout of 250 steps (50 time units) from t = 402. Black: true path; colour: model",
             fontsize=10.5, color=TXT)
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig("phase_rollouts_250step.pdf"); fig.savefig("phase_rollouts_250step.png", dpi=180)

# Fig P3: distance from mean
tt = 0.2 * np.arange(1, 251)
fig, axs = plt.subplots(1, 2, figsize=(12, 4.0), sharey=True)
for ax, Y, ttl in [(axs[0], d1, "one start (t = 402)"), (axs[1], D.mean(axis=2), "average over 20 starts")]:
    ax.plot(tt, Y[3], color=TXT, lw=1.5, label="true")
    for k in range(3): ax.plot(tt, Y[k], color=cols[k], lw=2, label=names[k])
    ax.axvline(4, color=TXT2, lw=0.8, ls=":")
    if ax is axs[0]: ax.text(4.6, 70, "end of the\n20-step\ntraining horizon", fontsize=8, color=TXT2)
    ax.set_title(ttl, fontsize=10, color=TXT); ax.set_xlabel("forecast time (time units)", color=TXT)
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True); ax.set_ylim(50, 410)
axs[0].set_ylabel(r"distance from mean state  $\|\tilde x-\bar x\|$", color=TXT)
axs[1].legend(loc="center right", fontsize=9)
fig.suptitle("Run 3: all three forecasts relax towards the mean state; the true flow keeps its distance", fontsize=10.5, color=TXT)
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig("phase_distance_from_mean.pdf"); fig.savefig("phase_distance_from_mean.png", dpi=180)
print("ok")
