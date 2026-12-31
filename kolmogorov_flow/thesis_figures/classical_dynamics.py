# Classical pictures of the Kolmogorov flow: python classical_dynamics.py series.npz more.npz outdir
# series.npz: energy and enstrophy per unit area of the training runs; more.npz: first POD coordinates and long runs of the models (Code 157e, run 35)
import sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from stripe_stability import growth
S, M, O = np.load(sys.argv[1]), np.load(sys.argv[2]), sys.argv[3]; R = (1, 2, 10, 11, 12, 13, 14, 15); BLUE, RED, GREY, ORANGE = "#1f5fa8", "#c0392b", "#6b6b6b", "#b35c00"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 300})
E, Z = (np.concatenate([S[f"{k}{r}"] for r in R]) for k in "EZ"); per = 2 * 256 ** 2; long = lambda m: (M[f"free_{m}_energy"] / per, M[f"free_{m}_enstrophy"] / per)
fig = lambda n, h, w=7.2, **k: plt.subplots(1, n, figsize=(w, h), layout="constrained", **k)

f, ax = fig(3, 2.7, sharex=True, sharey=True)
for a, m, t in zip(ax, ("local_b", "local_a", "unet"), ("Local EDMD, carried vorticity", "Local EDMD, random features", "U-Net")):
    H = a.hexbin(E, Z, gridsize=45, bins="log", mincnt=1, cmap="Greys", linewidths=0, extent=(.45, 2.3, 4, 27)); a.plot(*long(m), ".", ms=2, color=RED, mew=0, alpha=.6); a.set(title=t, xlabel="Energy", xlim=(.45, 2.3), ylim=(4, 27))
ax[0].set_ylabel("Enstrophy"); ax[0].plot([], [], "s", color="#777777", label="true flow"); ax[0].plot([], [], ".", color=RED, label="long run of the model"); ax[0].legend(loc="upper left", handletextpad=.2); f.savefig(O + "/phase_energy_enstrophy.png"); plt.close(f)

f, ax = fig(3, 2.6); X = np.concatenate([M[f"X{r}"] for r in (1, 2, 10)]); P = M["X1"][300:501]
for a, (i, j) in zip(ax[:2], ((0, 1), (0, 2))):
    H = a.hexbin(X[:, i], X[:, j], gridsize=45, bins="log", mincnt=1, cmap="Blues", linewidths=0); a.plot(P[:, i], P[:, j], color=RED, lw=.9); a.set(xlabel=f"POD coordinate {i + 1}", ylabel=f"POD coordinate {j + 1}")
ax[0].set_title("Phase portrait"); ax[1].set_title("Another view"); c = []
for r in (1, 2, 10): x = M[f"X{r}"]; k = np.flatnonzero((x[:-1, 0] < 0) & (x[1:, 0] >= 0)); t = -x[k, 0] / (x[k + 1, 0] - x[k, 0]); c.append(x[k, 1:3] + t[:, None] * (x[k + 1, 1:3] - x[k, 1:3]))
c = np.concatenate(c); ax[2].plot(c[:, 0], c[:, 1], ".", ms=3, color=BLUE, mew=0, alpha=.7); ax[2].set(title="Poincaré section", xlabel="POD coordinate 2", ylabel="POD coordinate 3"); f.savefig(O + "/phase_pod.png"); plt.close(f); print("crossings", len(c))

f, ax = plt.subplots(1, 3, figsize=(7.2, 2.5), layout="constrained", width_ratios=[1.7, 1, 1]); e = long("local_b")[0]; t = np.arange(1000) * .2
ax[0].plot(t, S["E1"][:1000], color="black", lw=.8, label="true flow"); ax[0].plot(t, e[:1000], color=RED, lw=.8, label="local EDMD"); ax[0].set(title="Energy over time", xlabel="Time", ylabel="Energy", ylim=(.5, 2.35)); ax[0].legend(loc="upper left", ncols=2, handlelength=1.2)
b = np.linspace(.5, 2, 41); ax[1].hist(E, b, density=True, histtype="step", color="black"); ax[1].hist(e, b, density=True, histtype="step", color=RED); ax[1].set(title="How often", xlabel="Energy", ylabel="Density")
def ac(x, n=60): x = x - x.mean(); return np.array([np.mean(x[:len(x) - k] * x[k:]) for k in range(n)]) / x.var()
ax[2].axhline(0, color=GREY, lw=.6); ax[2].plot(np.arange(60) * .2, np.mean([ac(S[f"E{r}"]) for r in R], 0), color="black"); ax[2].plot(np.arange(60) * .2, ac(e), color=RED); ax[2].set(title="Memory of the energy", xlabel="Time apart", ylabel="Correlation"); f.savefig(O + "/energy_statistics.png"); plt.close(f)
print("energy mean and spread, true and local EDMD", E.mean(), E.std(), e.mean(), e.std())

f, ax = plt.subplots(1, 3, figsize=(7.2, 2.45), layout="constrained", width_ratios=[1.25, 1, 1]); A = np.sqrt(2.5); s = np.linspace(.02, 1.2, 60); g = [growth(q * A, N=10)[0] for q in s]; y = np.array([v[0] for v in g]); crit = np.interp(0, y, s)
ax[0].axhline(0, color=GREY, lw=.6); ax[0].plot(s, y, color=BLUE); ax[0].plot(1, growth(A)[0][0], "o", color=RED, ms=5); ax[0].annotate("this flow", (1, growth(A)[0][0]), (.55, .38), color=RED, arrowprops=dict(arrowstyle="-", color=RED, lw=.7)); ax[0].set(title="Growth of a disturbance", xlabel="Strength of the stripes / this flow", ylabel="Growth rate")
n = np.arange(192) * 2 * np.pi / 192; zz, xx = np.meshgrid(n, n, indexing="ij"); w0 = 2 * A * np.cos(2 * xx + 2 * zz); b = growth(A)[0]; d = sum(v * np.exp(1j * (m[0] * xx + m[1] * zz)) for m, v in zip(b[3], b[4])).real; d *= .5 * abs(w0).max() / abs(d).max()
for a, w, t in ((ax[1], w0, "Stripes"), (ax[2], w0 + d, "Stripes and disturbance")): a.imshow(w, origin="lower", cmap="RdBu_r", extent=(0, 2 * np.pi, 0, 2 * np.pi), vmin=-4.5, vmax=4.5); a.set(title=t, xlabel="$x$", ylabel="$z$", xticks=[0, 3, 6], yticks=[0, 3, 6])
f.savefig(O + "/stripe_stability.png"); print("growth", b[0], b[2], "critical strength", crit, "doubling time", np.log(2) / b[0])
