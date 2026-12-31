# Return maps: Lorenz system (cobweb) and Kolmogorov flow (energy peaks), and energy against enstrophy. python return_map.py series.npz out.png
# series.npz: energy E<run> and enstrophy Z<run> per unit area at every save (0.2 time units) of the training runs
import sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import find_peaks
S = np.load(sys.argv[1]); R = (1, 2, 10, 11, 12, 13, 14, 15); BLUE, RED, GREY = "#1f5fa8", "#c0392b", "#6b6b6b"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
s = solve_ivp(lambda t, y: [10 * (y[1] - y[0]), y[0] * (28 - y[2]) - y[1], y[0] * y[1] - 8 / 3 * y[2]], (0, 900), [1, 1, 20], t_eval=np.arange(50, 900, .005), rtol=1e-9, atol=1e-9); z = s.y[2]
p = find_peaks(z)[0]; c = z[p] - (z[p + 1] - z[p - 1]) ** 2 / (8 * (z[p + 1] - 2 * z[p] + z[p - 1])); a, b = c[:-1], c[1:]          # height of the parabola through three points
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.75), layout="constrained")
ax[0].plot([a.min(), a.max()], [a.min(), a.max()], color=GREY, lw=.8, ls="--"); ax[0].plot(a, b, ".", ms=2, color=BLUE, mew=0); m = c[40:49]; X, Y = [m[0]], [a.min()]
for u, v in zip(m[:-1], m[1:]): X += [u, v]; Y += [v, v]
ax[0].plot(X, Y, color=RED, lw=.9); ax[0].set(title="Lorenz system: a curve", xlabel="Peak of $z$", ylabel="Next peak of $z$")
A, B = [], []
for r in R: x = S[f"E{r}"]; q = find_peaks(x)[0]; A.append(x[q[:-1]]); B.append(x[q[1:]])
A, B = np.concatenate(A), np.concatenate(B); l = [min(A.min(), B.min()), max(A.max(), B.max())]
ax[1].plot(l, l, color=GREY, lw=.8, ls="--"); ax[1].plot(A, B, ".", ms=2, color=BLUE, mew=0, alpha=.6); ax[1].set(title="Kolmogorov flow: a cloud", xlabel="Peak of the energy", ylabel="Next peak of the energy")
E, Z = (np.concatenate([S[f"{k}{r}"] for r in R]) for k in "EZ"); H = ax[2].hexbin(E, Z, gridsize=45, bins="log", mincnt=1, cmap="Blues", linewidths=0); ax[2].plot(S["E1"][300:501], S["Z1"][300:501], color=RED, lw=.9)
ax[2].set(title="Energy against enstrophy", xlabel="Energy", ylabel="Enstrophy"); fig.colorbar(H, ax=ax[2], label="Snapshots", pad=.02)
fig.savefig(sys.argv[2], dpi=300); print(len(A), "peaks; correlation", np.corrcoef(A, B)[0, 1], np.corrcoef(a, b)[0, 1])
