# The two mirror-image states of the Kolmogorov flow: python two_states.py low.npz snaps.mat outdir
# low.npz: Fourier coefficients of the vorticity for a few long waves, training runs and long runs of models; snaps.mat: four snapshots of the velocity
import sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
z, V, O = np.load(sys.argv[1]), loadmat(sys.argv[2])["V"], sys.argv[3]; MD = [tuple(m) for m in z["modes"]]; i, j = MD.index((1, -2)), MD.index((2, -1)); R = (1, 2, 10, 11, 12, 13, 14, 15); BLUE, ORANGE, RED = "#1f5fa8", "#c2660a", "#c0392b"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 300})
f = plt.figure(figsize=(7.2, 4.7), layout="constrained"); g = f.add_gridspec(2, 3, height_ratios=[1.25, 1]); T = 2 * np.pi
def vort(k):
    v = V[:, :, :, k].transpose(2, 1, 0).astype(float); F = np.fft.rfft2(v); K = np.fft.fftfreq(128, 1 / 128); return np.fft.irfft2(1j * np.arange(65) * F[1] - 1j * K[:, None] * F[0], s=(128, 128))
for c, (k, t) in enumerate(((0, "State A: wave (1, −2)"), (1, "State B: wave (2, −1)"))):
    a = f.add_subplot(g[0, c]); a.imshow(vort(k), origin="lower", cmap="RdBu_r", vmin=-12, vmax=12, extent=(0, T, 0, T), interpolation="bicubic"); a.set(title=t, xlabel="$x$", ylabel="$z$", xticks=[0, 3, 6], yticks=[0, 3, 6])
W = np.concatenate([z[f"w{r}"] for r in R]); a = f.add_subplot(g[0, 2]); a.hexbin(abs(W[:, i]), abs(W[:, j]), gridsize=45, bins="log", mincnt=1, cmap="Blues", linewidths=0)
q = z["w10"][3050:3250]; a.plot(abs(q[:, i]), abs(q[:, j]), color=RED, lw=.9); a.text(1.42, .52, "A", fontsize=11, weight="bold"); a.text(.5, 1.42, "B", fontsize=11, weight="bold"); a.set(title="Two states", xlabel="Size of wave (1, −2)", ylabel="Size of wave (2, −1)", box_aspect=1)
a = f.add_subplot(g[1, :]); w = z["w10"]; t = np.arange(len(w)) * .2; a.plot(t, abs(w[:, i]), color=BLUE, lw=.8, label="wave (1, −2)"); a.plot(t, abs(w[:, j]), color=ORANGE, lw=.8, ls=(0, (3, .8)), label="wave (2, −1)"); a.set(title="The flow switches between them (run 10)", xlabel="Time", ylabel="Size of the wave", xlim=(0, t[-1]), ylim=(0, 2.5)); a.legend(loc="upper right", ncols=2)
f.savefig(O + "/two_states.png")
