"""Draws one picture per model: one step on the same snapshot of hold-out run 8 as local_edmd_model.pdf, with what happens inside the model.
usage: python model_pictures.py older.h5 matlab.h5 nets.h5 folder [names]
older.h5: model_pictures_older.m, matlab.h5: model_pictures_157.m, nets.h5: model_pictures_nets.py. Vorticity is w_x - u_z, with the same colors in every flow."""
import glob
import sys

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

for f in glob.glob("/usr/share/**/lmroman10-regular.otf", recursive=True)[:1]: fm.fontManager.addfont(f); plt.rcParams["font.family"] = fm.FontProperties(fname=f).get_name()
plt.rcParams.update({"mathtext.fontset": "cm", "font.size": 9, "axes.titlesize": 10, "axes.linewidth": .8, "pdf.fonttype": 42})
OLD, MAT, NET, OUT = sys.argv[1:5]; ONLY = sys.argv[5:]


def get(file, name): return h5py.File(file)[name][()]                 # MATLAB's (x, z) arrays arrive as (z, x)
def rms(F): return max(float(np.sqrt((np.asarray(F) ** 2).mean())), 1e-12)


def vort(V):
    """vorticity w_x - u_z of a velocity (u, w), z, x"""
    n = V.shape[-1]; k = np.fft.fftfreq(n, 1 / n); k[n // 2] = 0; return np.fft.ifft2(1j * k[None] * np.fft.fft2(V[1].astype(float)) - 1j * k[:, None] * np.fft.fft2(V[0].astype(float))).real


class Fig:
    """a figure of 6.5 inches; places in inches from the lower left corner"""

    def __init__(self, height): self.W, self.H = 6.5, height; self.f = plt.figure(figsize=(6.5, height))

    def im(self, F, x, y, s, title=None, v=9, cmap="RdBu_r", under=None, h=None, vmin=None, z=1):
        a = self.f.add_axes([x / self.W, y / self.H, s / self.W, (h or s) / self.H], zorder=z); a.set_xticks([]); a.set_yticks([])
        a.imshow(F, origin="lower" if cmap != "K" else "upper", cmap="RdBu_r" if cmap == "K" else cmap, vmin=-v if vmin is None else vmin, vmax=v, interpolation="nearest", aspect="auto")
        if title: a.set_title(title, pad=4)
        if under: self.text(x + s / 2, y - .11, under)
        return a

    def pair(self, F0, F1, x, y, s, title):
        """the flow at the last two snapshots, the present one in front"""
        self.im(F0, x, y + .14, s, title); return self.im(F1, x + .14, y, s, z=2)

    def stack(self, L, x, y, s, gap, title=None, **k):
        """fields one below the other, centered at y"""
        n = len(L); top = y + (n * s + (n - 1) * gap) / 2
        for i, F in enumerate(L): self.im(F, x, top - (i + 1) * s - i * gap, s, title if i == 0 else None, **k)

    def matrix(self, M, x, y, s, title=None, h=None, q=99, **k): return self.im(M, x, y, s, title, v=np.percentile(np.abs(M), q), cmap="K", h=h, **k)
    def text(self, x, y, t, **k): self.f.text(x / self.W, y / self.H, t, **{**dict(ha="center", va="center"), **k})
    def box(self, x, y, w, h): self.f.add_artist(FancyBboxPatch((x / self.W, y / self.H), w / self.W, h / self.H, transform=self.f.transFigure, boxstyle="square,pad=0", fc="none", ec="0.45", lw=.8))

    def arrow(self, *p, dashed=False):
        """arrow through the places p"""
        P = [(a / self.W, b / self.H) for a, b in p]; ls = "--" if dashed else "-"
        if len(P) > 2: self.f.add_artist(Line2D(*zip(*P[:-1]), transform=self.f.transFigure, color="k", lw=1.1, ls=ls))
        self.f.add_artist(FancyArrowPatch(P[-2], P[-1], transform=self.f.transFigure, arrowstyle="-|>", mutation_scale=9, lw=1.1, color="k", shrinkA=0, shrinkB=0))

    def save(self, name): self.f.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight", pad_inches=.02, dpi=300); self.f.savefig(f"{OUT}/{name}.png", bbox_inches="tight", pad_inches=.02, dpi=170); plt.close(self.f); print(name)


NOW, NEXT = "Flow at $t_k$", "Forecast at $t_{k+1}$"


def halves(K, n):
    """the first n columns (state) and the others (features) of a matrix, each scaled by its own size"""
    K = K.copy(); p = lambda M: np.percentile(np.abs(M), 99); K[:, :n] /= p(K[:, :n]); K[:, n:] /= p(K[:, n:]); return K


def dictionary(name, modes, patterns, K, now, forecast, rank, kind, power=False, shown="part of $K$ shown"):
    """EDMD models: POD coordinates and features, the matrix K, the forecast"""
    g = Fig(2.55); y = 1.42; g.im(now, .02, y - .72, 1.44, NOW); g.box(1.86, .5, 1.62, 1.98); g.text(2.67, 2.36, "Dictionary of features")
    for j in range(3): g.im(modes[j], 1.93 + .5 * j, 1.54, .47, v=3.2 * rms(modes[j])); g.im(patterns[j], 1.93 + .5 * j, .58, .47, v=3.2 * rms(patterns[j]))
    g.text(2.67, 2.14, f"{rank} POD coordinates"); g.text(2.67, 1.17, kind)
    g.im(K, 3.84, y - .47, .94, "EDMD matrix $K$", v=1, cmap="K", under=shown); g.im(forecast, 5.06, y - .72, 1.44, NEXT)
    g.arrow((1.5, y), (1.83, y)); g.arrow((3.51, y), (3.8, y)); g.arrow((4.81, y), (5.03, y))
    if power: g.arrow((4.62, .74), (4.62, .36), (4.0, .36), (4.0, .74)); g.text(4.31, .24, "next step")
    else: g.arrow((5.78, .66), (5.78, .2), (2.67, .2), (2.67, .47)); g.text(4.2, .31, "next step")
    g.save(name)


def random():
    m = "edmd"; k = get(MAT, m + "/K").T; dictionary("random_model", get(MAT, m + "/modes"), get(MAT, m + "/patterns"), halves(k, 200), get(MAT, "now"), get(MAT, m + "/forecast"), 1000, "120,000 random features")


def learned(): dictionary("learned_model", get(OLD, "learned/modes"), get(OLD, "learned/patterns"), halves(get(OLD, "learned/K").T, 200), get(OLD, "now"), get(OLD, "learned/forecast"), 200, "100 learned features", True, "300 $\\times$ 300 numbers")


def stochastic():
    g = Fig(2.6); y = 1.2; o = lambda n: get(OLD, "stochastic/" + n); N, M1, M20 = o("noise"), o("members1"), o("members20")
    g.im(get(OLD, "now"), .02, y - .65, 1.3, NOW); g.im(halves(o("K").T, 200), 1.68, y - .42, .84, "EDMD step", v=1, cmap="K", under="part of $K$"); g.stack(N[:3], 2.98, y, .62, .07, "Random\npast error", v=3.2 * rms(N))
    g.stack(M1[:3], 4.05, y, .62, .07, "Members\nat $t_{k+1}$"); g.stack(M20[:3], 5.62, y, .62, .07, "Members\nat $t_{k+20}$")
    g.arrow((1.36, y), (1.65, y)); g.arrow((2.55, y), (2.93, y)); g.text(2.72, y + .13, "$+$"); g.arrow((3.65, y), (4.0, y)); g.arrow((4.72, y), (5.57, y)); g.text(5.14, y + .24, "repeat"); g.text(5.14, y + .11, "19 times"); g.save("stochastic_model")


def twoscale():
    g = Fig(2.95); y = 1.35; o = lambda n: get(MAT, "twoscale/" + n); L, S = 9, 3.2 * rms(o("nowS")); a, b = 1.62, .1
    g.pair(get(MAT, "before"), get(MAT, "now"), .02, y - .68, 1.2, "Flow at $t_{k-1}$ and $t_k$")
    g.im(o("nowL"), 1.86, a, 1.02, "Large scales", v=L); g.im(o("beforeS"), 1.8, b + .1, 1.02, "Small scales", v=S); g.im(o("nowS"), 1.9, b, 1.02, v=S, z=2)
    g.im(o("nextL"), 3.68, a, 1.02, "at $t_{k+1}$", v=L); g.im(o("nextS"), 3.68, b, 1.02, "at $t_{k+1}$", v=S); g.im(o("forecast"), 5.1, y - .68, 1.36, NEXT)
    g.arrow((1.42, y + .15), (1.82, a + .4)); g.arrow((1.42, y - .15), (1.76, b + .7)); g.arrow((2.92, a + .51), (3.64, a + .51)); g.text(3.28, a + .63, "EDMD"); g.arrow((2.96, b + .4), (3.64, b + .4)); g.text(3.3, b + .27, "linear")
    g.arrow((2.92, a + .15), (3.64, b + .85)); g.arrow((4.74, a + .4), (5.06, y + .2)); g.arrow((4.74, b + .6), (5.06, y - .2)); g.save("twoscale_model")


def localrandom():
    N64 = get(NET, "locala/now64"); w = vort(N64); F = get(NET, "locala/features"); fc = vort(get(NET, "locala/forecast")); now = get(MAT, "now"); x0, z0, m, up = 23, 43, 4, .56
    g = Fig(4.24); mid = 1.6; P = lambda x, y: (x, y + up); s = 1.5; h = .5
    a = g.im(w, .02, mid - s / 2 + up, s, NOW); d = g.im(fc, 4.97, mid - s / 2 + up, s, NEXT); a.add_patch(Rectangle((x0 - m - .5, z0 - m - .5), 2 * m + 1, 2 * m + 1, fill=False, ec="k", lw=1.1)); r = 2; d.add_patch(Rectangle((r * (x0 - m) - .5, r * (z0 - m) - .5), r * (2 * m + 1), r * (2 * m + 1), fill=False, ec="k", lw=1.1))
    b = g.im(w, 2.14, 1.86 + up, 1.27, "Around the point"); b.set_xlim(x0 - m - .5, x0 + m + .5); b.set_ylim(z0 - m - .5, z0 + m + .5); b.add_patch(Rectangle((x0 - 2.5, z0 - 2.5), 5, 5, fill=False, ec="k", lw=1.4, zorder=4)); b.plot(x0, z0, "o", ms=6, mfc="#FFD400", mec="k", zorder=7)
    k = np.arange(-2, 3); X, Z = np.meshgrid(x0 + k, z0 + k); b.quiver(X, Z, N64[0][Z, X], N64[1][Z, X], color="0.15", scale=22, width=.013, pivot="mid", zorder=3)
    g.box(2.05, -.19 + up, 1.45, 3.78); g.text(2.775, 3.5 + up, "Dictionary of features"); g.text(2.775, 1.76 + up, "40 POD coordinates"); g.text(2.775, 1.45 + up, "Random features", fontsize=10)
    for i in range(4): f = F[i] - F[i].mean(); g.im(f, 2.14 + .65 * (i % 2), .71 - .65 * (i // 2) + up, .62, v=3 * rms(f), cmap="Greys")
    g.text(2.775, -.07 + up, "4096 fields")
    q = np.fft.fft2(w); n = 64; t = np.arange(128) * 2 * np.pi / 128; X, Z = np.meshgrid(t, t)
    for i, (kz, kx) in enumerate(((1, 2), (4, 3), (6, -8))): g.im(np.cos(kx * X + kz * Z + np.angle(q[kz, kx])), 3.86, (2.02, 1.29, .56)[i] + up, .62, "EDMD matrix $K$:\none block per wave" if i == 0 else None, v=1.6, cmap="Greys")
    g.text(4.17, .39 + up, "$\\vdots$", fontsize=10); g.arrow(P(1.56, mid), P(2.03, mid)); g.arrow(P(3.52, mid), P(3.82, mid)); g.arrow(P(4.54, mid), P(4.92, mid)); g.arrow(P(5.72, mid - s / 2 - .05), P(5.72, -.44), P(2.775, -.44), P(2.775, -.2)); g.text(4.25, -.33 + up, "next pass (six in total)"); g.save("localrandom_model")


def operator():
    g = Fig(1.85); y = .8; A = get(OLD, "window/A").transpose(0, 2, 1); S = get(OLD, "window/snapshots"); v = np.percentile(np.abs(A[4][A[4] != 0]), 97)
    for i in range(4): g.im(S[1 + i], .02 + .1 * i, y - .55 + .1 * (3 - i), 1.05, z=i + 1)
    g.text(.7, 1.78, "Past snapshots", fontsize=10)
    for i in range(3): g.im(A[2 + i], 1.78 + .12 * i, y - .5 + .12 * (2 - i), .95, v=v, cmap="K", z=i + 1)
    g.text(2.38, 1.78, "Window operators", fontsize=10); g.text(2.42, y - .63, "$\\tilde{A}_{k-2},\\ \\tilde{A}_{k-1},\\ \\tilde{A}_k$"); g.im(A[4], 3.86, y - .5, .95, "Next operator", v=v, cmap="K"); g.text(4.33, y - .63, "$\\hat{A}_{k+1}$"); g.im(get(OLD, "window/forecast"), 5.24, y - .6, 1.2, NEXT)
    g.arrow((1.42, y), (1.74, y)); g.arrow((3.02, y), (3.82, y)); g.text(3.42, y + .24, "keep the last"); g.text(3.42, y + .11, "or network"); g.arrow((4.85, y), (5.2, y)); g.text(5.02, y + .12, "$\\times\\,\\mathbf{z}_k$"); g.save("operator_model")


def snapshot():
    g = Fig(1.85); y = .8; S = get(OLD, "window/snapshots200"); A = get(OLD, "snapshot/A").T; v = np.percentile(np.abs(A[A != 0]), 97)
    for i in range(5): g.im(S[i], .02 + .08 * i, y - .55 + .08 * (4 - i), 1.05, z=i + 1)
    g.text(.7, 1.78, "Last five snapshots", fontsize=10); g.im(get(OLD, "snapshot/next"), 2.02, y - .55, 1.1, "Predicted snapshot"); g.im(A, 3.76, y - .5, 1.0, "Refitted operator", v=v, cmap="K"); g.text(4.26, y - .63, "$\\hat{A}_{k+1}$"); g.im(get(OLD, "snapshot/forecast"), 5.24, y - .6, 1.2, NEXT)
    g.arrow((1.43, y), (1.98, y)); g.text(1.7, y + .12, "network"); g.arrow((3.16, y), (3.72, y)); g.text(3.44, y + .24, "add to"); g.text(3.44, y + .11, "window"); g.arrow((4.8, y), (5.2, y)); g.text(5.0, y + .12, "$\\times\\,\\mathbf{z}_k$"); g.save("snapshot_model")


def reservoir():
    g = Fig(2.55); y = 1.42; o = lambda n: get(MAT, "reservoir/" + n); M = get(MAT, "edmd/modes"); g.im(get(MAT, "now"), .02, y - .72, 1.44, NOW); g.box(1.86, .5, 1.62, 1.98); g.text(2.67, 2.36, "Inputs of the fit")
    for j in range(3): g.im(M[j], 1.93 + .5 * j, 1.54, .47, v=3.2 * rms(M[j]))
    g.text(2.67, 2.14, "1000 POD coordinates"); g.text(2.67, 1.17, "160,000 nodes"); g.im(o("nodes").ravel()[:16 * 50].reshape(16, 50), 1.93, .58, 1.47, h=.47, v=1, cmap="Greys")
    g.im(halves(o("K").T, 200), 3.84, y - .47, .94, "Matrix $K$", v=1, cmap="K", under="part of $K$ shown"); g.im(o("forecast"), 5.06, y - .72, 1.44, NEXT)
    g.arrow((1.5, y), (1.83, y)); g.arrow((3.51, y), (3.8, y)); g.arrow((4.81, y), (5.03, y)); g.arrow((5.78, .66), (5.78, .2), (2.67, .2), (2.67, .47)); g.text(4.2, .31, "next step"); g.save("reservoir_model")


def fno():
    g = Fig(2.4); y = 1.2; g.pair(get(MAT, "before"), get(MAT, "now"), .02, y - .6, 1.06, "Flow at $t_{k-1}$ and $t_k$"); g.box(1.6, .22, 2.24, 2.08); g.text(2.72, 2.18, "Four Fourier layers")
    for l in range(4):
        a, b = get(MAT, f"fno/spectral{l + 1}")[0], get(MAT, f"fno/layer{l + 1}")[0]; x = 1.67 + .53 * l; g.im(a - a.mean(), x, 1.42, .5, v=3 * rms(a - a.mean()), cmap="Greys"); g.im(b - b.mean(), x, .55, .5, v=3 * rms(b - b.mean()), cmap="Greys"); g.text(x + .25, .4, str(l + 1))
    g.text(2.72, 2.02, "Low wavenumbers"); g.text(2.72, 1.18, "Output of the layer"); c = get(MAT, "fno/change"); g.im(c, 4.2, y - .4, .84, "Change", v=3.2 * rms(c)); g.im(get(MAT, "fno/forecast"), 5.36, y - .56, 1.12, NEXT)
    g.arrow((1.26, y), (1.57, y)); g.arrow((3.87, y), (4.16, y)); g.arrow((5.07, y), (5.32, y)); g.text(4.62, y - .52, "$+$ flow at $t_k$"); g.save("fno_model")


def unet():
    g = Fig(3.0); y = 1.45; S = (.8, .6, .44, .3); Y = (1.98, 1.24, .68, .26); g.pair(get(MAT, "before"), get(MAT, "now"), .02, y - .6, 1.06, "Flow at $t_{k-1}$ and $t_k$"); g.box(1.6, .1, 2.36, 2.8); xl, xr = 2.12, 3.44
    for d in range(4):
        for name, x in (("down", xl), ("up", xr)):
            h = get(NET, f"unet/{name}{d}")[0]; h = h - h.mean(); g.im(h, x - S[d] / 2, Y[d], S[d], v=3 * rms(h), cmap="Greys")
        c = Y[d] + S[d] / 2; g.arrow((xl + S[d] / 2 + .04, c), (xr - S[d] / 2 - .04, c)); g.text(2.78, c + .1, f"${128 >> d}^2$")
        if d < 3: g.arrow((xl, Y[d] - .02), (xl, Y[d + 1] + S[d + 1] + .02)); g.arrow((xr, Y[d + 1] + S[d + 1] + .02), (xr, Y[d] - .02))
    f = vort(get(NET, "unet/forecast")); c = f - get(MAT, "now"); g.im(c, 4.28, y - .4, .8, "Change", v=3.2 * rms(c)); g.im(f, 5.38, y - .55, 1.1, NEXT)
    g.arrow((1.26, y), (1.57, y)); g.arrow((3.99, y), (4.24, y)); g.arrow((5.11, y), (5.34, y)); g.text(4.68, y - .52, "$+$ flow at $t_k$"); g.save("unet_model")


def diffusion():
    g = Fig(3.25); sg = get(NET, "diffusion/sigma"); X = get(NET, "diffusion/x"); ch = vort(get(NET, "diffusion/change")); pick = [0] + [int(np.abs(np.log(sg) - np.log(t)).argmin()) for t in (.7, .2)]; s = 1.2; y = 1.8; xs = [.02 + 1.75 * i for i in range(4)]
    for i, k in enumerate(pick): F = vort(X[k]); g.im(F, xs[i], y, s, "Random noise" if i == 0 else f"After {k} steps", v=3.2 * rms(F))
    g.im(ch, xs[3], y, s, f"Change (after {len(sg)})", v=3.2 * rms(ch)); q = [x + s + .275 for x in xs[:3]]
    for i in range(3): g.arrow((xs[i] + s + .04, y + s / 2), (xs[i + 1] - .04, y + s / 2)); g.text(q[i], y + s / 2 + .12, "U-Net"); g.arrow((1.18, .62), (1.495, .62), (1.495, 1.55), (q[i], 1.55), (q[i], y + s / 2 - .07)) if i else g.arrow((1.495, .62), (1.495, y + s / 2 - .07))
    g.pair(get(MAT, "before"), get(MAT, "now"), .02, .02, 1.04, "Flow at $t_{k-1}$ and $t_k$"); g.im(vort(get(NET, "diffusion/samples")[0]), xs[3], .02, s, NEXT); g.text(3.3, 1.0, "The U-Net sees both snapshots"); g.text(3.3, .86, "in every step.")
    g.arrow((xs[3] + s - .1, y - .04), (xs[3] + s - .1, 1.46)); g.text(xs[3] + .5, 1.62, "$+$ flow at $t_k$"); g.save("diffusion_model")


if __name__ == "__main__":
    for n in ONLY or ["random", "learned", "stochastic", "twoscale", "localrandom", "operator", "snapshot", "fno", "reservoir", "diffusion", "unet"]: globals()[n]()
