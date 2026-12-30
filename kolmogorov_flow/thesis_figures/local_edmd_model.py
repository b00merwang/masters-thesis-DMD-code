"""Draws local_edmd_model.pdf: one step of the local EDMD with carried vorticity on a save of hold-out run 8.
usage: python local_edmd_model.py snap.h5 pic_step.h5 out.pdf
snap.h5: V, velocity (save, (u, w), z, x) at three saves in a row on the 128 x 128 grid.
pic_step.h5: now, pred, next, the state q as a field; pred is LocalEDMD.step(q[1], q[0], 3) of long_159/b-12-3-0-2-128_s1.pt (three passes)."""
import sys, glob, numpy as np, h5py, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Rectangle, FancyArrowPatch, FancyBboxPatch
from matplotlib.lines import Line2D
from scipy.ndimage import map_coordinates, spline_filter
for f in glob.glob("/usr/share/**/lmroman10-regular.otf", recursive=True)[:1]: fm.fontManager.addfont(f); plt.rcParams["font.family"] = fm.FontProperties(fname=f).get_name()
plt.rcParams.update({"mathtext.fontset": "cm", "font.size": 9, "axes.titlesize": 10, "axes.linewidth": .8, "pdf.fonttype": 42})
V = h5py.File(sys.argv[1])["V"][()].astype(float); H = h5py.File(sys.argv[2])
n = 128; dx = 2*np.pi/n; k = np.fft.fftfreq(n, 1/n); KZ, KX = np.meshgrid(k, k, indexing="ij"); K = np.hypot(KX, KZ)
Wn, Wp = (np.fft.ifft2(-K*np.fft.fft2(H[s][()].astype(float))).real for s in ("now", "pred"))   # vorticity w_x - u_z
Wb = np.fft.ifft2(1j*KX*np.fft.fft2(V[0, 1]) - 1j*KZ*np.fft.fft2(V[0, 0])).real           # the save before
S = [[spline_filter(V[j, c], order=3, mode="grid-wrap") for c in (1, 0)] for j in (0, 1)]
at = lambda F, q: map_coordinates(F, q, order=3, mode="grid-wrap", prefilter=False)
def path(p, steps=20):
    """the path that ends at p one save later, followed back in the velocity extrapolated from the last two saves (pass 1)"""
    p = np.array(p, float); out = [p.copy()]; h = .2/steps; d = 1/steps
    f = lambda q, s: np.stack([at(S[1][c], q)*(1+s) - at(S[0][c], q)*s for c in (0, 1)])/dx
    for i in range(steps):
        s = 1 - i/steps; a = f(p, s); b = f(p-h/2*a, s-d/2); c = f(p-h/2*b, s-d/2); e = f(p-h*c, s-d); p = p - h/6*(a+2*b+2*c+e); out.append(p.copy())
    return np.array(out)
z0, x0, m = 86, 47, 8; T = path([[z0], [x0]])[:, :, 0]
FW, FH, up = 6.5, 4.24, .56; fig = plt.figure(figsize=(FW, FH)); ax = lambda x, y, s: fig.add_axes([x/FW, (y+up)/FH, s/FW, s/FH])
s, z, w, mid, wx = 1.5, 1.27, .62, 1.6, 3.86
a0 = ax(.02, mid-s/2+.14, s); a = ax(.16, mid-s/2, s); b = ax(2.14, 1.86, z); c = ax(2.14, .05, z); d = ax(4.97, mid-s/2, s); q = [ax(wx, y, w) for y in (2.02, 1.29, .56)]
for t, u in ((a0, Wb), (a, Wn), (b, Wn), (c, Wn), (d, Wp)): t.imshow(u, origin="lower", cmap="RdBu_r", vmin=-9, vmax=9, interpolation="nearest")
for t in (a0, a, b, c, d, *q): t.set_xticks([]); t.set_yticks([])
for t, name in ((a0, "Flow at $t_{k-1}$ and $t_k$"), (b, "Along the flow"), (c, "Around the point"), (d, "Forecast at $t_{k+1}$"), (q[0], "EDMD matrix $K$:\none block per wave")): t.set_title(name)
for t in (a, d): t.add_patch(Rectangle((x0-m-.5, z0-m-.5), 2*m+1, 2*m+1, fill=False, ec="k", lw=1.1))
for t in (b, c): t.set_xlim(x0-m-.5, x0+m+.5); t.set_ylim(z0-m-.5, z0+m+.5); t.plot(x0, z0, "o", ms=6, mfc="#FFD400", mec="k", zorder=7)
b.plot(T[:, 1], T[:, 0], color="k", lw=1.8, zorder=5); b.plot(T[-1, 1], T[-1, 0], "s", ms=5.5, mfc="w", mec="k", zorder=6)
b.text(T[-1, 1]-.3, T[-1, 0]+1.2, "$t_k$", ha="center", va="bottom"); b.text(x0, z0+1.2, "$t_{k+1}$", ha="center", va="bottom")
g = np.arange(-6, 7, 2); GX, GZ = np.meshgrid(x0+g, z0+g)
c.quiver(GX, GZ, V[1, 0][GZ, GX], V[1, 1][GZ, GX], color="0.15", scale=30, width=.011, pivot="mid", zorder=3)
c.add_patch(Rectangle((x0-6.5, z0-6.5), 13, 13, fill=False, ec="k", lw=1.4, zorder=4))
F = np.fft.fft2(Wn); XX, ZZ = np.meshgrid(np.arange(n)*dx, np.arange(n)*dx)
for t, (kz, kx) in zip(q, ((1, 2), (4, 3), (6, -8))): t.imshow(np.cos(kx*XX+kz*ZZ+np.angle(F[kz, kx])), origin="lower", cmap="Greys", vmin=-1.6, vmax=1.6)
fig.text((wx+w/2)/FW, (.39+up)/FH, "$\\vdots$", ha="center", va="center", fontsize=10)
fig.add_artist(FancyBboxPatch((2.05/FW, (-.19+up)/FH), 1.45/FW, 3.78/FH, transform=fig.transFigure, boxstyle="square,pad=0", fc="none", ec="0.45", lw=.8))
P = lambda x, y: (x/FW, (y+up)/FH)
for p, r in (((1.72, mid), (2.03, mid)), ((3.52, mid), (3.82, mid)), ((4.54, mid), (4.92, mid))):
    fig.add_artist(FancyArrowPatch(P(*p), P(*r), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=9, lw=1.1, color="k", shrinkA=0, shrinkB=0))
fig.text(*P(2.775, 3.5), "Dictionary of features", ha="center", va="center")
fig.text(*P(2.775, 1.76), "values of $\\omega$, $q$ and $\\psi$", ha="center", va="center"); fig.text(*P(2.775, -.07), "12 POD coordinates", ha="center", va="center")
x1, x2, y = 2.775, 4.97+s/2, -.44                                    # the loop of the passes
fig.add_artist(Line2D(*zip(P(x2, mid-s/2-.05), P(x2, y), P(x1, y)), transform=fig.transFigure, color="k", lw=1.1))
fig.add_artist(FancyArrowPatch(P(x1, y), P(x1, -.2), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=9, lw=1.1, color="k", shrinkA=0, shrinkB=0))
fig.text(*P((x1+x2)/2, y+.05), "next pass (three in total)", ha="center", va="bottom")
fig.savefig(sys.argv[3], bbox_inches="tight", pad_inches=.02, dpi=300)
