"""Draws koopman_toy.pdf: DMD and EDMD on the map x1' = 0.9 x1, x2' = 0.5 x2 + x1^2, which is linear in x1, x2 and x1^2.
usage: python koopman_toy.py out.pdf
Both matrices are fitted by least squares to the same data: 60 random starts, 25 steps each."""
import sys, glob, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
for f in glob.glob("/usr/share/**/lmroman10-regular.otf", recursive=True)[:1]: fm.fontManager.addfont(f); plt.rcParams["font.family"] = fm.FontProperties(fname=f).get_name()
plt.rcParams.update({"mathtext.fontset": "cm", "font.size": 9, "axes.titlesize": 10, "axes.linewidth": .8, "pdf.fonttype": 42})

rng = np.random.default_rng(1); step = lambda x: np.array([.9*x[0], .5*x[1]+x[0]**2]); psi = lambda x: np.array([x[0], x[1], x[0]**2]); X, Y = [], []
for i in range(60):
    x = 2*rng.random(2)-1
    for t in range(25): X.append(x); x = step(x); Y.append(x)
X, Y = np.array(X).T, np.array(Y).T; A = Y@np.linalg.pinv(X); K = psi(Y)@np.linalg.pinv(psi(X))
assert abs(K-[[.9, 0, 0], [0, .5, 1], [0, 0, .81]]).max() < 1e-12
start = np.array([.9, -.6]); path, dmd, edmd = [start], [start], [psi(start)]
for t in range(15): path.append(step(path[-1])); dmd.append(A@dmd[-1]); edmd.append(K@edmd[-1])
path, dmd, edmd = map(np.array, (path, dmd, edmd)); assert abs(edmd[:, :2]-path).max() < 1e-12
eig = lambda M: ", ".join(f"{v:.2g}" for v in sorted(np.linalg.eigvals(M).real, reverse=True))
print("A =", A.round(4).tolist(), " eigenvalues of A:", np.linalg.eigvals(A).round(4), " of K:", np.linalg.eigvals(K).round(4))

L = 1.15; g = np.linspace(-L, L, 301); X1, X2 = np.meshgrid(g, g)                       # the state plane
W, H = 6.5, 3.95; fig = plt.figure(figsize=(W, H)); P = lambda x, y: (x/W, y/H); s, f, m = 1.32, .5, .84; top, low = 2.93, .98
def im(F, x, y, s, title=None, v=1.5):
    a = fig.add_axes([x/W, y/H, s/W, s/H]); a.set_xticks([]); a.set_yticks([]); a.imshow(F, origin="lower", extent=(-L, L, -L, L), cmap="RdBu_r", vmin=-v, vmax=v, interpolation="bilinear")
    if title: a.set_title(title, pad=4)
    return a
def text(x, y, t, **k): fig.text(*P(x, y), t, **{**dict(ha="center", va="center"), **k})
def box(x, y, w, h): fig.add_artist(FancyBboxPatch(P(x, y), w/W, h/H, transform=fig.transFigure, boxstyle="square,pad=0", fc="none", ec="0.45", lw=.8))
def arrow(*p):
    q = [P(*c) for c in p]
    if len(q) > 2: fig.add_artist(Line2D(*zip(*q[:-1]), transform=fig.transFigure, color="k", lw=1.1, solid_joinstyle="miter"))
    fig.add_artist(FancyArrowPatch(q[-2], q[-1], transform=fig.transFigure, arrowstyle="-|>", mutation_scale=9, lw=1.1, color="k", shrinkA=0, shrinkB=0))
def matrix(M, x, y, title):
    n = len(M); a = fig.add_axes([x/W, y/H, m/W, m/H]); a.set_xticks([]); a.set_yticks([]); a.imshow(M, cmap="RdBu_r", vmin=-1.7, vmax=1.7); a.set_title(title, pad=4)
    for i in range(n):
        for j in range(n): a.text(j, i, f"{M[i, j]:.2g}" if abs(M[i, j]) > 5e-3 else "0", ha="center", va="center")
    text(x+m/2, y-.13, "eigenvalues"); text(x+m/2, y-.29, eig(M))
def state(a, x0): a.plot(*x0, "o", ms=6, mfc="#FFD400", mec="k", zorder=7)

mid = (top+low)/2; a = im(X2, .2, mid-s/2, s, "State $\\mathbf{x}_k$"); state(a, start); a.set_xlabel("$x_1$", labelpad=2); a.set_ylabel("$x_2$", labelpad=2)
bx, bw = 1.98, 1.78; fx = [bx+.09+(f+.05)*j for j in range(3)]
for y, name, F, names in ((top, "EDMD: dictionary", (X1, X2, X1**2), ("$x_1$", "$x_2$", "$x_1^2$")), (low, "DMD: only the state", (X1, X2), ("$x_1$", "$x_2$"))):
    box(bx, y-.56, bw, 1.12); text(bx+bw/2, y+.42, name); off = (3-len(F))*(f+.05)/2
    for x, G, t in zip(fx, F, names): im(G, x+off, y-.24, f); text(x+off+f/2, y-.39, t)
    arrow((1.55, mid), (1.76, mid), (1.76, y), (bx-.03, y)); arrow((bx+bw+.03, y), (4.05, y)); arrow((4.97, y), (5.13, y))
matrix(K, 4.09, top-m/2, "EDMD matrix $K$"); matrix(A, 4.09, low-m/2, "DMD matrix $A$")
for y, M, d, name in ((top, K@np.array([X1, X2, X1**2]).reshape(3, -1), edmd, "EDMD forecast"), (low, A@np.array([X1, X2]).reshape(2, -1), dmd, "DMD forecast")):
    a = im(M[1].reshape(X1.shape), 5.16, y-s/2, s, name); a.plot(*path.T, color="k", lw=1.6, zorder=4); a.plot(*d[1:, :2].T, "o", ms=3.6, mfc="w", mec="k", mew=.8, zorder=5); state(a, start)
if __name__ == "__main__": fig.savefig(sys.argv[1], bbox_inches="tight", pad_inches=.02, dpi=300)
