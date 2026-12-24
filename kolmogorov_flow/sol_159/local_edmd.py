"""The local EDMD of Code 159 (protocols/PROTOCOL_159_local_edmd.md): observables, fits and forecasts.

State        q^(k), one complex number per wavenumber k of the velocity field on an N x N grid. The flow is divergence-free,
             so one number per wavenumber holds both velocity components, and |q^|^2 = |u^|^2 + |w^|^2.
Observables  Real functions of the state, computed in the same way at every grid point and then Fourier transformed, so
             every observable j has one number psi_j(k) per wavenumber.
Operator     q^(t+1)(k) - q^(t)(k) = sum_j a_j(k) psi_j(k). The numbers a_j(k) are found by ridge least squares, one small
             problem per wavenumber. Together they are the matrix K of EDMD, which here has one block per wavenumber.
Mirror       The complex conjugate of psi_j(k) is psi_j(-k), the same observable at the opposite wavenumber. The forcing
             holds the phase of one wavenumber nearly fixed, which couples k and -k there; mirror columns let K use that.
Passes       Pass 1 gives a first estimate of the next save. Pass 2 is a new fit whose observables also see that estimate,
             pass 3 sees the estimate of pass 2, and so on. Every pass is one least-squares fit; nothing is trained by
             gradient descent.
Noise        The inputs of a fit (never its targets) may carry noise with the size and shape of the model's own one-save
             error. K then learns to pull small errors back, which keeps long forecasts stable.
Forecast     Apply the passes, keep every wavenumber's size inside its range in the training data, lift again, repeat.

Two dictionaries are used: "a", random features of small patches (no physics), and "b", quantities carried along by the
flow plus products of local coefficients (told that velocity carries vorticity). See make_observables."""
import math
import time

import h5py
import numpy as np
import torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"
FULL = 256                                     # grid of the simulations; every error is measured on it
SAVE_TIME = 0.2                                # time between two saves
LEADS = 40                                     # saves per forecast
TRAIN = [1, 2, 10, 11, 12, 13, 14, 15]         # training runs of every Code 157 model
RIDGE_RUN = 15                                 # the training run on which ridges are picked (after a fit on the other seven)
HOLDOUT = [8, 9]                               # hold-out runs of every Code 157 model: choices only
RIDGES = [10.0 ** e for e in range(-12, 1)]    # relative to an observable's mean square
RIDGE_LINEAR = (1e-10, 1e-7, 1e-5)             # state, constant and mirror-state columns: the first one that works
CARRIED = (1, 0, -1)                           # |k|^p q for p = 1 (vorticity), 0 (velocity-sized), -1 (stream function)
LOCAL_COEFFICIENTS = 40                        # local coefficients per input field that random features may combine
NOISE_FEATURES = 512                           # random features of the noise-free fit that measures the one-save error
ACCUMULATE = torch.complex128                  # precision in which the least-squares sums are formed


# ====================================================================================== the grid and the state
class Grid:
    """Wavenumbers of an n x n periodic grid in the layout of torch.fft.rfft2: kz along axis 0, kx = 0 ... n/2 along axis 1."""

    def __init__(self, n):
        kz = torch.fft.fftfreq(n, 1 / n).float().to(DEV)
        kx = torch.arange(n // 2 + 1, device=DEV).float()
        self.n, self.scale = n, (FULL / n) ** 2                       # scale: sums of squares on this grid -> on the full grid
        self.kz, self.kx = torch.meshgrid(kz, kx, indexing="ij")
        self.k = torch.sqrt(self.kz ** 2 + self.kx ** 2)
        inverse = torch.where(self.k > 0, 1 / self.k.clamp(min=0.5), torch.zeros_like(self.k))
        self.to_u, self.to_w = -1j * self.kz * inverse, 1j * self.kx * inverse      # q^ -> u^ and w^
        self.inside = (self.k > 0) & (self.k <= n // 2 - 1)
        # a real field is fixed by half of its wavenumbers: these are the ones that get their own fit
        half = self.inside & ((self.kx > 0) | (self.kz > 0))
        self.fitted = half.flatten().nonzero()[:, 0]
        self.ring = torch.round(self.k.flatten()[self.fitted]).long()               # wavenumbers of about the same size
        self.count = torch.full_like(self.k, 2.0)                                   # how often a column counts in the plane
        self.count[:, 0] = 1; self.count[:, -1] = 1

    def pick(self, F):
        """values at the fitted wavenumbers: (..., n, n/2+1) -> (..., K)"""
        return F.flatten(-2)[..., self.fitted]

    def fill(self, y):
        """the inverse of pick for a real field: (B, K) -> (B, n, n/2+1)"""
        F = torch.zeros(y.shape[0], self.n * (self.n // 2 + 1), dtype=y.dtype, device=DEV)
        F[:, self.fitted] = y
        F = F.view(-1, self.n, self.n // 2 + 1)
        j = torch.arange(1, self.n // 2, device=DEV)
        F[:, self.n - j, 0] = F[:, j, 0].conj()                                     # column kx = 0 repeats itself
        return F

    def field(self, F):
        return torch.fft.irfft2(F, s=(self.n, self.n))

    def power(self, p):
        """|k|^p, and 0 at k = 0"""
        return torch.where(self.k > 0, self.k.clamp(min=0.5) ** float(p), torch.zeros_like(self.k))


def velocity_to_state(V, grid):
    """velocity (B, 2, m, m), u then w -> q^ on the grid; scales finer than the grid are dropped"""
    F = torch.fft.rfft2(V); m = V.shape[-1]; n = grid.n; h = n // 2 - 1
    old = torch.tensor(list(range(h + 1)) + list(range(m - h, m)), device=DEV)
    new = torch.tensor(list(range(h + 1)) + list(range(n - h, n)), device=DEV)
    G = torch.zeros(V.shape[0], 2, n, n // 2 + 1, dtype=torch.complex64, device=DEV)
    G[:, :, new, :h + 1] = F[:, :, old, :h + 1] * (n / m) ** 2
    return (grid.to_u.conj() * G[:, 0] + grid.to_w.conj() * G[:, 1]) * grid.inside


def refine(F, m):
    """half-plane spectra (B, C, n, n/2+1) -> the same real fields on a finer m x m grid"""
    n = F.shape[2]; h = n // 2
    G = torch.zeros(*F.shape[:2], m, m // 2 + 1, dtype=F.dtype, device=DEV)
    G[:, :, :h, :h] = F[:, :, :h, :h]; G[:, :, m - h + 1:, :h] = F[:, :, h + 1:, :h]
    return torch.fft.irfft2(G, s=(m, m)) * (m / n) ** 2


def state_to_velocity(Q, grid, m):
    """q^ -> velocity (B, 2, m, m) on a grid at least as fine as the model's"""
    F = torch.stack([grid.to_u * Q, grid.to_w * Q], 1)
    return grid.field(F) if m == grid.n else refine(F, m)


def load_runs(path, runs, grid, cap=None):
    """{run: q (saves, n, n) as a real field, energy of the full field, and the energy the grid cannot represent, which is
    charged to every forecast as error}, from the 128 x 128 velocity files of the diffusion model"""
    out = {}
    with h5py.File(path, "r") as f:
        for r in runs:
            V = f[f"run_{r}/V"]; n = V.shape[0] if cap is None else min(cap, V.shape[0])
            q = torch.empty(n, grid.n, grid.n, device=DEV)
            for a in range(0, n, 500):
                b = min(a + 500, n); q[a:b] = grid.field(velocity_to_state(torch.from_numpy(V[a:b]).to(DEV), grid))
            energy = torch.tensor(np.asarray(f[f"run_{r}/FE"], dtype=np.float64).ravel()[:n], device=DEV)
            inside = torch.cat([grid.scale * (q[a:a + 500].double() ** 2).sum((1, 2)) for a in range(0, n, 500)])
            out[r] = dict(q=q, energy=energy, outside=(energy - inside).clamp(min=0))
    return out


# ====================================================================================== observables
class LocalPOD:
    """POD of small patches: the leading eigenvectors of the covariance of the velocity in a (2R+1) x (2R+1) patch. The
    coefficient of eigenvector m at every grid point is the field filtered with one fixed filter. Because the flow's
    statistics are the same everywhere (up to the forcing), the covariance follows from the mean spectrum."""

    def __init__(self, spectrum, radius, rank, grid):
        o = torch.arange(-radius, radius + 1, device=DEV) * 2 * math.pi / grid.n
        dz, dx = (x.flatten() for x in torch.meshgrid(o, o, indexing="ij"))
        shift = torch.exp(1j * (dz[:, None] * grid.kz.flatten() + dx[:, None] * grid.kx.flatten())).to(torch.complex128)
        A = torch.cat([shift * grid.to_u.flatten(), shift * grid.to_w.flatten()], 0)      # patch values from q^
        B = A * torch.sqrt((spectrum * grid.count).flatten().double()) / grid.n ** 2
        size, vectors = torch.linalg.eigh((B @ B.mH).real)
        size, vectors = size.flip(0), vectors.flip(1)
        rank = min(rank, int((size > 1e-10 * size[0]).sum()))
        self.rank, self.size = rank, size[:rank].float()
        self.filter = (vectors[:, :rank].T.to(torch.complex128) @ A).to(torch.complex64).view(rank, grid.n, grid.n // 2 + 1)
        self.grid = grid

    def __call__(self, F):
        """(B, n, n/2+1) -> coefficients (B, rank, n, n) with unit variance"""
        return self.grid.field(self.filter * F[:, None]) / torch.sqrt(self.size)[None, :, None, None]


class RandomFeatures:
    """tanh(w_j . z + b_j), with z the local coefficients of every input field and (w_j, b_j) random and fixed: the thesis
    dictionary, computed from a patch in place of the whole field. Coefficients enter weighted by their size, as there."""

    def __init__(self, filters, count, scale, seed):
        random = torch.Generator().manual_seed(seed); r = sum(f.rank for f in filters)
        size = torch.cat([torch.sqrt(f.size / f.size.mean()) for f in filters])
        self.filters, self.count = filters, count
        self.w = (scale * torch.randn(count, r, generator=random) / math.sqrt(r)).to(DEV) * size
        self.b = (2 * torch.rand(count, generator=random) - 1).to(DEV)

    def __call__(self, fields):
        z = torch.cat([f(F) for f, F in zip(self.filters, fields)], 1).permute(0, 2, 3, 1)
        return torch.tanh(z @ self.w.T + self.b).permute(0, 3, 1, 2)


class Products:
    """all products of two local coefficients, over every pair of input fields"""

    def __init__(self, filters):
        r = sum(f.rank for f in filters); i, j = torch.triu_indices(r, r)
        self.filters, self.i, self.j, self.count = filters, i.to(DEV), j.to(DEV), len(i)

    def __call__(self, fields):
        z = torch.cat([f(F) for f, F in zip(self.filters, fields)], 1)
        return z[:, self.i] * z[:, self.j]


class Carried:
    """Quantities at the place each fluid parcel came from. The path of the parcel that ends at a grid point is followed back
    over one save in the velocity the model has: the present one (one save known, pass 1), extrapolated from the last two
    (pass 1), or in between the known saves and the model's own estimate of the next one (later passes). The carried
    quantities are read off at the start of the path and half way. source: a fixed field carried along with them, the
    constant term of the pass before, which is where the forcing shows up."""

    STEPS = 4                                                       # Runge-Kutta steps per save

    def __init__(self, grid, history, estimate, source=None):
        self.grid, self.history, self.estimate, self.source = grid, history, estimate, source
        self.back = torch.stack([grid.power(-p) for p in CARRIED] + ([grid.power(0)] if source is not None else []))
        self.count = 2 * len(self.back)
        o = torch.arange(grid.n, device=DEV) * 2 * math.pi / grid.n
        self.z, self.x = torch.meshgrid(o, o, indexing="ij")

    def velocity(self, fields):
        """the model's velocity as a function of time s (0 = now, 1 = next save, -1 = save before) and place"""
        g = self.grid; fine = 4 * g.n
        v = lambda q: refine(torch.stack([g.to_u * q, g.to_w * q], 1), fine)
        now = v(fields[0]); before = v(fields[0] - fields[1]) if self.history == 2 else None
        after = v(fields[0] + fields[-1]) if self.estimate else None

        def at(s, z, x):
            if after is not None and before is not None:
                F = now * (1 - s ** 2) + before * (s * (s - 1) / 2) + after * (s * (s + 1) / 2)
            elif after is not None: F = now * (1 - s) + after * s
            elif before is not None: F = now * (1 + s) - before * s
            else: F = now
            u = interpolate(F, z, x)
            return u[:, 1], u[:, 0]                                 # (dz/dt, dx/dt) = (w, u)
        return at

    def __call__(self, fields):
        g = self.grid; q = fields[0]; at = self.velocity(fields)
        carried = [g.power(p) * q for p in CARRIED] + ([self.source[None].expand_as(q)] if self.source is not None else [])
        carried = refine(torch.stack(carried, 1), 4 * g.n)
        z, x = self.z.expand(len(q), -1, -1), self.x.expand(len(q), -1, -1)
        ds = 1 / self.STEPS; h = SAVE_TIME * ds; out = []
        for i in range(self.STEPS):                                 # fourth-order Runge-Kutta, backwards in time from s = 1
            s = 1 - i * ds
            a = at(s, z, x)
            b = at(s - ds / 2, z - h / 2 * a[0], x - h / 2 * a[1])
            c = at(s - ds / 2, z - h / 2 * b[0], x - h / 2 * b[1])
            d = at(s - ds, z - h * c[0], x - h * c[1])
            z = z - h / 6 * (a[0] + 2 * b[0] + 2 * c[0] + d[0])
            x = x - h / 6 * (a[1] + 2 * b[1] + 2 * c[1] + d[1])
            if i + 1 in (self.STEPS // 2, self.STEPS):
                out.append(torch.fft.rfft2(interpolate(carried, z, x)) * self.back)      # |k|^-p turns it back into a q
        return g.field(torch.cat(out, 1))


def interpolate(F, z, x):
    """periodic cubic-convolution interpolation of fields F (B, C, m, m) at the places z, x (B, n, n), in radians"""
    B, C, m, _ = F.shape; h = 2 * math.pi / m
    z, x = z / h, x / h; iz, ix = torch.floor(z), torch.floor(x); tz, tx = z - iz, x - ix; iz, ix = iz.long(), ix.long()
    weights = lambda t: [(-t ** 3 + 2 * t ** 2 - t) / 2, (3 * t ** 3 - 5 * t ** 2 + 2) / 2, (-3 * t ** 3 + 4 * t ** 2 + t) / 2, (t ** 3 - t ** 2) / 2]
    wz, wx, flat, out = weights(tz), weights(tx), F.flatten(2), 0
    for a in range(4):
        for b in range(4):
            j = (((iz + a - 1) % m) * m + (ix + b - 1) % m).flatten(1)[:, None].expand(-1, C, -1)
            out = out + (wz[a] * wx[b])[:, None] * flat.gather(2, j).view(B, C, *z.shape[1:])
    return out


class Join:
    def __init__(self, parts):
        self.parts, self.count = parts, sum(p.count for p in parts)

    def __call__(self, fields):
        return torch.cat([p(fields) for p in self.parts], 1)


def make_observables(setting, number, spectra, grid, before, seed, features=None):
    """The dictionary of pass `number`. Input fields: the state, its last change (two past saves), and the change the pass
    before predicts (from pass 2). setting: see fit159.py."""
    radius = max(1, setting["patch"] * grid.n // 64)                # patch: half-width in cells of the 64 x 64 grid
    rank = setting["products"] if setting["kind"] == "b" else LOCAL_COEFFICIENTS
    changes = (setting["history"] == 2) + (number > 1)
    filters = [LocalPOD(spectra["state"], radius, rank, grid)] + [LocalPOD(spectra["change"], radius, rank, grid)] * changes
    if setting["kind"] == "a":
        return RandomFeatures(filters, features or setting["features"], setting["scale"], 1000 * seed + number)
    return Join([Carried(grid, setting["history"], number > 1, before.constant() if number > 1 else None), Products(filters)])


# ====================================================================================== one pass: design matrix and fit
class Pass:
    """One least-squares fit: q^(t+1) - q^(t) = [inputs, 1, mirrored inputs, observables, (mirrored observables)] a(k)."""

    def __init__(self, observables, grid, history, uses_estimate, mirror_all):
        self.observables, self.grid, self.history = observables, grid, history
        self.uses_estimate, self.mirror_all, self.a = uses_estimate, mirror_all, None
        self.inputs = 1 + (history == 2) + uses_estimate
        self.linear = 2 * self.inputs + 1                           # columns with the small fixed ridge
        self.columns = self.linear + observables.count * (2 if mirror_all else 1)

    def design(self, now, before, estimate):
        """every column at every fitted wavenumber: (samples, columns, wavenumbers)"""
        g = self.grid
        fields = [now] + ([now - before] if self.history == 2 else []) + ([estimate - now] if self.uses_estimate else [])
        inputs = torch.stack([g.pick(F) for F in fields], 1)
        psi = g.pick(torch.fft.rfft2(self.observables(fields))) / g.n
        parts = [inputs, torch.ones_like(inputs[:, :1]), inputs.conj(), psi] + ([psi.conj()] if self.mirror_all else [])
        return torch.cat(parts, 1)

    def predict(self, now, before, estimate):
        """the next save"""
        return now + self.grid.fill(torch.einsum("bjk,kj->bk", self.design(now, before, estimate), self.a))

    def constant(self):
        """the constant term as a field: the part of the change that is the same at every save"""
        return self.grid.fill(self.a[None, :, self.inputs])[0]


class Samples:
    """Neighbouring saves of the training runs, with a fixed draw of input noise and the estimate that the passes fitted so
    far give for each next save."""

    def __init__(self, runs, grid, batch, noise=None, seed=0):
        self.runs, self.grid, self.batch, self.noise, self.seed, self.estimate = runs, grid, batch, noise, seed, None

    def batches(self, which):
        """for saves t of the runs in `which`: run, range of t, q^(t), q^(t-1), q^(t+1), estimate of q^(t+1)"""
        for r in which:
            q = self.runs[r]["q"]
            for b, a in enumerate(range(1, len(q) - 1, self.batch)):
                e = min(a + self.batch, len(q) - 1)
                now, before, after = (torch.fft.rfft2(q[a + s:e + s]) for s in (0, -1, 1))
                if self.noise is not None:
                    both, last = self.draw(r, b, len(now))
                    now, before = now + both + last, before + both
                yield r, slice(a, e), now, before, after, None if self.estimate is None else torch.fft.rfft2(self.estimate[r][a:e])

    def draw(self, r, b, n):
        """noise of total size self.noise per wavenumber; half of its variance is shared by the last two saves, because the
        errors of a forecast mostly are"""
        random = torch.Generator(device=DEV).manual_seed(1_000_000 * self.seed + 10_000 * r + b)
        for _ in range(2):
            x = torch.randn(n, len(self.noise), 2, device=DEV, generator=random)
            yield self.grid.fill(torch.view_as_complex(x) * self.noise / 2)

    def update(self, fitted):
        """replace every estimate by the one of a newly fitted pass"""
        new = {r: torch.zeros_like(self.runs[r]["q"]) for r in self.runs}
        for r, t, now, before, after, estimate in self.batches(list(self.runs)):
            new[r][t] = self.grid.field(fitted.predict(now, before, estimate))
        self.estimate = new


def normal_equations(p, samples, which, ks, add_to=None):
    """sums over samples of (columns^H columns) and (columns^H target) for the wavenumbers ks, and the number of samples"""
    m = p.columns; zeros = lambda j: torch.zeros(len(ks), m, j, dtype=ACCUMULATE, device=DEV)
    G, c, n = add_to or (zeros(m), zeros(1), 0); waiting = []

    def flush():
        P, y = (torch.cat(x, 1) for x in zip(*waiting)); waiting.clear()
        G.baddbmm_(P.mH, P); c.baddbmm_(P.mH, y)

    for _, _, now, before, after, estimate in samples.batches(which):
        P = p.design(now, before, estimate)[:, :, ks].permute(2, 0, 1).to(ACCUMULATE)
        waiting.append((P, p.grid.pick(after - now)[:, ks].T[:, :, None].to(ACCUMULATE))); n += P.shape[1]
        if sum(x[0].numel() for x in waiting) * 16 > 3e9: flush()                  # few large updates are faster than many small ones
    if waiting: flush()
    return G, c, n


def ridge_solve(G, c, n, ridge, linear, rows=None):
    """Least squares with every column scaled to unit mean square and a ridge on the observables, for the wavenumbers `rows`
    of G (all by default). The first `linear` columns get the smallest ridge of RIDGE_LINEAR for which the matrix can be
    factorized (a later pass can be almost linear in its inputs). Coefficients that cannot be found are returned as nan."""
    m = G.shape[1]; rows = torch.arange(len(G), device=DEV) if rows is None else rows
    out = torch.zeros(len(rows), m, dtype=torch.complex64, device=DEV)
    reg = torch.full((m,), ridge, dtype=torch.float64, device=DEV); reg[:linear] = RIDGE_LINEAR[0]
    step = max(1, int(2.5e9 / (16 * m * m)))                                       # matrices factorized at the same time
    for a in range(0, len(rows), step):
        j = rows[a:a + step]; A = G[j].to(torch.complex128) / n; b = c[j, :, 0].to(torch.complex128) / n
        s = torch.sqrt(torch.diagonal(A, dim1=1, dim2=2).real.clamp(min=1e-300))
        A /= s[:, :, None] * s[:, None, :]; b = b / s; A.diagonal(dim1=1, dim2=2).add_(reg)
        L, info = torch.linalg.cholesky_ex(A); failed = (info > 0).nonzero()[:, 0]
        for larger in RIDGE_LINEAR[1:]:
            if len(failed) == 0: break
            B = A[failed]; B.diagonal(dim1=1, dim2=2)[:, :linear] += larger - RIDGE_LINEAR[0]
            L[failed], info = torch.linalg.cholesky_ex(B); failed = failed[info > 0]
        x = torch.cholesky_solve(b[:, :, None], L)[:, :, 0]; x[failed] = float("nan"); out[a:a + step] = (x / s).to(torch.complex64)
    return out


def groups(p, memory):
    """the fitted wavenumbers in groups whose matrices fit in `memory` bytes together. Rings stay whole if they fit."""
    limit = max(1, int(memory / (torch.zeros(1, dtype=ACCUMULATE).element_size() * p.columns ** 2)))
    order = torch.argsort(p.grid.ring, stable=True); out, here = [], []
    for ring in torch.split(order, torch.bincount(p.grid.ring).tolist()):
        for part in torch.split(ring, limit):
            if here and sum(map(len, here)) + len(part) > limit: out.append(torch.cat(here)); here = []
            here.append(part)
    return out + [torch.cat(here)]


class OverCap(Exception):
    """a pass is predicted to take longer than the time left"""


def fit_pass(p, samples, memory, seconds_left=math.inf):
    """Fit one pass. The ridge is picked ring by ring on RIDGE_RUN after a fit on the other training runs; the coefficients
    kept come from a fit on all of them. Returns a summary; p.error is the one-save error per wavenumber on RIDGE_RUN. The
    time of the first group of wavenumbers predicts the whole pass; OverCap is raised if that is more than seconds_left."""
    t0 = time.time(); g = p.grid; ring = g.ring; seven = [r for r in samples.runs if r != RIDGE_RUN]; parts = groups(p, memory)
    p.a = torch.zeros(len(ring), p.columns, dtype=torch.complex64, device=DEV)
    ridge = torch.zeros(len(ring), dtype=torch.long, device=DEV); err, change, energy = (torch.zeros(len(ring), dtype=torch.float64, device=DEV) for _ in range(3))
    for i, ks in enumerate(parts):
        if i == 1 and len(ring) / len(parts[0]) * (time.time() - t0) > seconds_left:
            raise OverCap(f"predicted {len(ring) / len(parts[0]) * (time.time() - t0) / 3600:.1f} hours for one pass of {p.columns} columns, {seconds_left / 3600:.1f} left")
        G, c, n = normal_equations(p, samples, seven, ks)
        A = torch.stack([ridge_solve(G, c, n, lam, p.linear) for lam in RIDGES])           # (ridge, wavenumber, column)
        e = torch.zeros(len(RIDGES), len(ks), dtype=torch.float64, device=DEV); n15 = 0
        for _, _, now, before, after, estimate in samples.batches([RIDGE_RUN]):
            y = g.pick(after - now)[:, ks]; n15 += len(y)
            d = torch.einsum("bjk,lkj->lbk", p.design(now, before, estimate)[:, :, ks], A) - y
            e += torch.nan_to_num((d.abs() ** 2).double(), nan=1e12, posinf=1e12).sum(1)
            change[ks] += (y.abs() ** 2).double().sum(0); energy[ks] += (g.pick(after)[:, ks].abs() ** 2).double().sum(0)
        by_ring = torch.zeros(len(RIDGES), int(ring.max()) + 1, dtype=torch.float64, device=DEV).index_add_(1, ring[ks], e)
        ridge[ks] = by_ring.argmin(0)[ring[ks]]; err[ks] = e[ridge[ks], torch.arange(len(ks), device=DEV)]
        G, c, n = normal_equations(p, samples, [RIDGE_RUN], ks, (G, c, n))
        for r in ridge[ks].unique():
            here = (ridge[ks] == r).nonzero()[:, 0]; p.a[ks[here]] = ridge_solve(G, c, n, RIDGES[int(r)], p.linear, here)
        del G, A
    total = lambda v: torch.zeros(int(ring.max()) + 1, dtype=torch.float64, device=DEV).index_add_(0, ring, v)
    p.error = torch.sqrt(total(err) / total(torch.ones_like(err)) / n15)[ring].float()
    share = torch.bincount(ridge, minlength=len(RIDGES)).double() / len(ridge)
    return dict(columns=p.columns, groups=len(parts), one_save_error=float(torch.sqrt(err.sum() / energy.sum())), no_change=float(torch.sqrt(change.sum() / energy.sum())),
                error_by_ring=torch.sqrt(total(err) / total(energy)).tolist(), ridge_share={f"{r:.0e}": round(float(s), 4) for r, s in zip(RIDGES, share)}, finite=bool(torch.isfinite(torch.view_as_real(p.a)).all()), seconds=time.time() - t0)


# ====================================================================================== the model
class LocalEDMD:
    """All passes together with the size range of every wavenumber in the training data."""

    def __init__(self, grid, setting, seed, smallest, largest):
        self.grid, self.setting, self.seed, self.smallest, self.largest, self.passes = grid, setting, seed, smallest, largest, []
        self.over_cap = False                                       # True if the time cap stopped the passes

    def step(self, now, before, passes=None):
        """one save ahead, using the first `passes` passes (all by default)"""
        estimate = None
        for p in self.passes[:passes]: estimate = p.predict(now, before, estimate)
        s = self.grid.pick(estimate); size = s.abs().clamp(min=1e-20)
        kept = torch.minimum(torch.maximum(size, self.smallest), self.largest)
        return self.grid.fill(torch.nan_to_num(s * (kept / size)))

    def parameters(self, passes=None):
        """fitted numbers (real ones), the counterpart of a network's trainable parameters"""
        return sum(2 * p.a.numel() for p in self.passes[:passes])


def spectra_and_range(runs, grid):
    """mean spectrum of the state and of its change over one save, and each wavenumber's smallest and largest size"""
    S = torch.zeros(grid.n, grid.n // 2 + 1, dtype=torch.float64, device=DEV); C = S.clone(); n = 0
    lo = torch.full((len(grid.fitted),), 1e30, device=DEV); hi = torch.zeros_like(lo)
    for r in runs:
        q = runs[r]["q"]
        for a in range(1, len(q), 256):
            F = torch.fft.rfft2(q[a - 1:a + 256]); now = F[1:]; size = grid.pick(now).abs()
            S += (now.abs() ** 2).double().sum(0); C += ((now - F[:-1]).abs() ** 2).double().sum(0); n += len(now)
            lo = torch.minimum(lo, size.min(0).values); hi = torch.maximum(hi, size.max(0).values)
    return dict(state=S / n, change=C / n), lo, hi


def batch_size(setting, grid):
    """samples processed at a time, from the memory of the widest design matrix (pass 2 onwards); at most 64"""
    n = setting["features"] if setting["kind"] == "a" else (setting["products"] * (2 + (setting["history"] == 2))) ** 2
    return int(max(2, min(64, 6e9 / (16 * n * len(grid.fitted) + 12 * n * grid.n ** 2))))


def fit(setting, runs, seed, keep_going, say=print, memory=None, hours=math.inf):
    """Fit passes one after another until keep_going(model, summaries) says stop or a pass would end after `hours` (then the
    model has the passes finished so far). runs: the training runs of load_runs."""
    start = time.time()
    grid = Grid(setting["grid"]); spectra, lo, hi = spectra_and_range(runs, grid); model = LocalEDMD(grid, setting, seed, lo, hi)
    if memory is None: memory = 0.5 * torch.cuda.mem_get_info()[0] if DEV == "cuda" else 2e9
    mirror_all = setting["kind"] == "b"; size = batch_size(setting, grid); summaries = []

    def new_pass(number, features=None):
        before = model.passes[-1] if number > 1 else None
        return Pass(make_observables(setting, number, spectra, grid, before, seed, features), grid, setting["history"], number > 1, mirror_all)

    noise = None
    if setting["noise"] > 0:                                        # the one-save error of a noise-free first pass
        p = new_pass(1, min(NOISE_FEATURES, setting["features"]) if setting["kind"] == "a" else None)
        r = fit_pass(p, Samples(runs, grid, size), memory); noise = setting["noise"] * p.error
        say(f"noise-free first pass: one-save error {r['one_save_error']:.4f} ({r['seconds']:.0f} s)")
    samples = None
    while keep_going(model, summaries):
        t0 = time.time(); p = new_pass(len(model.passes) + 1)
        if samples is None: samples = Samples(runs, grid, size, noise, seed)
        else: samples.update(model.passes[-1])
        try: summaries.append(fit_pass(p, samples, memory, 3600 * hours - (time.time() - start)))
        except OverCap as e: say(f"pass {len(model.passes) + 1} is over the {hours:g}-hour cap: {e}"); model.over_cap = True; break
        model.passes.append(p); summaries[-1]["seconds"] = time.time() - t0
    return model, summaries


# ====================================================================================== forecasts and scores
def origins(saves):
    """first saves of the forecasts, counted from 0: the MATLAB origins 51:20:n-40 of every Code 157 model"""
    return list(range(50, saves - LEADS, 20))


def forecast(model, q, starts, leads=LEADS, passes=None):
    """yields q^ for leads 1, 2, ... from the saves `starts` of the run q (saves, n, n)"""
    j = torch.tensor(starts, device=DEV); now, before = torch.fft.rfft2(q[j]), torch.fft.rfft2(q[j - 1])
    for _ in range(leads):
        now, before = model.step(now, before, passes), now
        yield now


def squared_errors(models, run, passes=None, group=32):
    """Squared error on the full field of the mean forecast of `models`, the mean squared error of a single one, and the
    energy of the truth: three arrays (origins, leads)"""
    q = run["q"]; g = models[0].grid; starts = origins(len(q)); mean_err, single_err, energy = [], [], []
    for a in range(0, len(starts), group):
        s = starts[a:a + group]; e, e1, fe = [], [], []
        for h, states in enumerate(zip(*(forecast(m, q, s, passes=passes) for m in models)), 1):
            j = torch.tensor(s, device=DEV) + h; X = torch.stack([g.field(x) for x in states]); lost = run["outside"][j]
            sq = lambda x: g.scale * ((x - q[j]).double() ** 2).sum((-2, -1)) + lost
            e.append(sq(X.mean(0))); e1.append(sq(X).mean(0)); fe.append(run["energy"][j])
        mean_err.append(torch.stack(e, 1)); single_err.append(torch.stack(e1, 1)); energy.append(torch.stack(fe, 1))
    return torch.cat(mean_err), torch.cat(single_err), torch.cat(energy)


def q_table(err, energy, leads=(1, 2, 5, 10, 20, 40)):
    """Q_h: root mean square over origins of the relative error over the first h saves"""
    return {str(h): float(torch.sqrt((err[:, :h].sum(1) / energy[:, :h].sum(1)).mean())) for h in leads}
