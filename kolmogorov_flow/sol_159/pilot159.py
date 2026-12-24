"""Code 159 pilot (PROTOCOL_159_pilot.md): which ingredients of the FNO and the diffusion model help EDMD?
Every model is an EDMD: a dictionary of observables of the current state (and optionally the previous save), one linear
operator K found by least squares, forecasts by applying K and lifting again. The rungs change only the dictionary or
the structure of K. Fits use runs 1, 2, 10-14; ridge and dictionary settings are picked on run 15; runs 3 and 4 (old
test runs, read by many earlier codes, never used to train any model) give the unseen check. No hold-out (8, 9) and no
sealed run is opened.

State: q, one scalar per wavenumber with |q(k)|^2 = |u(k)|^2+|w(k)|^2 (velocity is divergence-free), 64 x 64 band.
Usage: python pilot159.py --set main --out pilot159_main.json [--dry]"""
import argparse, json, math, os, time
import h5py, numpy as np, torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"
N = int(os.environ.get("P159_N", 64)); SC, H = (256 / N) ** 2, 40      # grid (64, or 128 as the diffusion model), Parseval factor, longest lead
TRAIN, VAL, CHECK = [1, 2, 10, 11, 12, 13, 14], [15], [3, 4]
LAMS = [10.0 ** e for e in range(-8, 1)]
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:6.0f} s]", *a, flush=True)


# ------------------------------------------------------------------ grid and state
class Grid:
    def __init__(s, n):
        kx = torch.arange(n // 2 + 1, device=DEV).float(); kz = torch.fft.fftfreq(n, 1 / n).float().to(DEV)
        s.n = n; s.KZ, s.KX = torch.meshgrid(kz, kx, indexing="ij"); s.K = torch.sqrt(s.KZ ** 2 + s.KX ** 2)
        s.iK = torch.where(s.K > 0, 1 / s.K.clamp(min=0.5), torch.zeros_like(s.K))
        s.su, s.sw = -1j * s.KZ * s.iK, 1j * s.KX * s.iK
        s.w = torch.full_like(s.KX, 2.0); s.w[:, 0] = 1; s.w[:, -1] = 1
        band = (s.K > 0) & (s.K <= n // 2 - 1)
        half = band & ((s.KX > 0) | (s.KZ > 0))
        s.idx = half.flatten().nonzero()[:, 0]; s.nk = len(s.idx); s.wk = torch.full((s.nk,), 2.0, device=DEV)
        s.k = s.K.flatten()[s.idx]; s.kx = s.KX.flatten()[s.idx]; s.kz = s.KZ.flatten()[s.idx]

    def sel(s, F):                       # (..., n, n/2+1) -> (..., nk) independent wavenumbers
        return F.flatten(-2)[..., s.idx]

    def fill(s, y):                      # (B, nk) -> (B, n, n/2+1) with the kx = 0 column made conjugate-symmetric
        Y = torch.zeros(y.shape[0], s.n * (s.n // 2 + 1), dtype=y.dtype, device=DEV); Y[:, s.idx] = y
        Y = Y.view(-1, s.n, s.n // 2 + 1); j = torch.arange(1, s.n // 2, device=DEV)
        Y[:, s.n - j, 0] = Y[:, j, 0].conj()
        return Y

    def real(s, F):
        return torch.fft.irfft2(F, s=(s.n, s.n))

    def vel(s, q):                       # q^ -> (B, 2, n, n) velocity
        return s.real(torch.stack([s.su * q, s.sw * q], 1))

    def vort(s, q):
        return s.real(-s.K * q)


g = Grid(N)


def to_q(V):
    """velocity on the 128 grid -> q^ on the 64 band (modes -31..31), as Code 154's downsample"""
    F = torch.fft.rfft2(V); m = V.shape[-1]; h = N // 2 - 1
    rs = torch.tensor(list(range(h + 1)) + list(range(m - h, m)), device=DEV); rd = torch.tensor(list(range(h + 1)) + list(range(N - h, N)), device=DEV)
    G = torch.zeros(V.shape[0], 2, N, N // 2 + 1, dtype=torch.complex64, device=DEV); G[:, :, rd, :h + 1] = F[:, :, rs, :h + 1] * (N / m) ** 2
    return 1j * (g.KZ * G[:, 0] - g.KX * G[:, 1]) * g.iK * (g.K <= h)


def load(path, runs, cap):
    D = {}
    with h5py.File(path, "r") as f:
        for r in runs:
            V, fe = f[f"run_{r}/V"], np.asarray(f[f"run_{r}/FE"], dtype=np.float64).ravel(); n = min(V.shape[0], cap); q = torch.empty(n, N, N, device=DEV)
            for a in range(0, n, 500):
                q[a:a + 500] = g.real(to_q(torch.from_numpy(V[a:min(a + 500, n)]).to(DEV)))
            fe = torch.tensor(fe[:n], device=DEV); D[r] = dict(q=q, FE=fe, tr=(fe - SC * (q.double() ** 2).sum((1, 2))).clamp(min=0))
            say(f"run {r}: {n} saves, share of the energy outside the {N} band {float((D[r]['tr'] / fe).mean()):.2e}")
    return D


def hat(q):
    return torch.fft.rfft2(q)


# ------------------------------------------------------------------ local POD filters
class LocalPOD:
    """Eigenvectors of the covariance of (2R+1) x (2R+1) velocity patches; coefficient m at every grid point is one filter."""

    def __init__(s, S, R, r):
        o = torch.arange(-R, R + 1, device=DEV) * 2 * math.pi / N; dz, dx = torch.meshgrid(o, o, indexing="ij"); dz, dx = dz.flatten(), dx.flatten()
        ph = torch.exp(1j * (dz[:, None] * g.KZ.flatten()[None] + dx[:, None] * g.KX.flatten()[None])).to(torch.complex128)
        A = torch.cat([ph * g.su.flatten()[None], ph * g.sw.flatten()[None]], 0)          # (2P^2, half plane)
        B = A * torch.sqrt((S * g.w).flatten().double())[None] / N ** 2; C = (B @ B.mH).real
        lam, E = torch.linalg.eigh(C); lam, E = lam.flip(0), E.flip(1); s.share = (lam.cumsum(0) / lam.sum()).tolist(); r = min(r, len(lam))
        s.lam = lam[:r].float(); s.H = (E[:, :r].T.to(torch.complex128) @ A).to(torch.complex64).view(r, N, N // 2 + 1); s.r = r

    def coef(s, q):                      # (B, half plane) -> (B, r, n, n), unit variance
        return g.real(s.H[None] * q[:, None]) / torch.sqrt(s.lam)[None, :, None, None]


# ------------------------------------------------------------------ dictionaries: fields -> real channels on the grid
class RandomFeatures:
    """phi_j(x) = f(w_j . z(x) + b_j) with z the local POD coefficients of every input field (weights lam^(alpha/2)),
    the local version of the thesis dictionary (tanh, scale sc). kind: tanh | gate (one linear factor times cos)"""

    def __init__(s, pods, n, sc, alpha, seed, kind="tanh"):
        gen = torch.Generator().manual_seed(seed); s.pods, s.kind, s.n = pods, kind, n; r = sum(p.r for p in pods)
        pre = torch.cat([(p.lam / p.lam[0]) ** (alpha / 2) / torch.sqrt(((p.lam / p.lam[0]) ** alpha).mean()) for p in pods])
        s.W = (sc * torch.randn(n, r, generator=gen) / math.sqrt(r)).to(DEV) * pre; s.b = (2 * torch.rand(n, generator=gen) - 1).to(DEV)
        if kind == "gate":
            s.A = (torch.randn(n, r, generator=gen) / math.sqrt(r)).to(DEV) * pre; s.b = s.b * math.pi

    def __call__(s, fields):
        z = torch.cat([p.coef(q) for p, q in zip(s.pods, fields)], 1); B = z.shape[0]; z = z.permute(0, 2, 3, 1)
        y = z @ s.W.T + s.b
        y = torch.tanh(y) if s.kind == "tanh" else torch.cos(y) * (z @ s.A.T)
        return y.permute(0, 3, 1, 2)


class Products:
    """all pairwise products of the first r local POD coefficients of every input field (a local quadratic dictionary)"""

    def __init__(s, pods, cubic=0):
        s.pods = pods; r = sum(p.r for p in pods); i, j = torch.triu_indices(r, r); s.i, s.j = i.to(DEV), j.to(DEV); s.n = len(i); s.cubic = cubic
        if cubic:
            c = torch.combinations(torch.arange(cubic), 3, with_replacement=True).to(DEV); s.c = c; s.n += len(c)

    def __call__(s, fields):
        z = torch.cat([p.coef(q) for p, q in zip(s.pods, fields)], 1); y = z[:, s.i] * z[:, s.j]
        if s.cubic:
            y = torch.cat([y, z[:, s.c[:, 0]] * z[:, s.c[:, 1]] * z[:, s.c[:, 2]]], 1)
        return y


def cubic_interp(F, Z, X):
    """periodic cubic-convolution (a = -1/2) interpolation of F (B, C, M, M) at positions Z, X (B, n, n) in radians"""
    B, C, M, _ = F.shape; h = 2 * math.pi / M; z, x = Z / h, X / h; iz, ix = torch.floor(z), torch.floor(x); tz, tx = z - iz, x - ix; iz, ix = iz.long(), ix.long()

    def w(t):
        return [0.5 * (-t ** 3 + 2 * t ** 2 - t), 0.5 * (3 * t ** 3 - 5 * t ** 2 + 2), 0.5 * (-3 * t ** 3 + 4 * t ** 2 + t), 0.5 * (t ** 3 - t ** 2)]
    wz, wx = w(tz), w(tx); Ff = F.flatten(2); out = 0
    for a in range(4):
        for b in range(4):
            j = (((iz + a - 1) % M) * M + (ix + b - 1) % M).flatten(1)[:, None].expand(-1, C, -1)
            out = out + (wz[a] * wx[b])[:, None] * Ff.gather(2, j).view(B, C, *Z.shape[1:])
    return out


def upsample(q, M=4 * N):                # half-plane spectra (B, C, n, n/2+1) -> real fields on an M grid
    F = torch.zeros(*q.shape[:2], M, M // 2 + 1, dtype=q.dtype, device=DEV); h = N // 2
    F[:, :, :h, :h] = q[:, :, :h, :h]; F[:, :, M - h + 1:, :h] = q[:, :, h + 1:, :h]
    return torch.fft.irfft2(F, s=(M, M)) * (M / N) ** 2


def kpow(p):
    return torch.where(g.K > 0, g.K.clamp(min=0.5) ** float(p), torch.zeros_like(g.K))


class Advected:
    """Carried quantities at the point each parcel came from, followed back over the save interval in the velocity the
    model has. kinds: 'now' (the current field alone), 'extrap' (extrapolated with the previous save), 'est' (in between
    the current field and the model's own first estimate, with the previous save if hist). powers: the carried quantities
    are |k|^p q, so 1 is vorticity, 0 a velocity-sized quantity, -1 the stream function. src: a fixed field carried too
    (the constant term of an earlier fit, which is where the forcing shows up). law: a fitted linear map from the state to
    the carrying velocity (default: the velocity itself). half: also the values half way back."""

    def __init__(s, hist, est, kinds=None, powers=(1,), src=None, law=None, dt=0.2, sub=4, half=True):
        s.hist, s.est, s.dt, s.sub, s.powers, s.src, s.law, s.half = hist, est, dt, sub, powers, src, law, half; s.kinds = kinds or (("est",) if est else ("extrap",) if hist else ("now",)); s.n = len(s.kinds) * (len(powers) + (src is not None)) * (2 if half else 1)
        o = torch.arange(N, device=DEV) * 2 * math.pi / N; s.Z, s.X = torch.meshgrid(o, o, indexing="ij"); s.back = torch.stack([kpow(-p) for p in powers] + ([kpow(0)] if src is not None else []))

    def __call__(s, fields):
        q = fields[0]; k = 1; prev = est = None
        if s.hist: prev = q - fields[k]; k += 1
        if s.est: est = q + fields[k]
        carry = s.law if s.law is not None else (lambda p: torch.stack([g.su * p, g.sw * p], 1)); v = lambda p: upsample(carry(p)); V0 = v(q); Vm = v(prev) if s.hist else None; Vp = v(est) if s.est else None
        om = upsample(torch.stack([kpow(p) * q for p in s.powers] + ([s.src[None].expand_as(q)] if s.src is not None else []), 1)); out = []
        for kind in s.kinds:
            def vel(tau, Z, X):          # velocity (w, u) at time t + tau*dt
                if kind == "est" and s.hist: F = V0 * (1 - tau ** 2) + Vm * (tau * (tau - 1) / 2) + Vp * (tau * (tau + 1) / 2)
                elif kind == "est": F = V0 * (1 - tau) + Vp * tau
                elif kind == "extrap": F = V0 * (1 + tau) - Vm * tau
                else: F = V0
                u = cubic_interp(F, Z, X); return u[:, 1], u[:, 0]
            Z = s.Z[None].expand(q.shape[0], -1, -1); X = s.X[None].expand_as(Z); h = s.dt / s.sub; dt = 1 / s.sub
            for i in range(s.sub):
                t1 = 1 - i / s.sub; a = vel(t1, Z, X); b = vel(t1 - dt / 2, Z - h / 2 * a[0], X - h / 2 * a[1]); c = vel(t1 - dt / 2, Z - h / 2 * b[0], X - h / 2 * b[1]); d = vel(t1 - dt, Z - h * c[0], X - h * c[1])
                Z = Z - h / 6 * (a[0] + 2 * b[0] + 2 * c[0] + d[0]); X = X - h / 6 * (a[1] + 2 * b[1] + 2 * c[1] + d[1])
                if i == s.sub - 1 or (s.half and i == s.sub // 2 - 1): out.append(torch.fft.rfft2(cubic_interp(om, Z, X)) * s.back)     # back to the q variable
        return g.real(torch.cat(out, 1))


def transport_law(D, pod, power, stride=20, bs=64, kmax=5):
    """What carries |k|^power q? Least squares over all saves of the training runs and the wavenumbers up to kmax (the
    short-time form below holds only while |u| k dt is not much above 1): with f = |k|^power q,
    q(t+1) - q(t) = l(k) q + c(k) - |k|^-power FFT[(C a) . grad f], a the local coefficients, q, f and a half way between
    the two saves; l and c (damping and forcing) are free for every wavenumber, C is shared by all. Returns the map
    q^ -> (u, w) carrying velocity, the share of the change that the shared part adds to l and c, its distance from the
    velocity field, and C scaled so that the velocity itself is the identity."""
    r = pod.r; low = g.k <= kmax; nl = int(low.sum()); m2 = 2 * r + 2; G = torch.zeros(nl, m2, m2, dtype=torch.complex128, device=DEV); c = torch.zeros(nl, m2, dtype=torch.complex128, device=DEV); yy = torch.zeros(nl, dtype=torch.float64, device=DEV); w, back = kpow(power), kpow(-power)
    for q, qp, qn in batches(D, TRAIN, stride, bs):
        m = (q + qn) / 2; a = pod.coef(m); fz, fx = g.real(1j * g.KZ * w * m), g.real(1j * g.KX * w * m); y = g.sel(qn - q)[:, low].to(torch.complex128)
        P = torch.cat([g.sel(m)[:, None], torch.ones_like(g.sel(m))[:, None] * N ** 2, g.sel(hat(torch.cat([-a * fx[:, None], -a * fz[:, None]], 1)) * back)], 1)[:, :, low].to(torch.complex128).permute(2, 0, 1)
        G += P.mH @ P; c += (P.mH @ y.T[:, :, None])[:, :, 0]; yy += (y.abs() ** 2).sum(0)
    Gl = G[:, :2, :2]; X = torch.linalg.solve(Gl, G[:, :2, 2:]); yl = torch.linalg.solve(Gl, c[:, :2, None]); S = (G[:, 2:, 2:] - G[:, 2:, :2] @ X).real.sum(0); b = (c[:, 2:] - (G[:, 2:, :2] @ yl)[:, :, 0]).real.sum(0)
    x = torch.linalg.solve(S, b); rest = float(yy.sum() - (c[:, :2].conj() * yl[:, :, 0]).real.sum()); expl = float(x @ b) / rest; C = (x.view(2, r) / torch.sqrt(pod.lam)[None].double()).to(torch.complex64) / 0.2
    M = torch.einsum("cm,mzx->czx", C, pod.H); law = lambda p: M[None] * p[:, None]
    q = hat(D[VAL[0]]["q"][::200]); v, u = g.real(law(q)), g.vel(q); vf, uf = v.transpose(0, 1).flatten(1), u.transpose(0, 1).flatten(1)
    return law, dict(explained=expl, linear_part=1 - rest / float(yy.sum()), distance_from_velocity=float(torch.sqrt(((v - u) ** 2).sum() / (u ** 2).sum())), as_multiple_of_velocity=(vf @ uf.T @ torch.linalg.inv(uf @ uf.T)).tolist())


def source(st):
    """the constant term of a fitted stage as a field: the part of the change that is the same at every save (the forcing)"""
    return g.fill(st.a[None, :, st.ic])[0]


class Join:
    def __init__(s, parts):
        s.parts = parts; s.n = sum(p.n for p in parts)

    def __call__(s, fields):
        return torch.cat([p(fields) for p in s.parts], 1)


# ------------------------------------------------------------------ one EDMD stage
class Stage:
    """q^(t+1) - q^(t) = [q^, (q^ - q^prev), (first estimate - q^), 1 | dictionary] a(k), least squares per wavenumber
    ('spectral'), with one set of coefficients in flux form for all wavenumbers ('shared'), or per wavenumber shrunk
    towards the shared ones ('shrunk')."""

    def __init__(s, feat, hist, prev, kmode="spectral", mirror=False):
        """mirror: also the complex conjugates (the observables at the opposite wavenumber). A shift-symmetric flow does
        not need them; the forcing fixes the phase of one wavenumber, and there the pair k, -k is coupled"""
        s.feat, s.hist, s.prev, s.kmode, s.mirror = feat, hist, prev, kmode, mirror

    def fields(s, q, qp):
        f = [q]
        if s.hist: f.append(q - qp)
        if s.prev is not None: f.append(s.prev.step(q, qp) - q)
        return f

    def design(s, q, qp):
        f = s.fields(q, qp); lin = torch.stack([g.sel(x) for x in f] + [torch.ones(q.shape[0], g.nk, device=DEV, dtype=torch.complex64)], 1); s.ic = len(f)
        if s.mirror: lin = torch.cat([lin, lin[:, :s.ic].conj()], 1)
        s.nl = lin.shape[1]
        if s.feat is None: return lin
        d = g.sel(hat(s.feat(f))) / N; return torch.cat([lin, d, d.conj()] if s.mirror is True else [lin, d], 1)      # mirror='linear': the linear part only

    def step(s, q, qp):
        return q + g.fill(torch.einsum("bnk,kn->bk", s.design(q, qp), s.a))


def batches(D, runs, stride, bs):
    for r in runs:
        n = D[r]["q"].shape[0]; t = torch.arange(1, n - 1, stride, device=DEV)
        for a in range(0, len(t), bs):
            j = t[a:a + bs]; Q = D[r]["q"]; yield hat(Q[j]), hat(Q[j - 1]), hat(Q[j + 1])


def solve(G, c, d, lam, nl, prior=None):
    """(G/n scaled to unit diagonal + lam on the dictionary part) a = c, optionally shrunk towards prior; in chunks. The
    linear part gets 1e-7, or 1e-5 at wavenumbers where that is not enough (a second pass can be almost linear there)"""
    out = torch.zeros(G.shape[0], G.shape[1], dtype=torch.complex64, device=DEV); m = G.shape[1]; reg = torch.full((m,), lam, device=DEV, dtype=torch.float64); reg[:nl] = 1e-7; ch = max(1, int(2.5e9 / (16 * m * m)))
    for a in range(0, G.shape[0], ch):
        s = d[a:a + ch].double(); A = G[a:a + ch].to(torch.complex128) / (s[:, :, None] * s[:, None, :]); b = c[a:a + ch].to(torch.complex128) / s
        A.diagonal(dim1=1, dim2=2).add_(reg)
        if prior is not None: b = b + reg * prior[a:a + ch].to(torch.complex128) * s
        L, info = torch.linalg.cholesky_ex(A); bad = info > 0
        if bad.any():
            B = A[bad]; B.diagonal(dim1=1, dim2=2)[:, :nl] += 1e-5; L[bad], i2 = torch.linalg.cholesky_ex(B); info = info.clone(); info[bad] = i2
        x = torch.cholesky_solve(b[:, :, None], L)[:, :, 0]; x[info > 0] = float("nan"); out[a:a + ch] = (x / s).to(torch.complex64)
    return out


def own_forecasts(st, D, cap, leads, stride, bs=64):
    """training states met on the model's own forecasts: from every start, the true state and the model's states 1 to
    leads-1 saves later, each paired with the true next save (the closed-form counterpart of a multi-step loss)"""
    def src(runs):
        for r in runs:
            Q = D[r]["q"]; t = torch.arange(1, Q.shape[0] - leads, stride, device=DEV)
            for a in range(0, len(t), bs):
                j = t[a:a + bs]; q, qp = hat(Q[j]), hat(Q[j - 1])
                for h in range(leads):
                    yield q, qp, hat(Q[j + h + 1])
                    if h < leads - 1: q, qp = clip(st.step(q, qp), cap), q
    return src


def noisy(src, sd, c, seed=7):
    """the same stream with noise added to the input states only: per wavenumber, c times the size of the model's own
    one-save error sd; half of it is shared by the current and the previous save, as real forecast errors mostly are"""
    def out(runs):
        gen = torch.Generator(device=DEV).manual_seed(seed + (runs is VAL)); r = lambda n: g.fill(torch.view_as_complex(torch.randn(n, g.nk, 2, device=DEV, generator=gen)) * (c * sd / 2))
        for q, qp, qn in src(runs): a, b = r(len(q)), r(len(q)); yield q + a + b, qp + a, qn
    return out


def clip(q, cap):
    """every wavenumber's size kept inside the range seen in training, as the thesis EDMD clips its coordinates (the forced
    wavenumber hardly varies in size, so this holds it at its level)"""
    s = g.sel(q); m = s.abs().clamp(min=1e-20); return g.fill(torch.nan_to_num(s * (torch.minimum(torch.maximum(m, cap[0]), cap[1]) / m)))


def fit(st, D, stride=2, bs=64, lams=LAMS, tag="", src=None):
    t0 = time.time(); m = None; src = src or (lambda runs: batches(D, runs, stride, bs))
    for q, qp, qn in src(TRAIN):
        P = st.design(q, qp).permute(2, 0, 1); y = g.sel(qn - q).T[:, :, None]
        if m is None:
            m = P.shape[2]; G = torch.zeros(g.nk, m, m, dtype=torch.complex64, device=DEV); c = torch.zeros(g.nk, m, 1, dtype=torch.complex64, device=DEV); cnt = 0
        G.baddbmm_(P.mH, P); c.baddbmm_(P.mH, y); cnt += P.shape[1]
    G /= cnt; c = c[:, :, 0] / cnt; d = torch.sqrt(torch.diagonal(G, dim1=1, dim2=2).real.clamp(min=1e-30)); nl = st.nl; tG = time.time() - t0
    prior = None
    if st.kmode in ("shared", "shrunk"):
        A = shared(G, c, nl, lams)
        if st.kmode == "shrunk": prior = A[int(val_error(st, src, A)[0].sum(1).argmin())]
    if st.kmode in ("spectral", "shrunk"):
        A = torch.stack([solve(G, c, d, l, nl, prior) for l in lams])
    del G
    st.n_val = 0; err, per, en = val_error(st, src, A)
    if st.kmode == "shared":
        b = int(err.sum(1).argmin()); st.a = A[b]; e1 = err[b]; pick = f"{lams[b]:.0e}"
    else:                                 # one ridge per ring of wavenumbers
        ring = torch.round(g.k).long(); E = torch.zeros(len(lams), int(ring.max()) + 1, dtype=torch.float64, device=DEV).index_add_(1, ring, err); bb = E.argmin(0)[ring]
        ix = torch.arange(g.nk, device=DEV); st.a = A[bb, ix]; e1 = err[bb, ix]; pick = "/".join(f"{lams[int(E[:, j].argmin())]:.0e}" for j in (1, 3, 5, 8, 12, 20))
    ring = torch.round(g.k).long(); sh = lambda v: torch.zeros(int(ring.max()) + 1, dtype=torch.float64, device=DEV).index_add_(0, ring, v); st.sd = torch.sqrt(sh(e1) / sh(torch.ones_like(e1)) / st.n_val)[ring].float()
    res = dict(tag=tag, n_dict=m, one_save_val=float(torch.sqrt(e1.sum() / en.sum())), persistence_val=float(torch.sqrt(per.sum() / en.sum())), ridge=pick, shell_val=torch.sqrt(sh(e1) / sh(en)).tolist(), shell_pers=torch.sqrt(sh(per) / sh(en)).tolist(), fit_s=time.time() - t0)
    say(f"{tag}: {m} observables per wavenumber, one-save error on run 15 {res['one_save_val']:.4f} (persistence {res['persistence_val']:.4f}), ridge {pick}, {tG:.0f}+{time.time() - t0 - tG:.0f} s")
    return st, res


def val_error(st, src, A):
    """one-save squared error per wavenumber on run 15 for every column of coefficients in A (L, nk, m)"""
    err = torch.zeros(A.shape[0], g.nk, dtype=torch.float64, device=DEV); per = torch.zeros(g.nk, dtype=torch.float64, device=DEV); en = torch.zeros(g.nk, dtype=torch.float64, device=DEV)
    for q, qp, qn in src(VAL):
        y = g.sel(qn - q); e = torch.einsum("bnk,lkn->lbk", st.design(q, qp), A) - y; a2 = torch.nan_to_num((e.abs() ** 2).double(), nan=1e12, posinf=1e12)
        st.n_val = getattr(st, "n_val", 0) + len(y); err += a2.sum(1); per += (y.abs() ** 2).double().sum(0); en += (g.sel(qn).abs() ** 2).double().sum(0)
    return err, per, en


def shared(G, c, nl, lams):
    """dictionary coefficients shared by all wavenumbers in flux form (i kx/|k|) a + (i kz/|k|) b; linear part per wavenumber"""
    m = G.shape[1] - nl; mx, mz = 1j * g.kx / g.k, 1j * g.kz / g.k; Gll, Glf, Gff = G[:, :nl, :nl].to(torch.complex128), G[:, :nl, nl:].to(torch.complex128), G[:, nl:, nl:]
    Gi = torch.linalg.inv(Gll + 1e-12 * torch.diag_embed(torch.diagonal(Gll, dim1=1, dim2=2))); X = Gi @ Glf; y = (Gi @ c[:, :nl, None].to(torch.complex128)); cf = c[:, nl:].to(torch.complex128) - (Glf.mH @ y)[:, :, 0]
    A = torch.zeros(2 * m, 2 * m, dtype=torch.float64, device=DEV); b = torch.zeros(2 * m, dtype=torch.float64, device=DEV)
    for a in range(0, g.nk, 64):
        S = Gff[a:a + 64].to(torch.complex128) - Glf[a:a + 64].mH @ X[a:a + 64]; M = torch.stack([mx, mz], 1)[a:a + 64].to(torch.complex128)
        for i in range(2):
            b[i * m:(i + 1) * m] += (M[:, i].conj()[:, None] * cf[a:a + 64]).real.sum(0)
            for j in range(2): A[i * m:(i + 1) * m, j * m:(j + 1) * m] += ((M[:, i].conj() * M[:, j])[:, None, None] * S).real.sum(0)
    d = torch.sqrt(torch.diagonal(A).clamp(min=1e-300)); A = A / (d[:, None] * d[None]); out = []
    for l in lams:
        L, info = torch.linalg.cholesky_ex(A + l * torch.eye(2 * m, device=DEV, dtype=torch.float64)); x = torch.cholesky_solve((b / d)[:, None], L)[:, 0] / d
        if info > 0: x[:] = float("nan")
        f = mx[:, None].to(torch.complex128) * x[:m] + mz[:, None].to(torch.complex128) * x[m:]; lin = y[:, :, 0] - (X @ f[:, :, None])[:, :, 0]; out.append(torch.cat([lin, f], 1).to(torch.complex64))
    return torch.stack(out)


# ------------------------------------------------------------------ forecasts
def rollout(stepf, D, runs, cap, H=H, every=20, bs=64):
    """relative full-field error over the first h saves (Q_h of the thesis) and the error of the first save alone"""
    e, fe, sh = [], [], 0
    for r in runs:
        Q = D[r]["q"]; n = Q.shape[0]; o = torch.arange(50, n - H, every, device=DEV)
        for a in range(0, len(o), bs):
            j = o[a:a + bs]; q, qp = hat(Q[j]), hat(Q[j - 1]); E = torch.zeros(len(j), H, dtype=torch.float64, device=DEV)
            for h in range(H):
                q, qp = clip(stepf(q, qp), cap), q
                T = Q[j + h + 1]; E[:, h] = SC * ((g.real(q) - T).double() ** 2).sum((1, 2)) + D[r]["tr"][j + h + 1]
            e.append(E); fe.append(torch.stack([D[r]["FE"][j + h + 1] for h in range(H)], 1))
    return qtable(torch.cat(e), torch.cat(fe))


LEADS = (1, 2, 5, 10, 20, 40)


def qtable(e, fe):
    """Q_h = root mean square over origins of the relative error of the first h saves; squares per origin are kept too"""
    r = {h: e[:, :h].sum(1) / fe[:, :h].sum(1) for h in LEADS if h <= e.shape[1]}
    return {**{str(h): float(torch.sqrt(v.mean())) for h, v in r.items()}, "sq_per_origin": {str(h): [round(float(x), 9) for x in v] for h, v in r.items()}}


def qline(t):
    return " ".join(f"{t[str(h)]:.4f}" for h in LEADS if str(h) in t)


def run_model(st, D, cap, res, out, name):
    for nm, rr in (("run15", VAL), ("runs34", CHECK)):
        res["Q_" + nm] = rollout(st.step, D, rr, cap)
    say(f"   {name}: Q1/2/5/10/20/40 run 15 " + qline(res["Q_run15"]) + " | runs 3+4 " + qline(res["Q_runs34"]))
    out[name] = res


def save(out, f):
    json.dump(out, open(f, "w"), indent=1)


def one_save_diag(stepf, D, runs=CHECK, every=5, bs=64):
    return where((q, stepf(q, qp), qn) for q, qp, qn in batches(D, runs, every, bs))


def where(it):
    """where the one-save error sits: by ring of wavenumbers and by how far the fluid moves in one save (|u| dt).
    it yields (q^ now, q^ forecast, q^ true) on the 64 band"""
    ring = torch.round(g.k).long(); nr = int(ring.max()) + 1; a = torch.zeros(3, nr, dtype=torch.float64, device=DEV); nb = 12; b = torch.zeros(3, nb, dtype=torch.float64, device=DEV); tot = torch.zeros(3, dtype=torch.float64, device=DEV)
    for q, p, qn in it:
        e = p - qn; d = qn - q
        for i, f in enumerate((e, d, qn)): a[i].index_add_(0, ring, (g.sel(f).abs() ** 2).double().sum(0)); tot[i] += (g.w * f.abs() ** 2).double().sum()
        sp = torch.sqrt((g.vel(q) ** 2).sum(1)) * 0.2; j = (sp / 0.06).long().clamp(max=nb - 1).flatten()
        for i, f in enumerate((e, d)): b[i].index_add_(0, j, (g.vel(f) ** 2).sum(1).double().flatten())
        b[2].index_add_(0, j, torch.ones(len(j), dtype=torch.float64, device=DEV))
    return dict(one_save=float(torch.sqrt(tot[0] / tot[2])), one_save_of_change=float(torch.sqrt(tot[0] / tot[1])), shell=torch.sqrt(a[0] / a[2]).tolist(), shell_of_change=torch.sqrt(a[0] / a[1]).tolist(),
                shell_energy=(a[2] / a[2].sum()).tolist(), move_of_change=torch.sqrt(b[0] / b[1]).tolist(), move_share=(b[2] / b[2].sum()).tolist(), move_width=0.06)


# ------------------------------------------------------------------ the thesis model for reference: POD coordinates + tanh features
class GlobalEDMD:
    """Code 157a's random-feature EDMD (POD coordinates of the whole field, tanh features, one dense K, clipping to the
    training range), single precision features, double precision fit. hist: the last change of the coordinates as a
    second set of inputs, so the model sees two saves like the diffusion model"""

    def __init__(s, D, r, n, sc, seed, lams, hist=False):
        C = sum((D[i]["q"].flatten(1).T.double() @ D[i]["q"].flatten(1).double()) for i in TRAIN); lam, V = torch.linalg.eigh(C); s.V = V.flip(1)[:, :r]; s.r, s.hist = r, hist
        X = {i: D[i]["q"].flatten(1).double() @ s.V for i in TRAIN}; Xa = torch.cat(list(X.values())); s.m, s.s = Xa.mean(0), Xa.std(0); s.pre = s.s / torch.sqrt((s.s ** 2).mean()); U = {i: (x - s.m) / s.s for i, x in X.items()}
        Ua = torch.cat(list(U.values())); s.lo, s.hi = Ua.min(0).values, Ua.max(0).values; del Xa, Ua
        if hist: s.sv = torch.cat([u[1:] - u[:-1] for u in U.values()]).std(0); s.pre = torch.cat([s.pre, s.pre]); U = {i: torch.cat([u[1:], (u[1:] - u[:-1]) / s.sv], 1) for i, u in U.items()}
        ri = s.pre.numel(); gen = torch.Generator().manual_seed(seed); s.W = (sc * torch.randn(n, ri, generator=gen) / math.sqrt(ri)).double().to(DEV); s.b = (2 * torch.rand(n, generator=gen) - 1).double().to(DEV); s.n = n
        m = n + ri; G = torch.zeros(m, m, dtype=torch.float64, device=DEV); A = torch.zeros(m, r, dtype=torch.float64, device=DEV)
        for i in TRAIN:
            for a in range(0, len(U[i]) - 1, 4000):
                u = U[i][a:min(a + 4000, len(U[i]) - 1)]; P = s.lift(u); G.addmm_(P.T, P); A.addmm_(P.T, U[i][a + 1:a + 1 + len(u), :r])
        dg = torch.diagonal(G).clone(); s.K = []
        for l in lams:
            G.diagonal().copy_(dg + l * dg.mean()); L, info = torch.linalg.cholesky_ex(G); s.K.append(torch.cholesky_solve(A, L) if info == 0 else None); del L
        del G; s.lams = lams; s.pick(0)

    def lift(s, u):
        return torch.cat([u, torch.tanh((u * s.pre) @ s.W.T + s.b) / math.sqrt(s.n)], 1)

    def pick(s, i):
        s.k = s.K[i]

    def step(s, q, qp):
        c = lambda q: (g.real(q).flatten(1).double() @ s.V - s.m) / s.s; u = c(q)
        if s.hist: u = torch.cat([u, (u - c(qp)) / s.sv], 1)
        u = (s.lift(u) @ s.k).clamp(s.lo, s.hi)
        return hat(((u * s.s + s.m) @ s.V.T).float().view(-1, N, N))


# ------------------------------------------------------------------ the ladder
def main():
    p = argparse.ArgumentParser(); p.add_argument("--set", required=True); p.add_argument("--out", required=True); p.add_argument("--dry", action="store_true")
    p.add_argument("--data", default="kf128_trainval.h5"); p.add_argument("--check", default="kf128_runs3and4.h5"); a = p.parse_args(); dry = a.dry
    torch.manual_seed(0); D = load(a.data, TRAIN[:2] + VAL if dry else TRAIN + VAL, 300 if dry else 10 ** 9); D.update(load(a.check, CHECK, 300 if dry else 10 ** 9))
    if dry: TRAIN[:] = TRAIN[:2]
    S = torch.zeros(N, N // 2 + 1, device=DEV, dtype=torch.float64); Sd = S.clone(); hi = torch.zeros(g.nk, device=DEV); lo = hi + 1e30; nS = 0
    for q, qp, qn in batches(D, TRAIN, 1, 256):
        S += (q.abs() ** 2).double().sum(0); Sd += ((q - qp).abs() ** 2).double().sum(0); hi = torch.maximum(hi, g.sel(q).abs().max(0).values); lo = torch.minimum(lo, g.sel(q).abs().min(0).values); nS += len(q)
    cap = (lo, hi); jf = int(((g.kx == 2) & (g.kz == 2)).nonzero()[0, 0]); say(f"forced wavenumber (2,2): size between {float(lo[jf] / hi[jf]):.4f} and 1 of its largest value; the median wavenumber between {float((lo / hi).median()):.4f} and 1")
    S /= nS; Sd /= nS; out = {}; K = lambda x: max(16, x // 16) if dry else x
    say("local POD, 11 x 11 patches: share of the energy in the first 2, 5, 8, 12, 16, 24, 40 coefficients " + " ".join(f"{LocalPOD(S, 5, 60).share[i - 1]:.5f}" for i in (2, 5, 8, 12, 16, 24, 40)))

    def go(name, feat, hist, prev=None, kmode="spectral", lams=LAMS, roll=True):
        st, res = fit(Stage(feat, hist, prev, kmode), D, tag=name, lams=lams)
        if roll: run_model(st, D, cap, res, out, name); res["diag"] = one_save_diag(st.step, D)
        else: out[name] = res
        save(out, a.out); torch.cuda.empty_cache() if DEV == "cuda" else None
        return st, res

    def pods(R, r, hist, prev=False):            # local coefficients for the state, the last change, and the model's own estimated change
        return [LocalPOD(S, R, r)] + ([LocalPOD(Sd, R, r)] if hist else []) + ([LocalPOD(Sd, R, r)] if prev else [])

    if a.set == "base2":                           # the thesis model with two saves as input
        for r, n in ((200, 20000), (1000, 30000)):
            n = n // 100 if dry else n; r = r // 10 if dry else r; lams = [10.0 ** e for e in range(-10, -2)]; m = GlobalEDMD(D, r, n, 0.25, 1, lams, hist=True); best = None
            for i in range(len(lams)):
                if m.K[i] is None: continue
                m.pick(i); v = rollout(m.step, D, VAL, cap)
                if best is None or v["20"] < best[0]: best = (v["20"], i)
            m.pick(best[1]); res = dict(ridge=lams[best[1]]); run_model(m, D, cap, res, out, f"global EDMD, two saves, rank {r}, {n} features"); res["diag"] = one_save_diag(m.step, D); say(f"   ridge {res['ridge']:.0e}, first save {res['diag']['one_save']:.4f}"); save(out, a.out); del m; torch.cuda.empty_cache() if DEV == "cuda" else None

    if a.set == "base":
        per = dict(); run_model(type("P", (), dict(step=staticmethod(lambda q, qp: q))), D, cap, per, out, "persistence"); per["diag"] = one_save_diag(lambda q, qp: q, D)
        go("linear, one save", None, False); go("linear, two saves", None, True)
        for r, n in ((200, 20000), (1000, 30000), (2000, 40000)):
            n = n // 100 if dry else n; r = r // 10 if dry else r; t0 = time.time(); lams = [10.0 ** e for e in range(-10, -2)]; m = GlobalEDMD(D, r, n, 0.25, 1, lams); best = None; tr = []
            for i in range(len(lams)):
                if m.K[i] is None: tr.append(None); continue
                m.pick(i); v = rollout(m.step, D, VAL, cap); tr.append(v)
                if best is None or v["20"] < best[0]: best = (v["20"], i)
            m.pick(best[1]); res = dict(ridge=lams[best[1]], run15_by_ridge=tr, fit_s=time.time() - t0); nm = f"global EDMD, rank {r}, {n} features"; run_model(m, D, cap, res, out, nm); res["diag"] = one_save_diag(m.step, D)
            # one-save error on fitted and on unseen training-run saves: is the model short of samples or of features?
            f = lambda runs: math.sqrt(sum(float(((g.real(m.step(q, qp)) - g.real(qn)) ** 2).sum()) for q, qp, qn in batches(D, runs, 10, 256)) / sum(float((g.real(qn) ** 2).sum()) for q, qp, qn in batches(D, runs, 10, 256)))
            res["one_save_fitted"], res["one_save_run15"] = f(TRAIN), f(VAL); say(f"   ridge {res['ridge']:.0e}; one-save error on fitted saves {res['one_save_fitted']:.4f}, on run 15 {res['one_save_run15']:.4f}"); save(out, a.out); del m; torch.cuda.empty_cache() if DEV == "cuda" else None

    if a.set == "random":
        best = None
        for al in (1.0, 0.5, 0.25):
            for sc in (0.0625, 0.125, 0.25, 0.5, 1.0):
                _, res = go(f"local tanh, 512 features, scale {sc}, weight {al}", RandomFeatures(pods(5, 40, False), K(512), sc, al, 1), False, roll=False)
                if best is None or res["one_save_val"] < best[0]: best = (res["one_save_val"], sc, al)
        _, sc, al = best; say(f"chosen on run 15: scale {sc}, weight {al}")
        for R in (2, 8): go(f"local tanh, 512 features, patch radius {R}", RandomFeatures(pods(R, 40, False), K(512), sc, al, 1), False, roll=False)
        for km in ("shared", "shrunk", "spectral"): go(f"local tanh, 1024 features, K {km}", RandomFeatures(pods(5, 40, False), K(1024), sc, al, 1), False, kmode=km)
        go("local tanh, 1024 features, two saves", RandomFeatures(pods(5, 40, True), K(1024), sc, al, 1), True)
        go("local gate, 1024 features, two saves", RandomFeatures(pods(5, 40, True), K(1024), sc, al, 1, "gate"), True)
        go("local tanh, 2048 features, two saves", RandomFeatures(pods(5, 40, True), K(2048), sc, al, 1), True)

    if a.set == "products":
        for r in (5, 8, 12, 16, 24): go(f"products of {r} local coefficients", Products(pods(5, r, False)), False)
        for R in (2, 8): go(f"products of 12 local coefficients, patch radius {R}", Products(pods(R, 12, False)), False)
        go("products of 12 local coefficients, K shared", Products(pods(5, 12, False)), False, kmode="shared")
        for r in (5, 8, 12, 20): go(f"products of {r} local coefficients, two saves", Products(pods(5, r, True)), True)
        go("products of 12 + cubes of 12, two saves", Products(pods(5, 12, True), 12), True)

    if a.set == "refine":
        for r in (8, 14):
            st = None
            for s in range(1, 5): st, _ = go(f"products of {r}, two saves, pass {s}", Products(pods(5, r, True, s > 1)), True, st)
        st = None
        for s in range(1, 4): st, _ = go(f"products of 14, one save, pass {s}", Products(pods(5, 14, False, s > 1)), False, st)

    if a.set == "advected":
        go("advected vorticity, one save", Advected(False, False), False); st, _ = go("advected vorticity, two saves", Advected(True, False), True); s0 = st
        for s in range(2, 5): st, _ = go(f"advected vorticity, two saves, pass {s}", Advected(True, True), True, st)
        st2, _ = go("advected vorticity + products of 8, two saves", Join([Advected(True, False), Products(pods(5, 8, True))]), True)
        for s in range(2, 4): st2, _ = go(f"advected vorticity + products of 8, two saves, pass {s}", Join([Advected(True, True), Products(pods(5, 8, True, True))]), True, st2)
    if a.set == "refit":                           # the closed-form counterpart of the FNO's 4-step loss
        def again(st, name, leads=4, times=2):
            for i in range(1, times + 1):
                src = own_forecasts(st, D, cap, leads, 2 * leads); st, res = fit(st, D, tag=f"{name}, refit {i} on own {leads}-save forecasts", src=src); run_model(st, D, cap, res, out, res["tag"]); res["diag"] = one_save_diag(st.step, D); save(out, a.out)
            return st
        s1, _ = go("products of 8, two saves", Products(pods(5, 8, True)), True); s2, _ = go("products of 8, two saves, pass 2", Products(pods(5, 8, True, True)), True, s1); s3, _ = go("products of 8, two saves, pass 3", Products(pods(5, 8, True, True)), True, s2)
        again(s3, "products of 8, two saves, pass 3"); again(s3, "products of 8, two saves, pass 3", 10, 1)
        t1, _ = go("products of 8, one save", Products(pods(5, 8, False)), False); again(t1, "products of 8, one save")

    if a.set == "data":                            # how little data does a local dictionary need?
        for strd in (2, 8, 32, 128):
            st = None
            for s in range(1, 4):
                st, res = fit(Stage(Products(pods(5, 8, True, s > 1)), True, st), D, stride=strd, tag=f"products of 8, two saves, pass {s}, every {strd} saves"); run_model(st, D, cap, res, out, res["tag"]); save(out, a.out)
            st, res = fit(Stage(Advected(True, False), True, None), D, stride=strd, tag=f"advected vorticity, two saves, every {strd} saves"); run_model(st, D, cap, res, out, res["tag"]); save(out, a.out)

    if a.set == "transport":                       # is the transport law itself visible in the data, by least squares?
        for pw in (-1, 0, 1, 2):
            for r in (2, 5):                       # 3 x 3 patches: 2 coefficients are the local velocity, 5 add its slopes
                law, t = transport_law(D, LocalPOD(S, 1, r), pw, 100 if dry else 20); out[f"law {pw} {r}"] = t; say(f"carried quantity |k|^{pw} q, {r} local coefficients: transport explains {t['explained']:.4f} of what damping and forcing leave ({t['linear_part']:.4f}); fitted carrying velocity = " + str([[round(x, 3) for x in z] for z in t['as_multiple_of_velocity']]) + f" x velocity, distance {t['distance_from_velocity']:.4f}"); save(out, a.out)
        law, _ = transport_law(D, LocalPOD(S, 1, 2), 1, 100 if dry else 20)
        for pw in (0, 1): go(f"carried |k|^{pw} q, two saves", Advected(True, False, powers=(pw,)), True)
        st, _ = go("carried vorticity, fitted transport law, two saves", Advected(True, False, law=law), True); go("carried vorticity, fitted transport law, two saves, pass 2", Advected(True, True, law=law), True, st)

    if a.set == "carry":                           # what is carried, and along which estimate of the path
        go("carried vorticity, one save", Advected(False, False), False); go("carried vorticity, two saves, two paths", Advected(True, False, ("now", "extrap")), True)
        al = (1, 0, -1); st, _ = go("three carried quantities, two saves", Advected(True, False, ("extrap",), al), True)
        for s in range(2, 5): st, _ = go(f"three carried quantities + source, two saves, pass {s}", Advected(True, True, ("est",), al, source(st)), True, st)
        st, _ = go("three carried quantities, one save", Advected(False, False, ("now",), al), False)
        for s in range(2, 5): st, _ = go(f"three carried quantities + source, one save, pass {s}", Advected(False, True, ("est",), al, source(st)), False, st)

    def base_src(runs): return batches(D, runs, 2, 64)

    def fitn(name, st, src, prev_sd=None):
        st, res = fit(st, D, tag=name, src=src); run_model(st, D, cap, res, out, name); res["diag"] = one_save_diag(st.step, D); save(out, a.out); return st

    if a.set == "stable":                          # the diffusion ingredient: learn to remove noise shaped like the model's own errors
        for nm, mk, hist in (("local tanh, 512 features, two saves", lambda pr: RandomFeatures(pods(5, 40, True, pr), K(512), 0.5, 1.0, 1), True), ("local tanh, 512 features, one save", lambda pr: RandomFeatures(pods(5, 40, False, pr), K(512), 0.5, 1.0, 1), False), ("products of 8, two saves", lambda pr: Products(pods(5, 8, True, pr)), True)):
            s1 = fitn(nm, Stage(mk(False), hist, None), base_src); sd = s1.sd
            for c in (1, 2, 4): sn = fitn(f"{nm}, noise {c}", Stage(mk(False), hist, None), noisy(base_src, sd, c)); keep = sn if c == 2 else (keep if c == 4 else None)
            s2 = fitn(f"{nm}, noise 2, pass 2", Stage(mk(True), hist, keep), noisy(base_src, sd, 2)); s3 = fitn(f"{nm}, noise 2, pass 3", Stage(mk(True), hist, s2), noisy(base_src, sd, 2))
            for i in (1, 2): s3 = fitn(f"{nm}, noise 2, pass 3, refit {i} on own 4-save forecasts", s3, own_forecasts(s3, D, cap, 4, 8))

    if a.set == "carry2":                          # carried quantities, mirror observables, refits on own forecasts
        al = (1, 0, -1)
        for mir in (False, True):
            nm = "carried, two saves" + (", mirror" if mir else ""); st = fitn(nm, Stage(Advected(True, False, ("extrap",), al), True, None, mirror=mir), base_src)
            for s in range(2, 4): st = fitn(f"{nm}, pass {s}", Stage(Advected(True, True, ("est",), al, source(st)), True, st, mirror=mir), base_src)
        for i in (1, 2, 3): st = fitn(f"{nm}, pass 3, refit {i} on own 4-save forecasts", st, own_forecasts(st, D, cap, 4, 8))
        st = fitn(f"{nm}, pass 3, refit 4 on own 10-save forecasts", st, own_forecasts(st, D, cap, 10, 20))

    if a.set == "hybrid":                          # carried quantities plus local random features
        al = (1, 0, -1)
        for nm, f1, f2 in (("carried + 256 local tanh", lambda: RandomFeatures(pods(5, 40, True), K(256), 0.5, 1.0, 1), lambda: RandomFeatures(pods(5, 40, True, True), K(256), 0.5, 1.0, 1)), ("carried + products of 8", lambda: Products(pods(5, 8, True)), lambda: Products(pods(5, 8, True, True)))):
            st = fitn(f"{nm}, two saves", Stage(Join([Advected(True, False, ("extrap",), al), f1()]), True, None), base_src)
            for s in (2, 3): st = fitn(f"{nm}, two saves, pass {s}", Stage(Join([Advected(True, True, ("est",), al, source(st)), f2()]), True, st), base_src)
            for i in (1, 2): st = fitn(f"{nm}, two saves, pass 3, refit {i} on own 4-save forecasts", st, own_forecasts(st, D, cap, 4, 8))

    if a.set == "push":                            # the hybrid: what else lowers its error? passes 1 and 2 of each variant
        al = (1, 0, -1)
        for nm, n, R, sc, mir, strd in (("256 tanh, patch radius 2", 256, 2, 0.5, False, 2), ("256 tanh, scale 1", 256, 5, 1.0, False, 2), ("256 tanh, scale 0.25", 256, 5, 0.25, False, 2), ("256 tanh, mirror", 256, 5, 0.5, True, 2), ("1024 tanh", 1024, 5, 0.5, False, 2), ("1024 tanh, every save", 1024, 5, 0.5, False, 1)):
            src = lambda runs, strd=strd: batches(D, runs, strd, 64 if N == 64 else 24); st = None
            for s in (1, 2):
                feat = Join([Advected(True, s > 1, ("est",) if s > 1 else ("extrap",), al, source(st) if s > 1 else None), RandomFeatures(pods(R, 40, True, s > 1), K(n), sc, 1.0, 1)])
                st = fitn(f"carried + {nm}, two saves, pass {s}", Stage(feat, True, st, mirror=mir), src)

    if a.set == "best":                            # carried quantities + local products + mirror observables
        al = (1, 0, -1)
        for nm, r, mir, c in (("products of 8, linear mirror", 8, "linear", 0), ("products of 8, mirror", 8, True, 0), ("products of 12, linear mirror", 12, "linear", 0), ("products of 8, linear mirror, noise 1", 8, "linear", 1)):
            st = None; src = base_src if N == 64 else (lambda runs: batches(D, runs, 2, 16))
            for s in (1, 2, 3):
                feat = Join([Advected(True, s > 1, ("est",) if s > 1 else ("extrap",), al, source(st) if s > 1 else None), Products(pods(5 * N // 64, r, True, s > 1))])
                st = fitn(f"carried + {nm}, {N} x {N}, two saves, pass {s}", Stage(feat, True, st, mirror=mir), noisy(src, st.sd if st else sd1, c) if c else src)
                if s == 1 and c == 0: sd1 = st.sd
            if N > 64: break

    if a.set == "generic":                         # no carried quantities: local features, K per wavenumber, noise removal, passes
        for nm, n, R, sc, mir, c in (("512 tanh, mirror", 512, 5, 0.5, True, 2), ("512 tanh, linear mirror", 512, 5, 0.5, "linear", 2), ("512 tanh, linear mirror, patch radius 2", 512, 2, 0.5, "linear", 2), ("1024 tanh, linear mirror", 1024, 5, 0.5, "linear", 2), ("1024 tanh, linear mirror, noise 3", 1024, 5, 0.5, "linear", 3), ("2048 tanh, linear mirror", 2048, 5, 0.5, "linear", 2)):
            s0 = Stage(RandomFeatures(pods(R, 40, False), K(min(n, 512)), sc, 1.0, 1), False, None, mirror="linear"); fit(s0, D, tag="   (noise level)", src=base_src); sd = s0.sd; st = None
            for s in (1, 2): st = fitn(f"local {nm}, one save, pass {s}", Stage(RandomFeatures(pods(R, 40, False, s > 1), K(n), sc, 1.0, 1), False, st, mirror=mir), noisy(base_src, sd, c))

    if a.set == "top":                             # the best combination on this grid; at 64 also more products and refits
        al = (1, 0, -1); src = base_src if N == 64 else (lambda runs: batches(D, runs, 2, 16))
        for r in ((8,) if N > 64 else (8, 5, 12)):
            st = None
            for s in (1, 2, 3):
                feat = Join([Advected(True, s > 1, ("est",) if s > 1 else ("extrap",), al, source(st) if s > 1 else None), Products(pods(5 * N // 64, r, True, s > 1))])
                st = fitn(f"carried + products of {r}, mirror, {N} x {N}, two saves, pass {s}", Stage(feat, True, st, mirror=True), src)
            if r == 8 and N == 64:
                for i in (1, 2): st = fitn(f"carried + products of {r}, mirror, {N} x {N}, two saves, pass 3, refit {i} on own 4-save forecasts", st, own_forecasts(st, D, cap, 4, 8))

    if a.set == "nofit":                           # how far does the transport idea go by itself, with nothing fitted?
        class Bare:                                 # the vorticity carried along the path, three passes, no K, no damping, no forcing
            f1, f2 = Advected(True, False, ("extrap",), (1,), half=False), Advected(True, True, ("est",), (1,), half=False)

            def step(m, q, qp):
                e = hat(m.f1([q, q - qp])[:, 0])
                for _ in range(2): e = hat(m.f2([q, q - qp, e - q])[:, 0])
                return e
        m = Bare(); res = {}; run_model(m, D, cap, res, out, "carried vorticity alone, nothing fitted"); res["diag"] = one_save_diag(m.step, D); say(f"   first save {res['diag']['one_save']:.4f}"); save(out, a.out)

    if a.set == "generic_small":                   # the same with small patches, which did best
        for n, R, sc, c in ((1024, 2, 0.5, 2), (1024, 2, 0.5, 1), (1024, 1, 0.5, 2), (1024, 3, 0.5, 2), (1024, 2, 1.0, 2), (1024, 2, 0.25, 2), (2048, 2, 0.5, 2)):
            mk = lambda n, pr: RandomFeatures(pods(R, min(40, 2 * (2 * R + 1) ** 2), False, pr), K(n), sc, 1.0, 1); s0 = Stage(mk(min(n, 512), False), False, None, mirror="linear"); fit(s0, D, tag="   (noise level)", src=base_src); sd = s0.sd; st = None
            for s in (1, 2): st = fitn(f"local {n} tanh, linear mirror, patch radius {R}, scale {sc}, noise {c}, one save, pass {s}", Stage(mk(n, s > 1), False, st, mirror="linear"), noisy(base_src, sd, c))

    if a.set == "fine":                            # the hybrid on whatever grid P159_N says (128 = the diffusion model's)
        al = (1, 0, -1); src = lambda runs: batches(D, runs, 2, 64 if N == 64 else 16); st = None
        for s in (1, 2, 3):
            feat = Join([Advected(True, s > 1, ("est",) if s > 1 else ("extrap",), al, source(st) if s > 1 else None), RandomFeatures(pods(5 * N // 64, 40, True, s > 1), K(256), 0.5, 1.0, 1)])
            st = fitn(f"carried + 256 tanh, {N} x {N} grid, two saves, pass {s}", Stage(feat, True, st), src)

    if a.set == "deeprandom":                      # passes with bounded random features instead of products
        sc, al = 0.25, 1.0; st = None
        for s in range(1, 4): st, _ = go(f"local tanh, 512 features, two saves, pass {s}", RandomFeatures(pods(5, 40, True, s > 1), K(512), sc, al, s), True, st)
    say("PILOT159 DONE", a.set)


if __name__ == "__main__":
    main()
