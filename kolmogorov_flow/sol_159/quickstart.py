"""The local EDMD (local_edmd.py) on data that is not the thesis flow: a small two-dimensional turbulent flow made here, 64 x 64.
Shows what has to be set for a new data set. Needs PyTorch, NumPy and h5py; a few minutes on a CPU, faster on a GPU.
    python quickstart.py velocity     the state is an incompressible velocity field: both dictionaries, "a" and "b"
    python quickstart.py scalar       the state is one periodic field (the two-dimensional Kuramoto-Sivashinsky equation): dictionary "a" only
    python quickstart.py vorticity    a case that does not work: a patch of vorticity does not fix the velocity there, which depends on the whole field
To use other data, replace make_runs() by arrays of shape (saves, 2, n, n) for velocity or (saves, n, n) for a scalar."""
import math
import sys
import time

import torch

import local_edmd as le

N, SAVE = 64, float(sys.argv[2]) if len(sys.argv) > 2 else 0.1                                    # grid; time between saves
le.FULL = N                                          # grid on which errors are counted: here the grid of the data itself
le.SAVE_TIME = SAVE                                  # used by dictionary "b" to follow the flow back over one save (domain length 2 pi)
le.RIDGE_RUN = 5                                     # the training run on which the ridges are picked


def make_runs(ids, saves=500, nu=4e-3, dt=0.01):
    """vorticity of a forced, damped flow from random starts: {run: (saves, n, n)}, axis 1 = z, axis 2 = x"""
    k = torch.fft.fftfreq(N, 1 / N).to(le.DEV); kz, kx = torch.meshgrid(k, k, indexing="ij"); k2 = kz ** 2 + kx ** 2; inv = torch.where(k2 > 0, 1 / k2.clamp(min=1), 0 * k2)
    keep = (kz.abs() < N / 3) & (kx.abs() < N / 3); x = torch.arange(N, device=le.DEV) * 2 * math.pi / N
    force = torch.fft.fft2(2 * torch.cos(4 * x)[:, None].expand(N, N)); random = torch.Generator().manual_seed(1)

    def rate(w):
        u, v, wz, wx = (torch.fft.ifft2(f).real for f in (1j * kz * w * inv, -1j * kx * w * inv, 1j * kz * w, 1j * kx * w))      # u = -psi_z, w = psi_x, omega = laplace(psi)
        return -torch.fft.fft2(u * wx + v * wz) * keep + force - (nu * k2 + 0.05) * w
    w = torch.fft.fft2(torch.randn(len(ids), N, N, generator=random).to(le.DEV)) * keep * torch.exp(-(k2.sqrt() - 4) ** 2 / 4) * 4; out = []
    for s in range(saves + 150):                                                                                             # the first 150 saves are not used
        for _ in range(int(round(SAVE / dt))):
            a = rate(w); b = rate(w + dt / 2 * a); c = rate(w + dt / 2 * b); w = w + dt / 6 * (a + 2 * b + 2 * c + rate(w + dt * c))
        if s >= 150: out.append(torch.fft.ifft2(w).real.float())
    return {r: torch.stack([o[i] for o in out]) for i, r in enumerate(ids)}, inv, kz, kx


def make_scalar_runs(ids, saves=500, length=40.0, dt=0.02):
    """h_t = -laplace(h) - laplace^2(h) - |grad h|^2 / 2 on a periodic square of side `length`, one save per 0.2 time units, from random starts. The mean of h plays no part"""
    k = torch.fft.fftfreq(N, 1 / N, dtype=torch.float64).to(le.DEV) * 2 * math.pi / length; kz, kx = torch.meshgrid(k, k, indexing="ij"); k2 = kz ** 2 + kx ** 2; keep = (kz.abs() < k.max() * 2 / 3) & (kx.abs() < k.max() * 2 / 3)
    L = k2 - k2 ** 2; safe = torch.where(L.abs() > 1e-9, L, torch.ones_like(L)); E = torch.exp(dt * L)                       # exponential Runge-Kutta steps of second order
    P1 = torch.where(L.abs() > 1e-9, (E - 1) / safe, torch.full_like(L, dt)); P2 = torch.where((L * dt).abs() > 1e-6, (E - 1 - L * dt) / (safe ** 2 * dt), torch.full_like(L, dt / 2))

    def rest(w):
        a, b = torch.fft.ifft2(1j * kz * w).real, torch.fft.ifft2(1j * kx * w).real; f = -0.5 * torch.fft.fft2(a ** 2 + b ** 2) * keep; f[:, 0, 0] = 0; return f
    random = torch.Generator().manual_seed(2); w = torch.fft.fft2(0.1 * torch.randn(len(ids), N, N, generator=random, dtype=torch.float64).to(le.DEV)) * keep; w[:, 0, 0] = 0; out = []
    for s in range(saves + 300):                                                                                             # the first 300 saves are not used
        for _ in range(10): f = rest(w); a = E * w + P1 * f; w = a + P2 * (rest(a) - f)
        if s >= 300: out.append(torch.fft.ifft2(w).real.float())
    return {r: torch.stack([o[i] for o in out]) for i, r in enumerate(ids)}


def as_runs(fields, grid, to_state):
    """what local_edmd.fit and squared_errors expect: the state as a real field, the energy of the full field, and the part of it the grid cannot hold"""
    out = {}
    for r, V in fields.items():
        q = grid.field(to_state(V)); energy = (V.double() ** 2).flatten(1).sum(1); inside = grid.scale * (q.double() ** 2).sum((1, 2)); out[r] = dict(q=q, energy=energy, outside=(energy - inside).clamp(min=0))
    return out


def main(mode):
    omega, inv, kz, kx = make_runs([1, 2, 3, 4, 5, 6]); grid = le.Grid(N)
    if mode != "scalar": speed = (torch.fft.ifft2(1j * kz * torch.fft.fft2(omega[6]) * inv).real ** 2).mean().sqrt().item() * math.sqrt(2)
    if mode != "scalar": print(f"the flow moves {speed * SAVE * N / (2 * math.pi):.1f} grid cells per save (root mean square); a patch of half-width 2 reaches 2 cells")
    if mode == "velocity":
        W = {r: torch.fft.fft2(w) for r, w in omega.items()}
        fields = {r: torch.stack([torch.fft.ifft2(1j * kz * w * inv).real, torch.fft.ifft2(-1j * kx * w * inv).real], 1) for r, w in W.items()}                  # (saves, 2, n, n): u, then w
        runs = as_runs(fields, grid, lambda V: le.velocity_to_state(V, grid))
        settings = [dict(kind="a", features=256, patch=2, scale=1.0, noise=0.5, history=1, grid=N), dict(kind="b", products=6, patch=2, noise=0.0, history=2, grid=N)]
    else:                                                                                                                     # one field: the patches hold the field itself, not two velocity components
        class ScalarGrid(le.Grid):
            def __init__(self, n):
                super().__init__(n); self.to_u, self.to_w = torch.ones_like(self.to_u), torch.zeros_like(self.to_w)
        le.Grid = ScalarGrid; grid = le.Grid(N); field = omega if mode == "vorticity" else make_scalar_runs([1, 2, 3, 4, 5, 6]); runs = as_runs(field, grid, lambda V: torch.fft.rfft2(V) * grid.inside)          # the mean of the field (k = 0) is not part of the state
        settings = [dict(kind="a", features=256, patch=2, scale=1.0, noise=0.5, history=1, grid=N)]
    train = {r: runs[r] for r in (1, 2, 3, 4, 5)}; test = runs[6]; starts = torch.tensor(le.origins(len(test["q"])), device=le.DEV)
    still = [((test["q"][starts] - test["q"][starts + h]).double() ** 2).sum((1, 2)) + test["outside"][starts + h] for h in range(1, le.LEADS + 1)]
    print("no change     ", le.q_table(torch.stack(still, 1), torch.stack([test["energy"][starts + h] for h in range(1, le.LEADS + 1)], 1)))
    for s in settings:
        t = time.time(); model, summary = le.fit(s, train, 1, lambda m, done: len(m.passes) < 3)                             # three passes
        e, _, fe = le.squared_errors([model], test); print(f"dictionary {s['kind']}  ", le.q_table(e, fe), f"{model.parameters():,} fitted numbers, {time.time() - t:.0f} s")
    now, before = (torch.fft.rfft2(test["q"][[i]]) for i in (100, 99))                                                       # a forecast by hand: 3 saves from save 100
    for _ in range(3): now, before = model.step(now, before), now
    print("shape of a forecast:", tuple((le.state_to_velocity(now, grid, N) if mode == "velocity" else grid.field(now)).shape))


if __name__ == "__main__":
    with torch.no_grad(): main(sys.argv[1] if len(sys.argv) > 1 else "velocity")
