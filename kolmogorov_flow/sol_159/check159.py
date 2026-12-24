"""Checks of local_edmd.py before it is frozen: it must do what the pilot code (pilot159.py) does. Uses 300 saves of training
runs 1, 2 and 15 only. Prints the largest relative difference of every check and stops at the first one that is too large.
Usage: P159_N=64 python check159.py [--data kf128_trainval.h5]   (P159_N=128 for the finer grid)"""
import argparse
import os
import tempfile

import torch

import local_edmd as le
import pilot159 as pilot


def close(name, a, b, tol):
    d = float((a - b).abs().max() / b.abs().max().clamp(min=1e-30)); print(f"{name:<62s} {d:.1e}", flush=True)
    assert d <= tol, f"{name}: difference {d:.2e} is above {tol:.0e}"


def main():
    p = argparse.ArgumentParser(); p.add_argument("--data", default="kf128_trainval.h5"); a = p.parse_args()
    n = pilot.N; grid = le.Grid(n); which = [1, 2, 15]
    runs = le.load_runs(a.data, which, grid, 300); old = pilot.load(a.data, which, 300)
    for r in which:
        close(f"run {r}: state", runs[r]["q"], old[r]["q"], 1e-5); close(f"run {r}: energy left out, relative to all of it", runs[r]["outside"] + runs[r]["energy"], old[r]["tr"] + old[r]["FE"], 1e-6)
    spectra, lo, hi = le.spectra_and_range(runs, grid); S, Sd = spectra["state"], spectra["change"]
    q = runs[1]["q"]; now, before, after = (torch.fft.rfft2(q[t:t + 8]) for t in (100, 99, 101)); R = n // 64

    # kind b, passes 1 and 2: every column of the design matrix, then the forecast of a fitted pass
    pods = lambda k: [pilot.LocalPOD(S, 5 * R, 8)] + [pilot.LocalPOD(Sd, 5 * R, 8)] * k
    setting = dict(kind="b", products=8, patch=5, noise=0.0, history=2, grid=n)
    p1 = le.Pass(le.make_observables(setting, 1, spectra, grid, None, 1), grid, 2, False, True)
    s1 = pilot.Stage(pilot.Join([pilot.Advected(True, False, ("extrap",), (1, 0, -1)), pilot.Products(pods(1))]), True, None, mirror=True)
    close("b, pass 1: columns", p1.design(now, before, None), s1.design(now, before), 2e-4)
    samples = le.Samples(runs, grid, 16); le.fit_pass(p1, samples, 4e9); s1.a = p1.a
    close("b, pass 1: forecast of one save", p1.predict(now, before, None), s1.step(now, before), 1e-4)
    p2 = le.Pass(le.make_observables(setting, 2, spectra, grid, p1, 1), grid, 2, True, True)
    s2 = pilot.Stage(pilot.Join([pilot.Advected(True, True, ("est",), (1, 0, -1), pilot.source(s1)), pilot.Products(pods(2))]), True, s1, mirror=True)
    close("b, pass 2: columns", p2.design(now, before, p1.predict(now, before, None)), s2.design(now, before), 5e-4)
    samples.update(p1); est = torch.fft.rfft2(samples.estimate[1][100:108]); close("stored estimate of the next save", est, p1.predict(now, before, None), 1e-4)

    # kind a: random features with the same random numbers
    setting = dict(kind="a", features=64, patch=2, scale=0.5, noise=1.0, history=1, grid=n)
    f = le.RandomFeatures([le.LocalPOD(S, 2 * R, 40, grid)], 64, 0.5, 7); pa = le.Pass(f, grid, 1, False, False)
    sa = pilot.Stage(pilot.RandomFeatures([pilot.LocalPOD(S, 2 * R, 40)], 64, 0.5, 1.0, 7), False, None, mirror="linear")
    close("a, pass 1: columns", pa.design(now, before, None), sa.design(now, before), 2e-4)

    # least squares: against the pilot's solver, and split into groups of wavenumbers against all at once
    G, c, m = le.normal_equations(pa, samples, [1, 2], torch.arange(200, device=le.DEV)); d = torch.sqrt(torch.diagonal(G, dim1=1, dim2=2).real / m)
    fields = lambda x: torch.einsum("bjk,kj->bk", pa.design(now, before, None)[:, :, :200], x)
    close("ridge fit: fitted change", fields(le.ridge_solve(G, c, m, 1e-3, pa.linear)), fields(pilot.solve(G / m, c[:, :, 0] / m, d, 1e-3, sa.nl)), 1e-3)
    r1 = le.fit_pass(pa, samples, 4e9); whole = pa.a.clone(); r2 = le.fit_pass(pa, samples, 16 * pa.columns ** 2 * 300); assert r2["groups"] > r1["groups"] == 1
    close(f"fit in {r2['groups']} groups of wavenumbers", pa.a, whole, 1e-4)

    # noise: half of its variance shared by the two saves, total size as asked
    size = torch.linspace(1, 2, len(grid.fitted), device=le.DEV); x = [[grid.pick(y) for y in le.Samples(runs, grid, 16, size, 3).draw(1, b, 64)] for b in range(40)]
    both, last = (torch.cat(y) for y in zip(*x)); close("noise: total size per wavenumber", (both + last).abs().pow(2).mean(0).view(-1)[:1500].mean(), (size ** 2)[:1500].mean(), 0.02)
    close("noise: shared part", both.abs().pow(2).mean(), (size ** 2).mean() / 2, 0.02)

    # a whole fit with noise and two passes, scored by both codes, and read back from its file
    model, _ = le.fit(setting, runs, 1, lambda m, s: len(m.passes) < 2, memory=4e9)
    e, e1, fe = le.squared_errors([model], runs[2]); t = pilot.rollout(model.step, old, [2], (model.smallest, model.largest)); t.pop("sq_per_origin")
    close("forecast errors Q1 ... Q40", torch.tensor(list(le.q_table(e, fe).values())), torch.tensor(list(t.values())), 2e-3); close("mean forecast of one model", e, e1, 1e-12)
    with tempfile.TemporaryDirectory() as d:
        torch.save(model, os.path.join(d, "m.pt")); again = torch.load(os.path.join(d, "m.pt"), map_location=le.DEV, weights_only=False)
    close("model read back from its file", le.squared_errors([again], runs[2])[0], e, 1e-12)
    e2, e21, _ = le.squared_errors([model, le.fit(setting, runs, 2, lambda m, s: len(m.passes) < 2, memory=4e9)[0]], runs[2])
    print(f"two seeds: error of their mean {float(e2.mean()):.4g}, mean error of one {float(e21.mean()):.4g}"); assert float(e2.mean()) < float(e21.mean())
    capped, _ = le.fit(setting, runs, 1, lambda m, s: len(m.passes) < 2, memory=16 * 70 ** 2 * 300, hours=1e-6); assert capped.over_cap and not capped.passes; print("a fit over the time cap stops after its first group of wavenumbers")
    print("ALL CHECKS PASSED", n)


if __name__ == "__main__":
    main()
