"""Code 159 pilot, part 1 (PROTOCOL_159_pilot.md): what makes the trained FNO and diffusion networks work on this flow?
--part nets: first-save error of the trained networks on runs 3 and 4 by wavenumber and by distance moved, their
  forecasts, the diffusion network with 1 to 20 noise-removal steps, and EDMD on the FNO's own last hidden layer.
--part ablate: the FNO retrained (4 passes) with one ingredient removed, scored on runs 3 and 4.
--part unet_direct / unet_noise: the diffusion model's U-Net trained for 30,000 steps with the settings of Code 156, once to
  predict the change directly (no noise anywhere) and once as the diffusion model: is it the network or the noise removal?
The networks are read only; runs 8, 9 and all sealed runs stay closed (except stored FNO forecasts of run 8, compared
with this port's forecasts to check the port)."""
import argparse, json, math, sys, time
import h5py, numpy as np, torch
import torch.nn.functional as F
import pilot159 as P
from pilot159 import DEV, SC, N, g, hat, say, to_q, where, qtable, qline

R = "/scratch/bhwang10/k154/drive_mirror"


def band(V, n):
    """velocity on the 128 grid -> n x n grid, modes -(n/2-1)..n/2-1 in each direction (Code 154's downsample)"""
    m = V.shape[-1]; h = n // 2 - 1; keep = torch.tensor(list(range(h + 1)) + list(range(m - h, m)), device=V.device); kd = torch.tensor(list(range(h + 1)) + list(range(n - h, n)), device=V.device)
    A = torch.fft.fft2(V); B = torch.zeros(*V.shape[:2], n, n, dtype=A.dtype, device=V.device); B[:, :, kd[:, None], kd[None]] = A[:, :, keep[:, None], keep[None]]
    return torch.fft.ifft2(B).real * (n / m) ** 2


# ------------------------------------------------------------------ FNO (port of Code 157b's fnoStep; arrays are (batch, channel, x2, x1))
def fno_load(f, dtype=torch.float32):
    with h5py.File(f, "r") as h:
        M = {k: torch.tensor(np.array(h["v/M/" + k]), device=DEV) for k in h["v/M"]}; q = float(np.array(h["v/q"]).ravel()[0])
    d, m = int(M["depth"].item()), int(M["m"].item()); p = dict(depth=d, m=m, q=q); c = torch.complex64 if dtype == torch.float32 else torch.complex128
    for k in ["Wl", "W1", "W2"] + [f"Wp{l}" for l in range(1, d + 1)]: p[k] = M[k].T.to(dtype)
    for k in ["bl", "b1", "b2"] + [f"bp{l}" for l in range(1, d + 1)]: p[k] = M[k].ravel().to(dtype)
    for l in range(1, d + 1):
        s = torch.complex(M[f"Sr{l}"], M[f"Si{l}"]).to(c); p[f"S{l}"] = torch.cat([torch.cat([s[0], s[2]], 3), torch.cat([s[1], s[3]], 3)], 2)   # (out, in, k2, k1)
    return p


def pw(W, b, x): return torch.einsum("oi,bixy->boxy", W, x) + b[None, :, None, None]


def fno_hidden(p, x):
    n = x.shape[-1]; m = p["m"]
    if "pos" in p: x = torch.cat([x, p["pos"].expand(x.shape[0], -1, -1, -1)], 1)
    kk = torch.tensor(list(range(m)) + list(range(n - m, n)), device=DEV); x = pw(p["Wl"], p["bl"], x); full = 2 * m == n
    for l in range(1, p["depth"] + 1):
        A = torch.fft.fft2(x); A = A if full else A[:, :, kk[:, None], kk[None]]; Y = torch.einsum("bixy,oixy->boxy", A, p[f"S{l}"])
        if not full: Z = torch.zeros(x.shape[0], Y.shape[1], n, n, dtype=Y.dtype, device=DEV); Z = Z.index_put((torch.arange(Z.shape[0], device=DEV)[:, None, None, None], torch.arange(Z.shape[1], device=DEV)[None, :, None, None], kk[None, None, :, None], kk[None, None, None, :]), Y); Y = Z
        x = torch.fft.ifft2(Y).real + pw(p[f"Wp{l}"], p[f"bp{l}"], x)
        if l < p["depth"]: x = F.gelu(x)
    return F.gelu(pw(p["W1"], p["b1"], x))


def fno_step(p, x, prev=None): return x + pw(p["W2"], p["b2"], fno_hidden(p, x if prev is None else torch.cat([x, prev], 1)))


def stats(f, data):
    """channel mean and standard deviation the network was trained with (Code 157f kept them in an old-format .mat file, which
    this environment cannot read; they are the ones stored with the 128 x 128 data)"""
    keys, f = (("vm", "vs"), f) if h5py.is_hdf5(f) else (("stats/mean", "stats/std"), data)
    with h5py.File(f, "r") as h: return [torch.tensor(np.array(h[k]).ravel(), device=DEV, dtype=torch.float32).view(1, 2, 1, 1) for k in keys]


# ------------------------------------------------------------------ scoring on runs 3 and 4 (fields kept on the 128 grid in memory)
class Check:
    def __init__(s, path, cap=10 ** 9):
        s.V, s.fe = {}, {}
        with h5py.File(path, "r") as f:
            for r in P.CHECK: s.V[r] = torch.from_numpy(f[f"run_{r}/V"][:cap]); s.fe[r] = torch.tensor(np.asarray(f[f"run_{r}/FE"], dtype=np.float64).ravel()[:cap])

    def one(s, step, n, every=5, bs=32):       # step: (previous, current) velocity at n x n -> next
        def it():
            for r in P.CHECK:
                t = torch.arange(1, len(s.V[r]) - 1, every)
                for a in range(0, len(t), bs):
                    j = t[a:a + bs]; A, B, C = (s.V[r][j + d].to(DEV) for d in (-1, 0, 1)); yield to_q(B), to_q(step(band(A, n) if n < 128 else A, band(B, n) if n < 128 else B)), to_q(C)
        return where(it())

    def roll(s, step, n, H=40, every=20, bs=32, first=lambda x: x, mean=lambda x: x):
        """first(x0) prepares the state (e.g. copies for an ensemble), mean() turns the state into the point forecast"""
        E, FE, sc = [], [], (256 / n) ** 2
        for r in P.CHECK:
            o = torch.arange(50, len(s.V[r]) - P.H, every)
            for a in range(0, len(o), bs):
                j = o[a:a + bs]; b = (lambda v: band(v, n)) if n < 128 else (lambda v: v); p, c = first(b(s.V[r][j - 1].to(DEV))), first(b(s.V[r][j].to(DEV))); e = torch.zeros(len(j), H, dtype=torch.float64)
                for h in range(H):
                    p, c = c, step(p, c); T = b(s.V[r][j + h + 1].to(DEV)); m = mean(c)
                    e[:, h] = (sc * ((m - T).double() ** 2).sum((1, 2, 3)) - sc * (T.double() ** 2).sum((1, 2, 3))).cpu() + s.fe[r][j + h + 1]
                E.append(e); FE.append(torch.stack([s.fe[r][j + h + 1] for h in range(H)], 1))
        return qtable(torch.cat(E), torch.cat(FE))


def report(out, name, one, roll, f):
    out[name] = dict(diag=one, Q_runs34=roll); say(f"{name}: first save {one['one_save']:.4f} ({one['one_save_of_change']:.3f} of the change)" + (f" | runs 3+4 Q1/2/5/10/20/40 {qline(roll)}" if roll else "")); json.dump(out, open(f, "w"), indent=1)


# ------------------------------------------------------------------ part 1: the trained networks
def nets(a, out):
    C = Check(a.check, 400 if a.dry else 10 ** 9); evr = 100 if a.dry else 20
    for lab, d, n in (("FNO 64 x 64, 16 passes", "long_157b", 64), ("FNO 128 x 128, 16 passes", "long_157f", 128)):
        p = fno_load(f"{R}/{d}/nets/net_m32_w64_p16_s1.mat"); m, s = stats(f"{R}/{d}/prep_{d[5:]}.mat", a.data); step = lambda q, c: fno_step(p, (c - m) / s) * s + m
        with torch.no_grad():
            if n == 64:                           # does the port reproduce the MATLAB network? (stored forecasts of run 8, first origins)
                with h5py.File(f"{R}/{d}/nets/net_m32_w64_p16_s1.mat", "r") as h, h5py.File(a.data, "r") as v:
                    Y = torch.tensor(h[h["v/Y"][7, 0]][0:3, :8], device=DEV); x = band(torch.from_numpy(v["run_8/V"][[50 + 20 * i for i in range(8)]]).to(DEV), 64); x = (x - m) / s
                    for i in range(3): x = fno_step(p, x); say(f"port check, save {i + 1}: largest difference to MATLAB {float((x - Y[i]).abs().max()):.1e} (field size {float(Y[i].abs().max()):.1f})")
            report(out, lab, C.one(step, n), C.roll(step, n, every=evr), a.out)
            if n == 64: fno_dictionary(a, out, p, m, s, C)
    sys.path.insert(0, a.diff); from model import EDM, UNet; ck = torch.load(f"{a.diff}/runs/lr2e-4/model.pt", map_location="cpu"); net = EDM(UNet()); net.load_state_dict(ck["ema"]); net = net.to(DEV).eval()
    with h5py.File(a.data, "r") as h: m, s, dm, ds = (torch.tensor(np.array(h["stats/" + k]).ravel(), device=DEV).float().view(1, 2, 1, 1) for k in ("mean", "std", "dmean", "dstd"))

    def sampler(steps, members, gen):
        def step(p, c):
            cond = torch.cat([(p - m) / s, (c - m) / s], 1).repeat_interleave(members, 0) if members > 1 else torch.cat([(p - m) / s, (c - m) / s], 1)
            with torch.autocast(DEV, torch.bfloat16, enabled=DEV == "cuda"):
                if steps == 1: t = torch.full((cond.shape[0],), 80.0, device=DEV); d = net(80.0 * torch.randn(cond.shape[0], 2, 128, 128, device=DEV, generator=gen), t, cond)
                else: d = net.sample(cond, steps, gen)
            d = d.float() * ds + dm
            return c + (d.view(-1, members, 2, 128, 128).mean(1) if members > 1 else d)
        return step
    with torch.no_grad():
        for steps, mem in ((1, 1), (2, 1), (3, 1), (5, 1), (20, 1), (20, 16)):   # members averaged at every save here; the thesis model averages whole forecasts
            gen = torch.Generator(device=DEV).manual_seed(1); f = sampler(steps, mem, gen); ev = 400 if a.dry else (100 if mem > 1 else 50 if steps > 5 else 20)
            report(out, f"diffusion network, {steps} step{'s' * (steps > 1)}, {mem} sample{'s' * (mem > 1)}", C.one(f, 128, every=ev, bs=32 if mem == 1 else 8), C.roll(f, 128, every=100, bs=32) if mem == 1 else None, a.out)


def fno_dictionary(a, out, p, m, s, C):
    """EDMD whose dictionary is the FNO's last hidden layer (128 trained channels), K refitted by least squares per wavenumber"""
    D = P.load(a.data, P.TRAIN[:2] + P.VAL if a.dry else P.TRAIN + P.VAL, 300 if a.dry else 10 ** 9); D.update(P.load(a.check, P.CHECK, 400 if a.dry else 10 ** 9))
    if a.dry: P.TRAIN[:] = P.TRAIN[:2]
    hi = torch.zeros(g.nk, device=DEV); lo = hi + 1e30
    for q, _, _ in P.batches(D, P.TRAIN, 5, 256): hi = torch.maximum(hi, g.sel(q).abs().max(0).values); lo = torch.minimum(lo, g.sel(q).abs().min(0).values)
    cap = (lo, hi)

    class Hid:
        n = 128
        def __call__(self, f): return fno_hidden(p, (g.vel(f[0]) - m) / s)
    st, res = P.fit(P.Stage(Hid(), False, None), D, tag="EDMD on the FNO's trained dictionary (K per wavenumber)"); P.run_model(st, D, cap, res, out, res["tag"]); res["diag"] = P.one_save_diag(st.step, D); del D


# ------------------------------------------------------------------ part 2: FNO with one ingredient removed
def fno_init(m, w, depth, proj, seed, cin=2):
    ge = torch.Generator().manual_seed(seed); r = lambda *z: torch.randn(*z, generator=ge); p = dict(Wl=r(w, cin) / math.sqrt(cin), bl=torch.zeros(w), W1=r(proj, w) / math.sqrt(w), b1=torch.zeros(proj), W2=r(2, proj) / math.sqrt(proj) * 0.1, b2=torch.zeros(2))
    for l in range(1, depth + 1): p[f"S{l}"] = torch.complex(r(w, w, 2 * m, 2 * m), r(w, w, 2 * m, 2 * m)) / w ** 2; p[f"Wp{l}"] = r(w, w) / math.sqrt(w); p[f"bp{l}"] = torch.zeros(w)
    return {k: v.to(DEV).requires_grad_() for k, v in p.items()}


def ablate(a, out, extra=None):
    C = Check(a.check, 400 if a.dry else 10 ** 9); m, s = stats(f"{R}/long_157b/prep_157b.mat", a.data); X = {}
    with h5py.File(a.data, "r") as f:
        for r in ([1, 15] if a.dry else P.TRAIN + P.VAL):
            V = f[f"run_{r}/V"]; n = 300 if a.dry else V.shape[0]; X[r] = torch.cat([((band(torch.from_numpy(V[i:min(i + 500, n)]).to(DEV), 64) - m) / s) for i in range(0, n, 500)])
    say("training runs read"); idx = [(r, t) for r in X for t in range(len(X[r]) - 4)]; runs = list(X)
    o = torch.arange(64, device=DEV) * 2 * math.pi / 64; c0, c1 = torch.meshgrid(o, o, indexing="ij"); pos = torch.stack([c1.cos(), c1.sin(), c0.cos(), c0.sin()])[None]      # where on the periodic domain
    todo = (("4 layers, 4-step loss, with position inputs", 4, 4),) if extra == "pos" else (("4 layers, 4-step loss, two saves as input", 4, 4),) if extra == "two" else (("4 layers, 4-step loss (as trained)", 4, 4), ("4 layers, 1-step loss", 4, 1), ("2 layers, 4-step loss", 2, 4), ("1 layer, 4-step loss", 1, 4), ("1 layer, 1-step loss", 1, 1))
    for lab, depth, roll in todo:
        two = extra == "two"; p = fno_init(32, 64, depth, 128, 1, {"pos": 6, "two": 4}.get(extra, 2)); M = dict(depth=depth, m=32, **(dict(pos=pos) if extra == "pos" else {})); ix = [(r, t) for r, t in idx if t > 0 or not two]; par = list(p.values()); opt = torch.optim.Adam(par, lr=1e-3); nIt = 30 if a.dry else round(4 * len(idx) / 16); rng = np.random.default_rng(1001); w = max(1, round(0.3 * nIt)); t0 = time.time()
        for it in range(1, nIt + 1):
            lr = 1e-3 * (0.04 + 0.96 * it / w) if it <= w else max(1e-3 * 0.5 * (1 + math.cos(math.pi * (it - w) / max(1, nIt - w))), 1e-6)
            for gr in opt.param_groups: gr["lr"] = lr
            j = [ix[i] for i in rng.integers(len(ix), size=16)]; x = torch.stack([X[r][t] for r, t in j]); xp = torch.stack([X[r][t - 1] for r, t in j]) if two else None; loss = 0
            for k in range(1, roll + 1):
                x, xp = fno_step({**p, **M}, x, xp), x if two else None; T = torch.stack([X[r][t + k] for r, t in j]); loss = loss + (torch.sqrt(((x - T) ** 2).sum((1, 2, 3))) / (torch.sqrt((T ** 2).sum((1, 2, 3))) + 1e-6)).mean() / roll
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if it % max(1, nIt // 4) == 0: say(f"   {lab}: iteration {it}/{nIt}, loss {float(loss):.4f}, {(time.time() - t0) / it:.3f} s each")
        with torch.no_grad():
            step = lambda q, c: fno_step({**p, **M}, (c - m) / s, (q - m) / s if two else None) * s + m; report(out, f"FNO 64 x 64, 4 passes, {lab}", C.one(step, 64), C.roll(step, 64, every=100 if a.dry else 20), a.out)


# ------------------------------------------------------------------ part 3: the same U-Net with and without noise removal
def unet(a, out, direct):
    sys.path.insert(0, a.diff); from model import EDM, UNet; from data import PairDataset, load_runs, load_stats; import copy
    torch.manual_seed(1); np.random.seed(1); tr = [1, 2] if a.dry else P.TRAIN + P.VAL; R0 = load_runs(a.data, tr); R0 = {r: (v[:300], f[:300]) for r, (v, f) in R0.items()} if a.dry else R0
    st = load_stats(a.data); ds = PairDataset(R0, st); dl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True, drop_last=True, num_workers=0 if a.dry else 6, pin_memory=True); steps = 30 if a.dry else 30000
    model = EDM(UNet()).to(DEV); ema = copy.deepcopy(model).eval(); opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-6); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-4, total_steps=steps, pct_start=0.1 if a.dry else 0.05)
    one = lambda net, cond: net.net(torch.zeros(cond.shape[0], 2, 128, 128, device=DEV), cond, torch.zeros(cond.shape[0], device=DEV)); step, t0 = 0, time.time()
    while step < steps:
        for cond, target in dl:
            cond, target = cond.to(DEV, non_blocking=True), target.to(DEV, non_blocking=True)
            with torch.autocast(DEV, torch.bfloat16): loss = ((one(model, cond) - target) ** 2).mean() if direct else model.loss(target, cond)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); step += 1
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()): pe.mul_(0.999).add_(pm.detach(), alpha=0.001)
            if step % (10 if a.dry else 2000) == 0: say(f"step {step} loss {float(loss):.4f}, {(time.time() - t0) / step:.3f} s each")
            if step >= steps: break
    torch.save(ema.state_dict(), a.out.replace(".json", ".pt")); del model, opt; m, s, dm, dsd = (torch.tensor(st[k], device=DEV).view(1, 2, 1, 1) for k in ("mean", "std", "dmean", "dstd")); C = Check(a.check, 400 if a.dry else 10 ** 9)
    with torch.no_grad():
        for k in ((1,) if direct else (5, 20)):
            gen = torch.Generator(device=DEV).manual_seed(1)

            def f(p, c):
                cond = torch.cat([(p - m) / s, (c - m) / s], 1)
                with torch.autocast(DEV, torch.bfloat16): d = one(ema, cond) if direct else ema.sample(cond, k, gen)
                return c + d.float() * dsd + dm
            report(out, f"U-Net, 30,000 training steps, {'trained to predict the change directly' if direct else f'trained as the diffusion model, {k} noise-removal steps, one sample'}", C.one(f, 128, every=50), C.roll(f, 128, every=100), a.out)


if __name__ == "__main__":
    q = argparse.ArgumentParser(); q.add_argument("--part", required=True); q.add_argument("--out", required=True); q.add_argument("--dry", action="store_true"); q.add_argument("--data", default="kf128_trainval.h5"); q.add_argument("--check", required=True); q.add_argument("--diff", default="."); a = q.parse_args(); o = {}
    dict(nets=nets, ablate=ablate, ablate_pos=lambda a, o: ablate(a, o, "pos"), ablate_two=lambda a, o: ablate(a, o, "two"), unet_direct=lambda a, o: unet(a, o, True), unet_noise=lambda a, o: unet(a, o, False))[a.part](a, o); say("DIAG159 DONE", a.part)
