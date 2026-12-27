# Vorticity of the long runs of Code 157e (2,000 saves, 128 x 128) and of the true flow at the same times, for long_video.py:
# python extract_long_157.py <long_157 folder> <coords_157a.mat> <sol_diffusion folder> <output.npz>   (on Sol, h5py)
# Stored in 8 bits, -20 to 20 (0.157 per step). Saves that are not finite, or larger than 1e6, are marked in "ok".
import sys, json, numpy as np, h5py
D, CO, SD, out = sys.argv[1:]; F = h5py.File(D + "/figdata_157.mat", "r"); FR = F["FR"]; n = FR["unet"].shape[0]; run, org = int(FR["run"][0, 0]), int(FR["origin"][0, 0])
def vort(V, g=128):                                              # V: saves x (u, w) x z x x  ->  w_x - u_z on the g x g grid
    m = V.shape[-1]; k = np.fft.fftfreq(m, 1 / m); k[m // 2] = 0; h = np.fft.fft2(V.astype(np.float64)); W = 1j * k[None, None, :] * h[:, 1] - 1j * k[None, :, None] * h[:, 0]
    if m != g:
        q = min(m, g) // 2 - 1; ix = np.r_[0:q + 1, -q:0]; G = np.zeros((len(V), g, g), complex); G[np.ix_(range(len(V)), ix, ix)] = W[np.ix_(range(len(V)), ix, ix)]; W = G * (g / m) ** 2
    return np.fft.ifft2(W).real
C = h5py.File(CO, "r"); cell = lambda a, j: C[C[a][()].ravel()[j]]; rk = C["rkAll"][()].ravel(); sel = cell("sel", int(np.where(rk == 1000)[0][0]))[()].ravel().astype(int) - 1
bas = cell("bases", -1); BL = [C[r] for r in bas["blocks"][()].ravel()]; r0 = int(bas["r"][0, 0])
cx = lambda a: a["real"] + 1j * a["imag"] if a.dtype.names else a.astype(complex)
P = [(int(b["f"][0, 0]) - 1, b["rows"][()].ravel().astype(int) - 1, int(b["m"][0, 0]), bool(b["real_mode"][0, 0]), cx(b["U"][()]).T) for b in BL]
def pod(Y):                                                      # saves x 1000 coordinates -> velocity fields 256 x 256 (reconQ of Code 157e)
    Z = np.zeros((len(Y), r0)); Z[:, sel] = Y; H = np.zeros((len(Y), 512, 256), complex)
    for f, rows, m, real, U in P:
        if real: H[:, :, f] = Z[:, rows] @ U.T
        else:
            a = (Z[:, rows[:m]] + 1j * Z[:, rows[m:]]) / np.sqrt(2) @ U.T; H[:, :, f] = a; H[:, :, 256 - f] = a.conj()
    q = np.fft.ifft(H, axis=2).real * 16; return np.stack([q[:, :256], q[:, 256:]], 1).swapaxes(2, 3)          # rows of Q are x, columns z
def go(read, conv):
    W, ok = np.zeros((n, 128, 128), np.uint8), np.zeros(n, bool)
    for a in range(0, n, 100):
        with np.errstate(all="ignore"):
            v = read(a, min(a + 100, n)); good = np.isfinite(v).reshape(len(v), -1).all(1); v = np.where(good.reshape(-1, *[1] * (v.ndim - 1)), v, 0); w = conv(v); ok[a:a + 100] = good & (abs(w).max((1, 2)) < 1e6)
        W[a:a + 100] = np.clip((w + 20) / 40 * 255, 0, 255).round()
    return W, ok
z = {}; T = h5py.File(SD + "/kf128_test3536.h5", "r")[f"run_{run}/V"]; dif = np.load(f"{SD}/test157/seed1_run{run}/free_run_fields.npy", mmap_mode="r"); assert dif.shape == (n, 2, 128, 128)
src = {"truth": (lambda a, b: T[org + a:org + b], vort), "diffusion": (lambda a, b: np.array(dif[a:b]), vort)}
for m in ("fno", "fno128", "fno128two", "local_a", "local_b", "unet"): src[m] = (lambda a, b, m=m: FR[m][a:b], vort)
for m in ("edmd", "twoscale", "esn"): src[m] = (lambda a, b, m=m: FR[m][a:b], lambda Y: vort(pod(Y)))
for m, (rd, cv) in src.items():
    z[m], z["ok_" + m] = go(rd, cv); msg = ""
    if m != "truth":                                             # against the vorticity that Code 157e saved for the first 200 saves
        ref = F[f"frs/{m}/fields"][0:200:40][:, ::2, ::2]; msg = "largest difference from Code 157e %.2f" % np.abs(np.clip(ref, -20, 20) - (z[m][0:200:40] / 255. * 40 - 20)).max()
    print(m, "finite saves", int(z["ok_" + m].sum()), msg, flush=True)
np.savez_compressed(out, start_run=run, start=org, **z); print("written", out)
