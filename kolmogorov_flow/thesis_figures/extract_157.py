# Small file with what the comparison figures and videos of Code 157 need: python extract_157.py <long_157 folder> <output.npz>   (on Sol, h5py)
# Start point of the pictures: the first of the preset figure origins of the first test run (fixed before the scores were read).
import sys, re, numpy as np, h5py
D, out = sys.argv[1:]
MODELS = ["edmd", "twoscale", "fno", "esn", "diffusion", "fno128", "fno128two", "local_a", "local_b", "unet"]    # order of Code 157e's tables
R, F = h5py.File(D + "/results_157.mat", "r"), h5py.File(D + "/figdata_157.mat", "r")
z = {"models": MODELS}
for k in ("Q2", "Q5", "Q20", "Q40"):
    z["tab_" + k], z["tab1_" + k], z["origins_" + k] = R["tab/" + k][()].T, R["tab1/" + k][()].T, R["Q/" + k][()].T     # value and 95% interval; per origin
for k in ("qc", "qe", "qL", "qS"):
    z[k] = R[k][()].T                                                                                               # leads x models
for k in R["D"]:
    z["D_" + k] = np.ravel(R["D/" + k][()])
z["spec"], z["spec_leads"] = F["spec/E"][()].T, np.ravel(F["spec/leads"][()])                                       # wavenumber x lead x (truth, models)
names = sorted(F["fig"], key=lambda s: tuple(int(v) for v in re.findall(r"\d+", s)))
g = F["fig/" + names[0]]; z["start"] = names[0]
half = lambda a: a.astype(np.float32).clip(-6e4, 6e4).astype(np.float16)
for m in ["truth"] + MODELS:
    z["w_" + m] = half(g[m][()])                                                                                    # lead x z x x
z["EtrL"], z["EtrS"] = F["frs/EtrL"][0, 0], F["frs/EtrS"][0, 0]
for m in MODELS:
    s = F["frs/" + m]
    for k in ("eL", "eS", "energy", "enstrophy", "ratioL", "ratioS", "ac"):
        z[f"free_{m}_{k}"] = np.ravel(s[k][()])
    z["freew_" + m] = half(s["fields"][()][:, ::2, ::2])
np.savez(out, **z); print("written", out, names[0], "origins", z["origins_Q20"].shape)
