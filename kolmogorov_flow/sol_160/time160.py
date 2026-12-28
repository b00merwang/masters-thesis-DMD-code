"""Code 160a for the PyTorch models of Code 157: forecast time, operations and memory of the diffusion model, the U-Net and the
two local EDMDs (protocols/PROTOCOL_160_efficiency_all_models.md). kolmogorov_flow_160a_time.m does the same for the MATLAB models.
One 20-save forecast from one start point of hold-out run 8, made by the functions that Code 157 uses. The clock starts with the
input on the device and stops when the forecast is finished there. Runs 35 and 36 are not read. Without a visible GPU, the CPU is timed.
Usage: python time160.py --out long_160 [--dry]"""
import argparse, json, os, sys, time

import h5py
import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.flop_counter import FlopCounterMode

CODE = "/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow"; MIRROR = "/scratch/bhwang10/k154/drive_mirror"; SD = CODE + "/sol_diffusion"
sys.path[:0] = [SD, CODE + "/sol_159"]
import forecast157h
import local_edmd as le
from data import load_stats
from model import EDM, UNet

DEV = "cuda" if torch.cuda.is_available() else "cpu"
RUN, H, STARTS, MEMBERS = 8, 20, 20, 16
VALUES = {"add", "add_", "sub", "rsub", "mul", "mul_", "div", "div_", "neg", "pow", "sqrt", "exp", "log", "sin", "cos", "tanh", "silu", "clamp",
          "clamp_min", "where", "floor", "remainder", "conj_physical", "abs", "reciprocal", "sum", "mean", "avg_pool2d"}     # one operation per number


class Operations(TorchDispatchMode):
    """Real operations of everything that runs inside: a multiplication and an addition count as two, one per function value, 2.5 N log2 N
    per real Fourier transform of N numbers (5 N log2 N if complex). Moving, copying and indexing numbers is not counted."""

    def __init__(self):
        super().__init__(); self.total = self.products = 0; self.unknown = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {})); name = func.overloadpacket.__name__; x = out[0] if isinstance(out, (tuple, list)) and len(out) else out
        if not isinstance(x, torch.Tensor): return out
        n = x.numel(); c = x.is_complex()
        if name in ("mm", "bmm"): k = 2 * n * args[0].shape[-1] * (4 if c else 1); self.products += k
        elif name in ("addmm", "baddbmm"): k = 2 * n * args[1].shape[-1] * (4 if c else 1); self.products += k
        elif name in ("convolution", "_convolution", "cudnn_convolution", "mkldnn_convolution", "convolution_overrideable"): k = 2 * n * int(np.prod(args[1].shape[1:])); self.products += k
        elif "scaled_dot_product" in name:                                    # queries, keys and values of shape (batch, heads, length, size)
            q, v = args[0], args[2]; k = 4 * q.shape[0] * q.shape[1] * q.shape[2] * v.shape[2] * q.shape[3]; self.products += k
        elif name.startswith("_fft"):
            a = args[0]; dims = args[1]; real = "r2c" in name or "c2r" in name; full = x if "c2r" in name else a
            N = int(np.prod([full.shape[d] for d in dims])); k = (2.5 if real else 5) * full.numel() * np.log2(N)
        elif name in ("group_norm", "native_group_norm"): k = 8 * args[0].numel()
        elif name == "_softmax": k = 3 * n
        elif name in VALUES:
            m = max([n] + [a.numel() for a in args if isinstance(a, torch.Tensor)]) if name in ("sum", "mean", "avg_pool2d") else n
            k = m * ((6 if name.startswith(("mul", "div")) else 2) if c else 1)
        else: k = 0; self.unknown.add(name)
        self.total += k
        return out


def sync():
    if DEV == "cuda": torch.cuda.synchronize()


PARTS = ""


def clock(f, budget):
    """seconds of f(j) for the start points j, after 3 warm-ups. If the 23 forecasts would take longer than `budget` seconds: 1 warm-up
    and as many start points as fit in the budget, at least 3"""
    f(0); sync(); t = time.perf_counter(); f(0); sync(); one = time.perf_counter() - t; n = STARTS
    if (n + 3) * one <= budget: f(0); f(0); sync()
    else: n = min(n, max(3, int(budget / one)))
    out = []
    for j in range(n):
        t = time.perf_counter(); f(j); sync(); out.append(time.perf_counter() - t)
    return out


def memory_start():
    """the peak memory counts from here"""
    if DEV == "cuda": torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); return torch.cuda.memory_allocated()
    with open("/proc/self/clear_refs", "w") as f: f.write("5")
    return peak()


def peak():
    if DEV == "cuda": return torch.cuda.max_memory_allocated()
    return next(int(x.split()[1]) * 1024 for x in open("/proc/self/status") if x.startswith("VmHWM"))


def row(name, one, every, count, fitted, fixed, size, precision, budget, times=1, note="", count_ops=None):
    """times one seed, network or sample (one) and the whole model (every); times: (the forecast is `times` as long as what is timed)"""
    start = memory_start(); r = dict(name=name, seeds=count, precision=precision, fitted_one=fitted, fixed_one=fixed, model_bytes_all=size, note=note)
    for key, f in (("one", one), ("all", every)):
        if f is None: continue
        if key == "all" and count == 1: r[key] = r["one"]; continue                             # one fit is the whole model
        # on the CPU every timed row is saved at once, so that a job that ends early is continued by the next one on the same type of CPU
        part = f"{PARTS}/{name.replace(' ', '_')}_{key}.json" if PARTS else ""
        if part and os.path.exists(part): r[key] = json.load(open(part)); print("from an earlier job:", end=" "); continue
        r[key] = [t * times for t in clock(f, budget)]
        if part: json.dump(r[key], open(part, "w"))
    r["peak_bytes"] = peak() if DEV == "cuda" else size + max(0, peak() - start)
    f = count_ops or one
    with FlopCounterMode(display=False) as check, torch.no_grad(): f(0)
    with Operations() as ops, torch.no_grad(): f(0)
    r["ops_one"] = float(ops.total) * times; r["ops_all"] = r["ops_one"] * count; r["products_one"] = float(ops.products) * times; r["products_pytorch"] = float(check.get_total_flops()) * times
    med = lambda k: f"{np.median(r[k]):.4f} s, {len(r[k])} start points" if k in r else "not timed"
    print(f"{name:20s} one {med('one')}; whole model ({count}) {med('all')}; {r['ops_all']:.3g} operations (products {r['products_one']:.3g}, PyTorch's counter {r['products_pytorch']:.3g}); peak {r['peak_bytes'] / 1e9:.2f} GB; not counted: {sorted(ops.unknown)}", flush=True)
    return r


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(); p.add_argument("--out", required=True); p.add_argument("--dry", action="store_true"); a = p.parse_args()
    if DEV == "cpu" and not a.dry:
        global PARTS
        PARTS = a.out + "/parts_py_" + "_".join(next(x.split(":")[1] for x in open("/proc/cpuinfo") if x.startswith("model name")).split()); os.makedirs(PARTS, exist_ok=True)
    budget = 60 if a.dry else 900; torch.backends.mha.set_fastpath_enabled(False); data = SD + "/kf128_trainval.h5"; rows = []; half = "bfloat16" if DEV == "cuda" else "float32"
    with h5py.File(data, "r") as f:
        n = f[f"run_{RUN}/V"].shape[0] if not a.dry else 600; every = np.arange(50, n - 40, 20); starts = every[np.linspace(0, len(every) - 1, STARTS).round().astype(int)]
        V = torch.from_numpy(np.stack([f[f"run_{RUN}/V"][o - 1:o + 1] for o in starts])).to(DEV)                  # (start points, save before and start save, 2, 128, 128)
    st = {k: torch.tensor(v, device=DEV).view(1, 2, 1, 1) for k, v in load_stats(data).items()}; bytes_of = lambda ms: sum(x.numel() * x.element_size() for m in ms for x in m.state_dict().values())

    # U-Net without noise
    file = f"{SD}/runs157h{'_dry' if a.dry else ''}/choice157h.json"
    if os.path.exists(file):
        nets = [forecast157h.load(os.path.join(SD, m)) for m in json.load(open(file))["models"]]

        def unet(which):
            def f(j):
                for net in which:
                    for x in forecast157h.forecast(net, V[j, :1], V[j, 1:], H, st): pass
                return x
            return f
        rows.append(row("U-Net", unet(nets[:1]), unet(nets), len(nets), sum(x.numel() for x in nets[0].parameters()), 0, bytes_of(nets), half, budget)); del nets
    else: print("U-Net: no final choice yet, row left out")

    # diffusion model: 16 samples from each of 5 networks; on the CPU one save of one sample is timed and multiplied
    if a.dry: files, steps = ["runs157/smoke/model.pt"] * 2, 4
    else: c = json.load(open(SD + "/choice157d.json")); files, steps = c["models"], c["sampling_steps"]
    nets = []
    for file in files:
        ck = torch.load(os.path.join(SD, file), map_location="cpu"); m = EDM(UNet(widths=(16, 32, 32, 32)) if ck["smoke"] else UNet()); m.load_state_dict(ck["ema"]); nets.append(m.to(DEV).eval())

    def diffusion(which, members, saves):
        def f(j):
            for net in which:
                g = torch.Generator(device=DEV).manual_seed(j); before, now = V[j, :1].expand(members, -1, -1, -1), V[j, 1:].expand(members, -1, -1, -1)
                for _ in range(saves):
                    with torch.autocast(DEV, torch.bfloat16, enabled=DEV == "cuda"): d = net.sample(torch.cat([(before - st["mean"]) / st["std"], (now - st["mean"]) / st["std"]], 1), steps, g).float()
                    before, now = now, now + d * st["dstd"] + st["dmean"]
            return now
        return f
    on_gpu = DEV == "cuda"
    r = row("diffusion", diffusion(nets[:1], 1, H if on_gpu else 1), diffusion(nets, MEMBERS, H) if on_gpu else None, len(nets) * MEMBERS, sum(x.numel() for x in nets[0].parameters()), 0, bytes_of(nets), half, budget,
            1 if on_gpu else H, "" if on_gpu else "one save of one sample timed and multiplied by 20; the whole model is 80 times that", None if not on_gpu else diffusion(nets[:1], 1, 1))
    if on_gpu:                                                                                                       # its operations were counted on one save
        for k in ("ops_one", "ops_all", "products_one", "products_pytorch"): r[k] *= H
    else: r["all"] = [t * len(nets) * MEMBERS for t in r["one"]]
    r["networks"] = len(nets); r["fitted_all"] = r["fitted_one"] * len(nets); rows.append(r); del nets

    # local EDMDs
    for kind, name in (("a", "local EDMD"), ("b", "local EDMD carried")):
        c = json.load(open(f"{MIRROR}/long_159{'_dry' if a.dry else ''}/choice159{kind}.json")); models = [torch.load(f, map_location=le.DEV, weights_only=False) for f in c["models"]]; grid = models[0].grid
        q = torch.stack([grid.field(le.velocity_to_state(v, grid)) for v in V]).flatten(0, 1)                         # start j is save 2 j + 1

        def local(which):
            def f(j):
                for m in which:
                    for x in le.forecast(m, q, [2 * j + 1], H, c["passes"]): pass
                return x
            return f
        rows.append(row(name, local(models[:1]), local(models), len(models), c["parameters"], 0, sum(tensors(m, set()) for m in models), "float32", budget)); del models
    hardware = torch.cuda.get_device_name() if on_gpu else next(x.split(":")[1].strip() for x in open("/proc/cpuinfo") if x.startswith("model name"))
    info = dict(device="gpu" if on_gpu else "cpu", hardware=hardware, threads=torch.get_num_threads(), node=os.environ.get("SLURMD_NODENAME", ""), torch=torch.__version__, starts=(starts + 1).tolist(), run=RUN, saves=H, dry=a.dry, date=time.strftime("%Y-%m-%d %I:%M %p"))
    os.makedirs(a.out, exist_ok=True); json.dump(dict(info=info, rows=rows), open(f"{a.out}/time_python_{info['device']}.json", "w"), indent=1); print(f"Code 160a (Python, {info['device']}, {hardware}, {info['threads']} threads) finished", flush=True)


def tensors(x, seen):
    """bytes of every tensor an object holds, each counted once"""
    if id(x) in seen: return 0
    seen.add(id(x))
    if isinstance(x, torch.Tensor): return x.numel() * x.element_size()
    if isinstance(x, dict): return sum(tensors(v, seen) for v in x.values())
    if isinstance(x, (list, tuple)): return sum(tensors(v, seen) for v in x)
    return tensors(vars(x), seen) if hasattr(x, "__dict__") and type(x).__module__.endswith("local_edmd") else 0


if __name__ == "__main__":
    main()
