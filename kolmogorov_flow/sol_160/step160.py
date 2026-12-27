"""Code 160c: seconds per training step of the diffusion model and the U-Net of Code 157 on one GPU or, if none is visible, on the CPU
(protocols/PROTOCOL_160_efficiency_all_models.md). A fresh network takes the steps of train157.py (loss, gradient, clipping, AdamW,
averaged weights) on pairs of training run 1 that are already in memory: 3 steps to warm up, then 20 on the GPU or 3 on the CPU.
The networks are thrown away. kolmogorov_flow_160c_step_time.m does the same for the FNOs.
Usage: python step160.py --out long_160 [--dry]"""
import argparse, copy, json, os, sys, time

import h5py
import torch

SD = "/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow/sol_diffusion"; sys.path.insert(0, SD)
from data import load_stats
from model import EDM, UNet
from train157h import Direct

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def sync():
    if DEV == "cuda": torch.cuda.synchronize()


def main():
    p = argparse.ArgumentParser(); p.add_argument("--out", required=True); p.add_argument("--dry", action="store_true"); a = p.parse_args()
    data = SD + "/kf128_trainval.h5"; batch = 4 if a.dry else 64; timed = 20 if DEV == "cuda" else 3; rows = []
    with h5py.File(data, "r") as f: v = torch.from_numpy(f["run_1/V"][:batch + 2])
    m, s, dm, ds = (torch.tensor(load_stats(data)[k]).view(1, 2, 1, 1) for k in ("mean", "std", "dmean", "dstd"))
    cond = torch.cat([(v[:batch] - m) / s, (v[1:batch + 1] - m) / s], 1).to(DEV); target = ((v[2:] - v[1:-1] - dm) / ds).to(DEV)
    for name, kind, lr in (("diffusion", EDM, 2e-4), ("U-Net", Direct, 4e-4)):
        torch.manual_seed(1); model = kind(UNet(widths=(16, 32, 32, 32)) if a.dry else UNet()).to(DEV); average = copy.deepcopy(model).eval()
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-6); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=200000, pct_start=0.05)

        def step():
            with torch.autocast(device_type=DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"): loss = model.loss(target, cond)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            with torch.no_grad():
                for x, y in zip(average.parameters(), model.parameters()): x.mul_(0.999).add_(y.detach(), alpha=0.001)
            return loss
        for _ in range(3): step()
        sync(); t = time.perf_counter()
        for _ in range(timed): loss = step()
        sync(); t = (time.perf_counter() - t) / timed; assert torch.isfinite(loss)
        rows.append(dict(name=name, batch=batch, seconds_per_step=t, steps=200000, hours=t * 200000 / 3600, peak_gb=torch.cuda.max_memory_allocated() / 1e9 if DEV == "cuda" else None))
        print(f"{name:10s} on {DEV}: {t:.3f} s per step, 200,000 steps -> {rows[-1]['hours']:.1f} hours", flush=True)
    hardware = torch.cuda.get_device_name() if DEV == "cuda" else next(x.split(":")[1].strip() for x in open("/proc/cpuinfo") if x.startswith("model name"))
    info = dict(device="gpu" if DEV == "cuda" else "cpu", hardware=hardware, threads=torch.get_num_threads(), node=os.environ.get("SLURMD_NODENAME", ""), timed_steps=timed, dry=a.dry, date=time.strftime("%Y-%m-%d %I:%M %p"))
    os.makedirs(a.out, exist_ok=True); json.dump(dict(info=info, rows=rows), open(f"{a.out}/step_python_{info['device']}.json", "w"), indent=1); print(f"Code 160c (Python, {info['device']}, {hardware}) finished")


if __name__ == "__main__":
    main()
