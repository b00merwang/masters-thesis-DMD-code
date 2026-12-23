"""Train the conditional EDM denoiser on the training runs (Code 156). Usage: python train.py --lr 2e-4 --out runs/lr2e-4"""
import argparse, copy, json, os, time
import numpy as np
import torch
from data import PairDataset, load_runs, load_stats
from model import EDM, UNet

TRAIN_RUNS = [1, 2, 10, 11, 12, 13, 14, 15]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="kf128_trainval.h5")
    p.add_argument("--out", required=True)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--smoke", action="store_true", help="tiny CPU test: 2 runs, small net, 20 steps")
    a = p.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() and not a.smoke else "cpu"
    runs = load_runs(a.data, TRAIN_RUNS[:2] if a.smoke else TRAIN_RUNS)
    if a.smoke:
        runs = {r: (v[:200], fe[:200]) for r, (v, fe) in runs.items()}
    ds = PairDataset(runs, load_stats(a.data))
    dl = torch.utils.data.DataLoader(ds, batch_size=4 if a.smoke else a.batch, shuffle=True, drop_last=True, num_workers=0 if a.smoke else 8, pin_memory=dev == "cuda")
    net = UNet(widths=(16, 32, 32, 32)) if a.smoke else UNet()
    model = EDM(net).to(dev)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-6)
    steps = 20 if a.smoke else a.steps
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.25 if a.smoke else 0.05)
    os.makedirs(a.out, exist_ok=True)
    step, t0, log = 0, time.time(), []
    while step < steps:
        for cond, target in dl:
            cond, target = cond.to(dev, non_blocking=True), target.to(dev, non_blocking=True)
            with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                loss = model.loss(target, cond)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(0.999).add_(pm.detach(), alpha=0.001)
            if step % (5 if a.smoke else 1000) == 0:
                log.append((step, float(loss), time.time() - t0)); print(f"step {step} loss {float(loss):.4f} {time.time() - t0:.0f} s", flush=True)
            if step >= steps:
                break
    torch.save({"ema": ema.state_dict(), "smoke": a.smoke, "lr": a.lr, "steps": steps, "seed": a.seed}, os.path.join(a.out, "model.pt"))
    json.dump({"lr": a.lr, "steps": steps, "batch": a.batch, "seed": a.seed, "seconds": time.time() - t0, "log": log}, open(os.path.join(a.out, "train.json"), "w"))
    print("saved", os.path.join(a.out, "model.pt"))


if __name__ == "__main__":
    main()
