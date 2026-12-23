#!/bin/bash
#SBATCH -J kf_gpu_check
#SBATCH -p public
#SBATCH -q public
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 0-01:00:00
#SBATCH -o /scratch/bhwang10/k154/gpu_check_%j.out
# Checks Code 154's network functions on the GPU (MATLAB) and times Code 156's sampler at selection size (PyTorch).
C=/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow
module load matlab/2026b
cd $C/sol_154 && matlab -batch "maxNumCompThreads(8); gpu_check154"
cd $C/sol_diffusion && source env.sh && python - <<'PY'
import time, torch
from model import EDM, UNet
dev = "cuda"; model = EDM(UNet()).to(dev).eval(); gen = torch.Generator(device=dev).manual_seed(0)
cond = torch.randn(128, 4, 128, 128, device=dev)
with torch.no_grad(), torch.autocast(device_type=dev, dtype=torch.bfloat16):
    model.sample(cond, 2, gen); torch.cuda.synchronize(); t = time.time(); model.sample(cond, 20, gen); torch.cuda.synchronize(); s = (time.time() - t) / 39
print(f"one network evaluation, batch 128: {s:.3f} s")
for st in (20, 50, 100):
    ev = 2 * st - 1
    print(f"steps {st}: selection (100 origins) {13 * 40 * ev * s / 3600:.2f} h, test (258 origins) {33 * 40 * ev * s / 3600:.2f} h")
PY
echo GPU-CHECK-DONE
