#!/bin/bash
#SBATCH -J kf157d_smoke
#SBATCH -p htc
#SBATCH -q public
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 0-01:00:00
#SBATCH -o logs/smoke157_%j.out
# Code 157 diffusion smoke test (CPU): train157.py 20 steps, stopped and resumed from its step-10 checkpoint;
# forecast157.py on a stand-in "run 35" (hold-out run 8 copied into a small file), with a free run.
source env.sh
set -e
rm -rf runs157/smoke test157_smoke kf_smoke35.h5
python train157.py --smoke --steps 20 --out runs157/smoke
python - <<'PY'
import torch; c = torch.load("runs157/smoke/checkpoint.pt", weights_only=False); print("checkpoint at step", c["step"])
PY
rm runs157/smoke/model.pt
python train157.py --smoke --steps 20 --out runs157/smoke | tee logs/smoke157_resume.txt
grep -q "resumed from step 10" logs/smoke157_resume.txt
python - <<'PY'
import h5py
with h5py.File("kf128_trainval.h5", "r") as f, h5py.File("kf_smoke35.h5", "w") as g:
    g["run_35/V"] = f["run_8/V"][:400]; g["run_35/FE"] = f["run_8/FE"][..., :400] if f["run_8/FE"].ndim > 1 else f["run_8/FE"][:400]
    for k in ("mean", "std", "dmean", "dstd"): g[f"stats/{k}"] = f[f"stats/{k}"][()]
PY
python forecast157.py --model runs157/smoke/model.pt --data kf_smoke35.h5 --run 35 --steps 4 --seed 1 --members 2 --group 2 --free_run --smoke --out test157_smoke
ls test157_smoke
echo SMOKE157-OK
