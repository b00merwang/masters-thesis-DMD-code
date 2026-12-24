#!/bin/bash
#SBATCH -J kf159_final
#SBATCH -p htc
#SBATCH -q public
#SBATCH --gres=gpu:a100:1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 0-02:00:00
#SBATCH -o /scratch/bhwang10/k154/log_159_%x_%j.out
# Hold-out score of the chosen Code 159 model with all its seeds: sbatch --export=ALL,KIND=a final159.sbatch
C=/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow; O=${OUT:-/scratch/bhwang10/k154/drive_mirror/long_159} # OUT is set by choose159.sbatch
cd $C/sol_diffusion; source env.sh; cd $C/sol_159; set -e
for R in 8 9; do python forecast159.py --choice $O/choice159$KIND.json --data $C/sol_diffusion/kf128_trainval.h5 --run $R --scores_only --out $O/final159${KIND}_run$R $ARGS; done
python - $O $KIND <<'PY'
import json, math, sys
d = [json.load(open(f"{sys.argv[1]}/final159{sys.argv[2]}_run{r}/scores.json")) for r in (8, 9)]
rms = lambda k, h: math.sqrt(sum(x * x for s in d for x in s[k][h]) / sum(len(s[k][h]) for s in d))
print("hold-out runs 8+9:", d[0]["name"], "| all seeds averaged", " ".join(f"Q{h} {rms('Q', h):.4f}" for h in ("2", "5", "20", "40")), "| one seed", " ".join(f"Q{h} {rms('Q_single', h):.4f}" for h in ("2", "5", "20", "40")))
PY
