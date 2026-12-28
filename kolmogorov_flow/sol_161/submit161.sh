#!/bin/bash
# All of Code 161: checks on a CPU node and four fits, all at once, then the scores (only if every one of them went well).
cd "$(dirname "$0")"; s() { sbatch --parsable "$@"; }
W=afterok:$(s -J kf161_dry --gres=none -c 8 -t 120 --export=ALL,DO=dry job161.sbatch)
for N in products-b-12-3-0-2-128 products-b-12-3-0.5-2-128 products-b-12-3-1-2-128 carried-b-12-3-0-2-128; do
  W=$W:$(s -J kf161_$N --export=ALL,DO=fit,NAME=$N job161.sbatch); done
s -J kf161_score -t 60 --dependency=$W --kill-on-invalid-dep=yes --export=ALL,DO=score job161.sbatch; squeue -u $USER
