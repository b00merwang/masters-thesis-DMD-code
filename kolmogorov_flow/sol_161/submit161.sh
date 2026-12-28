#!/bin/bash
# All of Code 161: checks, then four fits at the same time, then the scores. Each step starts only if the one before went well.
cd "$(dirname "$0")"; s() { sbatch --parsable "$@"; }
A=$(s -J kf161_dry -t 45 --export=ALL,DO=dry job161.sbatch); W=afterok
for N in products-b-12-3-0-2-128 products-b-12-3-0.5-2-128 products-b-12-3-1-2-128 carried-b-12-3-0-2-128; do
  W=$W:$(s -J kf161_$N --dependency=afterok:$A --kill-on-invalid-dep=yes --export=ALL,DO=fit,NAME=$N job161.sbatch); done
s -J kf161_score -t 60 --dependency=$W --kill-on-invalid-dep=yes --export=ALL,DO=score job161.sbatch; squeue -u $USER
