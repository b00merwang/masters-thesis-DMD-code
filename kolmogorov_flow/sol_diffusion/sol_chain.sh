#!/bin/bash
# Usage on Sol: bash sol_chain.sh <SHA-256 of kf128_trainval.h5 from the PC>
# Checks the environment and the uploaded data, then queues smoke test -> training (3 rates) -> selection (9 settings),
# each starting only if the one before it succeeded.
set -e
cd /scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow/sol_diffusion
git -C ../.. pull -q --ff-only
mkdir -p logs runs
grep -h "torch\|ENV-READY" logs/setup_env_*.out | tail -3
grep -q ENV-READY logs/setup_env_*.out
echo "$1  kf128_trainval.h5" | sha256sum -c -
S=$(sbatch --parsable smoke.sbatch)
T=$(sbatch --parsable --dependency=afterok:$S train.sbatch)
E=$(sbatch --parsable --dependency=afterok:$T select.sbatch)
echo "QUEUED smoke $S train $T select $E"
squeue -u $USER -o "%.10i %.16j %.8T %.20R"
