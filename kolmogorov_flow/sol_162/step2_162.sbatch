#!/bin/bash
#SBATCH -J kf162_res2
#SBATCH -p public
#SBATCH -q public
#SBATCH -c 16
#SBATCH -t 0-14:00:00
#SBATCH -o /scratch/bhwang10/k154/log_162_%x_%A_%a.out
# Step 2 of the reservoir computer of PROTOCOL_162 on CPU nodes: one job per size and seed (parts/ holds their forecasts), then reservoir162.sbatch.
# Start: DO=start bash step2_162.sbatch
S=/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow/sol_162; O=/scratch/bhwang10/k154/drive_mirror/long_162/reservoir; N=(5000 10000 20000 40000)
if [ "$DO" = start ]; then
  touch $O/cpu_job.txt                                                                    # keeps the GPU jobs away
  A=$(sbatch --parsable -a 0-8 --mem=64G --export=ALL,DO=part $S/step2_162.sbatch); B=$(sbatch --parsable -a 9-11 --mem=120G --export=ALL,DO=part $S/step2_162.sbatch)
  C=$(sbatch --parsable -J kf162_res2run -c 32 --mem=120G -t 1-12:00:00 --dependency=afterany:$A:$B --export=ALL,MAXN=40000 $S/reservoir162.sbatch); echo "$A $B $C"; exit
fi
export C162_V=${N[$((SLURM_ARRAY_TASK_ID / 3))]}; Q=$((SLURM_ARRAY_TASK_ID % 3 + 1)); echo "$C162_V nodes, seed $Q"; bash $S/reservoir162.sh part $Q
