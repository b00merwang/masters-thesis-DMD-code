#!/bin/bash
#SBATCH -J kf162_reservoir
#SBATCH -p public
#SBATCH -q public
#SBATCH -c 64
#SBATCH --mem=490G
#SBATCH -t 4-00:00:00
#SBATCH -o /scratch/bhwang10/k154/log_162_%x_%j.out
# On a CPU node: the size search from the saved parts of step2_162.sbatch, then the 5 final seeds. Goes on where a former job stopped.
# As it is: every size up to 480 GB. With MAXN=40000 (step2_162.sbatch): if larger sizes are needed, reservoir162.sh submits this job again.
S=/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow/sol_162; O=/scratch/bhwang10/k154/drive_mirror/long_162/reservoir; export C162_MAXN=${MAXN:-1000000}; unset MAXN
touch $O/cpu_job.txt                                                                      # keeps the GPU jobs away
[ -f $O/choice_162.mat ] || bash $S/reservoir162.sh run || exit 1
[ -f $O/choice_162.mat ] || { echo "larger sizes are needed"; exit; }
for q in 1 2 3 4 5; do [ -f $O/final_seed$q.mat ] || bash $S/reservoir162.sh final $q || exit 1; done
bash $S/reservoir162.sh finish && touch $O/done.txt
