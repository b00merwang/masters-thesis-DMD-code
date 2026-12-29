#!/bin/bash
#SBATCH -J kf162_reservoir
#SBATCH -p public
#SBATCH -q public
#SBATCH -c 64
#SBATCH --mem=490G
#SBATCH -t 4-00:00:00
#SBATCH -o /scratch/bhwang10/k154/log_162_%x_%j.out
# Reservoirs above 40,000 nodes (no GPU): the rest of the size search, then the 5 final seeds. Goes on where a former job stopped.
S=/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow/sol_162; O=/scratch/bhwang10/k154/drive_mirror/long_162/reservoir; export C162_MAXN=1000000
[ -f $O/choice_162.mat ] || bash $S/reservoir162.sh run || exit 1
for q in 1 2 3 4 5; do [ -f $O/final_seed$q.mat ] || bash $S/reservoir162.sh final $q || exit 1; done
bash $S/reservoir162.sh finish && touch $O/done.txt
