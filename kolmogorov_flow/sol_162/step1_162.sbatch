#!/bin/bash
#SBATCH -J kf162_res1
#SBATCH -p htc
#SBATCH -q public
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 0-04:00:00
#SBATCH -o /scratch/bhwang10/k154/log_162_%x_%A_%a.out
# Step 1 of the reservoir computer of PROTOCOL_162 on CPU nodes. DO=start: the carried fields of the 10 runs (one task each), then
# DO=plan: lists what step 1 still needs, submits one task per setting (DO=one) and itself again after them, until the list is empty.
# need_cpu.txt keeps the GPU jobs (worker162.py) away; when step 1 is complete it is removed and they go on with step 2.
S=/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow/sol_162; O=/scratch/bhwang10/k154/drive_mirror/long_162/reservoir; export OMP_NUM_THREADS=8
R=(1 2 8 9 10 11 12 13 14 15); go() { sbatch --parsable "$@" $S/step1_162.sbatch; }
case "$DO" in
start) echo "step 1 runs on CPU nodes" > $O/need_cpu.txt; J=$(go -a 0-9 --export=ALL,DO=inputs); go -J kf162_res1plan -t 60 --dependency=afterany:$J --export=ALL,DO=plan,N=1;;
inputs) export C162_MODE=inputs; bash $S/reservoir162.sh inputs ${R[$SLURM_ARRAY_TASK_ID]};;
one) export C162_V=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $O/todo_A_$N.txt); echo "setting $C162_V"; bash $S/reservoir162.sh one 0;;
plan) for i in ${R[@]}; do [ -f $O/inputs/run_$i.mat ] || { echo "STOP: no carried fields of run $i"; exit 1; }; done
  bash $S/reservoir162.sh plan 0 || exit 1; K=$(grep -c "[0-9]" $O/todo_A.txt); [ "$K" -gt 0 ] || { mv $O/need_cpu.txt $O/step1_done.txt; echo "step 1 complete"; exit; }
  [ "$N" -le 12 ] || { echo "STOP: 12 rounds"; exit 1; }; cp $O/todo_A.txt $O/todo_A_$N.txt
  J=$(go -a 0-$((K - 1)) --export=ALL,DO=one,N=$N); go -J kf162_res1plan -t 60 --dependency=afterany:$J --export=ALL,DO=plan,N=$((N + 1));;
esac
