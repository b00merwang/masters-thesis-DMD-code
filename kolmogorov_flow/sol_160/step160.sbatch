#!/bin/bash
#SBATCH -J kf160_step
#SBATCH -p htc
#SBATCH -q public
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 0-02:00:00
#SBATCH -o /scratch/bhwang10/k154/log_160_%x_%j.out
# Code 160c: seconds per training step of the networks of Code 157 on one A100 80 GB and on 8 CPU cores. DRY=1: the dry-run sizes.
# STAGES: any of mg (MATLAB, GPU), mc (MATLAB, CPU), pg (Python, GPU), pc (Python, CPU), one after the other.
C=/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow; U=/scratch/bhwang10/k154; O=$U/drive_mirror/long_160; X=""
if [ "$DRY" = 1 ]; then O=${O}_dry; X=--dry; fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; lscpu | grep "Model name"; export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK; bad=0
source $C/sol_157/matlab_retry.sh
for S in ${STAGES:-mg pg mc pc}; do
  echo "=== $S $(date '+%I:%M %p')"
  case $S in
    m?) ( module load matlab/2026b; cd $C; export C160_DRY=$DRY; [ $S = mg ] && export C160_DEV=gpu || export C160_DEV=cpu
          run_matlab "userpath('$U'); addpath('$C'); maxNumCompThreads(8); disp(version); kolmogorov_flow_160c_step_time" ) || bad=1 ;;
    p?) ( cd $C/sol_diffusion; source env.sh; [ $S = pc ] && export CUDA_VISIBLE_DEVICES=""; cd $C/sol_160; python step160.py --out $O $X ) || bad=1 ;;
  esac
done
echo "=== end $(date '+%I:%M %p'), failed stages: $bad"; exit $bad
