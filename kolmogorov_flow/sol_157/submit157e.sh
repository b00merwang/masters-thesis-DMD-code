#!/bin/bash
# Usage on Sol: bash submit157e.sh <SHA-256 of kolmogorov_flow_157e_test.m>   (dry run: bash submit157e.sh dry)
# Queues the common test: export (reads runs 35-36 once) -> the MATLAB forecasts (one GPU), the 10 diffusion forecast
# jobs (5 networks x 2 runs), the 4 of the local EDMDs (2 models x 2 runs) and the 2 of the U-Net without noise -> the scores.
# Every stage checks long_157/frozen_157.txt, which must list this code. afterok throughout: if a stage fails nothing after it
# runs, and a rerun must repeat exactly the same computation.
# Every job fits into 4 hours (partition htc): the diffusion forecasts (about 12 hours each) go to the list of sol_pool, whose workers
# go on with them where the last one stopped; its last piece, score157e_go.sbatch, hands the scoring to Slurm.
set -e
U=/scratch/bhwang10/k154; C=$U/masters-thesis-DMD/kolmogorov_flow; S=$C/sol_157/run157e.sbatch; SD=/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow/sol_diffusion
if [ "$1" = dry ]; then export C157_DRY=1
else unset C157_DRY; echo "$1  $C/kolmogorov_flow_157e_test.m" | sha256sum -c -; grep -q "^$1 " $U/drive_mirror/long_157/frozen_157.txt; fi
E=$(sbatch --parsable -J kf157e_export -c 8 --mem=64G -t 0-04:00:00 --export=ALL,C157_MODE=export $S)
F=$(sbatch --parsable -J kf157e_forecast --gres=gpu:a100:1 -c 8 --mem=128G -p htc -t 0-04:00:00 --dependency=afterok:$E --export=ALL,C157_MODE=forecast $S)
J=":$F"; [ "$1" = dry ] && { DR=1; RUNS="8 9"; } || { DR=0; RUNS="35 36"; }
for KIND in a b; do for RUN in $RUNS; do
  J="$J:$(sbatch --parsable -p htc -t 0-03:00:00 -J kf159${KIND}_test_r${RUN} --dependency=afterok:$E --export=ALL,KIND=$KIND,RUN=$RUN,DRY=$DR /scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow/sol_159/test159.sbatch)"
done; done
for RUN in $RUNS; do J="$J:$(cd $SD && unset FINAL && sbatch --parsable -J kf157h_test_r${RUN} --dependency=afterok:$E --export=ALL,RUN=$RUN,DRY=$DR test157h.sbatch)"; done
if [ "$1" != dry ]; then
  export POOL=$U/pool; W=""
  if [ -f $U/drive_mirror/long_157/frozen_157d.txt ]; then   # forecasts made early (early157d.sbatch): wait for them, then compute their errors
    for SEED in 1 2 3 4 5; do for RUN in 35 36; do
      j=$(python3 $SD/../sol_pool/pool.py find kf157d_test_s${SEED}_r${RUN}); [ -z "$j" ] || W="$W:$j"
      [ -n "$j" ] || [ -f $SD/test157/seed${SEED}_run${RUN}/scores_hidden.json ] || { echo "no early forecast of seed $SEED on run $RUN" >&2; exit 1; }
    done; done
    W=":$(cd $SD && PATH=$POOL/bin:$PATH sbatch --parsable -J kf157e_unseal --dependency=afterok:$E$W unseal157.sbatch)"
  else for SEED in 1 2 3 4 5; do for RUN in 35 36; do
    j=$(cd $SD && PATH=$POOL/bin:$PATH sbatch --parsable -J kf157d_test_s${SEED}_r${RUN} --dependency=afterok:$E --export=ALL,SEED=$SEED,RUN=$RUN test157d.sbatch); W="$W:$j"
  done; done; fi
  Z=$(cd $C/sol_157 && PATH=$POOL/bin:$PATH sbatch --parsable -J kf157e_score_go --dependency=afterok$J$W score157e_go.sbatch)
  echo "QUEUED export $E, forecasts$J, in the list: diffusion$W, then score_go $Z"; exit
fi
Z=$(sbatch --parsable -J kf157e_score -c 8 --mem=128G -p htc -t 0-04:00:00 --dependency=afterok$J --export=ALL,C157_MODE=score $S)
echo "QUEUED export $E, forecasts$J, score $Z${C157_DRY:+ (dry run)}"
