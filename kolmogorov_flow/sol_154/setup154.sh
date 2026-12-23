#!/bin/bash
# Usage on Sol: bash setup154.sh "<expected file counts and bytes>"  (prepares /scratch/bhwang10/k154 and queues wait154)
set -e
U=/scratch/bhwang10/k154; C=/scratch/bhwang10/masters-thesis-DMD-code
mkdir -p $U/drive_mirror
[ -d $U/masters-thesis-DMD ] || git clone -q $C $U/masters-thesis-DMD
git -C $U/masters-thesis-DMD pull -q --ff-only
module -t avail matlab 2>&1 | tail -3
sinfo -h -p public -o "public max time %l"
W=$(sbatch --parsable $C/kolmogorov_flow/sol_154/wait154.sbatch "$1")
echo "QUEUED wait154 $W"
