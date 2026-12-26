#!/bin/bash
# Uses what is left of one of our own running Slurm jobs: bash worker.sh <Slurm job number>, started inside that job by launch.sh
# (or by worker.sbatch, a job that has no program of its own).
# 1. pauses the job's batch script, so the job does not end when its own program does   2. waits for that program to end
# 3. does waiting work from the list (pool.py), one piece at a time, until 6 minutes before the time limit; work that resumes from
#    a checkpoint is stopped then and put back   4. lets the batch script go on, which ends the job. The GPU is also given back after
#    5 minutes without work, or at once if the file $POOL/STOP exists.
J=$1; HERE=$(dirname "$(readlink -f "$0")"); export POOL=${POOL:-/scratch/bhwang10/k154/pool}
pool() { /usr/bin/python3 "$HERE/pool.py" "$@"; }
say() { echo "$(date '+%b %d %I:%M:%S %p') worker $J: $*"; }
INFO=$(scontrol show job "$J" -o) || { say "no such job"; exit 1; }
END=$(date -d "$(grep -o ' EndTime=[^ ]*' <<< "$INFO" | cut -d= -f2)" +%s); CORES=$(grep -o ' NumCPUs=[0-9]*' <<< "$INFO" | cut -d= -f2)
GB=$(grep -o 'mem=[0-9]*G' <<< "$INFO" | head -1 | tr -dc 0-9); GPUS=$(grep -c 'gres/gpu' <<< "$INFO")
left() { echo $(( (END - $(date +%s)) / 60 - 6 )); }                                                  # usable minutes
mkdir -p "$POOL/beat" "$POOL/main_ended" "$POOL/log"
( while :; do touch "$POOL/beat/$J"; sleep 60; done ) & BEAT=$!
SH=$(pgrep -u "$USER" -f "^[^ ]*bash [^ ]*/job$J/slurm_script" | head -1)
finish() { kill $BEAT 2>/dev/null; [ -n "$SH" ] && kill -CONT "$SH" 2>/dev/null; }
trap finish EXIT; trap 'exit 1' TERM INT
if [ "$2" = own ]; then SH=""
else
  [ -n "$SH" ] || { say "batch script not found"; exit 1; }
  kill -STOP "$SH"; say "$(squeue -h -j "$J" -o %j): $CORES cores, $GB GB, $GPUS GPU, time limit in $(left) minutes; waiting for its own program"
  running() { ps -u "$USER" -o ppid=,stat=,comm= | awk -v p="$SH" '$1 == p && $2 !~ /^Z/ && $3 != "sleep" && $3 != "tail"' | grep -q .; }
  while running; do sleep 15; done
  touch "$POOL/main_ended/$J"; say "its own program has ended"
fi
idle=0
while [ "$(left)" -ge 20 ] && [ ! -e "$POOL/STOP" ] && [ $idle -lt 5 ]; do
  id=$(pool next "$J" "$CORES" "$GB" "$GPUS" "$(left)")
  if [ -z "$id" ]; then idle=$((idle + 1)); sleep 60; continue; fi
  idle=0; eval "$(pool show "$id")"; T=$(left); say "starts $id $W_NAME ($T minutes left), log $W_LOG"
  # a clean login environment as in a batch job, with the submitted variables and the stand-ins for sbatch and squeue first in the path
  setsid env -i HOME="$HOME" USER="$USER" LOGNAME="$USER" SHELL=/bin/bash POOL="$POOL" ${POOL_TEST:+POOL_TEST=$POOL_TEST REAL_SQUEUE=$REAL_SQUEUE} \
    ${CUDA_VISIBLE_DEVICES:+CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES} timeout -k 90 "${T}m" bash -l -c '
      source "$1"; export SLURM_CPUS_PER_TASK=$2 SLURM_JOB_ID=$3 SLURM_JOB_NAME=$4 PATH="$POOL/bin:$PATH"; cd "$5" || exit 1; f=$6; shift 6
      exec bash "$f" "$@"' pool "$POOL/jobs/$id.env" "$W_CORES" "$id" "$W_NAME" "$W_CWD" "$POOL/jobs/$id.sh" "${W_ARGS[@]}" >> "$W_LOG" 2>&1 < /dev/null &
  P=$!; WATCH=""
  # an early test forecast (saved after every step) makes room as soon as a network in training or a rule stage waits that this GPU could take
  if [[ $W_NAME == kf157d_test_s* ]]; then
    ( while sleep $((60 + RANDOM % 60)); do B=$(pool better "$J" "$CORES" "$GB" "$GPUS" "$(left)"); [ -n "$B" ] && { say "$id makes room for $B"; kill -KILL $P; break; }; done ) & WATCH=$!
  fi
  wait $P; rc=$?; [ -n "$WATCH" ] && kill $WATCH 2>/dev/null; pkill -KILL -s $P 2>/dev/null
  if { [ $rc = 124 ] || [ $rc = 137 ]; } && [ "$W_RESUMES" = 1 ]; then pool requeue "$id"; say "$id $W_NAME stopped at the time limit and put back"
  else pool end "$id" $rc; say "$id $W_NAME ended with code $rc"; fi
done
say "gives the job back ($(left) minutes left)"
