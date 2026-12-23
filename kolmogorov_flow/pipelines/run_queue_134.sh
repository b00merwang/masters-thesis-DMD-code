#!/bin/bash
# Start Code 134 simulations after the Code 133 queue (PID as argument) has finished.
cd "$HOME/Documents/MATLAB" || exit 1
while kill -0 "$1" 2>/dev/null; do sleep 120; done
bash run_pipeline_134.sh
