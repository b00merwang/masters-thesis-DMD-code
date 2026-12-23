#!/bin/bash
while pgrep -f kolmogorov_flow_110_random_features_followup > /dev/null; do sleep 60; done
cd "/Users/brandonwang/Documents/MATLAB" && "/Applications/MATLAB_R2026b.app/bin/matlab" -batch "kolmogorov_flow_111_figures" > "/Users/brandonwang/Documents/MATLAB/log_111.txt" 2>&1
