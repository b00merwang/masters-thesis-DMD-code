#!/bin/bash
cd "$HOME/Documents/MATLAB"
M=/Applications/MATLAB_R2026b.app/bin/matlab
"$M" -batch "kolmogorov_flow_111b_replot" > log_111b.txt 2>&1
"$M" -batch "kolmogorov_flow_112_animation" > log_112.txt 2>&1
