% First run: verify the port, then run 20 steps from the supplied 256^2 restart.
% SPDX-License-Identifier: GPL-2.0-or-later
clear; clc;
root = fileparts(mfilename('fullpath'));
addpath(root);
diablo_verify;
cfg = diablo_config('case1');
original_step_count = cfg.n_steps;
cfg.n_steps = 20;                 % Smoke run. Original input requests 10100.
cfg.save_every = 1;               % Same as the supplied input.dat.
cfg.show_plots = true;
cfg.plot_every = 20;
[state,history] = diablo_matlab(cfg);
fprintf('Smoke run finished. The original input uses %d steps.\n',original_step_count);
% Full supplied run, in a separate new output folder:
% cfg = diablo_config('case1');
% [state,history] = diablo_matlab(cfg);
