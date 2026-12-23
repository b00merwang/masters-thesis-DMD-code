function T = bin_stride_check(bin_folder,max_steps)
%BIN_STRIDE_CHECK Measure the solver-step spacing between existing BIN files.
% Starts the MATLAB Diablo port from each BIN file, steps forward, and finds
% the step count that best reproduces the next BIN file. Uses existing data
% only; nothing new is written.
% SPDX-License-Identifier: GPL-2.0-or-later
if nargin < 2, max_steps = 160; end
cfg = diablo_config('case1'); op = diablo_operators(cfg);
pairs = [1496 1497; 1497 1498; 1498 1499; 1499 1500];
rows = zeros(size(pairs,1),6);
for p = 1:size(pairs,1)
    a = read_diablo_bin(fullfile(bin_folder,sprintf('bin%05d',pairs(p,1))),cfg.nx,cfg.nz);
    b = read_diablo_bin(fullfile(bin_folder,sprintf('bin%05d',pairs(p,2))),cfg.nx,cfg.nz);
    state = stateFromBin(a,op);
    roundtrip = norm(diablo_transform('inverse',state.omega,op)-a.omega,'fro')/norm(a.omega,'fro');
    err = zeros(max_steps,1);
    for n = 1:max_steps
        state = diablo_step(state,op,cfg);
        w = diablo_transform('inverse',state.omega,op);
        err(n) = norm(w-b.omega,'fro')/norm(b.omega,'fro');
    end
    [best,nbest] = min(err);
    rows(p,:) = [pairs(p,:) nbest best err(100) roundtrip];
    fprintf('bin%05d -> bin%05d: best %d steps, relative omega error %.3e (at 100: %.3e); start round trip %.1e\n', ...
        pairs(p,:),nbest,best,err(100),roundtrip);
end
T = array2table(rows,'VariableNames',{'from','to','best_steps','best_error','error_at_100','start_roundtrip'});
end

function s = stateFromBin(f,op)
s.omega = diablo_transform('forward',f.omega,op);
s.psi = -s.omega.*op.inverse_k2; s.psi(1,1) = 0;
s.u_hat = diablo_transform('forward',f.u,op); s.w_hat = diablo_transform('forward',f.w,op);
s.theta = complex(zeros(op.shape)); s.step = 0; s.time = 0;
end
