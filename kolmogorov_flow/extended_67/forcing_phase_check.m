% Phase and magnitude of the forced vorticity mode over the Code 62 run.
addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
cfg = diablo_config('case1'); op = diablo_operators(cfg);
d = fullfile(userpath,'drive_mirror','diff_ext_run'); steps = 0:1000:300000; ph = zeros(size(steps)); mg = ph;
for i = 1:numel(steps)
    s = diablo_restart('read',fullfile(d,sprintf('diablo.saved.%07d',steps(i))));
    c = s.omega(op.force_row,op.force_column); ph(i) = angle(c); mg(i) = abs(c);
end
ph = unwrap(ph);
fprintf('forced mode (row %d, col %d)\n',op.force_row,op.force_column);
T = table((steps/100)',ph',mg','VariableNames',{'snapshot','unwrapped_phase','magnitude'});
disp(T(1:30:end,:)); fprintf('total phase drift %.2f rad over %d snapshots; std of 10-snapshot increments %.3f rad\n', ...
    ph(end)-ph(1),steps(end)/100,std(diff(ph)));
writetable(T,fullfile(userpath,'drive_mirror','extended_67','forcing_phase.csv'));
