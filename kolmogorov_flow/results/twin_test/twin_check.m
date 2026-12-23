% Twin-run predictability check (fitting-range start, bin01500).
% A: forcing noise as in the Code 62 record (gfortran default seed).
% B1, B2: same start, forcing noise seeded from the OS (different sequences).
T = fileparts(mfilename('fullpath'));
addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
cfg = diablo_config('case1'); op = diablo_operators(cfg);
rd = @(f) diablo_restart('read',f); vel = @(s) [reshape(diablo_transform('inverse',s.u_hat,op),[],1); ...
    reshape(diablo_transform('inverse',s.w_hat,op),[],1)];
q0 = vel(rd(fullfile(T,'A','diablo.start'))); n = 50; R = zeros(n,6);
for j = 1:n
    f = sprintf('diablo.saved.%07d',100*j);
    a = vel(rd(fullfile(T,'A',f))); b1 = vel(rd(fullfile(T,'B1',f))); b2 = vel(rd(fullfile(T,'B2',f)));
    rec = read_diablo_bin(fullfile(userpath,'drive_mirror','diff_ext',sprintf('bin%05d',1500+j)),cfg.nx,cfg.nz);
    qr = [rec.u(:);rec.w(:)]; nr = @(x) norm(x)/norm(a);
    R(j,:) = [j nr(a-qr) nr(a-b1) nr(a-b2) nr(b1-b2) nr(a-q0)];
end
twin_table = array2table(R,'VariableNames',{'snapshots_ahead','A_vs_record','A_vs_B1','A_vs_B2','B1_vs_B2','persistence_change'});
disp(twin_table(unique([1:5 10 15 20 30 40 50]),:));
writetable(twin_table,fullfile(T,'twin_table.csv'));
