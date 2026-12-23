function bin_dt_check(bin_folder)
%BIN_DT_CHECK One interval (bin01499 -> bin01500) with several solver timesteps.
cfg0 = diablo_config('case1');
r = @(k) read_diablo_bin(fullfile(bin_folder,sprintf('bin%05d',k)),cfg0.nx,cfg0.nz);
a = r(1499); b = r(1500);
for dt = [0.002 0.001 0.0005]
    cfg = cfg0; cfg.dt = dt; op = diablo_operators(cfg);
    s.omega = diablo_transform('forward',a.omega,op); s.psi = -s.omega.*op.inverse_k2; s.psi(1,1) = 0;
    s.u_hat = diablo_transform('forward',a.u,op); s.w_hat = diablo_transform('forward',a.w,op);
    s.theta = complex(zeros(op.shape)); s.step = 0; s.time = 0;
    for n = 1:round(0.2/dt), s = diablo_step(s,op,cfg); end
    w = diablo_transform('inverse',s.omega,op);
    fprintf('dt %.4g (%d steps): relative omega error %.3e\n',dt,round(0.2/dt),norm(w-b.omega,'fro')/norm(b.omega,'fro'));
end
end
