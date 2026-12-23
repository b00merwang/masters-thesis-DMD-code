function bin_error_spectrum(bin_folder)
%BIN_ERROR_SPECTRUM Where (in wavenumber) is the one-interval mismatch?
cfg = diablo_config('case1'); op = diablo_operators(cfg);
r = @(k) read_diablo_bin(fullfile(bin_folder,sprintf('bin%05d',k)),cfg.nx,cfg.nz);
a = r(1499); b = r(1500);
s.omega = diablo_transform('forward',a.omega,op); s.psi = -s.omega.*op.inverse_k2; s.psi(1,1) = 0;
s.u_hat = diablo_transform('forward',a.u,op); s.w_hat = diablo_transform('forward',a.w,op);
s.theta = complex(zeros(op.shape)); s.step = 0; s.time = 0;
for n = 1:100, s = diablo_step(s,op,cfg); end
target = diablo_transform('forward',b.omega,op); d = s.omega-target;
kr = round(sqrt(op.k2)); w = 2*ones(op.shape); w(1,:) = 1;
fprintf('shell k : share of error energy | share of vorticity energy | relative error in shell\n');
for kk = 0:8
    m = kr == kk; ed = sum(w(m).*abs(d(m)).^2); et = sum(w(m).*abs(target(m)).^2);
    fprintf('%7d : %8.3f | %8.3f | %8.3e\n',kk,ed/sum(w(:).*abs(d(:)).^2),et/sum(w(:).*abs(target(:)).^2),sqrt(ed/max(et,eps)));
end
m = kr > 8; fprintf('    >8 : %8.3f | %8.3f | %8.3e\n',sum(w(m).*abs(d(m)).^2)/sum(w(:).*abs(d(:)).^2), ...
    sum(w(m).*abs(target(m)).^2)/sum(w(:).*abs(target(:)).^2),sqrt(sum(w(m).*abs(d(m)).^2)/sum(w(m).*abs(target(m)).^2)));
fprintf('forced mode (2,2): port |omega|^2 %.6f, record %.6f\n',abs(s.omega(3,3))^2,abs(target(3,3))^2);
end
