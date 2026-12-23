function bin_mismatch_check(bin_folder)
%BIN_MISMATCH_CHECK Is the 1% one-interval mismatch a start-up offset or a
% dynamics difference? Compares 100 and 200 steps from bin01496, and the
% divergence of two port runs whose starts differ by 1e-10.
cfg = diablo_config('case1'); op = diablo_operators(cfg);
r = @(k) read_diablo_bin(fullfile(bin_folder,sprintf('bin%05d',k)),cfg.nx,cfg.nz);
a = r(1496); targets = {r(1497), r(1498), r(1499), r(1500)};
s = stateFromBin(a,op); p = s;
p.omega = s.omega.*(1+1e-10*randn(size(s.omega))); p.psi = -p.omega.*op.inverse_k2; p.psi(1,1) = 0;
for n = 1:400
    s = diablo_step(s,op,cfg); p = diablo_step(p,op,cfg);
    if mod(n,100) == 0
        w = diablo_transform('inverse',s.omega,op); t = targets{n/100}.omega;
        fprintf('%d intervals: error vs record %.3e; twin-run divergence %.3e\n', n/100, ...
            norm(w-t,'fro')/norm(t,'fro'), norm(s.omega(:)-p.omega(:))/norm(s.omega(:)));
    end
end
end

function s = stateFromBin(f,op)
s.omega = diablo_transform('forward',f.omega,op);
s.psi = -s.omega.*op.inverse_k2; s.psi(1,1) = 0;
s.u_hat = diablo_transform('forward',f.u,op); s.w_hat = diablo_transform('forward',f.w,op);
s.theta = complex(zeros(op.shape)); s.step = 0; s.time = 0;
end
