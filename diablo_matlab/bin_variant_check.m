function bin_variant_check(bin_folder)
%BIN_VARIANT_CHECK Which source convention, if changed, closes the 1% gap
% between the port and the original BIN record? One interval, 1499 -> 1500,
% and four intervals, 1496 -> 1500. Existing data only.
cfg = diablo_config('case1');
r = @(k) read_diablo_bin(fullfile(bin_folder,sprintf('bin%05d',k)),cfg.nx,cfg.nz);
variants = ["as ported";"exact 1/k^2 damping";"exact pi and stage fractions";"fresh psi after forcing"; ...
    "nu x 0.9";"nu x 1.1";"forcing target x 0.95";"forcing target x 1.05"];
for v = 1:numel(variants)
    c = cfg; fresh = false;
    switch v
        case 5, c.nu = 0.9*cfg.nu;
        case 6, c.nu = 1.1*cfg.nu;
        case 7, c.forcing_target = 0.95*cfg.forcing_target;
        case 8, c.forcing_target = 1.05*cfg.forcing_target;
    end
    op = diablo_operators(c);
    if v == 2 || v == 3
        if v == 3
            op.kx = (0:op.nkx)'*(2*pi)/c.lx; op.kz = [0:op.nkz,-op.nkz:-1]*(2*pi)/c.lz;
            op.dx = 1i*op.kx; op.dz = 1i*op.kz; op.k2 = op.kx.^2+op.kz.^2;
            op.inverse_k2 = zeros(op.shape); op.inverse_k2(op.k2 > 0) = 1./op.k2(op.k2 > 0);
            op.h = c.dt*[8 2 5]/15;
        end
        if v == 2, op.damping = 1./op.k2; op.damping(1,1) = Inf; end
        for s = 1:3
            a = c.nu*op.h(s)/2;
            op.explicit{s} = 1-a*op.k2; op.implicit{s} = 1+a*op.k2+op.h(s)*op.damping;
            op.scalar_explicit{s} = 1-a/c.prandtl*op.k2; op.scalar_implicit{s} = 1+a/c.prandtl*op.k2;
        end
    end
    if v == 4, fresh = true; end
    e1 = runFrom(r(1499),r(1500),1,op,c,fresh);
    e4 = runFrom(r(1496),r(1500),4,op,c,fresh);
    fprintf('%-30s one interval %.3e   four intervals %.3e\n',variants(v),e1,e4);
end
end

function e = runFrom(a,b,intervals,op,c,fresh)
s.omega = diablo_transform('forward',a.omega,op); s.psi = -s.omega.*op.inverse_k2; s.psi(1,1) = 0;
s.u_hat = diablo_transform('forward',a.u,op); s.w_hat = diablo_transform('forward',a.w,op);
s.theta = complex(zeros(op.shape)); s.step = 0; s.time = 0;
for n = 1:100*intervals
    s = diablo_step(s,op,c);
    if fresh, s.psi = -s.omega.*op.inverse_k2; s.psi(1,1) = 0; end
end
w = diablo_transform('inverse',s.omega,op); e = norm(w-b.omega,'fro')/norm(b.omega,'fro');
end
