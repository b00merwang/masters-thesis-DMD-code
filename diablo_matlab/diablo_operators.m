function op = diablo_operators(cfg)
%DIABLO_OPERATORS Wavenumbers and source-compatible RKW3/CN coefficients.
% SPDX-License-Identifier: GPL-2.0-or-later
assert(cfg.ny == 1 && cfg.num_periodic == 3,'Requires the active 2-D periodic case.');
assert(mod(cfg.nx,2) == 0 && mod(cfg.nz,2) == 0);
assert(cfg.nx >= 8 && cfg.nz >= 8 && cfg.dt > 0 && cfg.nu >= 0);
op.nx = cfg.nx; op.nz = cfg.nz;
op.nkx = floor(cfg.nx/3); op.nkz = floor(cfg.nz/3);
op.shape = [op.nkx+1,2*op.nkz+1];
op.z_indices = [1:op.nkz+1,cfg.nz-op.nkz+1:cfg.nz];
% INIT_FFT evaluates 4.*ATAN(1.0) in default REAL before assigning REAL*8.
op.source_pi = double(single(4).*atan(single(1)));
op.kx = (0:op.nkx)'*(2*op.source_pi)/cfg.lx;
op.kz = [0:op.nkz,-op.nkz:-1]*(2*op.source_pi)/cfg.lz;
op.dx = 1i*op.kx; op.dz = 1i*op.kz;
op.k2 = op.kx.^2+op.kz.^2;
op.inverse_k2 = zeros(op.shape);
op.inverse_k2(op.k2 > 0) = 1./op.k2(op.k2 > 0);
% kkk begins with K and has no type declaration in periodic.f or header.
% Its integer conversion and the default-REAL reciprocal are intentional.
op.integer_radius = fix(sqrt(op.k2));
op.damping = double(single(1)./single(op.integer_radius.^2));
op.h = cfg.dt*double(single([8 2 5])./single(15));
op.beta = [1,25/8,9/4];
op.zeta = [0,-17/8,-5/4];
op.explicit = cell(1,3); op.implicit = cell(1,3);
op.scalar_explicit = cell(1,3); op.scalar_implicit = cell(1,3);
for s = 1:3
    a = cfg.nu*op.h(s)/2;
    op.explicit{s} = 1-a*op.k2;
    op.implicit{s} = 1+a*op.k2+op.h(s)*op.damping;
    op.scalar_explicit{s} = 1-a/cfg.prandtl*op.k2;
    op.scalar_implicit{s} = 1+a/cfg.prandtl*op.k2;
end
sigma0 = 0.5*(1+cos(sqrt((op.kx*cfg.lx/cfg.nx).^2 ...
    +(op.kz*cfg.lz/cfg.nz).^2)));
op.scalar_filter = sigma0.^4.*(35-84*sigma0+70*sigma0.^2-20*sigma0.^3);
op.force_row = cfg.forcing_index(1)+1;
op.force_column = cfg.forcing_index(2)+1;
assert(op.force_row <= op.shape(1) && op.force_column <= op.nkz+1);
end
