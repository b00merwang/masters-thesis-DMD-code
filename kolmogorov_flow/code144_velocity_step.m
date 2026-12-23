function [omega,psi,uHat,wHat] = code144_velocity_step(omega,psi,op,cfg,phaseDraw)
% Velocity-only RK_PER_1 step for the 2-D Turb case with an explicit phase draw.
% Adapted from diablo_step.m and original_fortran/periodic.f, with the
% random-phase forcing change in fortran_check/build_windows.sh.
% SPDX-License-Identifier: GPL-2.0-or-later
previous = zeros(op.shape);
for stage = 1:3
    rhs = op.explicit{stage}.*omega;
    if stage > 1
        rhs = rhs+op.zeta(stage)*op.h(stage)*previous;
    end
    u = diablo_transform('inverse',-op.dz.*psi,op);
    w = diablo_transform('inverse', op.dx.*psi,op);
    vorticity = diablo_transform('inverse',omega,op);
    previous = -op.dx.*diablo_transform('forward',u.*vorticity,op) ...
               -op.dz.*diablo_transform('forward',w.*vorticity,op);
    omega = (rhs+op.beta(stage)*op.h(stage)*previous)./op.implicit{stage};
    psi = -omega.*op.inverse_k2;
    psi(1,1) = 0;
end
% The source stores default-complex cphase and rrth and leaves psi unchanged
% after the forcing increment. Match its use of the real part of the root.
phase = single((phaseDraw-0.5)*(8*double(atan(single(1)))/50));
direction = double(exp(complex(single(0),phase)));
ix = op.force_row; iz = op.force_column;
f = omega(ix,iz);
parallel = real(f)*real(direction)+imag(f)*imag(direction);
root = sqrt(max(0,parallel^2-abs(f)^2+cfg.forcing_target));
omega(ix,iz) = f+direction*(root-parallel);
if nargout > 2
    uHat = diablo_transform('forward',u,op);
    wHat = diablo_transform('forward',w,op);
end
end
