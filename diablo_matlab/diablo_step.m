function state = diablo_step(state,op,cfg)
%DIABLO_STEP One complete source-compatible RK_PER_1 step.
% Retains integer-k damping, stage-three forcing, stale CPsi after forcing,
% and the last-stage velocities written by the original SAVE_FLOW routine.
% SPDX-License-Identifier: GPL-2.0-or-later
previous_omega_rhs = complex(zeros(op.shape));
previous_scalar_rhs = complex(zeros(op.shape));
for s = 1:3
    rhs_omega = op.explicit{s}.*state.omega;
    rhs_scalar = op.scalar_explicit{s}.*state.theta;
    if s > 1
        rhs_omega = rhs_omega+op.zeta(s)*op.h(s)*previous_omega_rhs;
        rhs_scalar = rhs_scalar+op.zeta(s)*op.h(s)*previous_scalar_rhs;
    end
    u = diablo_transform('inverse',-op.dz.*state.psi,op);
    w = diablo_transform('inverse', op.dx.*state.psi,op);
    theta = diablo_transform('inverse',state.theta,op);
    scalar_rhs = -op.dx.*diablo_transform('forward',u.*theta,op) ...
                 -op.dz.*diablo_transform('forward',w.*theta,op);
    omega = diablo_transform('inverse',state.omega,op);
    omega_rhs = -op.dx.*diablo_transform('forward',u.*omega,op) ...
                -op.dz.*diablo_transform('forward',w.*omega,op);
    state.omega = (rhs_omega+op.beta(s)*op.h(s)*omega_rhs)./op.implicit{s};
    state.psi = -state.omega.*op.inverse_k2;
    state.psi(1,1) = 0;
    state.theta = (rhs_scalar+op.beta(s)*op.h(s)*scalar_rhs) ...
        ./op.scalar_implicit{s};
    if s == 3
        f = state.omega(op.force_row,op.force_column);
        power = real(f*conj(f));
        assert(power > 0 && isfinite(power), ...
            'Forced coefficient is zero/nonfinite. The source scaling is undefined.');
        state.omega(op.force_row,op.force_column) = ...
            f*sqrt(cfg.forcing_target/power);
        % Do not recompute psi here: periodic.f does not do so.
        state.u_hat = diablo_transform('forward',u,op);
        state.w_hat = diablo_transform('forward',w,op);
    end
    previous_omega_rhs = omega_rhs;
    previous_scalar_rhs = scalar_rhs;
end
state.step = state.step+1;
state.time = state.time+cfg.dt;
assert(all(isfinite(state.omega(:))) && all(isfinite(state.theta(:))), ...
    'Nonfinite solution at step %d.',state.step);
end
