function checks = diablo_verify
%DIABLO_VERIFY MATLAB-side numerical and binary-format checks for the port.
% References were computed independently in NumPy and checked with C99/DFTs.
% They are not output from an original Fortran executable.
% SPDX-License-Identifier: GPL-2.0-or-later
root = fileparts(mfilename('fullpath'));
reference = load(fullfile(root,'verification','reference.mat'));
cfg = diablo_config('case1'); op = diablo_operators(cfg);
source = diablo_restart('read',cfg.restart_file);
assert(isequal([source.nx,source.ny,source.nz],[256,1,256]));
assert(source.step == 100000 && abs(source.time-200) < 1e-8);
assert(isinf(op.damping(2,1)) && isinf(op.damping(1,2)), ...
    'The implicit-integer damping convention changed.');
assert(op.source_pi == double(single(pi)));
checks = struct;
rng(731);
a = randn(cfg.nx,cfg.nz);
hat = diablo_transform('forward',a,op);
b = diablo_transform('inverse',hat,op);
back = diablo_transform('forward',b,op);
checks.packed_roundtrip = relative(back,hat);
weights = 2*ones(op.shape); weights(1,:) = 1;
spectral_energy = sum(weights(:).*abs(hat(:)).^2);
checks.parseval = abs(mean(b(:).^2)-spectral_energy);
assert(checks.packed_roundtrip < 1e-12 && checks.parseval < 1e-12);
work = tempname; mkdir(work);
cleanup = onCleanup(@() rmdir(work,'s')); %#ok<NASGU>
path = fullfile(work,'roundtrip.start');
diablo_restart('write',path,source,cfg);
checks.restart_byte_roundtrip = isequal(fileBytes(path),fileBytes(cfg.restart_file));
assert(checks.restart_byte_roundtrip,'Restart binary roundtrip changed bytes.');
source.u_hat(1,1) = 0; source.w_hat(1,1) = 0;
source.psi = -source.omega.*op.inverse_k2; source.psi(1,1) = 0;
source.theta = complex(zeros(op.shape));
state = source;
checks.source_restart_1_step = 0;
checks.source_restart_10_steps = 0;
for n = 1:10
    state = diablo_step(state,op,cfg);
    if n == 1 || n == 10
        error = 0;
        matlab_names = {'omega','psi','u_hat','w_hat','theta'};
        reference_names = {'omega','psi','u','w','theta'};
        for j = 1:numel(matlab_names)
            target = reference.(sprintf('%s_%d',reference_names{j},n));
            error = max(error,relative(state.(matlab_names{j}),target));
        end
        if n == 1, checks.source_restart_1_step = error;
        else, checks.source_restart_10_steps = error;
        end
    end
end
assert(checks.source_restart_1_step < 1e-10 ...
    && checks.source_restart_10_steps < 1e-10, ...
    'MATLAB and independent numerical references disagree.');
checks.forcing_power_error = abs(abs(state.omega(3,3))^2-2.5);
assert(checks.forcing_power_error < 1e-12);
% Nonzero passive scalar: verifies transport, not just zero-field handling.
small = cfg; small.nx = double(reference.small_n); small.nz = small.nx;
small_op = diablo_operators(small);
small_state.step = 0; small_state.time = 0;
matlab_names = {'omega','psi','u_hat','w_hat','theta'};
reference_names = {'omega','psi','u','w','theta'};
for j = 1:numel(matlab_names)
    small_state.(matlab_names{j}) = reference.(['small_initial_' reference_names{j}]);
end
small_state = diablo_step(small_state,small_op,small);
checks.nonzero_scalar_step = 0;
for j = 1:numel(matlab_names)
    target = reference.(['small_next_' reference_names{j}]);
    checks.nonzero_scalar_step = max(checks.nonzero_scalar_step, ...
        relative(small_state.(matlab_names{j}),target));
end
assert(checks.nonzero_scalar_step < 1e-10);
% Exercise the actual driver, native writer, BIN writer, and native reader.
test = cfg; test.n_steps = 2; test.show_plots = false;
test.progress_every = 0; test.output_folder = fullfile(work,'driver');
[s,h] = diablo_matlab(test);
assert(height(h) == 3 && s.step == source.step+2);
manifest = readtable(fullfile(test.output_folder,'snapshots.csv'));
assert(height(manifest) == 3);
last_bin = fullfile(test.output_folder,'bin',sprintf('bin%05d',test.first_bin+2));
fields = read_diablo_bin(last_bin,cfg.nx,cfg.nz);
checks.physical_bin_roundtrip = relative(fields.omega, ...
    diablo_transform('inverse',s.omega,op));
native = diablo_restart('read',fullfile(test.output_folder,'fortran','diablo.res'));
checks.final_restart_roundtrip = relative(native.omega,s.omega);
assert(checks.physical_bin_roundtrip == 0 && checks.final_restart_roundtrip == 0);
disp(struct2table(checks));
fprintf('MATLAB verification passed. References are independent translations.\n');
end

function d = relative(a,b)
d = norm(a(:)-b(:))/max(1,norm(b(:)));
end

function b = fileBytes(path)
fid = fopen(path,'rb'); assert(fid >= 0);
cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
b = fread(fid,Inf,'*uint8');
end
