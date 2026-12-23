function [state,history] = diablo_matlab(cfg,state)
%DIABLO_MATLAB Port of the supplied active Turb/diff, NY=1, RK_PER_1 branch.
% [state,history] = diablo_matlab(diablo_config('case1')) runs the input file.
% Pass a returned state as argument 2 to continue without reinitializing psi.
% SPDX-License-Identifier: GPL-2.0-or-later
% Original solver: Thomas Bewley and John Taylor. 2-D omega/psi: Wenbo Tang.
if nargin < 1 || isempty(cfg), cfg = diablo_config('case1'); end
validateConfig(cfg);
op = diablo_operators(cfg);
fresh_restart = nargin < 2 || isempty(state);
if fresh_restart
    state = diablo_restart('read',cfg.restart_file);
    assert(state.nx == cfg.nx && state.nz == cfg.nz,'Restart grid mismatch.');
    state.u_hat(1,1) = 0; state.w_hat(1,1) = 0;
    state.psi = -state.omega.*op.inverse_k2; state.psi(1,1) = 0;
    if cfg.create_scalar
        % CREATE_TH_PER has no assignment for the supplied diff/HD pairing.
        % Explicit zero replaces startup COMMON/BSS storage for this passive field.
        state.theta = complex(zeros(op.shape));
    else
        assert(isfile(cfg.scalar_restart_file),'Supply the scalar restart file.');
        scalar = diablo_restart('read_scalar',cfg.scalar_restart_file);
        assert(scalar.nx == cfg.nx && scalar.nz == cfg.nz ...
            && scalar.step == state.step && scalar.time == state.time, ...
            'Scalar and flow restarts must refer to the same grid/time.');
        state.theta = scalar.theta;
    end
    if cfg.reset_time, state.step = 0; state.time = 0; end
end
for name = {'omega','psi','u_hat','w_hat','theta'}
    a = state.(name{1});
    assert(isequal(size(a),op.shape) && all(isfinite(a(:))), ...
        'Invalid state field %s.',name{1});
end
start_step = state.step; start_time = state.time;
if isempty(cfg.output_folder)
    root = fileparts(mfilename('fullpath'));
    cfg.output_folder = fullfile(root,'runs', ...
        ['run_' datestr(now,'yyyymmdd_HHMMSS_FFF')]);
end
assert(~isfolder(cfg.output_folder), ...
    'Choose a new output folder. Existing run folders are not overwritten.');
mkdir(cfg.output_folder);
if cfg.write_fortran, mkdir(fullfile(cfg.output_folder,'fortran')); end
if cfg.write_bin, mkdir(fullfile(cfg.output_folder,'bin')); end
save(fullfile(cfg.output_folder,'configuration.mat'),'cfg','start_time','start_step');
fprintf('Source-compatible %s: %d x %d, dt %.12g.\n', ...
    cfg.case_name,cfg.nx,cfg.nz,cfg.dt);
fprintf('Starting at source time %.12g, step %d.\n',state.time,state.step);
fprintf('Running %d steps. Outputs: %s\n',cfg.n_steps,cfg.output_folder);
fprintf('Integer-k damping and source update order are retained.\n');
values = zeros(cfg.n_steps+1,9);
values(1,:) = diagnostic(state,op,cfg);
snapshot_index = cfg.first_bin;
manifest = zeros(0,4);
names = cell(0,1);
if cfg.create_scalar && fresh_restart
    [manifest,names,snapshot_index] = saveSnapshot( ...
        state,cfg,manifest,names,snapshot_index);
end
f = [];
if cfg.show_plots
    f = makeFigure(state,op,cfg,[]);
end
timer = tic;
for n = 1:cfg.n_steps
    state = diablo_step(state,op,cfg);
    values(n+1,:) = diagnostic(state,op,cfg);
    % The source writes snapshots before applying its scalar filter.
    if mod(state.step,cfg.save_every) == 0
        [manifest,names,snapshot_index] = saveSnapshot( ...
            state,cfg,manifest,names,snapshot_index);
    end
    if mod(state.step,100) == 0
        state.theta = diablo_transform('forward', ...
            diablo_transform('inverse',state.theta,op),op);
    end
    if cfg.filter_scalar && mod(state.step,cfg.filter_every) == 0
        state.theta = state.theta.*op.scalar_filter;
    end
    if cfg.progress_every > 0 && (mod(n,cfg.progress_every) == 0 || n == cfg.n_steps)
        fprintf('Step %d of %d, time %.8f, elapsed %.1f s.\n', ...
            n,cfg.n_steps,state.time,toc(timer));
    end
    if cfg.show_plots && cfg.plot_every > 0 ...
            && (mod(n,cfg.plot_every) == 0 || n == cfg.n_steps)
        f = makeFigure(state,op,cfg,f);
    end
end
if cfg.write_fortran
    diablo_restart('write',fullfile(cfg.output_folder,'fortran','diablo.res'),state,cfg);
    diablo_restart('write_scalar', ...
        fullfile(cfg.output_folder,'fortran','diablo_th01.res'),state,cfg);
end
history = array2table(values,'VariableNames',{'time_step','time', ...
    'stored_velocity_energy','vorticity_enstrophy','mean_u','mean_w', ...
    'forced_coefficient_power','advective_CFL','psi_omega_difference'});
writetable(history,fullfile(cfg.output_folder,'history.csv'));
snapshots = array2table(manifest,'VariableNames', ...
    {'bin_index','time_step','time','physical_fields_consistent'});
snapshots.filename = names;
writetable(snapshots,fullfile(cfg.output_folder,'snapshots.csv'));
save(fullfile(cfg.output_folder,'last_state.mat'),'state','cfg','history','snapshots');
fprintf('Finished. Final state: %s\n',fullfile(cfg.output_folder,'last_state.mat'));
end

function validateConfig(c)
assert(strcmp(c.flavor,'Turb') && strcmp(c.scalar_flavor,'diff') ...
    && strcmp(c.scalar_initialization,'HD'), ...
    'This port supports the supplied Turb/diff/HD configuration.');
assert(c.time_method == 1 && ~c.variable_dt && ~c.truck && ~c.gusts && ~c.les);
assert(c.n_scalars == 1 && c.richardson == 0 && c.prandtl > 0 ...
    && ~c.background_gradient && c.reaction == 0, ...
    'Only the supplied uncoupled passive-scalar setting is supported.');
assert(c.n_steps >= 0 && c.n_steps == fix(c.n_steps));
assert(c.save_every >= 1 && c.save_every == fix(c.save_every));
assert(c.filter_every >= 1 && c.filter_every == fix(c.filter_every));
assert(c.source_integer_damping && c.source_default_reals ...
    && c.source_stale_streamfunction, ...
    'Source numerical conventions must remain enabled in this port.');
assert(strcmp(c.output_velocity,'source_last_stage'));
end

function row = diagnostic(s,op,c)
u = diablo_transform('inverse',s.u_hat,op);
w = diablo_transform('inverse',s.w_hat,op);
omega = diablo_transform('inverse',s.omega,op);
energy = 0.5*mean(u(:).^2+w(:).^2);
enstrophy = 0.5*mean(omega(:).^2);
forced = s.omega(op.force_row,op.force_column);
psi_consistent = -s.omega.*op.inverse_k2;
delta = norm(s.psi(:)-psi_consistent(:));
cfl = c.dt*(max(abs(u(:)))/(c.lx/c.nx)+max(abs(w(:)))/(c.lz/c.nz));
row = [s.step,s.time,energy,enstrophy,mean(u(:)),mean(w(:)), ...
    real(forced*conj(forced)),cfl,delta];
end

function [rows,names,index] = saveSnapshot(s,c,rows,names,index)
if c.write_fortran
    base = sprintf('%07d',s.step);
    diablo_restart('write',fullfile(c.output_folder,'fortran', ...
        ['diablo.saved.' base]),s,c);
    diablo_restart('write_scalar',fullfile(c.output_folder,'fortran', ...
        ['diablo_th01.saved.' base]),s,c);
end
if c.write_bin
    op = diablo_operators(c);
    u = diablo_transform('inverse',s.u_hat,op);
    omega = diablo_transform('inverse',s.omega,op);
    w = diablo_transform('inverse',s.w_hat,op);
    filename = sprintf('bin%05d',index);
    path = fullfile(c.output_folder,'bin',filename);
    assert(~isfile(path),'Output exists: %s.',path);
    fid = fopen(path,'wb','ieee-le'); assert(fid >= 0,'Cannot write %s.',path);
    cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
    bytes = 3*c.nx*c.nz*8;
    fwrite(fid,bytes,'uint32');
    count = fwrite(fid,cat(3,u,omega,w),'double');
    assert(count == 3*c.nx*c.nz,'Incomplete BIN write.');
    fwrite(fid,bytes,'uint32');
    clear cleanup;
    rows(end+1,:) = [index,s.step,s.time,0]; %#ok<AGROW>
    names{end+1,1} = filename; %#ok<AGROW>
    index = index+1;
end
end

function f = makeFigure(s,op,c,f)
if isempty(f) || ~isgraphics(f)
    f = figure('Name','Diablo MATLAB: source-compatible fields', ...
        'Color','w','Visible','on');
end
arrays = {diablo_transform('inverse',s.u_hat,op), ...
    diablo_transform('inverse',s.w_hat,op), ...
    diablo_transform('inverse',s.omega,op)};
labels = {'Stored u','Stored w','Vorticity'};
for j = 1:3
    ax = subplot(1,3,j,'Parent',f);
    imagesc(ax,(0:c.nx-1)*c.lx/c.nx,(0:c.nz-1)*c.lz/c.nz,arrays{j}');
    axis(ax,'xy'); axis(ax,'image'); colorbar(ax);
    xlabel(ax,'x'); ylabel(ax,'z'); title(ax,labels{j});
end
sgtitle(f,sprintf('Source time %.6f, step %d',s.time,s.step));
drawnow;
end
