clear; clc;

make_plots = true;
ranks_to_check = [18 50 100 150];
diagnostic_tolerance = 1e-10;

snapshot_chunk = 16;
basis_chunk = 16;

out = fullfile(pwd,'kolmogorov_momentum_audit');
if ~isfolder(out)
    mkdir(out);
end

%% Locate the original SVD results

source = chooseFile( ...
    fullfile(pwd,'kolmogorov_flow_01_svd_results.mat'), ...
    'Select the original Kolmogorov Code 1 SVD results');

S = load(source,'snapshot_file','n_fit','k','reader_fields', ...
    'mean_removed','snapshot_indices','numerical_rank');

assert(S.n_fit == 320 && S.k == 256 && ~S.mean_removed, ...
    'Expected the original uncentered fitting snapshots 1:320.');

assert(isequal(S.reader_fields(:)',[1 3]));

assert(max(ranks_to_check) <= S.numerical_rank, ...
    'The saved fitting basis does not contain all requested ranks.');

%% Locate the saved velocity snapshots

snapshot_file = char(S.snapshot_file);

if ~isfile(snapshot_file)
    [~,name,extension] = fileparts(snapshot_file);
    snapshot_file = fullfile(fileparts(source),[name extension]);
end

snapshot_file = chooseFile(snapshot_file, ...
    'Select kolmogorov_velocity_snapshots.mat');

M = matfile(snapshot_file);
Ufile = matfile(source);

N = S.k^2;
n_fit = S.n_fit;

dimensions = size(M,'Q');
basis_dimensions = size(Ufile,'U_fit');

assert(dimensions(1) == 2*N && dimensions(2) >= n_fit);

assert(basis_dimensions(1) == 2*N ...
    && basis_dimensions(2) >= max(ranks_to_check));

cache_fields = M.reader_fields;
assert(isequal(cache_fields(:),S.reader_fields(:)));

cache_indices = M.snapshot_indices;

assert(isequal( ...
    reshape(cache_indices(1:n_fit),[],1), ...
    reshape(S.snapshot_indices(1:n_fit),[],1)), ...
    'The snapshot cache does not match the fitting basis.');

%% Calculate the spatial means of the POD modes

nr = numel(ranks_to_check);
max_r = max(ranks_to_check);

momentum_maps = zeros(2,max_r);
projected_mean_rows = zeros(2*nr,2*N);

fprintf('Checking fitting POD modes through rank %d...\n',max_r);

for first = 1:basis_chunk:max_r

    last = min(first+basis_chunk-1,max_r);
    P_block = double(Ufile.U_fit(:,first:last));

    assert(all(isfinite(P_block(:))));

    C_block = [ ...
        mean(P_block(1:N,:),1); ...
        mean(P_block(N+1:2*N,:),1)];

    momentum_maps(:,first:last) = C_block;

    for j = 1:nr

        count = min(last,ranks_to_check(j))-first+1;

        if count > 0
            rows = 2*j-1:2*j;

            projected_mean_rows(rows,:) = ...
                projected_mean_rows(rows,:) ...
                +C_block(:,1:count)*P_block(:,1:count)';
        end

    end

end

clear P_block C_block

%% Measure observed and projected mean velocities

observed_means = zeros(2,n_fit);
projected_means = zeros(2*nr,n_fit);
speed_squared_sum = 0;

for first = 1:snapshot_chunk:n_fit

    last = min(first+snapshot_chunk-1,n_fit);

    % Q contains [u(:);v(:)].
    Q = double(M.Q(:,first:last));

    assert(all(isfinite(Q(:))));

    observed_means(:,first:last) = [ ...
        mean(Q(1:N,:),1); ...
        mean(Q(N+1:2*N,:),1)];

    projected_means(:,first:last) = projected_mean_rows*Q;

    speed_squared_sum = speed_squared_sum+sum(Q.^2,'all');

    if mod(last,64) == 0 || last == n_fit
        fprintf('Checked fitting snapshots through %d of %d.\n', ...
            last,n_fit);
    end

end

clear Q M Ufile

%% Summarize observed momentum

% For constant density on a fixed uniform grid, total momentum
% is proportional to spatial mean velocity.
%
% Normalize by RMS speed because the initial momentum may be zero.
velocity_reference = sqrt(speed_squared_sum/(N*n_fit));

assert(isfinite(velocity_reference) && velocity_reference > 0);

mean_drift = observed_means-observed_means(:,1);

component = ["u";"v"];
initial_mean = observed_means(:,1);
minimum_mean = min(observed_means,[],2);
maximum_mean = max(observed_means,[],2);

max_abs_mean_over_velocity = ...
    max(abs(observed_means),[],2)/velocity_reference;

max_drift_over_velocity = ...
    max(abs(mean_drift),[],2)/velocity_reference;

max_step_change_over_velocity = ...
    max(abs(diff(observed_means,1,2)),[],2)/velocity_reference;

zero_at_tolerance = ...
    max_abs_mean_over_velocity <= diagnostic_tolerance;

constant_at_tolerance = ...
    max_drift_over_velocity <= diagnostic_tolerance;

momentum_table = table( ...
    component,initial_mean,minimum_mean,maximum_mean, ...
    max_abs_mean_over_velocity,max_drift_over_velocity, ...
    max_step_change_over_velocity, ...
    zero_at_tolerance,constant_at_tolerance);

disp(momentum_table)

%% Check whether the POD basis already enforces zero momentum

basis_values = zeros(nr,8);
C_by_rank = cell(nr,1);
functional_identity_error = 0;

for j = 1:nr

    r = ranks_to_check(j);
    rows = 2*j-1:2*j;

    C = momentum_maps(:,1:r);
    C_by_rank{j} = C;

    % C*b gives the two spatial mean velocities.
    % Preserving these means for every state requires C*A = C.
    % If C is zero, this condition is already automatic.

    singular_values_C = svd(sqrt(N)*C);

    momentum_directions = sum( ...
        singular_values_C > diagnostic_tolerance);

    u_overlap = sqrt(N)*norm(C(1,:));
    v_overlap = sqrt(N)*norm(C(2,:));

    zero_mean_automatic = ...
        max(singular_values_C) <= diagnostic_tolerance;

    means_r = projected_means(rows,:);

    mismatch = max(abs(means_r-observed_means),[],'all') ...
        /velocity_reference;

    projected_drift = max(abs(means_r-means_r(:,1)),[],'all') ...
        /velocity_reference;

    means_r_zero = max(abs(means_r),[],'all') ...
        /velocity_reference;

    basis_values(j,:) = [ ...
        r,u_overlap,v_overlap,momentum_directions, ...
        zero_mean_automatic,mismatch, ...
        projected_drift,means_r_zero];

    G = projected_mean_rows(rows,:);

    functional_identity_error = max( ...
        functional_identity_error, ...
        norm(G*G'-C*C','fro')/(2/N));

end

assert(functional_identity_error < 1e-8, ...
    'Projected-mean identity check failed.');

assert(all(basis_values(:,2:3) <= 1+1e-8,'all'));

basis_table = array2table(basis_values,'VariableNames', ...
    {'rank','u_mean_overlap','v_mean_overlap', ...
    'momentum_directions','zero_mean_automatic', ...
    'max_projection_mean_error_over_velocity', ...
    'max_projected_mean_drift_over_velocity', ...
    'max_projected_mean_over_velocity'});

basis_table.zero_mean_automatic = ...
    logical(basis_table.zero_mean_automatic);

disp(basis_table)

%% Print interpretation

fprintf('Numerical diagnostic tolerance: %.3g\n', ...
    diagnostic_tolerance);

fprintf('Velocity normalization: %.6g\n',velocity_reference);

fprintf('Projected-mean identity error: %.3g\n', ...
    functional_identity_error);

if all(constant_at_tolerance)
    disp('Both observed mean velocities are constant at this tolerance.');
else
    disp('Observed mean velocities vary above this tolerance.');
    disp('Check forcing, boundaries and numerical error before enforcing conservation.');
end

if all(zero_at_tolerance)
    disp('Both observed mean velocities are also approximately zero.');
end

if all(basis_table.zero_mean_automatic)
    disp('All checked POD spaces already enforce approximately zero mean.');
    disp('A total-momentum constraint adds no effective restriction at this tolerance.');
else
    disp('Some POD spaces allow nonzero mean velocity.');
    disp('Their C*A=C constraint is nontrivial.');
    disp('Check the projected mean errors before applying it.');
end

disp('These numerical checks do not establish the governing physical law.');

%% Save results before plotting

constraint_applied = false;

save(fullfile(out,'momentum_audit.mat'), ...
    'source','snapshot_file','n_fit','N','ranks_to_check', ...
    'diagnostic_tolerance','velocity_reference', ...
    'observed_means','projected_means','C_by_rank', ...
    'momentum_table','basis_table','functional_identity_error', ...
    'constraint_applied','-v7.3');

writetable(momentum_table,fullfile(out,'momentum_table.csv'));
writetable(basis_table,fullfile(out,'basis_table.csv'));

fprintf('Results saved in %s\n',out);

%% Native MATLAB plots

if make_plots

    f = figure('Name','Fitting-data momentum audit', ...
        'Color','w','Visible','on');

    ax = subplot(2,1,1,'Parent',f);

    plot(ax,1:n_fit,observed_means'/velocity_reference, ...
        'LineWidth',1.1)

    xlabel(ax,'Fitting snapshot')
    ylabel(ax,'Spatial mean / velocity scale')
    legend(ax,'u','v','Location','best')
    title(ax,'Observed mean velocities')
    grid(ax,'on')

    ax = subplot(2,1,2,'Parent',f);

    semilogy(ax,1:n_fit, ...
        max(abs(mean_drift')/velocity_reference,eps), ...
        'LineWidth',1.1)

    hold(ax,'on')
    yline(ax,diagnostic_tolerance,'k--','Tolerance');

    xlabel(ax,'Fitting snapshot')
    ylabel(ax,'Absolute mean drift / velocity scale')
    legend(ax,'u','v','Location','best')
    grid(ax,'on')

end

disp('Code 32 finished. Fitting data only. No new model was trained.');

%% Local function

function path = chooseFile(path,message)

    if isfile(path)
        return
    end

    [file,folder] = uigetfile('*.mat',message);

    assert(~isequal(file,0),'No file selected.');

    path = fullfile(folder,file);

end