clear; clc; close all;

source_file = 'kolmogorov_flow_01_svd_results.mat';
assert(isfile(source_file),'Run Kolmogorov Code 1 first.');

S = load(source_file,'snapshot_file','U_fit','singular_values', ...
    'cumulative_energy','numerical_rank','n_fit','n_train', ...
    'n_validation','n_test','validation_indices','snapshot_indices', ...
    'reader_fields','mean_removed','dt','previously_explored_record');

assert(isfile(S.snapshot_file), ...
    'The saved velocity snapshots are missing.');

assert(isequal(S.reader_fields,[1 3]) && ~S.mean_removed, ...
    'This block expects the uncentered velocity snapshots from Code 1.');

snapshot_file = S.snapshot_file;

U_fit = S.U_fit;
singular_values = S.singular_values;
cumulative_energy = S.cumulative_energy;

full_r = S.numerical_rank;

n_fit = S.n_fit;
n_train = S.n_train;
n_validation = S.n_validation;
n_test = S.n_test;

validation_indices = S.validation_indices;
snapshot_indices = S.snapshot_indices;

reader_fields = S.reader_fields;
mean_removed = S.mean_removed;
dt = S.dt;

previously_explored_record = S.previously_explored_record;

clear S

assert(all(validation_indices > n_fit) ...
    && all(validation_indices <= n_train));

assert(length(validation_indices) == n_validation);
assert(full_r <= size(U_fit,2));

r_values = [14;18;30;38;50;100];

assert(all(r_values <= full_r), ...
    'A candidate rank exceeds the fitting rank.');

% Read only the validation columns from the v7.3 cache.
M = matfile(snapshot_file);

assert(isequal(M.reader_fields,reader_fields) ...
    && isequal(M.snapshot_indices,snapshot_indices), ...
    'The snapshot cache does not match the saved SVD.');

Q_validation = M.Q(:,validation_indices);

clear M

assert(size(Q_validation,1) == size(U_fit,1));
assert(all(isfinite(Q_validation(:))));

% Project once into the available fitting basis.
B_validation = U_fit(:,1:full_r)'*Q_validation;

total_fitting_energy = sum(singular_values.^2);

validation_norm = norm(Q_validation,'fro');

snapshot_norms = sqrt(sum(Q_validation.^2,1));

assert(validation_norm > 0 && all(snapshot_norms > 0));

n_ranks = length(r_values);

fitting_energy = zeros(n_ranks,1);
fitting_projection_error = zeros(n_ranks,1);
validation_projection_error = zeros(n_ranks,1);
max_validation_snapshot_error = zeros(n_ranks,1);

snapshot_errors = zeros(n_ranks,n_validation);

for j = 1:n_ranks

    r = r_values(j);

    P = U_fit(:,1:r);

    % Fitting error comes from the discarded singular values.
    discarded_energy = sum(singular_values(r+1:end).^2);

    fitting_projection_error(j) = ...
        sqrt(discarded_energy/total_fitting_energy);

    fitting_energy(j) = cumulative_energy(r);

    reconstructed = P*B_validation(1:r,:);

    residual = Q_validation-reconstructed;

    validation_projection_error(j) = ...
        norm(residual,'fro')/validation_norm;

    snapshot_errors(j,:) = ...
        sqrt(sum(residual.^2,1))./snapshot_norms;

    max_validation_snapshot_error(j) = ...
        max(snapshot_errors(j,:));

    fprintf('Finished rank %d.\n',r);

    clear P reconstructed residual

end

% Full fitting span: representation diagnostic only.
full_reconstructed = U_fit(:,1:full_r)*B_validation;

full_residual = Q_validation-full_reconstructed;

full_basis_validation_error = ...
    norm(full_residual,'fro')/validation_norm;

full_snapshot_errors = ...
    sqrt(sum(full_residual.^2,1))./snapshot_norms;

clear full_reconstructed full_residual

% Adding nested POD modes should reduce projection error.
assert(all(diff(validation_projection_error) <= 1e-10), ...
    'Projection error should not increase as modes are added.');

assert(full_basis_validation_error ...
    <= min(validation_projection_error)+1e-10);

operator_entries = r_values.^2;

rank_table = table( ...
    r_values,operator_entries,fitting_energy, ...
    fitting_projection_error,validation_projection_error, ...
    max_validation_snapshot_error, ...
    'VariableNames',{'r','operator_entries','fitting_energy', ...
    'fitting_projection_error','validation_projection_error', ...
    'max_validation_snapshot_error'})

full_basis_table = table( ...
    full_r,full_basis_validation_error,max(full_snapshot_errors), ...
    'VariableNames',{'full_fitting_basis_rank', ...
    'validation_projection_error','max_validation_snapshot_error'})

results_file = 'kolmogorov_flow_02_rank_comparison_results.mat';

save(results_file,'source_file','snapshot_file','r_values', ...
    'rank_table','full_basis_table','snapshot_errors', ...
    'full_snapshot_errors','full_basis_validation_error', ...
    'full_r','B_validation','n_fit','n_train', ...
    'n_validation','n_test','validation_indices', ...
    'snapshot_indices','reader_fields','mean_removed','dt', ...
    'previously_explored_record');

figure

lines = plot(r_values, ...
    [fitting_projection_error,validation_projection_error],'o-');

hold on
yline(full_basis_validation_error,':','Full fitting basis')
hold off

xlabel('Number of modes')
ylabel('Relative reconstruction error')

legend(lines,'Fitting','Validation')

figure

plot(validation_indices,snapshot_errors')

xlabel('Snapshot index')
ylabel('Relative reconstruction error')

legend("r = "+string(r_values))

title('Validation snapshots only')

disp(['Kolmogorov Code 2 finished. ' ...
    'Rank comparison uses validation data only.']);