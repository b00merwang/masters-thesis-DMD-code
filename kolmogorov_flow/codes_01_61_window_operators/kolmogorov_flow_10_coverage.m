clear; clc; close all;

data_file = 'kolmogorov_flow_04_nn_results.mat';
grid_file = 'kolmogorov_flow_01_svd_results.mat';
operator_file = 'kolmogorov_flow_07_operator_svd_results.mat';
change_file = 'kolmogorov_flow_08_change_svd_results.mat';

assert(isfile(data_file) && isfile(grid_file) ...
    && isfile(operator_file) && isfile(change_file), ...
    'Run Kolmogorov Codes 1, 4, 7, and 8 first.');

S = load(data_file,'A','B','P','r','w','n_fit','n_train','n_test', ...
    'snapshot_file','dt','previously_explored_record');

G = load(grid_file,'k','snapshot_indices','reader_fields', ...
    'n_fit','n_train');

O = load(operator_file,'operator_mean','operator_modes', ...
    'operator_rank_table','r','w','n_fitting_operators');

C = load(change_file,'change_modes','change_rank_table', ...
    'r','w','n_fitting_changes','change_end_snapshots');

A = S.A;
B_saved = S.B;
P = S.P;

r = S.r;
w = S.w;

n_fit = S.n_fit;
n_train = S.n_train;
n_test = S.n_test;

snapshot_file = S.snapshot_file;
dt = S.dt;
previously_explored_record = S.previously_explored_record;

k = G.k;
snapshot_indices = G.snapshot_indices;
reader_fields = G.reader_fields;

operator_mean = O.operator_mean;
operator_basis = O.operator_modes;
change_basis = C.change_modes;

assert(G.n_fit == n_fit && G.n_train == n_train);
assert(O.r == r && C.r == r && O.w == w && C.w == w);
assert(isequal(reader_fields,[1 3]) && size(P,1) == 2*k*k);
assert(size(A,2)+w == n_train && size(B_saved,2) == n_train);

n_fitting_operators = n_fit-w;
n_fitting_changes = n_fitting_operators-1;

assert(O.n_fitting_operators == n_fitting_operators ...
    && C.n_fitting_changes == n_fitting_changes);

% Three fitting snapshots and three validation snapshots.
shown_snapshots = [1,round(n_fit/2),n_fit, ...
    n_fit+1,round((n_fit+n_train)/2),n_train];

assert(all(shown_snapshots <= n_train));

shown_Q = zeros(2*k*k,length(shown_snapshots));
B_checked = zeros(r,n_train);

snapshot_energy = zeros(1,n_train);
projection_energy = zeros(1,n_train);
relative_snapshot_change = NaN(1,n_train);

previous_snapshot = [];

M = matfile(snapshot_file);

assert(isequal(M.reader_fields,reader_fields) ...
    && isequal(M.snapshot_indices,snapshot_indices));

disp('Checking fitting and validation snapshots...');

% Read small batches instead of loading the whole snapshot matrix.
for first = 1:50:n_train

    last = min(first+49,n_train);

    Q_batch = M.Q(:,first:last);
    assert(all(isfinite(Q_batch(:))));

    B_batch = P'*Q_batch;
    residual = Q_batch-P*B_batch;

    B_checked(:,first:last) = B_batch;

    snapshot_energy(first:last) = sum(Q_batch.^2,1);
    projection_energy(first:last) = sum(residual.^2,1);

    for j = 1:size(Q_batch,2)

        index = first+j-1;

        if index > 1
            relative_snapshot_change(index) = ...
                norm(Q_batch(:,j)-previous_snapshot) ...
                /sqrt(snapshot_energy(index-1));
        end

        previous_snapshot = Q_batch(:,j);

    end

    selected = find(shown_snapshots >= first ...
        & shown_snapshots <= last);

    shown_Q(:,selected) = ...
        Q_batch(:,shown_snapshots(selected)-first+1);

    fprintf('Checked snapshots through %d of %d.\n', ...
        last,n_train);

end

clear M Q_batch B_batch residual previous_snapshot

assert(all(snapshot_energy > 0));

projection_error = sqrt(projection_energy./snapshot_energy);

% Spatial average of u^2 + v^2.
mean_squared_speed = snapshot_energy/(k*k);

coefficient_reproduction_difference = ...
    norm(B_checked-B_saved,'fro')/max(1,norm(B_saved,'fro'))

assert(coefficient_reproduction_difference < 1e-10);

% Components outside the full fitting operator span.
% Use the fitting mean already calculated in Code 7.
operator_end_snapshots = w+(1:size(A,2));

centered_A = A-operator_mean;

operator_residual = centered_A ...
    -operator_basis*(operator_basis'*centered_A);

operator_energy = sum(centered_A.^2,1);
outside_operator_energy = sum(operator_residual.^2,1);

operator_outside_fraction = zeros(size(operator_energy));

positive = operator_energy > 0;

operator_outside_fraction(positive) = sqrt( ...
    outside_operator_energy(positive)./operator_energy(positive));

% Components outside the full fitting operator-change span.
changes = diff(A,1,2);

change_end_snapshots = operator_end_snapshots(2:end);

assert(isequal(change_end_snapshots,C.change_end_snapshots));

change_residual = changes ...
    -change_basis*(change_basis'*changes);

change_energy = sum(changes.^2,1);
outside_change_energy = sum(change_residual.^2,1);

change_norm = sqrt(change_energy);
change_outside_fraction = zeros(size(change_energy));

positive = change_energy > 0;

change_outside_fraction(positive) = sqrt( ...
    outside_change_energy(positive)./change_energy(positive));

% Summaries for fitting and validation.
block = ["Fitting";"Validation"];

spatial_values = zeros(2,5);
operator_values = zeros(2,6);

for j = 1:2

    if j == 1

        snapshots = 1:n_fit;
        snapshot_changes = 2:n_fit;

        operators = 1:n_fitting_operators;
        operator_changes = 1:n_fitting_changes;

    else

        snapshots = n_fit+1:n_train;
        snapshot_changes = snapshots;

        operators = n_fitting_operators+1:size(A,2);
        operator_changes = n_fitting_changes+1:size(changes,2);

    end

    spatial_values(j,:) = [ ...
        length(snapshots), ...
        sqrt(sum(projection_energy(snapshots)) ...
            /sum(snapshot_energy(snapshots))), ...
        max(projection_error(snapshots)), ...
        mean(relative_snapshot_change(snapshot_changes)), ...
        max(relative_snapshot_change(snapshot_changes))];

    operator_values(j,:) = [ ...
        length(operators), ...
        length(operator_changes), ...
        sqrt(sum(outside_operator_energy(operators)) ...
            /sum(operator_energy(operators))), ...
        sqrt(sum(outside_change_energy(operator_changes)) ...
            /sum(change_energy(operator_changes))), ...
        mean(change_norm(operator_changes)), ...
        max(change_norm(operator_changes))];

end

spatial_summary_table = array2table(spatial_values, ...
    'VariableNames', ...
    {'n_snapshots','pooled_projection_error', ...
    'max_projection_error','mean_relative_snapshot_change', ...
    'max_relative_snapshot_change'});

spatial_summary_table = addvars( ...
    spatial_summary_table,block,'Before',1)

operator_summary_table = array2table(operator_values, ...
    'VariableNames', ...
    {'n_operators','n_changes', ...
    'relative_outside_operator_span', ...
    'relative_outside_change_span', ...
    'mean_change_norm_F','max_change_norm_F'});

operator_summary_table = addvars( ...
    operator_summary_table,block,'Before',1)

snapshot = shown_snapshots';
bin_number = reshape(snapshot_indices(shown_snapshots),[],1);

snapshot_block = repmat("Fitting",length(snapshot),1);
snapshot_block(snapshot > n_fit) = "Validation";

snapshot_table = table( ...
    snapshot_block,snapshot,bin_number, ...
    projection_error(shown_snapshots)', ...
    relative_snapshot_change(shown_snapshots)', ...
    'VariableNames', ...
    {'block','snapshot','bin_number', ...
    'projection_error','relative_snapshot_change'})

% Check against the full-span diagnostics from Codes 7 and 8.
operator_row = O.operator_rank_table.q == size(operator_basis,2);
change_row = C.change_rank_table.q == size(change_basis,2);

assert(sum(operator_row) == 1 && sum(change_row) == 1);

span_reproduction_difference = max(abs( ...
    [operator_values(2,3),operator_values(2,4)] ...
    -[O.operator_rank_table.val_relative_variation_error(operator_row), ...
    C.change_rank_table.val_relative_change_error_raw(change_row)]))

assert(span_reproduction_difference < 1e-10);

% Shared limits for displaying the selected velocity fields.
color_limit = max(abs(shown_Q(:)));

if color_limit == 0
    color_limit = 1;
end

% Save numerical results before creating figures.
results_file = 'kolmogorov_flow_10_coverage_results.mat';

save(results_file, ...
    'data_file','grid_file','operator_file','change_file', ...
    'snapshot_file','shown_snapshots','shown_Q','snapshot_indices', ...
    'snapshot_table','spatial_summary_table','operator_summary_table', ...
    'snapshot_energy','projection_energy','projection_error', ...
    'relative_snapshot_change','mean_squared_speed', ...
    'operator_end_snapshots','operator_outside_fraction', ...
    'change_end_snapshots','change_norm','change_outside_fraction', ...
    'operator_energy','outside_operator_energy','change_energy', ...
    'outside_change_energy','coefficient_reproduction_difference', ...
    'span_reproduction_difference','color_limit','reader_fields', ...
    'k','r','w','n_fit','n_train','n_test','dt', ...
    'previously_explored_record');

disp('Results saved. Creating MATLAB plots...');

% Figures 1 and 2: observed u and v.
for component = 1:2

    figure

    for j = 1:length(shown_snapshots)

        rows = (component-1)*k*k+(1:k*k);
        field = reshape(shown_Q(rows,j),k,k);

        subplot(2,3,j)

        imagesc(field')
        axis xy
        axis image

        caxis([-color_limit color_limit])
        colorbar

        xlabel('First grid index')
        ylabel('Second grid index')

        if component == 1
            name = 'u';
        else
            name = 'v';
        end

        title(sprintf('%s, %s, snapshot %d (bin%05d)', ...
            name,snapshot_block(j), ...
            shown_snapshots(j),bin_number(j)))

    end

end

% Figure 3: spatial representation and observed flow changes.
figure

subplot(3,1,1)
plot(1:n_train,projection_error)
xline(n_fit+0.5,'--')
xlabel('Snapshot index')
ylabel('Relative POD projection error')
title(sprintf( ...
    'Fixed spatial basis: r = %d; validation starts after %d', ...
    r,n_fit))

subplot(3,1,2)
plot(2:n_train,relative_snapshot_change(2:end))
xline(n_fit+0.5,'--')
xlabel('Snapshot index')
ylabel('Relative change from previous snapshot')

subplot(3,1,3)
plot(1:n_train,mean_squared_speed)
xline(n_fit+0.5,'--')
xlabel('Snapshot index')
ylabel('Grid mean of u^2 + v^2')

% Figure 4: operator changes and fitting-span coverage.
figure

subplot(3,1,1)
plot(change_end_snapshots,change_norm)
xline(n_fit+0.5,'--')
xlabel('Window end snapshot')
ylabel('Operator change Frobenius norm')
title(sprintf('Operator coverage: r = %d, w = %d',r,w))

subplot(3,1,2)
plot(operator_end_snapshots,operator_outside_fraction)
xline(n_fit+0.5,'--')
xlabel('Window end snapshot')
ylabel('Relative component outside operator span')

subplot(3,1,3)
plot(change_end_snapshots,change_outside_fraction)
xline(n_fit+0.5,'--')
xlabel('Window end snapshot')
ylabel('Relative component outside change span')

disp('Code 10 finished. Fitting and validation observations only.');
disp('Full-span fitting residuals are small by construction.');