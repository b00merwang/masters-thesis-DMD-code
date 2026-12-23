clear; clc; close all;

source_file = 'kolmogorov_flow_04_nn_results.mat';
comparison_file = 'kolmogorov_flow_07_operator_svd_results.mat';
assert(isfile(source_file) && isfile(comparison_file), ...
    'Run Kolmogorov Codes 4 and 7 first.');

S = load(source_file,'A','V','origins','r','w','p','width', ...
    'n_fit','n_train','n_test','scales','frozen_metrics','actual_metrics', ...
    'frozen_B','actual_B','dt','previously_explored_record');
T = load(comparison_file,'operator_modes','q_values', ...
    'compression_diagnostic_table','r','w','n_fitting_operators');

A = S.A; V = S.V; origins = S.origins;
r = S.r; w = S.w; p = S.p; width = S.width;
n_fit = S.n_fit; n_train = S.n_train; n_test = S.n_test;
scales = S.scales;
frozen_metrics = S.frozen_metrics;
actual_metrics = S.actual_metrics;
frozen_B = S.frozen_B; actual_B = S.actual_B;
dt = S.dt;
previously_explored_record = S.previously_explored_record;

old_basis = T.operator_modes;
old_table = T.compression_diagnostic_table;
assert(T.r == r && T.w == w && T.n_fitting_operators == n_fit-w);
old_q_values = T.q_values;
clear S T

d = r*r;
H = size(V.A,2);
n_origins = length(origins);
n_fitting_operators = n_fit-w;
n_fitting_changes = n_fitting_operators-1;

% Change column k maps operator k to operator k+1.
all_changes = diff(A,1,2);
fitting_changes = all_changes(:,1:n_fitting_changes);
validation_change_indices = n_fitting_operators:size(all_changes,2);
validation_changes = all_changes(:,validation_change_indices);

change_end_snapshots = w+(2:size(A,2));
assert(max(change_end_snapshots(1:n_fitting_changes)) <= n_fit);
assert(all(change_end_snapshots(validation_change_indices) > n_fit ...
    & change_end_snapshots(validation_change_indices) <= n_train));
assert(isequal(A(:,n_fitting_operators+1:end),reshape(V.A,d,[])));

% Uncentered changes: zero coefficients mean zero correction.
[change_modes,change_S,~] = svd(fitting_changes,'econ');
singular_values = diag(change_S);
total_change_energy = sum(singular_values.^2);
assert(total_change_energy > 0);

tolerance = max(size(fitting_changes))*eps(singular_values(1));
numerical_change_rank = sum(singular_values > tolerance);
assert(numerical_change_rank > 0);

change_modes = change_modes(:,1:numerical_change_rank);
change_coefficients = change_modes'*all_changes;
cumulative_change_energy = cumsum(singular_values.^2)/total_change_energy;

q_values = unique([0;old_q_values(:);numerical_change_rank]);
q_values = q_values(q_values <= numerical_change_rank);
horizons = [1 5 10 20];
assert(H == max(horizons));

% Each validation forecast starts at its latest observed operator.
anchors = A(:,origins-w);
reference_radius = reshape(radiusCurve(reshape(V.A,d,[])),1,H,n_origins);

% Check that uncompressed changes recover the actual future operators.
actual_changes = reshape(validation_changes,d,H,n_origins);
recovered_A = reshape(anchors,d,1,n_origins)+cumsum(actual_changes,2);
uncompressed_operator_difference = max(abs(recovered_A(:)-V.A(:)))
uncompressed_states = advanceStates(recovered_A,V.initial);
uncompressed_field_difference = ...
    abs(fieldError(uncompressed_states,V,H)-actual_metrics(3))
assert(uncompressed_operator_difference < 1e-10 ...
    && uncompressed_field_difference < 1e-10);

% These full fitting spans should describe the same linear directions,
% up to numerical rank and roundoff. Anchoring changes the affine space.
fitting_span_difference = norm(change_modes*change_modes' ...
    -old_basis*old_basis','fro')

n_candidates = length(q_values);
change_results = zeros(n_candidates,6);
horizon_results = zeros(n_candidates*length(horizons),6);
comparison_results = NaN(n_candidates,7);
diagnostic_operators = cell(n_candidates,1);
diagnostic_states = cell(n_candidates,1);

raw_change_norm = norm(validation_changes,'fro');
change_scale = scales.sigma.*scales.delta;
scaled_change_norm = norm(validation_changes./change_scale,'fro');
assert(raw_change_norm > 0 && scaled_change_norm > 0);

previous_operator_RMSE = sqrt(mean(validation_changes.^2,'all'));
baseline_values = zeros(length(horizons),5);

for h = 1:length(horizons)
    steps = horizons(h);
    baseline_values(h,:) = [steps,fieldError(frozen_B,V,steps), ...
        sqrt(sum(V.persistence_energy(:,1:steps,:),'all') ...
        /sum(V.field_energy(:,1:steps,:),'all')), ...
        fieldError(actual_B,V,steps), ...
        sqrt(sum(V.projection_energy(:,1:steps,:),'all') ...
        /sum(V.field_energy(:,1:steps,:),'all'))];
end

for j = 1:n_candidates

    q = q_values(j);
    W = change_modes(:,1:q);
    projected_changes = W*(W'*validation_changes);
    residual = projected_changes-validation_changes;

    % Observed previous operator plus a measured projected future change.
    one_step_operator_RMSE = sqrt(mean(residual.^2,'all'));
    change_results(j,:) = [q, ...
        sum(singular_values(1:q).^2)/total_change_energy, ...
        sqrt(sum(singular_values(q+1:end).^2)/total_change_energy), ...
        norm(residual,'fro')/raw_change_norm, ...
        norm(residual./change_scale,'fro')/scaled_change_norm, ...
        one_step_operator_RMSE];

    % Accumulate the measured projected changes from each observed anchor.
    projected_changes = reshape(projected_changes,d,H,n_origins);
    operators = reshape(anchors,d,1,n_origins)+cumsum(projected_changes,2);
    states = advanceStates(operators,V.initial);
    diagnostic_operators{j} = operators;
    diagnostic_states{j} = states;

    radius_difference = reshape(radiusCurve(reshape(operators,d,[])), ...
        1,H,n_origins)-reference_radius;

    for h = 1:length(horizons)
        steps = horizons(h);
        operator_difference = operators(:,1:steps,:)-V.A(:,1:steps,:);
        state_difference = states(:,1:steps,:)-V.B(:,1:steps,:);
        radius_error = radius_difference(:,1:steps,:);
        row = (j-1)*length(horizons)+h;

        horizon_results(row,:) = [q,steps, ...
            sqrt(mean(operator_difference.^2,'all')), ...
            sqrt(mean(radius_error.^2,'all')), ...
            sqrt(sum(state_difference.^2,'all') ...
            /sum(V.B(:,1:steps,:).^2,'all')), ...
            fieldError(states,V,steps)];
    end

    % Same old basis, new anchoring: isolates the anchoring change.
    if q <= size(old_basis,2)
        W_old = old_basis(:,1:q);
        old_changes = W_old*(W_old'*validation_changes);
        old_operators = reshape(anchors,d,1,n_origins) ...
            +cumsum(reshape(old_changes,d,H,n_origins),2);
        old_states = advanceStates(old_operators,V.initial);
        old_anchored_error = fieldError(old_states,V,H);
    else
        old_anchored_error = NaN;
    end

    old_whole_error = NaN;
    match = find(old_table.q == q,1);
    if ~isempty(match)
        old_whole_error = old_table.val_future_operator_field_error(match);
    end

    comparison_results(j,:) = [q,horizon_results(row,3:6), ...
        old_anchored_error,old_whole_error];

    fprintf('Finished %d change coefficients.\n',q);
end

change_rank_table = array2table(change_results,'VariableNames', ...
    {'q','fitting_change_energy_fraction','fit_relative_change_error', ...
    'val_relative_change_error_raw','val_relative_change_error_scaled', ...
    'one_step_operator_RMSE'})

horizon_table = array2table(horizon_results,'VariableNames', ...
    {'q','steps','operator_RMSE','spectral_radius_RMSE', ...
    'relative_error_B','relative_error_Q'});

anchored_comparison_table = array2table(comparison_results,'VariableNames', ...
    {'q','anchored_operator_RMSE','anchored_spectral_radius_RMSE', ...
    'anchored_error_B','anchored_error_Q','old_basis_anchored_error_Q', ...
    'old_whole_operator_error_Q'})

baseline_horizon_table = array2table(baseline_values,'VariableNames', ...
    {'steps','frozen_error_Q','persistence_error_Q', ...
    'actual_operator_error_Q','projection_error_Q'})

% Raw matrix-error improvements follow from orthogonal projection.
% They assess representation using measured changes, not learner accuracy.
assert(all(diff(change_rank_table.one_step_operator_RMSE) <= 1e-10));
assert(all(change_rank_table.one_step_operator_RMSE <= previous_operator_RMSE+1e-10));
assert(all(diff(anchored_comparison_table.anchored_operator_RMSE) <= 1e-10));
assert(all(anchored_comparison_table.anchored_operator_RMSE <= frozen_metrics(1)+1e-10));

zero_row = anchored_comparison_table.q == 0;
zero_change_reproduction_difference = max(abs( ...
    anchored_comparison_table{zero_row, ...
    {'anchored_operator_RMSE','anchored_spectral_radius_RMSE','anchored_error_Q'}} ...
    -frozen_metrics))
assert(zero_change_reproduction_difference < 1e-10);

n_fitting_changes
n_validation_changes = length(validation_change_indices)
numerical_change_rank
previous_operator_RMSE

results_file = 'kolmogorov_flow_08_change_svd_results.mat';
save(results_file,'source_file','comparison_file','change_modes', ...
    'singular_values','cumulative_change_energy','change_coefficients', ...
    'change_end_snapshots','numerical_change_rank','q_values','horizons', ...
    'change_rank_table','horizon_table','anchored_comparison_table', ...
    'baseline_horizon_table','diagnostic_operators','diagnostic_states', ...
    'uncompressed_operator_difference','uncompressed_field_difference', ...
    'fitting_span_difference','zero_change_reproduction_difference', ...
    'previous_operator_RMSE','anchors','origins','r','w','p','width', ...
    'n_fit','n_train','n_test','n_fitting_operators','n_fitting_changes', ...
    'validation_change_indices','change_scale','dt', ...
    'previously_explored_record');

disp('Results saved. Creating MATLAB plots...');

figure
subplot(2,1,1)
plot(singular_values)
xlabel('Change mode index')
ylabel('Singular value')
title('Fitting operator changes only')

subplot(2,1,2)
plot(q_values,[change_rank_table.fit_relative_change_error, ...
    change_rank_table.val_relative_change_error_raw],'o-')
xlabel('Number of change coefficients')
ylabel('Relative change reconstruction error')
legend('Fitting','Validation')

figure
plot(q_values,[anchored_comparison_table.anchored_error_Q, ...
    anchored_comparison_table.old_basis_anchored_error_Q, ...
    anchored_comparison_table.old_whole_operator_error_Q],'o-')
hold on
yline(frozen_metrics(3),'--')
yline(actual_metrics(3),':')
hold off
xlabel('Number of coefficients')
ylabel('20-step relative field error')
legend('Change basis, observed anchor','Old basis, observed anchor', ...
    'Old basis, fitting mean','Frozen DMD','Actual operators (diagnostic)')

figure
for h = 1:length(horizons)
    selected = horizon_table.steps == horizons(h);
    plot(horizon_table.q(selected),horizon_table.operator_RMSE(selected),'o-')
    hold on
end
hold off
xlabel('Number of change coefficients')
ylabel('Operator RMSE')
legend(string(horizons)+" steps")

disp('Code 8 finished. Measured future changes were used as diagnostics.');
disp('No NN training, model selection, or test evaluation was performed.');


function states = advanceStates(operators,state)
    r = size(state,1);
    n = size(state,2);
    H = size(operators,2);
    states = zeros(r,H,n);
    for h = 1:H
        A = reshape(operators(:,h,:),r,r,n);
        state = reshape(sum(A.*reshape(state,1,r,n),2),r,n);
        states(:,h,:) = reshape(state,r,1,n);
    end
end


function value = fieldError(states,V,steps)
    difference = states(:,1:steps,:)-V.B(:,1:steps,:);
    value = sqrt((sum(difference.^2,'all') ...
        +sum(V.projection_energy(:,1:steps,:),'all')) ...
        /sum(V.field_energy(:,1:steps,:),'all'));
    if ~isfinite(value), value = Inf; end
end


function values = radiusCurve(operators)
    r = round(sqrt(size(operators,1)));
    values = zeros(1,size(operators,2));
    for h = 1:size(operators,2)
        values(h) = max(abs(eig(reshape(operators(:,h),r,r))));
    end
end