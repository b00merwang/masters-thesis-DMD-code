clear; clc; close all;

source_file = 'kolmogorov_flow_04_nn_results.mat';
assert(isfile(source_file),'Run Kolmogorov Code 4 first.');

S = load(source_file,'A','B','V','scales','r','w','p','width', ...
    'n_fit','n_train','n_test','actual_metrics','frozen_metrics', ...
    'persistence_error','dt','previously_explored_record');

A = S.A;
B = S.B;
V = S.V;
scales = S.scales;
r = S.r;
w = S.w;
p = S.p;
width = S.width;
n_fit = S.n_fit;
n_train = S.n_train;
n_test = S.n_test;
actual_operator_field_error = S.actual_metrics(3);
frozen_field_error = S.frozen_metrics(3);
persistence_field_error = S.persistence_error;
dt = S.dt;
previously_explored_record = S.previously_explored_record;
clear S

d = r*r;
n_fitting_operators = n_fit-w;
validation_indices = n_fitting_operators+1:size(A,2);
H = size(V.A,2);

assert(size(A,1) == d && size(A,2) == n_train-w);
assert(isequal(A(:,validation_indices),reshape(V.A,d,[])));

% Center operator entries using fitting operators only.
% This does not change the velocity POD basis or center the velocity data.
operator_mean = mean(A(:,1:n_fitting_operators),2);
centered_A = A-operator_mean;
fitting_A = centered_A(:,1:n_fitting_operators);
validation_A = centered_A(:,validation_indices);

[operator_modes,operator_S,~] = svd(fitting_A,'econ');
singular_values = diag(operator_S);
total_variance = sum(singular_values.^2);
assert(total_variance > 0);

tolerance = max(size(fitting_A))*eps(singular_values(1));
numerical_operator_rank = sum(singular_values > tolerance);
assert(numerical_operator_rank > 0);

cumulative_variance = cumsum(singular_values.^2)/total_variance;
modes_90 = find(cumulative_variance >= 0.90,1);
modes_95 = find(cumulative_variance >= 0.95,1);
modes_99 = find(cumulative_variance >= 0.99,1);

operator_modes = operator_modes(:,1:numerical_operator_rank);

% Validation coefficients are measured for reconstruction diagnostics.
% They are not predictions from a learner.
C = operator_modes'*centered_A;

full_fitting_reconstruction_error = ...
    norm(fitting_A-operator_modes*C(:,1:n_fitting_operators),'fro') ...
    /norm(fitting_A,'fro');

q_values = [1 2 4 8 12 16 24 32 48 64 numerical_operator_rank];
q_values = unique(q_values(q_values <= numerical_operator_rank))';
n_candidates = length(q_values);

actual_A = A(:,validation_indices);
previous_A = A(:,validation_indices-1);
previous_B = B(:,w+validation_indices-1);
actual_action = applyOperators(actual_A,previous_B);
actual_radius = radiusCurve(actual_A);

% Include the fitting/validation boundary change as the first validation change.
changes = actual_A-previous_A;
change_scale = scales.sigma.*scales.delta;
scaled_change_norm = norm(changes./change_scale,'fro');
assert(scaled_change_norm > 0 && norm(validation_A,'fro') > 0);

previous_operator_validation_RMSE = ...
    sqrt(mean((actual_A-previous_A).^2,'all'));

representation_results = zeros(n_candidates,7);
diagnostic_results = zeros(n_candidates,4);

for j = 1:n_candidates

    q = q_values(j);
    W = operator_modes(:,1:q);
    reconstructed_A = operator_mean+W*C(1:q,:);

    validation_reconstructed = reconstructed_A(:,validation_indices);
    difference = validation_reconstructed-actual_A;

    fitting_variance_fraction = sum(singular_values(1:q).^2)/total_variance;
    fit_relative_variation_error = ...
        sqrt(sum(singular_values(q+1:end).^2)/total_variance);
    val_relative_variation_error = ...
        norm(difference,'fro')/norm(validation_A,'fro');
    val_operator_RMSE = sqrt(mean(difference.^2,'all'));

    % Check changes using the entry scales used by the earlier NN loss.
    reconstructed_changes = W*(W'*changes);
    val_relative_change_error = ...
        norm((reconstructed_changes-changes)./change_scale,'fro') ...
        /scaled_change_norm;

    % Parameter count for a future q-coefficient NN with the same p and width.
    candidate_NN_parameters = (q*p+1)*width+(width+1)*q;

    representation_results(j,:) = [q,candidate_NN_parameters, ...
        fitting_variance_fraction,fit_relative_variation_error, ...
        val_relative_variation_error,val_operator_RMSE, ...
        val_relative_change_error];

    % Isolate the effect of compression on operator action.
    reconstructed_action = applyOperators(validation_reconstructed,previous_B);
    val_action_relative_error_B = ...
        norm(reconstructed_action-actual_action,'fro') ...
        /norm(actual_action,'fro');

    % Spectral radius is a summary, not a full-spectrum matching metric.
    val_spectral_radius_RMSE = sqrt(mean( ...
        (radiusCurve(validation_reconstructed)-actual_radius).^2));

    % Actual future coefficients are used here: diagnostic only.
    operators = reshape(validation_reconstructed,d,H,[]);
    states = advanceStates(operators,V.initial);
    val_future_operator_field_error = fieldError(states,V);

    diagnostic_results(j,:) = [q,val_action_relative_error_B, ...
        val_spectral_radius_RMSE,val_future_operator_field_error];

    fprintf('Finished %d operator coefficients.\n',q);

end

operator_rank_table = array2table(representation_results,'VariableNames', ...
    {'q','candidate_NN_parameters','fitting_variance_fraction', ...
    'fit_relative_variation_error','val_relative_variation_error', ...
    'val_operator_RMSE','val_relative_change_error'})

compression_diagnostic_table = array2table(diagnostic_results,'VariableNames', ...
    {'q','val_action_relative_error_B','val_spectral_radius_RMSE', ...
    'val_future_operator_field_error'})

% Orthogonal projections in raw operator coordinates should improve with q.
assert(all(diff(operator_rank_table.val_operator_RMSE) <= 1e-10));
assert(all(diff(operator_rank_table.val_relative_variation_error) <= 1e-10));

size_operator_sequence = size(A)
n_fitting_operators
n_validation_operators = length(validation_indices)
original_NN_parameters = (d*p+1)*width+(width+1)*d
numerical_operator_rank
modes_90
modes_95
modes_99
full_fitting_reconstruction_error
previous_operator_validation_RMSE

projection_field_error = sqrt(sum(V.projection_energy,'all') ...
    /sum(V.field_energy,'all'));

baseline_table = table(actual_operator_field_error,frozen_field_error, ...
    persistence_field_error,projection_field_error)

results_file = 'kolmogorov_flow_07_operator_svd_results.mat';
save(results_file,'source_file','operator_mean','operator_modes', ...
    'singular_values','cumulative_variance','numerical_operator_rank', ...
    'C','q_values','operator_rank_table','compression_diagnostic_table', ...
    'baseline_table','full_fitting_reconstruction_error', ...
    'previous_operator_validation_RMSE','modes_90','modes_95','modes_99', ...
    'r','w','p','width','n_fit','n_train','n_test', ...
    'n_fitting_operators','validation_indices','change_scale','dt', ...
    'previously_explored_record');

disp('Results saved. Creating MATLAB plots...');

figure
subplot(2,1,1)
plot(singular_values)
xlabel('Operator mode index')
ylabel('Singular value')
title('Centered fitting operators only')

subplot(2,1,2)
plot(cumulative_variance)
xlabel('Number of operator coefficients')
ylabel('Cumulative fitting variance fraction')

figure
subplot(2,1,1)
plot(q_values,[operator_rank_table.fit_relative_variation_error, ...
    operator_rank_table.val_relative_variation_error],'o-')
xlabel('Number of operator coefficients')
ylabel('Relative operator variation error')
legend('Fitting','Validation')

subplot(2,1,2)
plot(q_values,operator_rank_table.val_operator_RMSE,'o-')
hold on
yline(previous_operator_validation_RMSE,'--')
hold off
xlabel('Number of operator coefficients')
ylabel('Validation operator RMSE')
legend('Reconstruction diagnostic','Previous-operator prediction')

figure
plot(q_values,compression_diagnostic_table.val_future_operator_field_error,'o-')
hold on
yline(actual_operator_field_error,'--')
yline(projection_field_error,':')
hold off
xlabel('Number of operator coefficients')
ylabel('Relative validation field error')
legend('Compressed future operators (diagnostic)', ...
    'Original future operators (diagnostic)','Spatial projection error')

disp('Code 7 finished. Fitting-only operator SVD; no NN training or test evaluation.');
disp('The full fitting operator span is included as a representation diagnostic.');


function states = applyOperators(A,previous)
    r = size(previous,1);
    states = reshape(sum(reshape(A,r,r,[]) ...
        .*reshape(previous,1,r,[]),2),r,[]);
end


function states = advanceStates(operators,state)
    r = size(state,1);
    n = size(state,2);
    H = size(operators,2);
    states = zeros(r,H,n);
    for h = 1:H
        state = applyOperators(reshape(operators(:,h,:),r*r,n),state);
        states(:,h,:) = reshape(state,r,1,n);
    end
end


function value = fieldError(states,V)
    difference = states-V.B;
    value = sqrt((sum(difference.^2,'all') ...
        +sum(V.projection_energy,'all'))/sum(V.field_energy,'all'));
    if ~isfinite(value), value = Inf; end
end


function values = radiusCurve(operators)
    r = round(sqrt(size(operators,1)));
    values = zeros(1,size(operators,2));
    for h = 1:size(operators,2)
        values(h) = max(abs(eig(reshape(operators(:,h),r,r))));
    end
end