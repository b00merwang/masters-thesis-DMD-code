clear; clc; close all;

% Load the completed forecasts from Code 8.
S = load('kinematic_flow_08_gradual_nn_results.mat', ...
    'data','test','seeds','A_predictions','A_ensemble', ...
    'test_summary_table');

data = S.data;
test = S.test;

n_seeds = length(S.seeds);
n_steps = size(test.A_test,2);

steps = [10; 20; 35; 42; 59];

assert(n_steps == 59, ...
    'This code expects the 59-step forecast from Code 8.');

dt = median(diff(test.t_test));
duration = steps*dt;

% Collect the operator sequences.
ensemble_index = n_seeds+1;
frozen_index = n_seeds+2;
actual_index = n_seeds+3;

n_methods = n_seeds+3;

operators = zeros(4,n_steps,n_methods);

operators(:,:,1:n_seeds) = S.A_predictions;
operators(:,:,ensemble_index) = S.A_ensemble;
operators(:,:,frozen_index) = repmat(data.A(:,end),1,n_steps);
operators(:,:,actual_index) = test.A_test;

n_horizons = length(steps);

field_errors = zeros(n_horizons,n_methods);
operator_errors = zeros(n_horizons,n_methods);
spectrum_errors = zeros(n_horizons,n_methods);

persistence_error = zeros(n_horizons,1);

disp('Calculating forecast errors...')

for q = 1:n_horizons

    h = steps(q);

    Q_reference = test.Q_test(:,1:h);
    A_reference = test.A_test(:,1:h);

    reference_norm = max(norm(Q_reference,'fro'),eps);

    Q_persistence = repmat(data.Q(:,end),1,h);

    persistence_error(q) = ...
        norm(Q_persistence-Q_reference,'fro')/reference_norm;

    for j = 1:n_methods

        A = operators(:,1:h,j);

        if any(~isfinite(A(:)))

            field_errors(q,j) = Inf;
            operator_errors(q,j) = Inf;
            spectrum_errors(q,j) = Inf;

            continue

        end

        b = test.B_test_initial;

        B_prediction = zeros(2,h);
        spectrum_sum = 0;

        for k = 1:h

            A_k = reshape(A(:,k),2,2);

            b = A_k*b;
            B_prediction(:,k) = b;

            lambda_prediction = eig(A_k);

            lambda_reference = ...
                eig(reshape(A_reference(:,k),2,2));

            match_1 = sum(abs( ...
                lambda_prediction-lambda_reference).^2);

            match_2 = sum(abs( ...
                lambda_prediction-flipud(lambda_reference)).^2);

            spectrum_sum = spectrum_sum+min(match_1,match_2);

        end

        Q_prediction = data.P*B_prediction;

        field_errors(q,j) = ...
            norm(Q_prediction-Q_reference,'fro')/reference_norm;

        difference = A-A_reference;

        operator_errors(q,j) = sqrt(mean(difference(:).^2));

        spectrum_errors(q,j) = sqrt(spectrum_sum/(2*h));

    end

end

% Field-error summary.
mean_NN_error = mean(field_errors(:,1:n_seeds),2);
std_NN_error = std(field_errors(:,1:n_seeds),0,2);

ensemble_error = field_errors(:,ensemble_index);
frozen_DMD_error = field_errors(:,frozen_index);
actual_operator_error = field_errors(:,actual_index);

n_better_than_persistence = sum( ...
    field_errors(:,1:n_seeds)<persistence_error,2);

horizon_table = table( ...
    steps,duration,mean_NN_error,std_NN_error, ...
    ensemble_error,persistence_error,frozen_DMD_error, ...
    actual_operator_error,n_better_than_persistence)

% Operator and spectrum summaries.
mean_NN_operator_RMSE = mean(operator_errors(:,1:n_seeds),2);
ensemble_operator_RMSE = operator_errors(:,ensemble_index);
frozen_operator_RMSE = operator_errors(:,frozen_index);

mean_NN_spectrum_RMSE = mean(spectrum_errors(:,1:n_seeds),2);
ensemble_spectrum_RMSE = spectrum_errors(:,ensemble_index);
frozen_spectrum_RMSE = spectrum_errors(:,frozen_index);

operator_horizon_table = table( ...
    steps,mean_NN_operator_RMSE,ensemble_operator_RMSE, ...
    frozen_operator_RMSE,mean_NN_spectrum_RMSE, ...
    ensemble_spectrum_RMSE,frozen_spectrum_RMSE)

% Check the full-horizon results against Code 8.
full_horizon_errors = [ ...
    mean_NN_error(end);
    ensemble_error(end);
    frozen_DMD_error(end);
    persistence_error(end);
    actual_operator_error(end)];

max_reproduction_difference = max(abs( ...
    full_horizon_errors-S.test_summary_table.relative_field_error(:)))

% Save the results before plotting.
output_folder = fullfile(pwd,'kinematic_flow_09_horizon_phase');

if ~isfolder(output_folder)
    mkdir(output_folder);
end

save(fullfile(output_folder,'horizon_check_results.mat'), ...
    'steps','duration','horizon_table','operator_horizon_table', ...
    'field_errors','operator_errors','spectrum_errors', ...
    'max_reproduction_difference');

writetable(horizon_table, ...
    fullfile(output_folder,'horizon_errors.csv'));

writetable(operator_horizon_table, ...
    fullfile(output_folder,'operator_horizon_errors.csv'));

disp('Results saved. Creating MATLAB plots...')

% Plot 1: field forecast errors.
figure
plot(steps,[mean_NN_error,ensemble_error,persistence_error, ...
    frozen_DMD_error,actual_operator_error])
xlabel('Forecast steps')
ylabel('Relative field error')
legend('NN mean','NN ensemble','Field persistence', ...
    'Frozen DMD','Actual operators (diagnostic)')
title('Field forecast error')

% Plot 2: operator forecast errors.
figure
plot(steps,[mean_NN_operator_RMSE,ensemble_operator_RMSE, ...
    frozen_operator_RMSE])
xlabel('Forecast steps')
ylabel('Operator RMSE')
legend('NN mean','NN ensemble','Frozen DMD')
title('Operator forecast error')

% Plot 3: spectrum forecast errors.
figure
plot(steps,[mean_NN_spectrum_RMSE,ensemble_spectrum_RMSE, ...
    frozen_spectrum_RMSE])
xlabel('Forecast steps')
ylabel('Spectrum RMSE')
legend('NN mean','NN ensemble','Frozen DMD')
title('Spectrum forecast error')

disp('Code 9 finished.')