clear; clc; close all;

% Generate the five NN forecasts with the original settings
run('scalar_pulse_03_seeds.m');
close all;

% Start every signal forecast at the final observed snapshot
v0 = v(last_train_snapshot);
v_test = v(last_train_snapshot+1:end);

v_NN = zeros(length(seeds),n_test);

for j = 1:length(seeds)

    previous_v = v0;

    for k = 1:n_test

        v_NN(j,k) = A_predictions(j,k)*previous_v;
        previous_v = v_NN(j,k);

    end

end

% Frozen DMD, initialized at the same cutoff
b0 = Phi\v0;
v_frozen_DMD = zeros(1,n_test);

for k = 1:n_test

    v_frozen_DMD(k) = real(Phi*(b0.*mu.^k));

end

% Hold the last observed signal value constant
v_persistence = v0*ones(1,n_test);

% Diagnostic using actual future window operators
% These use test data and are not a usable forecast
v_actual_operators = zeros(1,n_test);
previous_v = v0;

for k = 1:n_test

    v_actual_operators(k) = A_test(k)*previous_v;
    previous_v = v_actual_operators(k);

end

% Score each NN signal forecast
signal_results = zeros(length(seeds),5);

for j = 1:length(seeds)

    error_NN = v_NN(j,:) - v_test;

    difference_from_diagnostic = ...
        v_NN(j,:) - v_actual_operators;

    signal_results(j,:) = [seeds(j), ...
        sqrt(mean(error_NN.^2)), ...
        norm(error_NN)/norm(v_test), ...
        max(abs(error_NN)), ...
        sqrt(mean(difference_from_diagnostic.^2))];

end

signal_seed_table = array2table(signal_results,'VariableNames', ...
    {'seed','RMSE_signal_NN','relative_signal_error_NN', ...
    'max_signal_error_NN','RMSE_difference_from_diagnostic'})

% Summarize the individual NN scores and comparison methods
comparison_signals = ...
    [v_frozen_DMD; v_persistence; v_actual_operators];

summary_results = zeros(4,3);
summary_results(1,:) = mean(signal_results(:,2:4),1);

for j = 1:3

    error_signal = comparison_signals(j,:) - v_test;

    summary_results(j+1,:) = [sqrt(mean(error_signal.^2)), ...
        norm(error_signal)/norm(v_test), ...
        max(abs(error_signal))];

end

method = {'NN (mean over seeds)'; ...
    'Frozen DMD'; ...
    'Signal persistence'; ...
    'Actual future operators (diagnostic)'};

signal_summary = table(method,summary_results(:,1), ...
    summary_results(:,2),summary_results(:,3), ...
    'VariableNames',{'method','RMSE_signal', ...
    'relative_signal_error','max_signal_error'})

std_RMSE_signal_NN = std(signal_results(:,2))

% Show seed 1, fixed in advance
figure
plot([training_cutoff_time,t_test], ...
    [v0,v_test; ...
    v0,v_NN(1,:); ...
    v0,v_frozen_DMD; ...
    v0,v_persistence; ...
    v0,v_actual_operators]')
xlabel('Time')
ylabel('v')
legend('Test reference','NN seed 1','Frozen DMD', ...
    'Signal persistence','Actual future operators (diagnostic)')
title('Scalar signal forecasts')

% Average the pointwise NN absolute errors over all five seeds
figure
plot(t_test,[mean(abs(v_NN-v_test),1); ...
    abs(v_frozen_DMD-v_test); ...
    abs(v_persistence-v_test); ...
    abs(v_actual_operators-v_test)]')
xlabel('Time')
ylabel('Absolute signal error')
legend('NN mean absolute error','Frozen DMD', ...
    'Signal persistence','Actual future operators (diagnostic)')
title('Signal forecast errors')