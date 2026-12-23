clear; clc; close all;

T = 2;
dt = 0.02;
t = 0:dt:3*T;
v = sin(2*pi*t/T) + 2;

% Keep the cutoff from the original w = 10 experiment
reference_w = 10;
last_train_snapshot = floor(0.8*(length(v)-reference_w)) + reference_w;

w = 1;
n_windows = length(v) - w;
n_train = last_train_snapshot - w;
n_test = n_windows - n_train;

r = rank(v(1:last_train_snapshot))
n_train
n_test
window_duration = w*dt
training_cutoff_time = t(last_train_snapshot)

Atilde = zeros(1,n_windows);

for k = 1:n_windows

    X = v(k:k+w-1);
    X2 = v(k+1:k+w);

    [U,S,V] = svd(X,'econ');

    Atilde(k) = U'*X2*V*inv(S);

    if k == n_train

        [W,eigs] = eig(Atilde(k));
        Phi = X2*V*inv(S)*W;
        mu = diag(eigs);

    end

end

% One-pair DMD should equal the neighboring-point ratio
Acheck = v(2:end)./v(1:end-1);

max_difference_from_ratios = max(abs(Atilde-Acheck))

A_train = Atilde(1:n_train);
A_test = Atilde(n_train+1:end);

t_test = t(last_train_snapshot+1:end);

v0 = v(last_train_snapshot);
v_test = v(last_train_snapshot+1:end);

% Prepare NN training examples
history_length = 25;
n_examples = n_train - history_length;

X_NN = zeros(n_examples,history_length);
Y_NN = zeros(n_examples,1);

for k = 1:n_examples

    X_NN(k,:) = A_train(k:k+history_length-1);
    Y_NN(k) = A_train(k+history_length);

end

% Chronological validation inside the training segment
n_fit = floor(0.8*n_examples);
n_validation = n_examples - n_fit;

last_fit_operator = history_length + n_fit;

% Normalize using fitting operators only
mu_A = mean(A_train(1:last_fit_operator));
sigma_A = std(A_train(1:last_fit_operator));

X_fit = single((X_NN(1:n_fit,:)-mu_A)/sigma_A);
Y_fit = single((Y_NN(1:n_fit)-mu_A)/sigma_A);

X_validation = single((X_NN(n_fit+1:end,:)-mu_A)/sigma_A);
Y_validation = single((Y_NN(n_fit+1:end)-mu_A)/sigma_A);

n_fit
n_validation

seeds = 1:5;

A_predictions = zeros(length(seeds),n_test);
v_NN = zeros(length(seeds),n_test);

for j = 1:length(seeds)

    rng(seeds(j));

    layers = [
        featureInputLayer(history_length,Normalization="none")
        fullyConnectedLayer(16)
        tanhLayer
        fullyConnectedLayer(1)];

    options = trainingOptions("adam", ...
        MaxEpochs=1000, ...
        MiniBatchSize=32, ...
        InitialLearnRate=0.001, ...
        Shuffle="every-epoch", ...
        ValidationData={X_validation,Y_validation}, ...
        ValidationFrequency=ceil(n_fit/32), ...
        ValidationPatience=30, ...
        OutputNetwork="best-validation", ...
        ExecutionEnvironment="cpu", ...
        Plots="none", ...
        Verbose=false);

    fprintf('Training w = 1, seed %d (%d of %d)...\n', ...
        seeds(j),j,length(seeds));

    net = trainnet(X_fit,Y_fit,layers,"mse",options);

    history = A_train(end-history_length+1:end);
    previous_v = v0;

    % Forecast operators and signal without test feedback
    for k = 1:n_test

        input_NN = single((history-mu_A)/sigma_A);

        output_NN = double(minibatchpredict(net,input_NN, ...
            ExecutionEnvironment="cpu"));

        A_predictions(j,k) = mu_A + sigma_A*output_NN;

        history = [history(2:end), A_predictions(j,k)];

        v_NN(j,k) = A_predictions(j,k)*previous_v;
        previous_v = v_NN(j,k);

    end

end

% Frozen DMD initialized at the final observed state
b0 = Phi\v0;
v_frozen_DMD = zeros(1,n_test);

for k = 1:n_test

    v_frozen_DMD(k) = real(Phi*(b0.*mu.^k));

end

% Signal persistence
v_persistence = v0*ones(1,n_test);

% Diagnostic only: actual future operators use test data
v_actual_operators = zeros(1,n_test);
previous_v = v0;

for k = 1:n_test

    v_actual_operators(k) = A_test(k)*previous_v;
    previous_v = v_actual_operators(k);

end

diagnostic_relative_error = ...
    norm(v_actual_operators-v_test)/norm(v_test)

% Individual NN results
seed_results = zeros(length(seeds),5);

for j = 1:length(seeds)

    error_A = A_predictions(j,:) - A_test;
    error_signal = v_NN(j,:) - v_test;

    seed_results(j,:) = [seeds(j), ...
        sqrt(mean(error_A.^2)), ...
        sqrt(mean(error_signal.^2)), ...
        norm(error_signal)/norm(v_test), ...
        max(abs(error_signal))];

end

seed_table = array2table(seed_results,'VariableNames', ...
    {'seed','RMSE_operator_NN','RMSE_signal_NN', ...
    'relative_signal_error_NN','max_signal_error_NN'})

% Compare signal forecasts
comparison_signals = ...
    [v_frozen_DMD; v_persistence; v_actual_operators];

summary_results = zeros(4,3);
summary_results(1,:) = mean(seed_results(:,3:5),1);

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

std_RMSE_signal_NN = std(seed_results(:,3))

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
title('Signal forecasts with w = 1')

% Average pointwise NN absolute errors across seeds
figure
plot(t_test,[mean(abs(v_NN-v_test),1); ...
    abs(v_frozen_DMD-v_test); ...
    abs(v_persistence-v_test); ...
    abs(v_actual_operators-v_test)]')
xlabel('Time')
ylabel('Absolute signal error')
legend('NN mean absolute error','Frozen DMD', ...
    'Signal persistence','Actual future operators (diagnostic)')
title('Signal forecast errors with w = 1')