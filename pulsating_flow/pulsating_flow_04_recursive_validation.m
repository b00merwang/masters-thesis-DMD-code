clear; clc; close all;

run('pulsating_flow_02_dmd.m');
close all;

% Same fitting examples and normalization
X_NN = zeros(n_examples,history_length);
Y_NN = zeros(n_examples,1);

for k = 1:n_examples

    X_NN(k,:) = A_train(k:k+history_length-1);
    Y_NN(k) = A_train(k+history_length);

end

mu_A = mean(A_train(1:last_fit_operator));
sigma_A = std(A_train(1:last_fit_operator));

X_fit = single((X_NN(1:n_fit,:)-mu_A)/sigma_A);
Y_fit = single((Y_NN(1:n_fit)-mu_A)/sigma_A);

X_validation = single((X_NN(n_fit+1:end,:)-mu_A)/sigma_A);
Y_validation = single((Y_NN(n_fit+1:end)-mu_A)/sigma_A);

A_validation = A_train(last_fit_operator+1:n_train);
Q_validation = Q(:,validation_indices);

validation_start_time = t(last_fit_snapshot)
validation_end_time = training_cutoff_time
n_validation

seeds = 1:5;
networks = cell(length(seeds),1);

validation_results = zeros(length(seeds),4);
A_validation_predictions = zeros(length(seeds),n_validation);

for j = 1:length(seeds)

    rng(seeds(j));

    layers = [
        featureInputLayer(history_length,Normalization="none")
        fullyConnectedLayer(16)
        tanhLayer
        fullyConnectedLayer(1)];

    % Epoch checkpoint selection still uses one-step validation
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

    fprintf('Training and validating seed %d (%d of %d)...\n', ...
        seeds(j),j,length(seeds));

    net = trainnet(X_fit,Y_fit,layers,"mse",options);
    networks{j} = net;

    % One-step validation: observed history for each target
    output_one_step = double(minibatchpredict(net,X_validation, ...
        ExecutionEnvironment="cpu"));

    A_one_step = mu_A + sigma_A*output_one_step(:)';
    error_one_step = A_one_step - A_validation;

    % Recursive validation: initialize with fitting data only
    history = A_train(last_fit_operator-history_length+1:last_fit_operator);

    for k = 1:n_validation

        input_NN = single((history-mu_A)/sigma_A);

        output_NN = double(minibatchpredict(net,input_NN, ...
            ExecutionEnvironment="cpu"));

        A_validation_predictions(j,k) = mu_A + sigma_A*output_NN;

        history = [history(2:end), A_validation_predictions(j,k)];

    end

    % Validation field rollout starts at t = 3.94
    B_validation_prediction = zeros(r,n_validation);
    previous_B = B(:,last_fit_snapshot);

    for k = 1:n_validation

        B_validation_prediction(:,k) = ...
            A_validation_predictions(j,k)*previous_B;

        previous_B = B_validation_prediction(:,k);

    end

    Q_validation_prediction = spatial_modes*B_validation_prediction;

    error_recursive = A_validation_predictions(j,:) - A_validation;
    error_field = Q_validation_prediction - Q_validation;

    validation_results(j,:) = [seeds(j), ...
        sqrt(mean(error_one_step.^2)), ...
        sqrt(mean(error_recursive.^2)), ...
        norm(error_field,'fro')/norm(Q_validation,'fro')];

end

validation_table = array2table(validation_results,'VariableNames', ...
    {'seed','RMSE_val_operator_one_step', ...
    'RMSE_val_operator_recursive','relative_val_field_error'})

% Validation baselines initialized at the fitting cutoff
RMSE_val_operator_persistence = ...
    sqrt(mean((A_train(last_fit_operator)-A_validation).^2))

Q_val_persistence = Q(:,last_fit_snapshot)*ones(1,n_validation);

Q_val_frozen = spatial_modes*(B(:,last_fit_snapshot) ...
    *A_train(last_fit_operator).^(1:n_validation));

relative_val_field_error_persistence = ...
    norm(Q_val_persistence-Q_validation,'fro')/norm(Q_validation,'fro')

relative_val_field_error_frozen = ...
    norm(Q_val_frozen-Q_validation,'fro')/norm(Q_validation,'fro')

% Select a seed using recursive VALIDATION field error
validation_scores = validation_results(:,4);
validation_scores(~isfinite(validation_scores)) = Inf;

[best_validation_field_error,selected_index] = min(validation_scores);

assert(isfinite(best_validation_field_error), ...
    'All recursive validation field forecasts failed.');

selected_seed = seeds(selected_index)
best_validation_field_error

selected_net = networks{selected_index};

% Evaluate NN test forecasts after seed selection
Q_test = Q(:,test_indices);

A_test_predictions = zeros(length(seeds),n_test);
Q_test_predictions = zeros(size(Q,1),n_test,length(seeds));
test_results = zeros(length(seeds),3);

for j = 1:length(seeds)

    net = networks{j};
    history = A_train(end-history_length+1:end);

    for k = 1:n_test

        input_NN = single((history-mu_A)/sigma_A);

        output_NN = double(minibatchpredict(net,input_NN, ...
            ExecutionEnvironment="cpu"));

        A_test_predictions(j,k) = mu_A + sigma_A*output_NN;

        history = [history(2:end), A_test_predictions(j,k)];

    end

    % Actual training-end state is available at the test origin
    B_test_prediction = zeros(r,n_test);
    previous_B = B(:,last_train_snapshot);

    for k = 1:n_test

        B_test_prediction(:,k) = A_test_predictions(j,k)*previous_B;
        previous_B = B_test_prediction(:,k);

    end

    Q_test_predictions(:,:,j) = spatial_modes*B_test_prediction;

    error_A = A_test_predictions(j,:) - A_test;
    error_field = Q_test_predictions(:,:,j) - Q_test;

    test_results(j,:) = [seeds(j), ...
        sqrt(mean(error_A.^2)), ...
        norm(error_field,'fro')/norm(Q_test,'fro')];

end

test_table = array2table(test_results,'VariableNames', ...
    {'seed','RMSE_test_operator','relative_test_field_error'})

selected_test_operator_RMSE = test_results(selected_index,2)
selected_test_relative_field_error = test_results(selected_index,3)

figure

subplot(2,1,1)
semilogy(seeds,validation_results(:,2:3),'o-')
xlabel('Random seed')
ylabel('Validation operator RMSE')
legend('One-step','Recursive')
title('Validation over the same 44 target times')

subplot(2,1,2)
semilogy(seeds,[validation_results(:,4),test_results(:,3)],'o-')
hold on
xline(selected_seed,'--')
hold off
xlabel('Random seed')
ylabel('Relative field error')
legend('44-step validation','59-step test','Selected using validation')
title('Recursive validation and test forecasts')