clear; clc; close all;

run('pulsating_flow_02_dmd.m');
close all;

% Prepare examples using the split from the SVD script
X_NN = zeros(n_examples,history_length);
Y_NN = zeros(n_examples,1);

for k = 1:n_examples

    X_NN(k,:) = A_train(k:k+history_length-1);
    Y_NN(k) = A_train(k+history_length);

end

% Normalize using fitting operators only
mu_A = mean(A_train(1:last_fit_operator));
sigma_A = std(A_train(1:last_fit_operator));

X_fit = single((X_NN(1:n_fit,:)-mu_A)/sigma_A);
Y_fit = single((Y_NN(1:n_fit)-mu_A)/sigma_A);

X_validation = single((X_NN(n_fit+1:end,:)-mu_A)/sigma_A);
Y_validation = single((Y_NN(n_fit+1:end)-mu_A)/sigma_A);

seeds = 1:5;

A_predictions = zeros(length(seeds),n_test);
Q_predictions = zeros(size(Q,1),n_test,length(seeds));

Q_test = Q(:,test_indices);
test_field_norms = sqrt(sum(Q_test.^2,1));

operator_results = zeros(length(seeds),4);
field_results = zeros(length(seeds),4);
relative_error_curves = zeros(length(seeds),n_test);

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

    fprintf('Training seed %d (%d of %d)...\n', ...
        seeds(j),j,length(seeds));

    [net,info] = trainnet(X_fit,Y_fit,layers,"mse",options);

    if j == 1
        info_seed1 = info;
    end

    % Forecast operators without actual test operators
    history = A_train(end-history_length+1:end);

    for k = 1:n_test

        input_NN = single((history-mu_A)/sigma_A);

        output_NN = double(minibatchpredict(net,input_NN, ...
            ExecutionEnvironment="cpu"));

        A_predictions(j,k) = mu_A + sigma_A*output_NN;

        history = [history(2:end), A_predictions(j,k)];

    end

    % Advance the temporal coefficient with predicted operators
    B_prediction = zeros(r,n_test);
    previous_B = B(:,last_train_snapshot);

    for k = 1:n_test

        B_prediction(:,k) = A_predictions(j,k)*previous_B;
        previous_B = B_prediction(:,k);

    end

    Q_predictions(:,:,j) = spatial_modes*B_prediction;

    % Operator errors
    error_A = A_predictions(j,:) - A_test;

    operator_results(j,:) = [seeds(j), ...
        sqrt(mean(error_A.^2)), ...
        max(abs(error_A)), ...
        sqrt(mean(error_A(w+1:end).^2))];

    % Velocity-field errors, including both u and v
    error_Q = Q_predictions(:,:,j) - Q_test;

    field_results(j,:) = [seeds(j), ...
        sqrt(mean(error_Q(:).^2)), ...
        norm(error_Q,'fro')/norm(Q_test,'fro'), ...
        max(abs(error_Q(:)))];

    relative_error_curves(j,:) = ...
        sqrt(sum(error_Q.^2,1))./test_field_norms;

    fprintf('Finished seed %d.\n',seeds(j));

end

% Operator persistence
A_persistence = A_train(end)*ones(1,n_test);
error_A_persistence = A_persistence - A_test;

RMSE_operator_persistence = sqrt(mean(error_A_persistence.^2))

RMSE_operator_persistence_no_overlap = ...
    sqrt(mean(error_A_persistence(w+1:end).^2))

operator_seed_table = array2table(operator_results,'VariableNames', ...
    {'seed','RMSE_operator_NN','max_operator_error_NN', ...
    'RMSE_operator_NN_no_overlap'})

mean_RMSE_operator_NN = mean(operator_results(:,2))
std_RMSE_operator_NN = std(operator_results(:,2))

n_better_than_operator_persistence = ...
    sum(operator_results(:,2)<RMSE_operator_persistence)

field_seed_table = array2table(field_results,'VariableNames', ...
    {'seed','RMSE_field_NN','relative_field_error_NN', ...
    'max_field_error_NN'})

% Compare field forecasts at the same test times
Q_persistence = Q(:,last_train_snapshot)*ones(1,n_test);
Q_frozen_test = Q_frozen_DMD(:,2:end);

error_frozen = Q_frozen_test - Q_test;
error_persistence = Q_persistence - Q_test;
error_diagnostic = Q_actual_operators - Q_test;

summary_results = zeros(4,3);

% Mean of the individual NN scores
summary_results(1,:) = mean(field_results(:,2:4),1);

summary_results(2,:) = [sqrt(mean(error_frozen(:).^2)), ...
    norm(error_frozen,'fro')/norm(Q_test,'fro'), ...
    max(abs(error_frozen(:)))];

summary_results(3,:) = [sqrt(mean(error_persistence(:).^2)), ...
    norm(error_persistence,'fro')/norm(Q_test,'fro'), ...
    max(abs(error_persistence(:)))];

summary_results(4,:) = [sqrt(mean(error_diagnostic(:).^2)), ...
    norm(error_diagnostic,'fro')/norm(Q_test,'fro'), ...
    max(abs(error_diagnostic(:)))];

method = {'NN (mean over seeds)'; ...
    'Frozen DMD'; ...
    'Field persistence'; ...
    'Actual future operators (diagnostic)'};

field_summary = table(method,summary_results(:,1), ...
    summary_results(:,2),summary_results(:,3), ...
    'VariableNames',{'method','RMSE_field', ...
    'relative_field_error','max_field_error'})

std_relative_field_error_NN = std(field_results(:,3))

% Training diagnostics and operator forecast for seed 1
figure

subplot(2,1,1)
semilogy(info_seed1.TrainingHistory.Iteration, ...
    info_seed1.TrainingHistory.Loss)
hold on
semilogy(info_seed1.ValidationHistory.Iteration, ...
    info_seed1.ValidationHistory.Loss)
hold off
xlabel('Training iteration')
ylabel('Normalized one-step MSE')
legend('Training','Validation')
title('NN training: seed 1')

subplot(2,1,2)
plot(t_test,[A_test; A_predictions(1,:); A_persistence]')
xlabel('Window end time')
ylabel('Atilde')
legend('Test reference','NN seed 1','Operator persistence')
title('Recursive operator forecast')

% Pointwise relative field errors
figure
plot(t_test,[mean(relative_error_curves,1); ...
    sqrt(sum(error_frozen.^2,1))./test_field_norms; ...
    sqrt(sum(error_persistence.^2,1))./test_field_norms; ...
    sqrt(sum(error_diagnostic.^2,1))./test_field_norms]')
xlabel('Time')
ylabel('Relative field error at each time')
legend('NN mean error','Frozen DMD','Field persistence', ...
    'Actual future operators (diagnostic)')
title('Velocity-field forecast errors')

% Final velocity fields; seed 1 is fixed in advance
fields_at_end = [Q_test(:,end),Q_predictions(:,end,1), ...
    Q_frozen_test(:,end)];

field_names = {'Original','NN seed 1','Frozen DMD'};
color_limit = max(abs(fields_at_end(:)));

figure

for j = 1:3

    subplot(2,3,j)
    imagesc(x(1,:),y(:,1), ...
        reshape(fields_at_end(1:n_space,j),size(x)))
    axis xy
    axis equal tight
    caxis([-color_limit,color_limit])
    colorbar
    title([field_names{j},' u at t = 6'])

    subplot(2,3,j+3)
    imagesc(x(1,:),y(:,1), ...
        reshape(fields_at_end(n_space+1:end,j),size(y)))
    axis xy
    axis equal tight
    caxis([-color_limit,color_limit])
    colorbar
    title([field_names{j},' v at t = 6'])

end