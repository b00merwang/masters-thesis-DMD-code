clear; clc; close all;

% Original scalar pulse
T = 2;
dt = 0.02;
t = 0:dt:3*T;
v = sin(2*pi*t/T) + 2;

w_values = [1 10 25];
seeds = 1:5;
history_length = 25;

% Keep the cutoff from the original w = 10 experiment
reference_w = 10;
last_train_snapshot = floor(0.8*(length(v)-reference_w)) + reference_w;
n_test = length(v) - last_train_snapshot;

training_cutoff_time = t(last_train_snapshot)
n_test

% Common test subset without training-window overlap for any w
first_no_overlap = max(w_values) + 1;
no_overlap_start_time = t(last_train_snapshot+first_no_overlap)

results = zeros(length(w_values),9);
seed_results = zeros(length(w_values)*length(seeds),4);

for j = 1:length(w_values)

    w = w_values(j);
    n_windows = length(v) - w;
    n_train = last_train_snapshot - w;

    Atilde = zeros(1,n_windows);
    Acheck = zeros(1,n_windows);

    for k = 1:n_windows

        X = v(k:k+w-1);
        X2 = v(k+1:k+w);

        [U,S,V] = svd(X,'econ');

        Atilde(k) = U'*X2*V*inv(S);
        Acheck(k) = X2*X'/(X*X');

    end

    fprintf('\nw = %d, training operators = %d, test operators = %d\n', ...
        w,n_train,n_test);

    max_difference = max(abs(Atilde-Acheck))

    A_train = Atilde(1:n_train);
    A_test = Atilde(n_train+1:end);

    % Prepare training examples
    n_examples = n_train - history_length;

    X_NN = zeros(n_examples,history_length);
    Y_NN = zeros(n_examples,1);

    for k = 1:n_examples

        X_NN(k,:) = A_train(k:k+history_length-1);
        Y_NN(k) = A_train(k+history_length);

    end

    % Chronological validation inside the training segment
    n_fit = floor(0.8*n_examples);
    last_fit_operator = history_length + n_fit;

    % Normalize using fitting operators only
    mu_A = mean(A_train(1:last_fit_operator));
    sigma_A = std(A_train(1:last_fit_operator));

    X_fit = single((X_NN(1:n_fit,:)-mu_A)/sigma_A);
    Y_fit = single((Y_NN(1:n_fit)-mu_A)/sigma_A);

    X_validation = single((X_NN(n_fit+1:end,:)-mu_A)/sigma_A);
    Y_validation = single((Y_NN(n_fit+1:end)-mu_A)/sigma_A);

    RMSE_NN = zeros(length(seeds),1);
    RMSE_NN_no_overlap = zeros(length(seeds),1);

    for s = 1:length(seeds)

        rng(seeds(s));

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

        fprintf('Training w = %d, seed %d (%d of %d)...\n', ...
            w,seeds(s),s,length(seeds));

        net = trainnet(X_fit,Y_fit,layers,"mse",options);

        % Recursive forecast
        history = A_train(end-history_length+1:end);
        A_prediction = zeros(1,n_test);

        for k = 1:n_test

            input_NN = single((history-mu_A)/sigma_A);

            output_NN = double(minibatchpredict(net,input_NN, ...
                ExecutionEnvironment="cpu"));

            A_prediction(k) = mu_A + sigma_A*output_NN;

            history = [history(2:end), A_prediction(k)];

        end

        % Score against test references
        error_NN = A_prediction - A_test;

        RMSE_NN(s) = sqrt(mean(error_NN.^2));

        RMSE_NN_no_overlap(s) = ...
            sqrt(mean(error_NN(first_no_overlap:end).^2));

        row = (j-1)*length(seeds) + s;

        seed_results(row,:) = ...
            [w,seeds(s),RMSE_NN(s),RMSE_NN_no_overlap(s)];

    end

    % Constant-operator persistence forecast
    A_persistence = A_train(end)*ones(1,n_test);
    error_persistence = A_persistence - A_test;

    RMSE_persistence = sqrt(mean(error_persistence.^2));

    RMSE_persistence_no_overlap = ...
        sqrt(mean(error_persistence(first_no_overlap:end).^2));

    results(j,:) = [w,w*dt,n_train, ...
        mean(RMSE_NN),std(RMSE_NN),RMSE_persistence, ...
        mean(RMSE_NN_no_overlap),std(RMSE_NN_no_overlap), ...
        RMSE_persistence_no_overlap];

end

% Individual runs
seed_table = array2table(seed_results,'VariableNames', ...
    {'w','seed','RMSE_NN','RMSE_NN_no_overlap'})

% Summary across five seeds
results_table = array2table(results,'VariableNames', ...
    {'w','window_duration','n_train', ...
    'mean_RMSE_NN','std_RMSE_NN','RMSE_persistence', ...
    'mean_RMSE_NN_no_overlap','std_RMSE_NN_no_overlap', ...
    'RMSE_persistence_no_overlap'})

figure

subplot(2,1,1)
semilogy(seed_results(:,1),seed_results(:,3),'o')
hold on
semilogy(w_values,results(:,4),'-')
semilogy(w_values,results(:,6),'--')
hold off
xticks(w_values)
xlabel('Snapshot pairs per window, w')
ylabel('Recursive test RMSE')
legend('NN runs','NN mean','Persistence')
title('All 59 test operators')

subplot(2,1,2)
semilogy(seed_results(:,1),seed_results(:,4),'o')
hold on
semilogy(w_values,results(:,7),'-')
semilogy(w_values,results(:,9),'--')
hold off
xticks(w_values)
xlabel('Snapshot pairs per window, w')
ylabel('Recursive test RMSE')
legend('NN runs','NN mean','Persistence')
title('Common subset without training-window overlap')