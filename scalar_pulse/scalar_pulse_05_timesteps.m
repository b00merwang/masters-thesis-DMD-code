clear; clc; close all;

T = 2;
dt_values = [0.04 0.02 0.01 0.005];
seeds = 1:5;

window_duration = 0.2;
history_span = 0.48;
training_end = 4.8;
evaluation_dt = max(dt_values);

% Common cutoff; each split is close to 80/20
training_cutoff_time = training_end

results = zeros(length(dt_values),9);
seed_results = zeros(length(dt_values)*length(seeds),5);

for j = 1:length(dt_values)

    dt = dt_values(j);
    t = 0:dt:3*T;
    v = sin(2*pi*t/T) + 2;

    % Keep window duration and history span fixed
    w = round(window_duration/dt);
    history_length = round(history_span/dt) + 1;

    last_train_snapshot = round(training_end/dt) + 1;

    n_windows = length(v) - w;
    n_train = last_train_snapshot - w;
    n_test = n_windows - n_train;

    Atilde = zeros(1,n_windows);
    Acheck = zeros(1,n_windows);

    for k = 1:n_windows

        X = v(k:k+w-1);
        X2 = v(k+1:k+w);

        [U,S,V] = svd(X,'econ');

        Atilde(k) = U'*X2*V*inv(S);
        Acheck(k) = X2*X'/(X*X');

    end

    fprintf('\ndt = %.3f, w = %d, history length = %d\n', ...
        dt,w,history_length);

    fprintf('Training operators = %d, test operators = %d\n', ...
        n_train,n_test);

    max_difference = max(abs(Atilde-Acheck))

    A_train = Atilde(1:n_train);
    A_test = Atilde(n_train+1:end);

    % Same 30 evaluation times: 4.84:0.04:6
    evaluation_step = round(evaluation_dt/dt);
    evaluation_indices = evaluation_step:evaluation_step:n_test;

    % Same 25 times beyond overlap: 5.04:0.04:6
    no_overlap_indices = evaluation_indices(evaluation_indices > w);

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

        fprintf('Training dt = %.3f, seed %d (%d of %d)...\n', ...
            dt,seeds(s),s,length(seeds));

        net = trainnet(X_fit,Y_fit,layers,"mse",options);

        % Forecast every native timestep without test feedback
        history = A_train(end-history_length+1:end);
        A_prediction = zeros(1,n_test);

        for k = 1:n_test

            input_NN = single((history-mu_A)/sigma_A);

            output_NN = double(minibatchpredict(net,input_NN, ...
                ExecutionEnvironment="cpu"));

            A_prediction(k) = mu_A + sigma_A*output_NN;

            history = [history(2:end), A_prediction(k)];

        end

        % Score at the common evaluation times
        error_NN = A_prediction - A_test;

        RMSE_NN(s) = ...
            sqrt(mean(error_NN(evaluation_indices).^2));

        RMSE_NN_no_overlap(s) = ...
            sqrt(mean(error_NN(no_overlap_indices).^2));

        row = (j-1)*length(seeds) + s;

        seed_results(row,:) = [dt,seeds(s),RMSE_NN(s), ...
            RMSE_NN(s)/dt,RMSE_NN_no_overlap(s)/dt];

    end

    % Constant-operator persistence forecast
    A_persistence = A_train(end)*ones(1,n_test);
    error_persistence = A_persistence - A_test;

    RMSE_persistence = ...
        sqrt(mean(error_persistence(evaluation_indices).^2));

    RMSE_persistence_no_overlap = ...
        sqrt(mean(error_persistence(no_overlap_indices).^2));

    % Scale errors by dt for comparison across timesteps
    results(j,:) = [dt,w,history_length, ...
        mean(RMSE_NN)/dt,std(RMSE_NN)/dt,RMSE_persistence/dt, ...
        mean(RMSE_NN_no_overlap)/dt,std(RMSE_NN_no_overlap)/dt, ...
        RMSE_persistence_no_overlap/dt];

end

seed_table = array2table(seed_results,'VariableNames', ...
    {'dt','seed','RMSE_NN','RMSE_NN_per_dt', ...
    'RMSE_NN_no_overlap_per_dt'})

results_table = array2table(results,'VariableNames', ...
    {'dt','w','history_length', ...
    'mean_RMSE_NN_per_dt','std_RMSE_NN_per_dt', ...
    'RMSE_persistence_per_dt', ...
    'mean_RMSE_NN_no_overlap_per_dt', ...
    'std_RMSE_NN_no_overlap_per_dt', ...
    'RMSE_persistence_no_overlap_per_dt'})

figure

subplot(2,1,1)
semilogy(seed_results(:,1),seed_results(:,4),'o')
hold on
semilogy(dt_values,results(:,4),'-')
semilogy(dt_values,results(:,6),'--')
hold off
xticks(sort(dt_values))
xlabel('dt')
ylabel('RMSE / dt')
legend('NN runs','NN mean','Persistence')
title('Same 30 evaluation times')

subplot(2,1,2)
semilogy(seed_results(:,1),seed_results(:,5),'o')
hold on
semilogy(dt_values,results(:,7),'-')
semilogy(dt_values,results(:,9),'--')
hold off
xticks(sort(dt_values))
xlabel('dt')
ylabel('RMSE / dt')
legend('NN runs','NN mean','Persistence')
title('Same 25 times beyond training-window overlap')