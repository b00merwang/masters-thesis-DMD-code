clear; clc; close all;

run('scalar_pulse_01_dmd.m');

% Prepare the same training examples
history_length = 25;
n_examples = n_train - history_length;

X_NN = zeros(n_examples,history_length);
Y_NN = zeros(n_examples,1);

for k = 1:n_examples

    X_NN(k,:) = A_train(k:k+history_length-1);
    Y_NN(k) = A_train(k+history_length);

end

n_fit = floor(0.8*n_examples);
n_validation = n_examples - n_fit;

% Normalize using fitting operators only
last_fit_operator = history_length + n_fit;
mu_A = mean(A_train(1:last_fit_operator));
sigma_A = std(A_train(1:last_fit_operator));

X_fit = single((X_NN(1:n_fit,:)-mu_A)/sigma_A);
Y_fit = single((Y_NN(1:n_fit)-mu_A)/sigma_A);

X_validation = single((X_NN(n_fit+1:end,:)-mu_A)/sigma_A);
Y_validation = single((Y_NN(n_fit+1:end)-mu_A)/sigma_A);

% Repeat with five random seeds
seeds = 1:5;
results = zeros(length(seeds),4);
A_predictions = zeros(length(seeds),n_test);

for j = 1:length(seeds)

    rng(seeds(j));

    % Create a fresh network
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

    net = trainnet(X_fit,Y_fit,layers,"mse",options);

    % Reset the history for each forecast
    history = A_train(end-history_length+1:end);

    for k = 1:n_test

        input_NN = single((history-mu_A)/sigma_A);

        output_NN = double(minibatchpredict(net,input_NN, ...
            ExecutionEnvironment="cpu"));

        A_predictions(j,k) = mu_A + sigma_A*output_NN;

        history = [history(2:end), A_predictions(j,k)];

    end

    % Score this run
    error_NN = A_predictions(j,:) - A_test;

    results(j,:) = [seeds(j), ...
        sqrt(mean(error_NN.^2)), ...
        max(abs(error_NN)), ...
        sqrt(mean(error_NN(w+1:end).^2))];

    fprintf('Finished seed %d.\n',seeds(j));

end

% Persistence is the same for all seeds
A_persistence = A_train(end)*ones(1,n_test);
error_persistence = A_persistence - A_test;

RMSE_persistence = sqrt(mean(error_persistence.^2))
max_error_persistence = max(abs(error_persistence))
RMSE_persistence_no_overlap = sqrt(mean(error_persistence(w+1:end).^2))

% Report every seed
results_table = array2table(results,'VariableNames', ...
    {'seed','RMSE_NN','max_error_NN','RMSE_NN_no_overlap'})

mean_RMSE_NN = mean(results(:,2))
std_RMSE_NN = std(results(:,2))
n_better_than_persistence = sum(results(:,2)<RMSE_persistence)

figure
semilogy(seeds,results(:,2),'o')
hold on
semilogy(seeds,RMSE_persistence*ones(size(seeds)),'--')
hold off
xlabel('Random seed')
ylabel('Recursive test RMSE')
legend('NN','Persistence')