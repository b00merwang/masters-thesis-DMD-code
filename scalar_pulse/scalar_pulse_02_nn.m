clear; clc; close all;

run('scalar_pulse_01_dmd.m');
rng(1);

% Use 25 past operators to predict the next operator
history_length = 25;
n_examples = n_train - history_length;

X_NN = zeros(n_examples,history_length);
Y_NN = zeros(n_examples,1);

for k = 1:n_examples

    X_NN(k,:) = A_train(k:k+history_length-1);
    Y_NN(k) = A_train(k+history_length);

end

% Validation stays inside the outer training segment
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

% Feedforward neural network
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

n_fit
n_validation

disp('Training neural network...')
[net,info] = trainnet(X_fit,Y_fit,layers,"mse",options);
disp('Training complete.')

% Forecast all test operators recursively
history = A_train(end-history_length+1:end);
A_prediction = zeros(1,n_test);

for k = 1:n_test

    input_NN = single((history-mu_A)/sigma_A);

    output_NN = double(minibatchpredict(net,input_NN, ...
        ExecutionEnvironment="cpu"));

    A_prediction(k) = mu_A + sigma_A*output_NN;

    history = [history(2:end), A_prediction(k)];

end

% Persistence forecast
A_persistence = A_train(end)*ones(1,n_test);

% Test references are used for scoring and plotting
error_NN = A_prediction - A_test;
error_persistence = A_persistence - A_test;

RMSE_NN = sqrt(mean(error_NN.^2))
RMSE_persistence = sqrt(mean(error_persistence.^2))

max_error_NN = max(abs(error_NN))
max_error_persistence = max(abs(error_persistence))

RMSE_NN_no_overlap = sqrt(mean(error_NN(w+1:end).^2))
RMSE_persistence_no_overlap = sqrt(mean(error_persistence(w+1:end).^2))

% Training and validation losses
figure
plot(info.TrainingHistory.Iteration,info.TrainingHistory.Loss)
hold on
plot(info.ValidationHistory.Iteration,info.ValidationHistory.Loss)
hold off
xlabel('Training iteration')
ylabel('Normalized one-step MSE')
legend('Training','Validation')

% Recursive forecasts of the test operators
figure
plot(t_test,[A_test; A_prediction; A_persistence]')
xlabel('Window end time')
ylabel('Atilde')
legend('Test reference','NN forecast','Persistence')