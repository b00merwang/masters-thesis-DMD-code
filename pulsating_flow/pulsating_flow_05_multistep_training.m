clear; clc; close all;

run('pulsating_flow_02_dmd.m');
close all;

% Keep the existing flow, basis, split, and w = 1.
% Compare two training rules using the SAME histories and future targets.
% One-step: insert the observed operator after each prediction.
% Recursive-10: insert the predicted operator for all 10 steps.
% Both are new matched controls; neither repeats the old trainnet run exactly.

rollout_steps = 10;
seeds = 1:5;
method_names = ["One-step"; "Recursive-10"];

max_epochs = 1000;
batch_size = 32;
learn_rate = 0.001;
l2 = 0.0001;
validation_every = 5;
patience = 10;                 % Validation checks without improvement

assert(r == 1 && w == 1,'This experiment requires rank 1 and w = 1.');

% Use only the inner fitting prefix to prepare training sequences.
mu_A = mean(A_train(1:last_fit_operator));
sigma_A = std(A_train(1:last_fit_operator));
assert(sigma_A > 0,'The fitting operator sequence must vary.');
z_fit = single((A_train(1:last_fit_operator)-mu_A)/sigma_A);

n_sequences = last_fit_operator-history_length-rollout_steps+1;
X_fit = zeros(history_length,n_sequences,'single');
Y_fit = zeros(rollout_steps,n_sequences,'single');

for k = 1:n_sequences
    X_fit(:,k) = z_fit(k:k+history_length-1)';
    Y_fit(:,k) = z_fit(k+history_length:k+history_length+rollout_steps-1)';
end

n_sequences
rollout_steps

% Validation starts at the same fitting cutoff as before.
val_history = A_train(last_fit_operator-history_length+1:last_fit_operator);
A_validation = A_train(last_fit_operator+1:n_train);
Q_validation = Q(:,validation_indices);
validation_norm = norm(Q_validation,'fro');

n_seeds = length(seeds);
networks = cell(n_seeds,2);
best_epoch = zeros(n_seeds,2);
val_operator_RMSE = NaN(n_seeds,2);
val_field_error = Inf(n_seeds,2);
validation_curves = NaN(max_epochs,n_seeds,2);

for j = 1:n_seeds

    rng(seeds(j));
    layers = [
        featureInputLayer(history_length,Normalization="none")
        fullyConnectedLayer(16)
        tanhLayer
        fullyConnectedLayer(1)];

    initial_net = dlnetwork(layers);

    % Precompute shuffles so both methods see the same batch order.
    batch_orders = zeros(n_sequences,max_epochs);
    for epoch = 1:max_epochs
        batch_orders(:,epoch) = randperm(n_sequences)';
    end

    for m = 1:2

        net = initial_net;
        average_grad = [];
        average_sq_grad = [];
        iteration = 0;
        checks_without_improvement = 0;
        use_predictions = (m == 2);

        fprintf('Training %s, seed %d...\n',char(method_names(m)),seeds(j));

        for epoch = 1:max_epochs

            order = batch_orders(:,epoch);

            for first = 1:batch_size:n_sequences
                indices = order(first:min(first+batch_size-1,n_sequences));
                dlX = dlarray(X_fit(:,indices),"CB");
                dlY = dlarray(Y_fit(:,indices),"CB");

                [loss,gradients] = dlfeval(@operatorLoss,net,dlX,dlY, ...
                    use_predictions,l2);

                assert(isfinite(double(extractdata(loss))), ...
                    'Training loss became nonfinite.');

                iteration = iteration+1;
                [net,average_grad,average_sq_grad] = adamupdate( ...
                    net,gradients,average_grad,average_sq_grad, ...
                    iteration,learn_rate);
            end

            if epoch == 1 || mod(epoch,validation_every) == 0

                % Forecast all 44 validation operators without observations.
                A_val_prediction = forecastOperators(net,val_history, ...
                    n_validation,mu_A,sigma_A);

                B_val_prediction = B(:,last_fit_snapshot) ...
                    *cumprod(A_val_prediction);
                Q_val_prediction = spatial_modes*B_val_prediction;

                score = norm(Q_val_prediction-Q_validation,'fro') ...
                    /validation_norm;
                validation_curves(epoch,j,m) = score;

                % Checkpoints are selected by recursive VALIDATION field error.
                if isfinite(score) && score < val_field_error(j,m)
                    networks{j,m} = net;
                    best_epoch(j,m) = epoch;
                    val_field_error(j,m) = score;
                    val_operator_RMSE(j,m) = ...
                        sqrt(mean((A_val_prediction-A_validation).^2));
                    checks_without_improvement = 0;
                else
                    checks_without_improvement = checks_without_improvement+1;
                end

                if epoch == 1 || mod(epoch,25) == 0
                    fprintf('  Epoch %d, validation field error = %.4g\n', ...
                        epoch,score);
                end

                if checks_without_improvement >= patience
                    break
                end
            end
        end

        assert(~isempty(networks{j,m}),'No finite validation checkpoint found.');
        fprintf('  Kept epoch %d, validation field error = %.4g\n', ...
            best_epoch(j,m),val_field_error(j,m));
    end
end

% Evaluate every saved checkpoint from the same test forecast origin.
% No observed test operators are fed back into either forecast.
test_history = A_train(end-history_length+1:end);
Q_test = Q(:,test_indices);
test_norm = norm(Q_test,'fro');
A_predictions = zeros(n_seeds,n_test,2);
test_operator_RMSE = zeros(n_seeds,2);
test_field_error = zeros(n_seeds,2);

for m = 1:2
    for j = 1:n_seeds
        A_prediction = forecastOperators(networks{j,m},test_history, ...
            n_test,mu_A,sigma_A);
        A_predictions(j,:,m) = A_prediction;

        B_prediction = B(:,last_train_snapshot)*cumprod(A_prediction);
        Q_prediction = spatial_modes*B_prediction;

        test_operator_RMSE(j,m) = sqrt(mean((A_prediction-A_test).^2));
        test_field_error(j,m) = norm(Q_prediction-Q_test,'fro')/test_norm;
    end
end

RMSE_operator_persistence = sqrt(mean((A_train(end)-A_test).^2))
relative_frozen_DMD_field_error
relative_field_persistence_error = ...
    norm(Q(:,last_train_snapshot)*ones(1,n_test)-Q_test,'fro')/test_norm

method_column = repelem(method_names,n_seeds);
seed_column = repmat(seeds(:),2,1);

seed_table = table(method_column,seed_column,best_epoch(:), ...
    val_operator_RMSE(:),val_field_error(:),test_operator_RMSE(:), ...
    test_field_error(:),'VariableNames', ...
    {'training','seed','selected_epoch','RMSE_val_operator', ...
    'relative_val_field_error','RMSE_test_operator','relative_test_field_error'})

summary_table = table(method_names,mean(test_operator_RMSE,1)', ...
    std(test_operator_RMSE,0,1)',mean(test_field_error,1)', ...
    std(test_field_error,0,1)',max(test_field_error,[],1)', ...
    sum(test_field_error < relative_frozen_DMD_field_error,1)', ...
    'VariableNames',{'training','mean_operator_RMSE','std_operator_RMSE', ...
    'mean_relative_field_error','std_relative_field_error', ...
    'worst_relative_field_error','n_better_than_frozen_DMD'})

n_seeds_improved_operator = ...
    sum(test_operator_RMSE(:,2) < test_operator_RMSE(:,1))
n_seeds_improved_field = sum(test_field_error(:,2) < test_field_error(:,1))

figure
subplot(2,1,1)
semilogy(seeds,test_operator_RMSE,'o-')
hold on
yline(RMSE_operator_persistence,'k--')
hold off
xlabel('Random seed')
ylabel('Test operator RMSE')
legend('One-step training','Recursive-10 training','Operator persistence')

subplot(2,1,2)
semilogy(seeds,test_field_error,'o-')
hold on
yline(relative_frozen_DMD_field_error,'k--')
yline(relative_field_persistence_error,'k:')
hold off
xlabel('Random seed')
ylabel('Relative test field error')
legend('One-step training','Recursive-10 training', ...
    'Frozen DMD','Field persistence')

figure
for m = 1:2
    subplot(2,1,m)
    plot(t_test,A_test,'k','LineWidth',1.5)
    hold on
    plot(t_test,A_predictions(:,:,m)')
    hold off
    xlabel('Time')
    ylabel('Atilde')
    title(method_names(m))
    legend('Reference','Seed 1','Seed 2','Seed 3','Seed 4','Seed 5')
end

% The training loss uses operators, not the velocity field.
% Keep predicted values as dlarrays throughout the recursive calculation.
function [loss,gradients] = operatorLoss(net,history,targets,use_predictions,l2)
    loss = 0;
    n_steps = size(targets,1);

    for h = 1:n_steps
        prediction = forward(net,history);
        loss = loss+mean((prediction-targets(h,:)).^2,'all')/n_steps;

        if use_predictions
            history = [history(2:end,:); prediction];
        else
            history = [history(2:end,:); targets(h,:)];
        end
    end

    % Apply the same weight penalty to both methods; exclude biases.
    for k = 1:height(net.Learnables)
        if strcmp(net.Learnables.Parameter{k},'Weights')
            weights = net.Learnables.Value{k};
            loss = loss+0.5*l2*sum(weights.^2,'all');
        end
    end
    gradients = dlgradient(loss,net.Learnables);
end

% Inference only: no gradient calculation and no future observations.
function A_prediction = forecastOperators(net,history,n_steps,mu_A,sigma_A)
    history = single((history(:)-mu_A)/sigma_A);
    A_prediction = zeros(1,n_steps);
    for h = 1:n_steps
        output = predict(net,dlarray(history,"CB"));
        output = extractdata(output);
        A_prediction(h) = mu_A+sigma_A*double(output);
        history = [history(2:end); output];
    end
end
