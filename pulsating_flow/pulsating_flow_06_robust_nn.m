clear; clc; close all;

run('pulsating_flow_02_dmd.m');
close all;

% Same pulsating flow, fitting-only spatial basis, split, and DMD w = 1.
% The NN learns a correction to operator persistence:
% predicted A(k+1) = A(k) + learned change.
% No analytic period, sine formula, or future test operators enter the NN.

assert(r == 1 && w == 1,'This script requires rank 1 and w = 1.');

seeds = 1:5;
stage_steps = [1 5 10];
iteration_budget = [300 300 600];
validation_every = 10;
l2 = 1e-6;

% All normalization statistics come from the inner fitting prefix.
mu_A = mean(A_train(1:last_fit_operator));
sigma_A = std(A_train(1:last_fit_operator));
z_fit = (A_train(1:last_fit_operator)-mu_A)/sigma_A;
delta_scale = std(diff(z_fit));
assert(sigma_A > 0 && delta_scale > 0,'Fitting operators must vary.');

% Use the same fitting sequences in every stage and for every seed.
max_steps = max(stage_steps);
n_sequences = last_fit_operator-history_length-max_steps+1;
X_fit = zeros(history_length,n_sequences);
Y_fit = zeros(max_steps,n_sequences);

for k = 1:n_sequences
    X_fit(:,k) = z_fit(k:k+history_length-1)';
    Y_fit(:,k) = z_fit(k+history_length:k+history_length+max_steps-1)';
end

dlX = dlarray(X_fit,"CB");
dlY = dlarray(Y_fit,"CB");

% Three origins within validation; later origins use observations available
% at those origins. Every validation forecast is recursive after its origin.
validation_origins = last_fit_operator + [0 floor(n_validation/4) ...
    floor(n_validation/2)];
validation_origin_times = t(validation_origins+w)
n_sequences

n_seeds = length(seeds);
networks = cell(n_seeds,1);
training_logs = cell(n_seeds,1);
selected_iteration = zeros(n_seeds,1);
validation_scores = Inf(n_seeds,1);
validation_errors = NaN(n_seeds,2);
stage_iterations = zeros(n_seeds,length(stage_steps));

for j = 1:n_seeds

    rng(seeds(j));
    layers = [
        featureInputLayer(history_length,Normalization="none")
        fullyConnectedLayer(16)
        tanhLayer
        fullyConnectedLayer(1,WeightsInitializer="zeros", ...
            BiasInitializer="zeros")];

    net = dlnetwork(layers);
    net = dlupdate(@double,net);
    log_values = [];
    total_iteration = 0;

    fprintf('Training residual NN, seed %d (%d of %d)...\n', ...
        seeds(j),j,n_seeds);

    for stage = 1:length(stage_steps)

        n_steps = stage_steps(stage);
        solver_state = lbfgsState(HistorySize=20);
        loss_function = @(model) dlfeval(@residualLoss,model, ...
            dlX,dlY,n_steps,delta_scale,l2);

        % Full-batch optimization: no shuffled mini-batches or validation
        % patience stopping. Reset L-BFGS history when the loss changes.
        for iteration = 1:iteration_budget(stage)

            [net,solver_state] = lbfgsupdate(net,loss_function,solver_state, ...
                LineSearchMethod="strong-wolfe",MaxNumLineSearchIterations=40);

            total_iteration = total_iteration+1;
            stage_iterations(j,stage) = iteration;
            fitting_loss = double(extractdata(solver_state.Loss));
            assert(isfinite(fitting_loss),'The training loss became nonfinite.');

            optimizer_stopped = solver_state.LineSearchStatus == "failed" ...
                || solver_state.GradientsNorm < 1e-9 ...
                || solver_state.StepNorm < 1e-12;

            check_validation = iteration == 1 ...
                || mod(iteration,validation_every) == 0 ...
                || iteration == iteration_budget(stage) || optimizer_stopped;

            if check_validation

                errors = zeros(length(validation_origins),2);

                for q = 1:length(validation_origins)
                    origin = validation_origins(q);
                    horizon = n_train-origin;
                    history = A_train(origin-history_length+1:origin);

                    prediction = forecastOperators({net},history,horizon, ...
                        mu_A,sigma_A,delta_scale);

                    true_A = A_train(origin+1:n_train);
                    true_Q = Q(:,origin+w+1:last_train_snapshot);
                    predicted_B = B(:,origin+w)*cumprod(prediction);
                    predicted_Q = spatial_modes*predicted_B;

                    errors(q,:) = [sqrt(mean((prediction-true_A).^2)), ...
                        norm(predicted_Q-true_Q,'fro')/norm(true_Q,'fro')];
                end

                mean_errors = mean(errors,1);
                % Dimensionless, fixed in advance; both targets matter.
                score = mean_errors(1)/sigma_A + mean_errors(2);
                log_values(end+1,:) = [total_iteration,n_steps, ...
                    fitting_loss,mean_errors,score];

                % Warm-up stages are not eligible checkpoints.
                if stage == length(stage_steps) && isfinite(score) ...
                        && score < validation_scores(j)
                    networks{j} = net;
                    selected_iteration(j) = iteration;
                    validation_scores(j) = score;
                    validation_errors(j,:) = mean_errors;
                end

                if iteration == 1 || mod(iteration,50) == 0 || optimizer_stopped
                    fprintf(['  Horizon %d, iteration %d, fitting loss %.4g, ' ...
                        'validation score %.4g\n'], ...
                        n_steps,iteration,fitting_loss,score);
                end
            end

            if optimizer_stopped
                fprintf('  Stage ended: line search = %s, gradient norm = %.3g.\n', ...
                    char(solver_state.LineSearchStatus),solver_state.GradientsNorm);
                break
            end
        end
    end

    assert(~isempty(networks{j}),'No finite final-stage checkpoint was found.');
    training_logs{j} = array2table(log_values,'VariableNames', ...
        {'iteration','rollout_steps','fitting_loss', ...
        'mean_val_operator_RMSE','mean_val_field_error','validation_score'});

    fprintf('Kept final-stage iteration %d; validation score = %.4g.\n', ...
        selected_iteration(j),validation_scores(j));
end

% Test every seed from the same observed history and velocity field.
% Model selection is complete. No test observations are fed back.
test_history = A_train(end-history_length+1:end);
Q_test = Q(:,test_indices);
field_norm = norm(Q_test,'fro');
pointwise_norm = sqrt(sum(Q_test.^2,1));
A_predictions = zeros(n_seeds,n_test);
test_errors = zeros(n_seeds,2);
field_error_curves = zeros(n_seeds,n_test);

for j = 1:n_seeds
    A_predictions(j,:) = forecastOperators(networks(j),test_history,n_test, ...
        mu_A,sigma_A,delta_scale);
    predicted_B = B(:,last_train_snapshot)*cumprod(A_predictions(j,:));
    predicted_Q = spatial_modes*predicted_B;
    error_Q = predicted_Q-Q_test;

    test_errors(j,:) = [sqrt(mean((A_predictions(j,:)-A_test).^2)), ...
        norm(error_Q,'fro')/field_norm];
    field_error_curves(j,:) = sqrt(sum(error_Q.^2,1))./pointwise_norm;
end

% Equal-weight ensemble: average the five NEXT-OPERATOR predictions,
% then feed that common prediction back to all five networks.
% All five members are included; no test-based seed selection or weighting.
A_ensemble = forecastOperators(networks,test_history,n_test, ...
    mu_A,sigma_A,delta_scale);
B_ensemble = B(:,last_train_snapshot)*cumprod(A_ensemble);
Q_ensemble = spatial_modes*B_ensemble;
ensemble_operator_RMSE = sqrt(mean((A_ensemble-A_test).^2))
ensemble_relative_field_error = norm(Q_ensemble-Q_test,'fro')/field_norm

RMSE_operator_persistence = sqrt(mean((A_train(end)-A_test).^2))
relative_frozen_DMD_field_error
relative_field_persistence_error = ...
    norm(Q(:,last_train_snapshot)*ones(1,n_test)-Q_test,'fro')/field_norm

seed_table = table(seeds(:),selected_iteration,validation_scores, ...
    validation_errors(:,1),validation_errors(:,2),test_errors(:,1), ...
    test_errors(:,2),'VariableNames',{'seed','selected_final_stage_iteration', ...
    'validation_score','mean_val_operator_RMSE','mean_val_relative_field_error', ...
    'RMSE_test_operator','relative_test_field_error'})

summary_table = table(mean(test_errors(:,1)),std(test_errors(:,1)), ...
    mean(test_errors(:,2)),std(test_errors(:,2)),max(test_errors(:,2)), ...
    sum(test_errors(:,2)<relative_frozen_DMD_field_error), ...
    'VariableNames',{'mean_operator_RMSE','std_operator_RMSE', ...
    'mean_relative_field_error','std_relative_field_error', ...
    'worst_relative_field_error','n_better_than_frozen_DMD'})

% The ensemble has one test forecast. It is not five independent ensembles.
figure
for j = 1:n_seeds
    values = training_logs{j};
    subplot(2,1,1)
    semilogy(values.iteration,values.fitting_loss)
    hold on
    subplot(2,1,2)
    semilogy(values.iteration,values.validation_score)
    hold on
end
subplot(2,1,1)
hold off
xlabel('Optimizer iteration')
ylabel('Fitting loss')
title('Training horizons increase from 1 to 5 to 10 steps')
legend('Seed 1','Seed 2','Seed 3','Seed 4','Seed 5')
subplot(2,1,2)
hold off
xlabel('Optimizer iteration')
ylabel('Validation score')
title('Recursive validation from three starting times')
legend('Seed 1','Seed 2','Seed 3','Seed 4','Seed 5')

figure
subplot(2,1,1)
plot(t_test,A_predictions')
hold on
plot(t_test,A_ensemble,'b','LineWidth',2)
plot(t_test,A_test,'k--','LineWidth',2)
hold off
xlabel('Time')
ylabel('Atilde')
legend('Seed 1','Seed 2','Seed 3','Seed 4','Seed 5','Ensemble','Reference')
title('Recursive test operator forecasts')

subplot(2,1,2)
plot(t_test,field_error_curves')
hold on
plot(t_test,sqrt(sum((Q_ensemble-Q_test).^2,1))./pointwise_norm, ...
    'b','LineWidth',2)
plot(t_test,sqrt(sum((Q_frozen_DMD(:,2:end)-Q_test).^2,1))./pointwise_norm, ...
    'k--','LineWidth',2)
hold off
xlabel('Time')
ylabel('Relative field error at each time')
legend('Seed 1','Seed 2','Seed 3','Seed 4','Seed 5','Ensemble','Frozen DMD')

% Save the trained networks so this run can be inspected without retraining.
results_file = fullfile(pwd,'pulsating_flow_06_robust_nn_results.mat');
save(results_file,'networks','training_logs','seed_table','summary_table', ...
    'stage_iterations','A_predictions','A_ensemble','Q_ensemble', ...
    'A_train','A_test','B','test_history','last_train_snapshot', ...
    'last_fit_operator','t','training_cutoff_time','Q_test', ...
    'spatial_modes','mu_A','sigma_A','delta_scale','history_length', ...
    'stage_steps','iteration_budget','l2','validation_origins','seeds', ...
    'ensemble_operator_RMSE','ensemble_relative_field_error','r','w','dt','t_test');
fprintf('Saved networks and results in:\n%s\n',results_file);

% One differentiable prediction in normalized operator coordinates.
function prediction = residualStep(net,history,delta_scale)
    changes = (history(2:end,:)-history(1:end-1,:))/delta_scale;
    features = [history(end,:); changes];
    prediction = history(end,:)+delta_scale*forward(net,features);
end

% Loss on recursively predicted OPERATORS; no field targets or PDE loss.
function [loss,gradients] = residualLoss(net,history,targets,n_steps,delta_scale,l2)
    loss = 0;
    for h = 1:n_steps
        prediction = residualStep(net,history,delta_scale);
        loss = loss+mean(((prediction-targets(h,:))/delta_scale).^2,'all')/n_steps;
        history = [history(2:end,:); prediction];
    end
    for k = 1:height(net.Learnables)
        if strcmp(net.Learnables.Parameter{k},'Weights')
            loss = loss+0.5*l2*sum(net.Learnables.Value{k}.^2,'all');
        end
    end
    gradients = dlgradient(loss,net.Learnables);
end

% The same inference rule handles either one NN or the five-member ensemble.
function A_prediction = forecastOperators(models,history,n_steps,mu_A,sigma_A,delta_scale)
    history = (history(:)-mu_A)/sigma_A;
    A_prediction = zeros(1,n_steps);
    for h = 1:n_steps
        next_values = zeros(length(models),1);
        for j = 1:length(models)
            output = residualStep(models{j},dlarray(history,"CB"),delta_scale);
            next_values(j) = double(extractdata(output));
        end
        next_value = mean(next_values);
        A_prediction(h) = mu_A+sigma_A*next_value;
        history = [history(2:end); next_value];
    end
end
