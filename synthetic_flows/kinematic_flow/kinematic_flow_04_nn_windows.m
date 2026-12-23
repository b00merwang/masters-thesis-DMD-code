clear; clc; close all;

run('kinematic_flow_01_svd.m');
close all;

assert(r == 2,'This comparison requires rank 2.');

w_values = [2 5];
seeds = 1:5;

stage_steps = [1 5 10];
iteration_budget = [300 300 600];

validation_every = 10;
l2 = 1e-6;
history_noise = 0.01;

m = r*r;

% Match operator END TIMES across both window sizes.
% Skip the first three w=2 operators to align with w=5.
first_end = max(w_values)+1;
operator_ends = first_end:last_train_snapshot;

n_fitting_operators = last_fit_snapshot-first_end+1;
n_validation = last_train_snapshot-last_fit_snapshot;

n_sequences = ...
    n_fitting_operators-history_length-max(stage_steps)+1;

validation_origins = last_fit_snapshot ...
    + [0 floor(n_validation/4) floor(n_validation/2)];

% Fixed fitting-history perturbations.
% Reuse the same perturbations for both windows and all seeds.
rng(100);
training_noise = ...
    history_noise*randn(m*history_length,n_sequences);

fprintf('\nMatched NN comparison: w = 2 and w = 5\n');

n_fitting_operators
n_sequences
n_validation
validation_origin_times = t(validation_origins)

n_cases = length(w_values);
n_seeds = length(seeds);

datasets = cell(n_cases,1);
networks = cell(n_seeds,n_cases);
training_logs = cell(n_seeds,n_cases);

selected_iteration = zeros(n_seeds,n_cases);
validation_metrics = Inf(n_seeds,3,n_cases);

for c = 1:n_cases

    % Generate fitting and validation operators only.
    data.A = operatorSequence(B,w_values(c),operator_ends,r);

    fitting_A = data.A(:,1:n_fitting_operators);

    % Normalize using fitting operators only.
    data.mu = mean(fitting_A,2);
    data.sigma = std(fitting_A,0,2);

    assert(all(data.sigma > 0), ...
        'A fitting matrix entry is constant.');

    z_fit = (fitting_A-data.mu)./data.sigma;

    data.delta = std(diff(z_fit,1,2),0,2);

    assert(all(data.delta > 0), ...
        'A fitting increment scale is zero.');

    data.p = history_length;
    data.first_end = first_end;
    data.origins = validation_origins;
    data.last_snapshot = last_train_snapshot;

    data.P = spatial_modes;
    data.B = B(:,1:last_train_snapshot);
    data.Q = Q(:,1:last_train_snapshot);

    datasets{c} = data;

    % 25 matrices give 100 input values.
    % The network predicts four matrix entries at each step.
    X_fit = zeros(m*history_length,n_sequences);
    Y_fit = zeros(m*max(stage_steps),n_sequences);

    for k = 1:n_sequences

        history = z_fit(:,k:k+history_length-1);

        targets = z_fit(:, ...
            k+history_length:k+history_length+max(stage_steps)-1);

        X_fit(:,k) = history(:);
        Y_fit(:,k) = targets(:);

    end

    % Clean and perturbed histories share the original targets.
    X_fit = [X_fit, ...
        X_fit+training_noise, ...
        X_fit-training_noise];

    Y_fit = repmat(Y_fit,1,3);

    dlX = dlarray(X_fit,"CB");
    dlY = dlarray(Y_fit,"CB");

    for j = 1:n_seeds

        % Identical initial weights for paired window comparisons.
        rng(seeds(j));

        layers = [
            featureInputLayer(m*history_length,Normalization="none")
            fullyConnectedLayer(16)
            tanhLayer
            fullyConnectedLayer(m,WeightsInitializer="zeros", ...
                BiasInitializer="zeros")];

        net = dlupdate(@double,dlnetwork(layers));

        best_score = Inf;
        total_iteration = 0;
        log_values = [];

        fprintf('Training w = %d, seed %d...\n', ...
            w_values(c),seeds(j));

        for stage = 1:length(stage_steps)

            horizon = stage_steps(stage);

            solver_state = lbfgsState(HistorySize=20);

            loss_function = @(model) dlfeval(@matrixLoss,model, ...
                dlX,dlY,horizon,data.delta,l2);

            for iteration = 1:iteration_budget(stage)

                [net,solver_state] = lbfgsupdate( ...
                    net,loss_function,solver_state, ...
                    LineSearchMethod="strong-wolfe", ...
                    MaxNumLineSearchIterations=40);

                total_iteration = total_iteration+1;

                fitting_loss = ...
                    double(extractdata(solver_state.Loss));

                assert(isfinite(fitting_loss), ...
                    'The fitting loss became nonfinite.');

                stopped = solver_state.LineSearchStatus == "failed" ...
                    || solver_state.GradientsNorm < 1e-9 ...
                    || solver_state.StepNorm < 1e-12;

                if iteration == 1 ...
                        || mod(iteration,validation_every) == 0 ...
                        || iteration == iteration_budget(stage) ...
                        || stopped

                    % Metrics averaged over three validation origins:
                    % operator RMSE, normalized operator RMSE,
                    % relative field error.
                    metrics = validateModels({net},data);

                    score = metrics(2)+metrics(3);

                    log_values(end+1,:) = ...
                        [total_iteration,horizon, ...
                        fitting_loss,score,metrics(3)];

                    % Keep checkpoints from the final training stage.
                    if stage == length(stage_steps) ...
                            && isfinite(score) ...
                            && score < best_score

                        best_score = score;
                        networks{j,c} = net;

                        selected_iteration(j,c) = iteration;
                        validation_metrics(j,:,c) = metrics;

                    end

                    if iteration == 1 ...
                            || mod(iteration,50) == 0 ...
                            || stopped

                        fprintf(['  Horizon %d, iteration %d, ' ...
                            'fit %.4g, validation score %.4g\n'], ...
                            horizon,iteration,fitting_loss,score);

                    end

                end

                if stopped
                    break
                end

            end

        end

        training_logs{j,c} = array2table(log_values, ...
            'VariableNames',{'iteration','horizon', ...
            'fitting_loss','validation_score','val_field_error'});

        if isempty(networks{j,c})

            fprintf(['No finite validation checkpoint ' ...
                'for w = %d, seed %d.\n'],w_values(c),seeds(j));

        else

            fprintf('Kept final-stage iteration %d.\n', ...
                selected_iteration(j,c));

        end

    end

end

val_operator = ...
    reshape(validation_metrics(:,1,:),n_seeds,n_cases);

val_normalized = ...
    reshape(validation_metrics(:,2,:),n_seeds,n_cases);

val_field = ...
    reshape(validation_metrics(:,3,:),n_seeds,n_cases);

validation_seed_table = table( ...
    repelem(w_values(:),n_seeds), ...
    repmat(seeds(:),n_cases,1), ...
    selected_iteration(:), ...
    val_operator(:), ...
    val_normalized(:), ...
    val_field(:), ...
    'VariableNames',{'w','seed','selected_iteration', ...
    'val_operator_RMSE','val_normalized_operator_RMSE', ...
    'val_relative_field_error'})

% Select the window using all five seeds:
% mean validation field error + standard deviation.
mean_val_field = mean(val_field,1)';
std_val_field = std(val_field,0,1)';

window_score = mean_val_field+std_val_field;

% Failed seeds make a window ineligible.
window_score(any(~isfinite(val_field),1)') = Inf;

validation_table = table( ...
    w_values(:),mean_val_field,std_val_field, ...
    max(val_field,[],1)',window_score, ...
    'VariableNames',{'w','mean_val_field_error', ...
    'std_val_field_error','worst_val_field_error', ...
    'selection_score'})

% Save validation results before computing test DMD targets.
results_file = ...
    fullfile(pwd,'kinematic_flow_04_nn_windows_results.mat');

save(results_file,'networks','datasets','training_logs', ...
    'validation_seed_table','validation_table','seeds','w_values', ...
    'stage_steps','iteration_budget','l2','history_noise', ...
    'training_noise','spatial_modes','dt');

[best_window_score,selected_case] = min(window_score);

assert(isfinite(best_window_score), ...
    'Neither window has finite validation checkpoints for all five seeds.');

selected_w = w_values(selected_case)

data = datasets{selected_case};
selected_models = networks(:,selected_case);

ensemble_validation_metrics = ...
    validateModels(selected_models,data);

ensemble_validation_operator_RMSE = ...
    ensemble_validation_metrics(1)

ensemble_validation_relative_field_error = ...
    ensemble_validation_metrics(3)

% Evaluate only the selected window on the test segment.
test_ends = last_train_snapshot+1:length(t);
t_test = t(test_ends);

A_test = operatorSequence(B,selected_w,test_ends,r);
Q_test = Q(:,test_ends);

test_history = data.A(:,end-history_length+1:end);
B_test_initial = B(:,last_train_snapshot);

test_norm = norm(Q_test,'fro');
pointwise_norm = sqrt(sum(Q_test.^2,1));

A_predictions = zeros(m,length(test_ends),n_seeds);
test_metrics = zeros(n_seeds,3);
field_error_curves = zeros(length(test_ends),n_seeds);

for j = 1:n_seeds

    prediction = forecastMatrices( ...
        selected_models(j),test_history,length(test_ends),data);

    A_predictions(:,:,j) = prediction;

    Q_prediction = ...
        fieldForecast(prediction,B_test_initial,spatial_modes);

    error_Q = Q_prediction-Q_test;
    error_A = prediction-A_test;

    test_metrics(j,:) = [sqrt(mean(error_A(:).^2)), ...
        spectrumRMSE(prediction,A_test), ...
        norm(error_Q,'fro')/test_norm];

    field_error_curves(:,j) = ...
        (sqrt(sum(error_Q.^2,1))./pointwise_norm)';

end

% Average next-matrix predictions, then feed back the common history.
A_ensemble = forecastMatrices( ...
    selected_models,test_history,length(test_ends),data);

Q_ensemble = ...
    fieldForecast(A_ensemble,B_test_initial,spatial_modes);

ensemble_difference = A_ensemble-A_test;

ensemble_metrics = [sqrt(mean(ensemble_difference(:).^2)), ...
    spectrumRMSE(A_ensemble,A_test), ...
    norm(Q_ensemble-Q_test,'fro')/test_norm];

% Frozen DMD also serves as operator persistence.
A_frozen = repmat(data.A(:,end),1,length(test_ends));

Q_frozen = ...
    fieldForecast(A_frozen,B_test_initial,spatial_modes);

frozen_difference = A_frozen-A_test;

frozen_metrics = [sqrt(mean(frozen_difference(:).^2)), ...
    spectrumRMSE(A_frozen,A_test), ...
    norm(Q_frozen-Q_test,'fro')/test_norm];

Q_persistence = ...
    Q(:,last_train_snapshot)*ones(1,length(test_ends));

persistence_error = ...
    norm(Q_persistence-Q_test,'fro')/test_norm;

% Diagnostic using actual future operators.
Q_actual = fieldForecast(A_test,B_test_initial,spatial_modes);

actual_operator_error = ...
    norm(Q_actual-Q_test,'fro')/test_norm;

test_seed_table = array2table([seeds(:),test_metrics], ...
    'VariableNames',{'seed','operator_RMSE', ...
    'spectrum_RMSE','relative_field_error'})

method = [
    "NNs: mean over seeds"
    "NN ensemble"
    "Frozen DMD"
    "Field persistence"
    "Actual operators: diagnostic"];

summary = [
    mean(test_metrics,1)
    ensemble_metrics
    frozen_metrics
    NaN,NaN,persistence_error
    0,0,actual_operator_error];

test_summary_table = table( ...
    method,summary(:,1),summary(:,2),summary(:,3), ...
    'VariableNames',{'method','operator_RMSE', ...
    'spectrum_RMSE','relative_field_error'})

std_relative_field_error = std(test_metrics(:,3))

worst_relative_field_error = max(test_metrics(:,3))

n_better_than_field_persistence = ...
    sum(test_metrics(:,3)<persistence_error)

figure

subplot(2,1,1)
semilogy(seeds,val_field,'o-')
xlabel('Random seed')
ylabel('Mean validation field error')
legend('w = 2','w = 5')
title('Window comparison uses validation only')

subplot(2,1,2)
semilogy(t_test,field_error_curves)
hold on

semilogy(t_test, ...
    sqrt(sum((Q_ensemble-Q_test).^2,1))./pointwise_norm, ...
    'b','LineWidth',2)

semilogy(t_test, ...
    sqrt(sum((Q_persistence-Q_test).^2,1))./pointwise_norm, ...
    'k--')

hold off
xlabel('Time')
ylabel('Relative test field error')
legend('Seed 1','Seed 2','Seed 3','Seed 4','Seed 5', ...
    'Ensemble','Field persistence')

figure

for i = 1:r
    for j = 1:r

        row = i+(j-1)*r;

        subplot(r,r,(i-1)*r+j)
        plot(t_test,[A_test(row,:);A_ensemble(row,:)]')

        xlabel('Window end time')
        ylabel(sprintf('Atilde(%d,%d)',i,j))
        legend('Reference','NN ensemble')

    end
end

save(results_file,'selected_w','selected_case', ...
    'ensemble_validation_metrics','test_seed_table', ...
    'test_summary_table','A_predictions','A_ensemble','A_test', ...
    'Q_ensemble','Q_test','B_test_initial','field_error_curves', ...
    't_test','test_history','-append');

fprintf('Saved networks and results in:\n%s\n',results_file);


function sequence = operatorSequence(B,w,end_snapshots,r)

    sequence = zeros(r*r,length(end_snapshots));

    for k = 1:length(end_snapshots)

        s = end_snapshots(k);

        X = B(:,s-w:s-1);
        X2 = B(:,s-w+1:s);

        [U,S,V] = svd(X,'econ');

        U = U(:,1:r);
        S = S(1:r,1:r);
        V = V(:,1:r);

        assert(S(r,r)>max(size(X))*eps(S(1,1)), ...
            'A DMD window lost rank.');

        A_local = U'*X2*V*inv(S);
        A = U*A_local*U';

        sequence(:,k) = A(:);

    end

end


function prediction = matrixStep(net,history,delta)

    m = length(delta);
    p = size(history,1)/m;

    scale = dlarray(delta,"CB");

    change_scale = ...
        dlarray(repmat(delta,p-1,1),"CB");

    changes = ...
        (history(m+1:end,:)-history(1:end-m,:))./change_scale;

    features = [history(end-m+1:end,:);changes];

    prediction = ...
        history(end-m+1:end,:)+scale.*forward(net,features);

end


function [loss,gradients] = ...
        matrixLoss(net,history,targets,horizon,delta,l2)

    m = length(delta);
    scale = dlarray(delta,"CB");

    loss = 0;

    for h = 1:horizon

        prediction = matrixStep(net,history,delta);

        rows = (h-1)*m+1:h*m;

        loss = loss ...
            + mean(((prediction-targets(rows,:))./scale).^2, ...
            'all')/horizon;

        history = [history(m+1:end,:);prediction];

    end

    for k = 1:height(net.Learnables)

        if strcmp(net.Learnables.Parameter{k},'Weights')

            loss = loss ...
                + 0.5*l2*sum(net.Learnables.Value{k}.^2,'all');

        end

    end

    gradients = dlgradient(loss,net.Learnables);

end


function prediction = ...
        forecastMatrices(models,history,horizon,data)

    m = length(data.mu);

    history = (history-data.mu)./data.sigma;
    history = history(:);

    prediction = zeros(m,horizon);

    for h = 1:horizon

        values = zeros(m,length(models));

        for j = 1:length(models)

            output = matrixStep( ...
                models{j},dlarray(history,"CB"),data.delta);

            values(:,j) = double(extractdata(output));

        end

        next = mean(values,2);

        prediction(:,h) = data.mu+data.sigma.*next;

        history = [history(m+1:end);next];

    end

end


function Q_prediction = fieldForecast(matrices,initial_B,P)

    r = length(initial_B);

    coefficients = zeros(r,size(matrices,2));
    previous = initial_B;

    for h = 1:size(matrices,2)

        previous = reshape(matrices(:,h),r,r)*previous;

        coefficients(:,h) = previous;

    end

    Q_prediction = P*coefficients;

end


function metrics = validateModels(models,data)

    errors = zeros(length(data.origins),3);

    for q = 1:length(data.origins)

        origin = data.origins(q);
        index = origin-data.first_end+1;

        history = data.A(:,index-data.p+1:index);

        prediction = forecastMatrices( ...
            models,history,data.last_snapshot-origin,data);

        difference = prediction-data.A(:,index+1:end);
        normalized = difference./data.sigma;

        Q_prediction = ...
            fieldForecast(prediction,data.B(:,origin),data.P);

        Q_reference = data.Q(:,origin+1:data.last_snapshot);

        errors(q,:) = [
            sqrt(mean(difference(:).^2)), ...
            sqrt(mean(normalized(:).^2)), ...
            norm(Q_prediction-Q_reference,'fro') ...
                /norm(Q_reference,'fro')];

    end

    metrics = mean(errors,1);
    metrics(~isfinite(metrics)) = Inf;

end


function value = spectrumRMSE(prediction,reference)

    if any(~isfinite(prediction(:)))
        value = Inf;
        return
    end

    total = 0;

    for h = 1:size(reference,2)

        a = eig(reshape(prediction(:,h),2,2));
        b = eig(reshape(reference(:,h),2,2));

        total = total ...
            + min(sum(abs(a-b).^2),sum(abs(a-flipud(b)).^2));

    end

    value = sqrt(total/(2*size(reference,2)));

end