clear; clc; close all;

source_file = 'kolmogorov_flow_04_nn_results.mat';
assert(isfile(source_file),'Run Kolmogorov Code 4 first.');

S = load(source_file,'A','B','V','scales','noise','targets','r','w','p', ...
    'width','seeds','n_fit','n_train','n_test','l2','history_noise', ...
    'logs','frozen_A','frozen_B','actual_B','dt','previously_explored_record');

A = S.A; B = S.B; V = S.V; scales = S.scales;
r = S.r; w = S.w; p = S.p; width = S.width;
seeds = S.seeds; noise = S.noise; targets = S.targets;
n_fit = S.n_fit; n_train = S.n_train; n_test = S.n_test;
l2 = S.l2; history_noise = S.history_noise;
previous_logs = S.logs;
frozen_A = S.frozen_A; frozen_B = S.frozen_B; actual_B = S.actual_B;
dt = S.dt; previously_explored_record = S.previously_explored_record;
clear S

sample_iterations = [0 1 10 20 40 80];
horizons = [1 5 10 20];
d = r*r;
H = size(V.A,2);
Z = (A-scales.mu)./scales.sigma;
val_targets = n_fit-w+1:size(A,2);
assert(H == 20 && isequal(reshape(V.A,d,[]),A(:,val_targets)));

% Clean observed histories for fitting and validation diagnostics.
D.fit_X = makeHistories(Z,targets,p);
D.val_X = makeHistories(Z,val_targets,p);
D.fit_A = A(:,targets);
D.val_A = A(:,val_targets);
D.fit_B0 = B(:,w+targets-1);
D.fit_B1 = B(:,w+targets);
D.val_B0 = B(:,w+val_targets-1);
D.val_B1 = B(:,w+val_targets);
assert(max(w+targets) <= n_fit);
assert(isequal(reshape(V.B,r,[]),D.val_B1));

% Recreate exactly the augmented fitting data from Code 4.
X_aug = [D.fit_X,D.fit_X+noise,D.fit_X-noise];
last_Z = X_aug(end-d+1:end,:);
target_change = (repmat(Z(:,targets),1,3)-last_Z)./scales.delta;
dlX = dlarray(makeFeatures(X_aug,scales.delta),"CB");
dlY = dlarray(target_change,"CB");
dlLast = dlarray(last_Z,"CB");
dlB0 = dlarray(repmat(D.fit_B0,1,3),"CB");
dlB1 = dlarray(repmat(D.fit_B1,1,3),"CB");

% One-step controls reset both history and flow state at each target.
[fit_previous,~] = oneStepMetrics(A(:,targets-1), ...
    D.fit_A,D.fit_B0,D.fit_B1,scales);
[val_previous,previous_states] = oneStepMetrics(A(:,val_targets-1), ...
    D.val_A,D.val_B0,D.val_B1,scales);
[fit_actual,~] = oneStepMetrics(D.fit_A, ...
    D.fit_A,D.fit_B0,D.fit_B1,scales);
[val_actual,actual_states] = oneStepMetrics(D.val_A, ...
    D.val_A,D.val_B0,D.val_B1,scales);

method = ["Previous operator";"Actual operators (diagnostic)"];
baseline_values = [fit_previous(1),val_previous(1), ...
    fit_previous(3),val_previous(3), ...
    fieldError(reshape(previous_states,r,H,[]),V,H); ...
    fit_actual(1),val_actual(1),fit_actual(3),val_actual(3), ...
    fieldError(reshape(actual_states,r,H,[]),V,H)];

one_step_baseline_table = array2table(baseline_values,'VariableNames', ...
    {'fit_operator_RMSE','val_operator_RMSE', ...
    'fit_error_B','val_error_B','val_error_Q'});
one_step_baseline_table = addvars(one_step_baseline_table,method,'Before',1)

baseline_values = zeros(length(horizons),5);
for h = 1:length(horizons)
    steps = horizons(h);
    baseline_values(h,:) = [steps,fieldError(frozen_B,V,steps), ...
        sqrt(sum(V.persistence_energy(:,1:steps,:),'all') ...
        /sum(V.field_energy(:,1:steps,:),'all')), ...
        fieldError(actual_B,V,steps), ...
        sqrt(sum(V.projection_energy(:,1:steps,:),'all') ...
        /sum(V.field_energy(:,1:steps,:),'all'))];
end
baseline_horizon_table = array2table(baseline_values,'VariableNames', ...
    {'steps','frozen_error_Q','persistence_error_Q', ...
    'actual_operator_error_Q','projection_error_Q'});

n_seeds = length(seeds);
n_checkpoints = length(sample_iterations);
n_horizons = length(horizons);
models = cell(n_seeds,n_checkpoints);
forecasts = cell(n_seeds,n_checkpoints);
completed = false(n_seeds,n_checkpoints);
one_step_data = NaN(n_seeds*n_checkpoints,11);
rollout_data = NaN(n_seeds*n_checkpoints*n_horizons,11);
reproduction_difference = NaN(n_seeds,n_checkpoints);
first_step_difference = NaN(n_seeds,n_checkpoints);

results_file = 'kolmogorov_flow_05_nn_diagnostic_results.mat';

disp('Same training setup as Code 4. No test data and no model selection.');
disp('Saving fixed trained checkpoints, even when their forecasts worsen.');

for j = 1:n_seeds

    rng(seeds(j));
    layers = [
        featureInputLayer(d*p,Normalization="none")
        fullyConnectedLayer(width)
        tanhLayer
        fullyConnectedLayer(d,WeightsInitializer="zeros", ...
            BiasInitializer="zeros")];

    net = dlupdate(@double,dlnetwork(layers));
    state = lbfgsState(HistorySize=20);
    loss_function = @(model) dlfeval(@modelLoss,model, ...
        dlX,dlY,dlLast,dlB0,dlB1,scales,l2);
    last_iteration = 0;
    stopped = false;

    fprintf('Diagnostic training: seed %d of %d...\n',seeds(j),n_seeds);

    for c = 1:n_checkpoints

        requested_iteration = sample_iterations(c);

        for iteration = last_iteration+1:requested_iteration
            [net,state] = lbfgsupdate(net,loss_function,state, ...
                LineSearchMethod="strong-wolfe", ...
                MaxNumLineSearchIterations=40,NumLossFunctionOutputs=2);

            values = [scalarValue(state.Loss), ...
                scalarValue(state.GradientsNorm),scalarValue(state.StepNorm)];

            if any(~isfinite(values))
                stopped = true;
                break
            end
            last_iteration = iteration;
            stopped = string(state.LineSearchStatus) == "failed" ...
                || values(2) < 1e-9 || values(3) < 1e-12;
            if stopped
                break
            end
        end

        if last_iteration ~= requested_iteration
            fprintf('  Solver stopped before checkpoint %d.\n',requested_iteration);
            break
        end

        % One-step predictions use observed histories and observed flow states.
        fit_A = predictOperators(net,D.fit_X,scales);
        observed_A = predictOperators(net,D.val_X,scales);
        [fit_stats,~] = oneStepMetrics(fit_A, ...
            D.fit_A,D.fit_B0,D.fit_B1,scales);
        [val_stats,reset_states] = oneStepMetrics(observed_A, ...
            D.val_A,D.val_B0,D.val_B1,scales);

        observed_A = reshape(observed_A,d,H,[]);
        reset_states = reshape(reset_states,r,H,[]);

        % Observed operator histories, but recursively propagated flow.
        observed_states = advanceStates(observed_A,V.initial);

        % Both operator histories and flow states evolve autonomously.
        [recursive_A,recursive_B] = forecastModel(net,V,scales);

        first_A = recursive_A(:,1,:);
        first_B = recursive_B(:,1,:);
        reference_A = observed_A(:,1,:);
        reference_B = reset_states(:,1,:);
        first_step_difference(j,c) = max( ...
            norm(first_A(:)-reference_A(:))/max(1,norm(reference_A(:))), ...
            norm(first_B(:)-reference_B(:))/max(1,norm(reference_B(:))));
        assert(~isfinite(first_step_difference(j,c)) ...
            || first_step_difference(j,c) < 1e-9, ...
            'The first-step predictions disagree: check the indexing.');

        row = (j-1)*n_checkpoints+c;
        one_step_data(row,:) = [seeds(j),requested_iteration, ...
            fit_stats(1),val_stats(1),fit_stats(2),val_stats(2), ...
            fit_stats(3),val_stats(3),fieldError(reset_states,V,H), ...
            fit_stats(4),val_stats(4)];

        for h = 1:n_horizons
            steps = horizons(h);
            selected = (row-1)*n_horizons+h;
            rollout_data(selected,:) = [seeds(j),requested_iteration,steps, ...
                operatorError(observed_A,V.A,steps), ...
                operatorError(recursive_A,V.A,steps), ...
                coefficientError(reset_states,V.B,steps), ...
                coefficientError(observed_states,V.B,steps), ...
                coefficientError(recursive_B,V.B,steps), ...
                fieldError(reset_states,V,steps), ...
                fieldError(observed_states,V,steps), ...
                fieldError(recursive_B,V,steps)];
        end

        % Compare this replay with the corresponding entries in Code 4.
        old = previous_logs{j};
        match = find(old(:,1) == requested_iteration,1);
        if ~isempty(match)
            difference = (recursive_A-V.A) ...
                ./reshape(scales.sigma.*scales.delta,[],1,1);
            state_difference = recursive_B-V.B;
            score = mean(difference.^2,'all') ...
                +mean(state_difference.^2,'all')/scales.field;
            current = [score,fieldError(recursive_B,V,H)];
            previous = old(match,3:4);
            if any(isfinite(current) ~= isfinite(previous))
                reproduction_difference(j,c) = Inf;
            else
                finite = isfinite(current) & isfinite(previous);
                reproduction_difference(j,c) = 0;
                if any(finite)
                    reproduction_difference(j,c) = max(abs( ...
                        current(finite)-previous(finite)) ...
                        ./max(1,abs(previous(finite))));
                end
            end
        end

        models{j,c} = net;
        forecasts{j,c} = struct('observed_A',observed_A, ...
            'reset_states',reset_states,'observed_states',observed_states, ...
            'recursive_A',recursive_A,'recursive_B',recursive_B);
        completed(j,c) = true;

        fprintf('  Iteration %d: fit B %.4g, validation B %.4g, rollout Q %.4g\n', ...
            requested_iteration,fit_stats(3),val_stats(3), ...
            fieldError(recursive_B,V,H));

        if stopped
            break
        end
    end

    save(results_file,'source_file','models','forecasts','completed', ...
        'one_step_data','rollout_data','sample_iterations','horizons', ...
        'reproduction_difference','first_step_difference', ...
        'one_step_baseline_table','baseline_horizon_table', ...
        'r','w','p','width','seeds','scales','V','D','l2','history_noise', ...
        'noise','n_fit','n_train','n_test','dt', ...
        'previously_explored_record','-v7.3');
end

one_step_names = {'seed','iteration','fit_operator_RMSE','val_operator_RMSE', ...
    'fit_scaled_operator_RMSE','val_scaled_operator_RMSE', ...
    'fit_error_B','val_error_B','val_error_Q','fit_data_loss','val_data_loss'};
rollout_names = {'seed','iteration','steps','observed_operator_RMSE', ...
    'recursive_operator_RMSE','reset_state_error_B','observed_history_error_B', ...
    'recursive_error_B','reset_state_error_Q','observed_history_error_Q', ...
    'recursive_error_Q'};

one_step_data = one_step_data(~isnan(one_step_data(:,1)),:);
rollout_data = rollout_data(~isnan(rollout_data(:,1)),:);
one_step_table = array2table(one_step_data,'VariableNames',one_step_names);
rollout_table = array2table(rollout_data,'VariableNames',rollout_names);

summary = NaN(n_checkpoints,11);
for c = 1:n_checkpoints
    rows = one_step_data(:,2) == sample_iterations(c);
    summary(c,1:2) = [sample_iterations(c),sum(rows)];
    if any(rows)
        summary(c,3:end) = mean(one_step_data(rows,3:end),1);
    end
end
one_step_summary_table = array2table(summary,'VariableNames', ...
    [{'iteration','n_seeds'},one_step_names(3:end)])

last_checkpoint_iteration = max(one_step_table.iteration)
summary = NaN(n_horizons,10);
for h = 1:n_horizons
    rows = rollout_data(:,2) == last_checkpoint_iteration ...
        & rollout_data(:,3) == horizons(h);
    summary(h,:) = [horizons(h),sum(rows),mean(rollout_data(rows,4:end),1)];
end
latest_horizon_table = array2table(summary,'VariableNames', ...
    [{'steps','n_seeds'},rollout_names(4:end)])

baseline_horizon_table

max_first_step_relative_difference = max(first_step_difference(:),[],'omitnan')
max_previous_run_relative_difference = max(reproduction_difference(:),[],'omitnan')

save(results_file,'one_step_table','rollout_table','one_step_summary_table', ...
    'latest_horizon_table','last_checkpoint_iteration', ...
    'max_first_step_relative_difference', ...
    'max_previous_run_relative_difference','-append');

disp('Results saved. Creating MATLAB plots...');

figure
subplot(2,1,1)
plot(one_step_summary_table.iteration, ...
    [one_step_summary_table.fit_data_loss, ...
    one_step_summary_table.val_data_loss],'o-')
xlabel('Training iteration')
ylabel('Clean one-step operator + flow loss')
legend('Fitting','Validation')

subplot(2,1,2)
plot(one_step_summary_table.iteration, ...
    [one_step_summary_table.fit_error_B,one_step_summary_table.val_error_B],'o-')
xlabel('Training iteration')
ylabel('Relative one-step coefficient error')
legend('Fitting','Validation')

figure
plot(horizons,[latest_horizon_table.reset_state_error_B, ...
    latest_horizon_table.observed_history_error_B, ...
    latest_horizon_table.recursive_error_B],'o-')
xlabel('Forecast steps')
ylabel('Relative coefficient error')
legend('Observed history and state','Observed history, recursive state', ...
    'Recursive history and state')
title(sprintf('Fixed iteration %d: mean over saved seeds',last_checkpoint_iteration))

figure
plot(horizons,[latest_horizon_table.recursive_error_Q, ...
    baseline_horizon_table.frozen_error_Q, ...
    baseline_horizon_table.persistence_error_Q, ...
    baseline_horizon_table.actual_operator_error_Q],'o-')
xlabel('Forecast steps')
ylabel('Relative field error')
legend('Trained NN mean','Frozen DMD','Field persistence', ...
    'Actual operators (diagnostic)')

disp('Code 5 finished. Diagnostic checkpoints only; no test evaluation.');


function X = makeHistories(Z,targets,p)
    X = zeros(size(Z,1)*p,length(targets));
    for j = 1:length(targets)
        history = Z(:,targets(j)-p:targets(j)-1);
        X(:,j) = history(:);
    end
end


function features = makeFeatures(history,delta)
    d = length(delta);
    p = size(history,1)/d;
    changes = (history(d+1:end,:)-history(1:end-d,:)) ...
        ./repmat(delta,p-1,1);
    features = [history(end-d+1:end,:);changes];
end


function states = applyOperators(A,previous)
    if isa(A,'dlarray')
        A = stripdims(A);
        previous = stripdims(previous);
    end
    r = size(previous,1);
    states = reshape(sum(reshape(A,r,r,[]) ...
        .*reshape(previous,1,r,[]),2),r,[]);
end


function [loss,gradients] = modelLoss(net,X,Y,last_Z,B0,B1,scales,l2)
    changes = forward(net,X);
    loss = mean((changes-Y).^2,'all');
    mu = dlarray(scales.mu,"CB");
    sigma = dlarray(scales.sigma,"CB");
    delta = dlarray(scales.delta,"CB");
    A = mu+sigma.*(last_Z+delta.*changes);
    predicted_B = applyOperators(A,B0);
    loss = loss+mean((predicted_B-stripdims(B1)).^2,'all')/scales.field;
    for k = 1:height(net.Learnables)
        if strcmp(net.Learnables.Parameter{k},'Weights')
            loss = loss+0.5*l2*sum(net.Learnables.Value{k}.^2,'all');
        end
    end
    gradients = dlgradient(loss,net.Learnables);
end


function [A,next_Z] = predictOperators(net,history,scales)
    features = dlarray(makeFeatures(history,scales.delta),"CB");
    changes = double(extractdata(forward(net,features)));
    d = length(scales.mu);
    next_Z = history(end-d+1:end,:)+scales.delta.*changes;
    A = scales.mu+scales.sigma.*next_Z;
end


function [statistics,states] = oneStepMetrics(A,reference,B0,B1,scales)
    states = applyOperators(A,B0);
    difference = A-reference;
    scaled = difference./(scales.sigma.*scales.delta);
    statistics = [sqrt(mean(difference.^2,'all')), ...
        sqrt(mean(scaled.^2,'all')),norm(states-B1,'fro')/norm(B1,'fro'), ...
        mean(scaled.^2,'all')+mean((states-B1).^2,'all')/scales.field];
    statistics(~isfinite(statistics)) = Inf;
end


function [operators,states] = forecastModel(net,V,scales)
    history = V.history;
    state = V.initial;
    d = length(scales.mu);
    r = size(state,1);
    n = size(state,2);
    H = size(V.A,2);
    operators = NaN(d,H,n);
    states = NaN(r,H,n);
    for h = 1:H
        [A,next_Z] = predictOperators(net,history,scales);
        state = applyOperators(A,state);
        if any(~isfinite(A(:))) || any(~isfinite(state(:)))
            return
        end
        operators(:,h,:) = reshape(A,d,1,n);
        states(:,h,:) = reshape(state,r,1,n);
        history = [history(d+1:end,:);next_Z];
    end
end


function states = advanceStates(operators,state)
    r = size(state,1);
    n = size(state,2);
    H = size(operators,2);
    states = zeros(r,H,n);
    for h = 1:H
        state = applyOperators(reshape(operators(:,h,:),r*r,n),state);
        states(:,h,:) = reshape(state,r,1,n);
    end
end


function value = operatorError(prediction,reference,steps)
    difference = prediction(:,1:steps,:)-reference(:,1:steps,:);
    value = sqrt(mean(difference.^2,'all'));
    if ~isfinite(value), value = Inf; end
end


function value = coefficientError(prediction,reference,steps)
    difference = prediction(:,1:steps,:)-reference(:,1:steps,:);
    value = sqrt(sum(difference.^2,'all')/sum(reference(:,1:steps,:).^2,'all'));
    if ~isfinite(value), value = Inf; end
end


function value = fieldError(states,V,steps)
    difference = states(:,1:steps,:)-V.B(:,1:steps,:);
    value = sqrt((sum(difference.^2,'all') ...
        +sum(V.projection_energy(:,1:steps,:),'all')) ...
        /sum(V.field_energy(:,1:steps,:),'all'));
    if ~isfinite(value), value = Inf; end
end


function value = scalarValue(value)
    if isa(value,'dlarray'), value = extractdata(value); end
    value = double(value);
end