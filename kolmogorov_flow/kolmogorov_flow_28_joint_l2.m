clear; clc; close all;

source_file = 'kolmogorov_flow_27_joint_validation_results.mat';
assert(isfile(source_file),'Run Kolmogorov Code 27 first.');

S = load(source_file,'D','V','scales','origins','r','w','p','width', ...
    'n_fit','n_train','seeds','sample_iterations','H','horizons', ...
    'parameter_count','models','forecasts','completed','log_values', ...
    'statuses','baseline_table','reference_spectra');

assert(all(S.completed(:)));
D = S.D; V = S.V; scales = S.scales;
origins = S.origins(:);
r = S.r; w = S.w; p = S.p; width = S.width;
n_fit = S.n_fit; n_train = S.n_train;
seeds = S.seeds(:);
sample_iterations = S.sample_iterations(:)';
H = S.H; horizons = S.horizons;
parameter_count = S.parameter_count;
reference_spectra = S.reference_spectra;
control_models = S.models;
control_forecasts = S.forecasts;
control_log = S.log_values;
control_statuses = S.statuses;

metric_names = {'operator_RMSE','scaled_operator_RMSE', ...
    'relative_operator_error','spectrum_RMSE','error_B'};
saved_baseline = S.baseline_table{:,metric_names};
clear S

% Fix this grid before evaluating any new regularized model.
lambda_values = [0 1e-4 1e-2 1];
n_strengths = length(lambda_values);
n_seeds = length(seeds);
n_checkpoints = length(sample_iterations);
n_origins = length(origins);
d = r*r;
protocol_names = ["Observed one-step";"Autonomous 20"];
initial_models = control_models(:,1);

assert(sample_iterations(1) == 0 && all(diff(sample_iterations) > 0));
assert(r == 18 && p == 5 && width == 64 && H == 20);
assert(parameter_count == (d*p+1)*width+(width+1)*d);
assert(size(D.fit_A,2) == n_fit-w-p);
assert(isequal(reshape(V.A,d,[]),D.val_A));
assert(isequal(reshape(V.B,r,[]),D.val_B1));
assert(isequal(reshape((1:H)'+origins',1,[]), ...
    n_fit+(1:size(D.val_A,2))));
assert(all(origins+H <= n_train));

first_columns = 1:H:size(D.val_A,2);
assert(relativeDifference(V.history,D.val_X(:,first_columns)) < 1e-12);
assert(relativeDifference(V.initial,D.val_B0(:,first_columns)) < 1e-12);
dlHistories = dlarray(D.fit_X);
dlTargets = dlarray((D.fit_A-scales.mu)./scales.sigma);
observed = struct('A',D.val_A,'B',D.val_B1);

previous_A = scales.mu+scales.sigma.*D.val_X(end-d+1:end,:);
previous_B = applyOperators(previous_A,D.val_B0);
last_A = scales.mu+scales.sigma.*V.history(end-d+1:end,:);
frozen_A = repmat(reshape(last_A,d,1,n_origins),1,H,1);
frozen_B = advanceStates(frozen_A,V.initial);
actual_B = advanceStates(V.A,V.initial);
persistent_B = repmat(reshape(V.initial,r,1,n_origins),1,H,1);

baseline_metrics = [ ...
    fitMetrics(previous_A,previous_B,observed,scales,reference_spectra); ...
    fitMetrics(frozen_A,frozen_B,V,scales,reference_spectra)];
max_saved_baseline_difference = max(abs( ...
    baseline_metrics(:)-saved_baseline(:)));
assert(max_saved_baseline_difference < 1e-8);

baseline_table = array2table(baseline_metrics,'VariableNames',metric_names);
baseline_table = addvars(baseline_table,protocol_names,'Before',1, ...
    'NewVariableNames','protocol');
baseline_table.persistence_error_B = [ ...
    relativeError(D.val_B0,D.val_B1);relativeError(persistent_B,V.B)];
baseline_table.actual_operator_error_B = [ ...
    relativeError(applyOperators(D.val_A,D.val_B0),D.val_B1); ...
    relativeError(actual_B,V.B)];
baseline_table

lambda_grid = lambda_values'
parameter_count
n_fitting_examples = size(D.fit_A,2)
n_validation_predictions = size(D.val_A,2)
disp('Lambda zero reuses the saved Code 27 checkpoints.');
disp('Positive penalties start from the same untrained weights.');
disp('Loss = scaled operator MSE + lambda/2 * (sum(W.^2)+sum(V.^2)).');
disp('Biases are not penalized. No flow loss, moments, or augmentation.');
disp('Each seed selects a checkpoint using 20-step validation spectrum RMSE.');
disp('Mean spectrum error across all five seeds selects one shared lambda.');
disp('Budget zero remains the frozen-operator candidate.');
disp('Validation only. No test snapshots are loaded.');

regularized_gradient_relative_error = checkRegularizedGradient( ...
    initial_models{1},dlHistories,dlTargets,scales.delta,lambda_values(end))

best_indices = zeros(n_strengths,n_seeds);
best_scores = Inf(n_strengths,n_seeds);
best_log_rows = zeros(n_strengths,n_seeds,2);
best_models = cell(n_strengths,n_seeds);
best_forecasts = cell(n_strengths,n_seeds,2);
completed = false(n_strengths,n_seeds);
log_values = zeros(0,16);
statuses = strings(0,1);
checkpoint_files = strings(n_strengths,1);
checkpoint_files(1) = source_file;
max_baseline_difference = 0;
max_objective_difference = 0;
max_first_step_difference = 0;
max_control_fit_difference = 0;
max_control_forecast_difference = 0;
results_file = 'kolmogorov_flow_28_joint_l2_results.mat';

for a = 1:n_strengths

    lambda = lambda_values(a);
    models = cell(n_seeds,n_checkpoints);
    forecasts = cell(n_seeds,n_checkpoints,2);

    if a > 1
        checkpoint_files(a) = sprintf( ...
            'kolmogorov_flow_28_l2_case_%02d.mat',a);
    end

    for j = 1:n_seeds

        parameters = initial_models{j};
        assert(parameterCount(parameters) == parameter_count);
        iteration = 0;
        stopped = false;
        reason = "active";

        if a > 1
            state = lbfgsState(HistorySize=20);
            loss_function = @(P) dlfeval(@regularizedLoss,P, ...
                dlHistories,dlTargets,scales.delta,lambda);
            fprintf('Training lambda %.4g, seed %d of %d...\n', ...
                lambda,j,n_seeds);
        else
            fprintf('Reusing lambda zero, seed %d of %d...\n',j,n_seeds);
        end

        for c = 1:n_checkpoints

            budget = sample_iterations(c);

            if a == 1
                rows = find(control_log(:,1) == seeds(j) ...
                    & control_log(:,2) == budget);
                assert(numel(rows) == 2);
                [~,order] = sort(control_log(rows,7));
                rows = rows(order);
                cached = control_log(rows,:);
                assert(isequal(cached(:,7),[1;2]));

                parameters = control_models{j,c};
                iteration = cached(1,3);
                objective = cached(1,4);
                gradient_norm = cached(1,5);
                status = control_statuses(rows(1));
                metrics = cached(:,8:12);
                F = control_forecasts{j,c,1};
                G = control_forecasts{j,c,2};
                val_A = F.operators; val_B = F.states;
                rollout_A = G.operators; rollout_B = G.states;
            else
                while iteration < budget && ~stopped

                    [candidate,state] = lbfgsupdate( ...
                        parameters,loss_function,state, ...
                        LineSearchMethod="strong-wolfe", ...
                        MaxNumLineSearchIterations=40,NumLossFunctionOutputs=2);

                    diagnostics = [scalarValue(state.Loss), ...
                        scalarValue(state.GradientsNorm), ...
                        scalarValue(state.StepNorm)];

                    if any(~isfinite(diagnostics))
                        stopped = true;
                        reason = "nonfinite solver result";
                        break
                    end

                    if string(state.LineSearchStatus) == "failed"
                        stopped = true;
                        reason = "line search failed";
                        break
                    end

                    parameters = candidate;
                    iteration = iteration+1;

                    if diagnostics(2) < 1e-9
                        stopped = true;
                        reason = "solver small gradient";
                    elseif diagnostics(3) < 1e-12
                        stopped = true;
                        reason = "solver small step";
                    end

                    if mod(iteration,50) == 0
                        fprintf('  Completed %d updates.\n',iteration);
                    end
                end

                [loss,gradients] = loss_function(parameters);
                objective = scalarValue(loss);
                gradient_norm = parameterNorm(gradients);
                status = reason;
                if ~stopped
                    status = "budget reached";
                end

                val_A = predictJoint(parameters,D.val_X,scales);
                val_B = applyOperators(val_A,D.val_B0);
                [rollout_A,rollout_B] = forecastJoint(parameters,V,scales);
                metrics = [ ...
                    fitMetrics(val_A,val_B,observed,scales,reference_spectra); ...
                    fitMetrics(rollout_A,rollout_B,V,scales,reference_spectra)];
            end

            fit_A = predictJoint(parameters,D.fit_X,scales);
            fit_relative = relativeError(fit_A,D.fit_A);
            data_loss = rmsValue( ...
                (fit_A-D.fit_A)./(scales.sigma.*scales.delta))^2;
            penalty = scalarValue(weightPenalty(parameters,lambda));
            max_objective_difference = max(max_objective_difference, ...
                relativeDifference(data_loss+penalty,objective));
            assert(max_objective_difference < 1e-8);

            if a == 1
                max_control_fit_difference = max(max_control_fit_difference, ...
                    relativeDifference(fit_relative,cached(1,6)));
                assert(max_control_fit_difference < 1e-8);
            end

            difference = max( ...
                relativeDifference(rollout_A(:,1,:),val_A(:,first_columns)), ...
                relativeDifference(rollout_B(:,1,:),val_B(:,first_columns)));
            max_first_step_difference = max(max_first_step_difference,difference);
            assert(max_first_step_difference < 1e-8);

            if budget == 0
                max_baseline_difference = max(max_baseline_difference, ...
                    max(abs(metrics(:)-baseline_metrics(:))));
                assert(max_baseline_difference < 1e-8);
            end

            models{j,c} = parameters;
            forecasts{j,c,1} = struct('operators',val_A,'states',val_B);
            forecasts{j,c,2} = struct('operators',rollout_A,'states',rollout_B);

            for protocol = 1:2
                log_values(end+1,:) = [a,lambda,seeds(j),budget, ...
                    iteration,objective,data_loss,penalty,gradient_norm, ...
                    fit_relative,protocol,metrics(protocol,:)];
                statuses(end+1,1) = status;
            end

            if metrics(2,4) < best_scores(a,j)
                best_scores(a,j) = metrics(2,4);
                best_indices(a,j) = c;
                best_log_rows(a,j,:) = reshape( ...
                    size(log_values,1)+[-1 0],1,1,2);
                best_models{a,j} = parameters;
                best_forecasts{a,j,1} = forecasts{j,c,1};
                best_forecasts{a,j,2} = forecasts{j,c,2};
            end

            fprintf(['  Lambda %.4g, budget %d, updates %d: ' ...
                'data loss %.4g, penalty %.4g, validation spectrum %.4g\n'], ...
                lambda,budget,iteration,data_loss,penalty,metrics(2,4));
        end

        assert(best_indices(a,j) >= 1);
        completed(a,j) = true;

        if a > 1
            save(checkpoint_files(a),'source_file','lambda','seeds', ...
                'sample_iterations','models','forecasts','r','w','p', ...
                'width','parameter_count','log_values','statuses', ...
                'completed','-v7.3');
        end
    end

    % Verify the selected cached control against its actual weights.
    if a == 1
        for j = 1:n_seeds
            P = best_models{a,j};
            A = predictJoint(P,D.val_X,scales);
            B = applyOperators(A,D.val_B0);
            [RA,RB] = forecastJoint(P,V,scales);
            F = best_forecasts{a,j,1};
            G = best_forecasts{a,j,2};
            difference = max([ ...
                relativeDifference(A,F.operators), ...
                relativeDifference(B,F.states), ...
                relativeDifference(RA,G.operators), ...
                relativeDifference(RB,G.states)]);
            max_control_forecast_difference = max( ...
                max_control_forecast_difference,difference);
        end
        assert(max_control_forecast_difference < 1e-8);
    end

    fprintf('Finished lambda %.4g: mean selected spectrum RMSE %.6g.\n', ...
        lambda,mean(best_scores(a,:)));

    save(results_file,'source_file','D','V','scales','origins', ...
        'r','w','p','width','n_fit','n_train','seeds','sample_iterations', ...
        'H','horizons','parameter_count','lambda_values','checkpoint_files', ...
        'baseline_table','reference_spectra','best_indices','best_scores', ...
        'best_log_rows','best_models','best_forecasts','completed', ...
        'log_values','statuses','regularized_gradient_relative_error', ...
        'max_saved_baseline_difference','max_baseline_difference', ...
        'max_objective_difference','max_first_step_difference', ...
        'max_control_fit_difference','max_control_forecast_difference','-v7.3');
end

assert(all(completed(:)));
assert(all(best_scores(:) <= baseline_metrics(2,4)+1e-12));

checkpoint_table = array2table(log_values,'VariableNames', ...
    {'strength_index','lambda','seed','iteration_budget','actual_iteration', ...
    'total_objective','data_loss','weight_penalty','gradient_norm', ...
    'fit_relative_operator_error','protocol_index','operator_RMSE', ...
    'scaled_operator_RMSE','relative_operator_error','spectrum_RMSE','error_B'});
checkpoint_table.protocol = protocol_names(log_values(:,11));
checkpoint_table.status = statuses;

strength_values = zeros(n_strengths,9);
for a = 1:n_strengths
    rows = reshape(best_log_rows(a,:,:),n_seeds,2);
    one = log_values(rows(:,1),:);
    recursive = log_values(rows(:,2),:);
    strength_values(a,:) = [lambda_values(a),mean(one(:,10)), ...
        mean(one(:,15)),mean(recursive(:,15)),std(recursive(:,15)), ...
        mean(recursive(:,16)),max(recursive(:,15)), ...
        sum(recursive(:,15) < baseline_metrics(2,4)-1e-12), ...
        sum(recursive(:,5) > 0)];
end

strength_table = array2table(strength_values,'VariableNames', ...
    {'lambda','fit_relative_operator_error','one_step_spectrum_RMSE', ...
    'autonomous_spectrum_RMSE','std_autonomous_spectrum_RMSE', ...
    'autonomous_error_B','worst_autonomous_spectrum_RMSE', ...
    'n_better_frozen_spectrum','n_trained_checkpoints'});
strength_table

% MIN keeps the first entry in a tie, so lambda zero is preferred.
[~,selected_strength] = min(strength_values(:,4));
selected_lambda = lambda_values(selected_strength)
selected_rows = sort(reshape(best_log_rows(selected_strength,:,:),[],1));
selected_seed_table = checkpoint_table(selected_rows, ...
    {'lambda','seed','protocol','iteration_budget','actual_iteration', ...
    'status','data_loss','weight_penalty','gradient_norm', ...
    'fit_relative_operator_error','relative_operator_error', ...
    'spectrum_RMSE','error_B'});
selected_seed_table
n_trained_checkpoints = strength_values(selected_strength,9)

selected_models = reshape(best_models(selected_strength,:),n_seeds,1);
selected_forecasts = reshape( ...
    best_forecasts(selected_strength,:,:),n_seeds,2);
ensemble_A = cell(2,1);
ensemble_B = cell(2,1);
summary_values = zeros(0,7);
methods = strings(0,1);
protocols = strings(0,1);

for protocol = 1:2
    rows = selected_rows(log_values(selected_rows,11) == protocol);
    metrics = log_values(rows,12:16);
    assert(size(metrics,1) == n_seeds);
    A = zeros(size(selected_forecasts{1,protocol}.operators));
    for j = 1:n_seeds
        A = A+selected_forecasts{j,protocol}.operators/n_seeds;
    end

    if protocol == 1
        B = applyOperators(A,D.val_B0);
        ensemble = fitMetrics(A,B,observed,scales,reference_spectra);
    else
        B = advanceStates(A,V.initial);
        ensemble = fitMetrics(A,B,V,scales,reference_spectra);
    end
    ensemble_A{protocol} = A;
    ensemble_B{protocol} = B;

    summary_values = [summary_values; ...
        mean(metrics,1),std(metrics(:,4)),std(metrics(:,5)); ...
        ensemble,NaN,NaN;baseline_metrics(protocol,:),NaN,NaN];
    methods = [methods;"Selected checkpoint mean"; ...
        "Operator ensemble";"Previous/frozen operator"];
    protocols = [protocols;repmat(protocol_names(protocol),3,1)];
end

validation_summary_table = array2table(summary_values, ...
    'VariableNames',[metric_names,{'std_spectrum_RMSE','std_error_B'}]);
validation_summary_table = addvars(validation_summary_table, ...
    methods,protocols,'Before',1,'NewVariableNames',{'method','protocol'});
validation_summary_table

horizon_values = zeros(length(horizons),11);
for h = 1:length(horizons)
    steps = horizons(h);
    C = struct('A',V.A(:,1:steps,:),'B',V.B(:,1:steps,:));
    reference = reference_spectra(:,1:steps,:);
    per_seed = zeros(n_seeds,5);
    for j = 1:n_seeds
        F = selected_forecasts{j,2};
        per_seed(j,:) = fitMetrics(F.operators(:,1:steps,:), ...
            F.states(:,1:steps,:),C,scales,reference);
    end
    ensemble = fitMetrics(ensemble_A{2}(:,1:steps,:), ...
        ensemble_B{2}(:,1:steps,:),C,scales,reference);
    frozen = fitMetrics(frozen_A(:,1:steps,:),frozen_B(:,1:steps,:), ...
        C,scales,reference);
    horizon_values(h,:) = [steps,mean(per_seed(:,4)), ...
        std(per_seed(:,4)),ensemble(4),frozen(4),mean(per_seed(:,5)), ...
        ensemble(5),frozen(5),relativeError(persistent_B(:,1:steps,:),C.B), ...
        relativeError(actual_B(:,1:steps,:),C.B), ...
        sum(per_seed(:,4) < frozen(4)-1e-12)];
end

horizon_table = array2table(horizon_values,'VariableNames', ...
    {'steps','mean_spectrum_RMSE','std_spectrum_RMSE', ...
    'ensemble_spectrum_RMSE','frozen_spectrum_RMSE','mean_error_B', ...
    'ensemble_error_B','frozen_error_B','persistence_error_B', ...
    'actual_operator_error_B','n_better_spectrum'});
horizon_table

learning_values = zeros(0,5);
for a = 1:n_strengths
    for c = 1:n_checkpoints
        rows = log_values(:,1) == a ...
            & log_values(:,4) == sample_iterations(c);
        one = log_values(rows & log_values(:,11) == 1,:);
        recursive = log_values(rows & log_values(:,11) == 2,:);
        assert(size(one,1) == n_seeds && size(recursive,1) == n_seeds);
        learning_values(end+1,:) = [lambda_values(a),sample_iterations(c), ...
            mean(one(:,10)),mean(one(:,15)),mean(recursive(:,15))];
    end
end

learning_summary_table = array2table(learning_values,'VariableNames', ...
    {'lambda','iteration_budget','fit_relative_operator_error', ...
    'one_step_spectrum_RMSE','autonomous_spectrum_RMSE'});
final_budget_table = learning_summary_table( ...
    learning_summary_table.iteration_budget == sample_iterations(end),:)

max_saved_baseline_difference
max_baseline_difference
max_objective_difference
max_first_step_difference
max_control_fit_difference
max_control_forecast_difference

save(results_file,'checkpoint_table','strength_table','selected_strength', ...
    'selected_lambda','selected_seed_table','n_trained_checkpoints', ...
    'selected_models','selected_forecasts','validation_summary_table', ...
    'ensemble_A','ensemble_B','horizon_table','learning_summary_table', ...
    'final_budget_table','-append');

disp('Results saved. Creating MATLAB plots...');
labels = compose('lambda = %g',lambda_values(:));

figure
subplot(2,1,1)
hold on
for a = 1:n_strengths
    rows = learning_values(:,1) == lambda_values(a);
    semilogy(sample_iterations,max(learning_values(rows,3),eps),'o-')
end
hold off
set(gca,'YScale','log')
xlabel('Iteration budget')
ylabel('Mean fitting operator error')
legend(labels,'Location','best')

subplot(2,1,2)
hold on
for a = 1:n_strengths
    rows = learning_values(:,1) == lambda_values(a);
    plot(sample_iterations,learning_values(rows,5),'o-')
end
plot([sample_iterations(1),sample_iterations(end)], ...
    repmat(baseline_metrics(2,4),1,2),'k--')
hold off
xlabel('Iteration budget')
ylabel('20-step validation spectrum RMSE')
legend([labels;"Frozen DMD"],'Location','best')

figure
subplot(2,1,1)
errorbar(horizons,horizon_values(:,2),horizon_values(:,3),'o-')
hold on
plot(horizons,horizon_values(:,4:5),'o-')
hold off
xlabel('Forecast steps')
ylabel('Autonomous spectrum RMSE')
legend('Selected mean and seed SD','Ensemble','Frozen DMD','Location','best')

subplot(2,1,2)
plot(horizons,horizon_values(:,6:10),'o-')
xlabel('Forecast steps')
ylabel('Relative reduced-flow error B')
legend('Selected mean','Ensemble','Frozen DMD','Persistence', ...
    'Actual operators (diagnostic)','Location','best')

disp('Code 28 finished. Fixed L2 grid; validation selection only.');
disp('A selected budget of zero is the frozen baseline.');
disp('Ensemble: average separate operator forecasts, then propagate B.');
disp('Validation scores were used to select checkpoints and lambda.');
disp('error_B measures reduced POD coefficients, not full fields.');
disp('No test snapshots were loaded or evaluated.');


function [loss,gradients] = regularizedLoss(P,histories,targets,delta,lambda)
    loss = regularizedObjective(P,histories,targets,delta,lambda);
    gradients = dlgradient(loss,P);
end


function loss = regularizedObjective(P,histories,targets,delta,lambda)
    loss = jointObjective(P,histories,targets,delta)+weightPenalty(P,lambda);
end


function penalty = weightPenalty(P,lambda)
    penalty = lambda/2*(sum(P.W.^2,'all')+sum(P.V.^2,'all'));
end


function difference = checkRegularizedGradient(P,histories,targets,delta,lambda)
    shape = size(P.V);
    P.V = dlarray(0.01*reshape(sin(1:prod(shape)),shape)/sqrt(shape(2)));
    [~,gradients] = dlfeval( ...
        @regularizedLoss,P,histories,targets,delta,lambda);
    names = {'W','V'};
    difference = 0;
    step = 1e-4;

    for k = 1:length(names)
        name = names{k};
        shape = size(P.(name));
        direction = reshape(cos(1:prod(shape)),shape);
        direction = direction/norm(direction(:));
        values = double(extractdata(gradients.(name)));
        analytic = sum(values(:).*direction(:));

        plus = P; minus = P;
        plus.(name) = P.(name)+step*direction;
        minus.(name) = P.(name)-step*direction;
        a = scalarValue(dlfeval(@regularizedObjective, ...
            plus,histories,targets,delta,lambda));
        b = scalarValue(dlfeval(@regularizedObjective, ...
            minus,histories,targets,delta,lambda));
        numerical = (a-b)/(2*step);
        assert(all(isfinite([analytic,numerical])), ...
            'A gradient probe produced nonfinite values.');
        relative_error = abs(analytic-numerical) ...
            /max([1,abs(analytic),abs(numerical)]);
        difference = max(difference,relative_error);
    end
    assert(isfinite(difference) && difference < 1e-5, ...
        'Regularized-network gradient check failed.');
end


function [operators,states] = forecastJoint(P,V,scales)
    history = V.history;
    state = V.initial;
    d = length(scales.mu);
    r = size(state,1);
    n = size(state,2);
    H = size(V.A,2);
    operators = NaN(d,H,n);
    states = NaN(r,H,n);
    for h = 1:H
        [A,next_Z] = predictJoint(P,history,scales);
        if any(~isfinite(A(:)))
            return
        end
        operators(:,h,:) = reshape(A,d,1,n);
        state = applyOperators(A,state);
        states(:,h,:) = reshape(state,r,1,n);
        history = [history(d+1:end,:);next_Z];
    end
end

function value = relativeError(prediction,truth)
    value = norm(prediction(:)-truth(:))/norm(truth(:));
    if ~isfinite(value)
        value = Inf;
    end
end

function loss = jointObjective(P,histories,targets,delta)
    prediction = nextJoint(P,histories,delta);
    loss = mean(((prediction-targets)./delta).^2,'all');
end

function next_Z = nextJoint(P,history,delta)
    features = jointFeatures(history,delta);
    changes = P.V*tanh(P.W*features+P.b)+P.a;
    d = length(delta);
    next_Z = history(end-d+1:end,:)+delta.*changes;
end

function features = jointFeatures(history,delta)
    d = length(delta);
    p = size(history,1)/d;
    changes = (history(d+1:end,:)-history(1:end-d,:)) ...
        ./repmat(delta,p-1,1);
    features = [history(end-d+1:end,:);changes];
end

function [A,next_Z] = predictJoint(P,history,scales)
    next_Z = double(extractdata(nextJoint(P,dlarray(history),scales.delta)));
    A = scales.mu+scales.sigma.*next_Z;
end

function count = parameterCount(P)
    names = fieldnames(P);
    count = 0;
    for k = 1:length(names)
        count = count+numel(P.(names{k}));
    end
end

function value = parameterNorm(P)
    names = fieldnames(P);
    squared = 0;
    for k = 1:length(names)
        values = double(extractdata(P.(names{k})));
        squared = squared+sum(values(:).^2);
    end
    value = sqrt(squared);
end

function metrics = fitMetrics(A,B,C,scales,reference)
    difference = A-C.A;
    scaled = difference./(scales.sigma.*scales.delta);
    errors = matchedSpectrumErrors(A,reference);
    metrics = [rmsValue(difference),rmsValue(scaled), ...
        norm(difference(:))/norm(C.A(:)),rmsValue(errors), ...
        norm(B(:)-C.B(:))/norm(C.B(:))];
    metrics(~isfinite(metrics)) = Inf;
end

function value = relativeDifference(A,B)
    value = norm(A(:)-B(:))/max(1,norm(B(:)));
    assert(isfinite(value),'A reproduction check produced nonfinite values.');
end

function states = advanceStates(operators,state)

    r = size(state,1);
    n = size(state,2);
    H = size(operators,2);
    states = NaN(r,H,n);

    for h = 1:H
        state = applyOperators(reshape(operators(:,h,:),r*r,n),state);
        states(:,h,:) = reshape(state,r,1,n);
    end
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

function errors = matchedSpectrumErrors(operators,reference)
    r = size(reference,1);
    flat = reshape(operators,r*r,[]);
    truth = reshape(reference,r,[]);
    errors = Inf(size(truth));
    for k = 1:size(flat,2)
        if any(~isfinite(flat(:,k)))
            continue
        end

        prediction = eig(reshape(flat(:,k),r,r));
        target = truth(:,k);
        if any(~isfinite(prediction))
            continue
        end

        scale = max([1;abs(prediction);abs(target)]);
        cost = abs(target/scale-prediction.'/scale).^2;
        assignment = minimumAssignment(cost);
        errors(:,k) = scale*abs( ...
            prediction(assignment)/scale-target/scale);
    end

    errors = reshape(errors,size(reference));
end

function value = rmsValue(values)
    if any(~isfinite(values(:)))
        value = Inf;
    else
        value = norm(values(:))/sqrt(numel(values));
    end

end

function value = scalarValue(value)
    if isa(value,'dlarray')
        value = extractdata(value);
    end

    value = double(value);
end

function assignment = minimumAssignment(cost)
    % Minimum-cost one-to-one assignment, using a dummy column at index 1.
    n = size(cost,1);
    assert(size(cost,2) == n && all(isfinite(cost(:))));
    u = zeros(n+1,1);
    v = zeros(n+1,1);
    matching = zeros(n+1,1);
    way = zeros(n+1,1);
    for row = 1:n
        matching(1) = row;
        column = 1;
        minimum = Inf(n+1,1);
        used = false(n+1,1);
        while true
            used(column) = true;
            current_row = matching(column);
            delta = Inf;
            next_column = 0;
            for j = 2:n+1
                if ~used(j)
                    value = cost(current_row,j-1)-u(current_row+1)-v(j);
                    if value < minimum(j)
                        minimum(j) = value;
                        way(j) = column;
                    end
                    if minimum(j) < delta
                        delta = minimum(j);
                        next_column = j;
                    end
                end
            end

            for j = 1:n+1
                if used(j)
                    u(matching(j)+1) = u(matching(j)+1)+delta;
                    v(j) = v(j)-delta;
                else
                    minimum(j) = minimum(j)-delta;
                end
            end

            column = next_column;
            if matching(column) == 0, break; end
        end

        while column ~= 1
            previous_column = way(column);
            matching(column) = matching(previous_column);
            column = previous_column;
        end
    end

    assignment = zeros(n,1);
    for j = 2:n+1
        assignment(matching(j)) = j-1;
    end
end