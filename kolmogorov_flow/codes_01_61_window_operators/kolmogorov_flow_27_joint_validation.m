clear; clc; close all;

data_file = 'kolmogorov_flow_19_training_horizon_results.mat';
model_file = 'kolmogorov_flow_26_joint_matrix_results.mat';
assert(isfile(data_file) && isfile(model_file), ...
    'The saved results from Kolmogorov Codes 19 and 26 are required.');

S = load(data_file,'D','V','scales','origins','r','w','p', ...
    'n_fit','n_train');
M = load(model_file,'models','model_names','sample_iterations', ...
    'parameter_counts','scales','seeds','r','w','p','width','completed');

assert(all(M.completed(:)));
assert(S.r == M.r && S.w == M.w && S.p == M.p);
D = S.D; V = S.V;
scales = M.scales;
origins = S.origins(:);
r = S.r; w = S.w; p = S.p; width = M.width;
n_fit = S.n_fit; n_train = S.n_train;
seeds = M.seeds(:);
sample_iterations = M.sample_iterations(:)';
d = r*r;
H = size(V.A,2);
n_origins = length(origins);
n_seeds = length(seeds);
n_checkpoints = length(sample_iterations);
horizons = [1 5 10 20];
protocol_names = ["Observed one-step";"Autonomous 20"];

joint_index = find(M.model_names == "Joint matrix output");
zero_index = find(M.sample_iterations == 0);
assert(isscalar(joint_index) && isscalar(zero_index));
initial_models = reshape(M.models(joint_index,:,zero_index),[],1);
parameter_count = M.parameter_counts(joint_index);
assert(parameter_count == (d*p+1)*width+(width+1)*d);
assert(r == 18 && p == 5 && width == 64 && H == 20);
assert(sample_iterations(1) == 0 && all(diff(sample_iterations) > 0));

max_scale_difference = max([ ...
    relativeDifference(S.scales.mu,scales.mu), ...
    relativeDifference(S.scales.sigma,scales.sigma), ...
    relativeDifference(S.scales.delta,scales.delta)]);
assert(max_scale_difference < 1e-12);
clear S M

n_fitting_examples = size(D.fit_A,2);
n_validation_predictions = size(D.val_A,2);
fitting_targets = w+p+(1:n_fitting_examples);
validation_targets = reshape((1:H)'+origins',1,[]);
assert(fitting_targets(end) == n_fit);
assert(isequal(validation_targets,n_fit+(1:n_validation_predictions)));
assert(n_train == validation_targets(end));
assert(all(origins >= n_fit) && all(origins+H <= n_train));
assert(isequal(size(D.fit_X),[d*p,n_fitting_examples]));
assert(isequal(size(D.val_X),[d*p,n_validation_predictions]));
assert(isequal(reshape(V.A,d,[]),D.val_A));
assert(isequal(reshape(V.B,r,[]),D.val_B1));

first_columns = 1:H:n_validation_predictions;
assert(relativeDifference(V.history,D.val_X(:,first_columns)) < 1e-12);
assert(relativeDifference(V.initial,D.val_B0(:,first_columns)) < 1e-12);

targets = (D.fit_A-scales.mu)./scales.sigma;
dlHistories = dlarray(D.fit_X);
dlTargets = dlarray(targets);
observed = struct('A',D.val_A,'B',D.val_B1);
reference_spectra = operatorSpectra(V.A);

n_fitting_examples
n_validation_predictions
parameter_count
fitting_target_range = [fitting_targets(1),fitting_targets(end)]
validation_origins = origins
selection_rule = "Lowest autonomous 20-step validation spectrum RMSE"
disp('Training starts from the original untrained Code 26 weights.');
disp('Clean fitting histories only. Same joint network and operator loss.');
disp('No flow loss, spectral loss, noise, or weight penalty.');
disp('Each seed selects its own checkpoint using the same spectral criterion.');
disp('Budget zero is the frozen-operator baseline.');
disp('Validation observations are supplied at each forecast origin only.');
disp('No test snapshots are loaded or evaluated.');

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

persistence_error_B = [ ...
    relativeError(D.val_B0,D.val_B1);relativeError(persistent_B,V.B)];
actual_operator_error_B = [ ...
    relativeError(applyOperators(D.val_A,D.val_B0),D.val_B1); ...
    relativeError(actual_B,V.B)];

metric_names = {'operator_RMSE','scaled_operator_RMSE', ...
    'relative_operator_error','spectrum_RMSE','error_B'};
baseline_table = array2table(baseline_metrics, ...
    'VariableNames',metric_names);
baseline_table = addvars(baseline_table,protocol_names,'Before',1, ...
    'NewVariableNames','protocol');
baseline_table.persistence_error_B = persistence_error_B;
baseline_table.actual_operator_error_B = actual_operator_error_B;
baseline_table

models = cell(n_seeds,n_checkpoints);
forecasts = cell(n_seeds,n_checkpoints,2);
completed = false(n_seeds,1);
selected_indices = zeros(n_seeds,1);
selected_scores = Inf(n_seeds,1);
log_values = zeros(0,12);
statuses = strings(0,1);
max_baseline_difference = 0;
max_objective_difference = 0;
max_first_step_difference = 0;
joint_gradient_relative_error = NaN;
results_file = 'kolmogorov_flow_27_joint_validation_results.mat';

for j = 1:n_seeds

    parameters = initial_models{j};
    assert(parameterCount(parameters) == parameter_count);

    if j == 1
        disp('Checking the joint-network gradient...');
        joint_gradient_relative_error = checkJointGradient( ...
            parameters,dlHistories,dlTargets,scales.delta)
    end

    state = lbfgsState(HistorySize=20);
    iteration = 0;
    stopped = false;
    reason = "active";
    loss_function = @(P) dlfeval( ...
        @jointLoss,P,dlHistories,dlTargets,scales.delta);

    fprintf('Training joint NN, seed %d of %d...\n',j,n_seeds);

    for c = 1:n_checkpoints

        budget = sample_iterations(c);

        while iteration < budget && ~stopped

            [candidate,state] = lbfgsupdate(parameters,loss_function,state, ...
                LineSearchMethod="strong-wolfe", ...
                MaxNumLineSearchIterations=40,NumLossFunctionOutputs=2);

            diagnostics = [scalarValue(state.Loss), ...
                scalarValue(state.GradientsNorm),scalarValue(state.StepNorm)];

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

            if mod(iteration,25) == 0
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

        fit_A = predictJoint(parameters,D.fit_X,scales);
        fit_relative_error = relativeError(fit_A,D.fit_A);
        fit_scaled_error = rmsValue( ...
            (fit_A-D.fit_A)./(scales.sigma.*scales.delta));
        max_objective_difference = max(max_objective_difference, ...
            relativeDifference(fit_scaled_error^2,objective));
        assert(max_objective_difference < 1e-8);

        val_A = predictJoint(parameters,D.val_X,scales);
        val_B = applyOperators(val_A,D.val_B0);
        [rollout_A,rollout_B] = forecastJoint(parameters,V,scales);

        metrics = [ ...
            fitMetrics(val_A,val_B,observed,scales,reference_spectra); ...
            fitMetrics(rollout_A,rollout_B,V,scales,reference_spectra)];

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
            log_values(end+1,:) = [seeds(j),budget,iteration, ...
                objective,gradient_norm,fit_relative_error,protocol, ...
                metrics(protocol,:)];
            statuses(end+1,1) = status;
        end

        if metrics(2,4) < selected_scores(j)
            selected_scores(j) = metrics(2,4);
            selected_indices(j) = c;
        end

        fprintf(['  Budget %d, updates %d: fit operator %.4g, ' ...
            'validation spectra one-step %.4g, autonomous %.4g (%s)\n'], ...
            budget,iteration,fit_relative_error,metrics(1,4),metrics(2,4),status);
    end

    assert(selected_indices(j) >= 1);
    completed(j) = true;
    fprintf('  Kept budget %d for seed %d.\n', ...
        sample_iterations(selected_indices(j)),seeds(j));

    % Save each completed seed before any plotting.
    save(results_file,'data_file','model_file','D','V','scales','origins', ...
        'r','w','p','width','n_fit','n_train','seeds','sample_iterations', ...
        'H','horizons','parameter_count','selection_rule','protocol_names', ...
        'fitting_targets','validation_targets','n_fitting_examples', ...
        'n_validation_predictions','reference_spectra','baseline_table', ...
        'models','forecasts','completed','selected_indices','selected_scores', ...
        'log_values','statuses','max_scale_difference', ...
        'max_baseline_difference','max_objective_difference', ...
        'max_first_step_difference','joint_gradient_relative_error','-v7.3');
end

assert(all(completed));
assert(all(isfinite(selected_scores)) ...
    && all(selected_scores <= baseline_metrics(2,4)+1e-12));

checkpoint_table = array2table(log_values,'VariableNames', ...
    {'seed','iteration_budget','actual_iteration','training_objective', ...
    'gradient_norm','fit_relative_operator_error','protocol_index', ...
    'operator_RMSE','scaled_operator_RMSE','relative_operator_error', ...
    'spectrum_RMSE','error_B'});
checkpoint_table.protocol = protocol_names(log_values(:,7));
checkpoint_table.status = statuses;

learning_values = zeros(n_checkpoints,7);
for c = 1:n_checkpoints
    rows = log_values(:,2) == sample_iterations(c);
    one_step = log_values(rows & log_values(:,7) == 1,:);
    recursive = log_values(rows & log_values(:,7) == 2,:);
    assert(size(one_step,1) == n_seeds && size(recursive,1) == n_seeds);
    learning_values(c,:) = [sample_iterations(c),mean(one_step(:,4)), ...
        mean(one_step(:,6)),mean(one_step(:,10)),mean(recursive(:,10)), ...
        mean(one_step(:,11)),mean(recursive(:,11))];
end

learning_summary_table = array2table(learning_values,'VariableNames', ...
    {'iteration_budget','training_objective','fit_relative_operator_error', ...
    'one_step_relative_operator_error','autonomous_relative_operator_error', ...
    'one_step_spectrum_RMSE','autonomous_spectrum_RMSE'});
learning_summary_table

selected_rows = false(size(log_values,1),1);
selected_models = cell(n_seeds,1);
selected_forecasts = cell(n_seeds,2);
ensemble_A = cell(2,1);
ensemble_B = cell(2,1);

for j = 1:n_seeds
    c = selected_indices(j);
    selected_models{j} = models{j,c};
    selected_rows = selected_rows | (log_values(:,1) == seeds(j) ...
        & log_values(:,2) == sample_iterations(c));
    for protocol = 1:2
        selected_forecasts{j,protocol} = forecasts{j,c,protocol};
    end
end

selected_seed_table = checkpoint_table(selected_rows, ...
    {'seed','protocol','iteration_budget','actual_iteration','status', ...
    'training_objective','gradient_norm','fit_relative_operator_error', ...
    'relative_operator_error','spectrum_RMSE','error_B'});
n_trained_checkpoints = sum(selected_indices ~= zero_index)
selected_seed_table

summary_values = zeros(0,7);
summary_method = strings(0,1);
summary_protocol = strings(0,1);

for protocol = 1:2
    metrics = log_values(selected_rows & log_values(:,7) == protocol,8:12);
    assert(size(metrics,1) == n_seeds);

    A = zeros(size(selected_forecasts{1,protocol}.operators));
    for j = 1:n_seeds
        A = A+selected_forecasts{j,protocol}.operators/n_seeds;
    end
    ensemble_A{protocol} = A;

    if protocol == 1
        B = applyOperators(A,D.val_B0);
        ensemble_metrics = fitMetrics(A,B,observed,scales,reference_spectra);
    else
        B = advanceStates(A,V.initial);
        ensemble_metrics = fitMetrics(A,B,V,scales,reference_spectra);
    end
    ensemble_B{protocol} = B;

    summary_values = [summary_values; ...
        mean(metrics,1),std(metrics(:,4)),std(metrics(:,5)); ...
        ensemble_metrics,NaN,NaN; ...
        baseline_metrics(protocol,:),NaN,NaN];
    summary_method = [summary_method; ...
        "Joint NN mean over seeds";"Joint NN ensemble";"Previous/frozen operator"];
    summary_protocol = [summary_protocol;repmat(protocol_names(protocol),3,1)];
end

validation_summary_table = array2table(summary_values, ...
    'VariableNames',[metric_names,{'std_spectrum_RMSE','std_error_B'}]);
validation_summary_table = addvars(validation_summary_table, ...
    summary_method,summary_protocol,'Before',1, ...
    'NewVariableNames',{'method','protocol'});
validation_summary_table

% Average independently predicted operator sequences, then propagate B.
ensemble_definition = ...
    "Mean of separate operator forecasts; propagate the averaged operators";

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
        ensemble(5),frozen(5), ...
        relativeError(persistent_B(:,1:steps,:),C.B), ...
        relativeError(actual_B(:,1:steps,:),C.B), ...
        sum(per_seed(:,4) < frozen(4)-1e-12)];
end

horizon_table = array2table(horizon_values,'VariableNames', ...
    {'steps','mean_spectrum_RMSE','std_spectrum_RMSE', ...
    'ensemble_spectrum_RMSE','frozen_spectrum_RMSE', ...
    'mean_error_B','ensemble_error_B','frozen_error_B', ...
    'persistence_error_B','actual_operator_error_B','n_better_spectrum'});
horizon_table

max_scale_difference
max_baseline_difference
max_objective_difference
max_first_step_difference

save(results_file,'checkpoint_table','learning_summary_table', ...
    'selected_seed_table','validation_summary_table','horizon_table', ...
    'selected_models','selected_forecasts','ensemble_A','ensemble_B', ...
    'ensemble_definition','n_trained_checkpoints','-append');

disp('Results saved. Creating MATLAB plots...');

figure
subplot(2,1,1)
semilogy(sample_iterations,max(learning_values(:,3:5),eps),'o-')
xlabel('Iteration budget')
ylabel('Mean relative operator error')
legend('Fitting one-step','Validation one-step','Validation autonomous', ...
    'Location','best')

subplot(2,1,2)
plot(sample_iterations,learning_values(:,6:7),'o-')
hold on
plot([sample_iterations(1),sample_iterations(end)], ...
    repmat(baseline_metrics(:,4)',2,1),'--')
hold off
xlabel('Iteration budget')
ylabel('Validation spectrum RMSE')
legend('One-step','Autonomous 20','Previous operator','Frozen DMD', ...
    'Location','best')

figure
subplot(2,1,1)
errorbar(horizons,horizon_values(:,2),horizon_values(:,3),'o-')
hold on
plot(horizons,horizon_values(:,4:5),'o-')
hold off
xlabel('Forecast steps')
ylabel('Autonomous spectrum RMSE')
legend('NN mean and seed SD','NN ensemble','Frozen DMD','Location','best')

subplot(2,1,2)
plot(horizons,horizon_values(:,6:10),'o-')
xlabel('Forecast steps')
ylabel('Relative reduced-flow error B')
legend('NN mean','NN ensemble','Frozen DMD','Persistence', ...
    'Actual operators (diagnostic)','Location','best')

disp('Code 27 finished. Checkpoints selected using validation spectra.');
disp('These validation scores were used for checkpoint selection.');
disp('Iteration zero is a baseline, not a trained NN.');
disp('error_B measures reduced POD coefficients, not full fields.');
disp('No test snapshots were loaded or evaluated.');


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


function spectra = operatorSpectra(operators)
    d = size(operators,1);
    r = round(sqrt(d));
    flat = reshape(operators,d,[]);
    spectra = complex(zeros(r,size(flat,2)));
    for j = 1:size(flat,2)
        spectra(:,j) = eig(reshape(flat(:,j),r,r));
    end
    shape = size(operators);
    spectra = reshape(spectra,[r,shape(2:end)]);
end


function [loss,gradients] = jointLoss(P,histories,targets,delta)
    loss = jointObjective(P,histories,targets,delta);
    gradients = dlgradient(loss,P);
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

function difference = checkJointGradient(P,histories,targets,delta)
    % Probe separate weights with a nonzero output layer.
    shape = size(P.W);
    out_shape = size(P.V);
    P.V = dlarray(0.01*reshape(sin(1:prod(out_shape)),out_shape) ...
        /sqrt(out_shape(2)));
    direction = reshape(cos(1:prod(shape)),shape);
    direction = direction/norm(direction(:));

    [~,gradients] = dlfeval(@jointLoss,P,histories,targets,delta);
    values = double(extractdata(gradients.W));
    analytic = sum(values(:).*direction(:));

    step = 1e-4;
    plus = P;
    minus = P;
    plus.W = P.W+step*direction;
    minus.W = P.W-step*direction;
    a = scalarValue(dlfeval(@jointObjective,plus,histories,targets,delta));
    b = scalarValue(dlfeval(@jointObjective,minus,histories,targets,delta));
    numerical = (a-b)/(2*step);
    difference = abs(analytic-numerical)/max([1,abs(analytic),abs(numerical)]);
    assert(isfinite(difference) && difference < 1e-5, ...
        'Joint-network gradient check failed.');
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