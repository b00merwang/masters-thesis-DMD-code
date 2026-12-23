clear; clc; close all;

source_file = 'kolmogorov_flow_23_width_comparison_results.mat';
assert(isfile(source_file),'Run Kolmogorov Code 23 first.');

S = load(source_file,'C','Y','observed_histories','observed_states', ...
    'reference_spectra','scales','models','forecasts','completed', ...
    'log_values','statuses','seeds','sample_iterations', ...
    'origin_snapshot','H','r','w','p','widths','n_fit', ...
    'relative_operator_tolerance');

C = S.C;
Y = S.Y;
observed_histories = S.observed_histories;
observed_states = S.observed_states;
reference_spectra = S.reference_spectra;
scales = S.scales;
seeds = S.seeds;
sample_iterations = S.sample_iterations;
origin_snapshot = S.origin_snapshot;
H = S.H; r = S.r; w = S.w; p = S.p;
n_fit = S.n_fit;
relative_operator_tolerance = S.relative_operator_tolerance;

assert(all(S.completed(:)));
assert(H == 20 && p == 5 && sample_iterations(1) == 0);
assert(origin_snapshot+H <= n_fit);

width = 64;
wide_index = find(S.widths == width);
assert(isscalar(wide_index));
n_seeds = length(seeds);
n_checkpoints = length(sample_iterations);
d = r*r;

reference_models = reshape( ...
    S.models(wide_index,:,:),n_seeds,n_checkpoints);
reference_forecasts = reshape( ...
    S.forecasts(wide_index,:,:,:),n_seeds,n_checkpoints,2);
reference_log = S.log_values;
reference_statuses = S.statuses;
clear S

model_names = ["Entry history";"Entry history + operator"];
protocol_names = ["Observed one-step";"Autonomous 20"];
parameter_counts = [(p+1)*width+width+1, ...
    (p+d+1)*width+width+1];

targets = reshape(Y,d,H);
dlHistories = dlarray(observed_histories);
dlTargets = dlarray(targets);

origin_snapshot
target_snapshot_range = [origin_snapshot+1,origin_snapshot+H]
parameter_table = table(model_names,parameter_counts(:), ...
    'VariableNames',{'model','parameters'})
relative_operator_tolerance

disp('Reusing the width-64 control from Code 23.');
disp('The added context is the latest standardized operator vector.');
disp('During autonomous forecasting, context comes from predicted operators.');
disp('Both models use observed-history training and scaled operator loss.');
disp('The context model has additional trainable parameters.');
disp('No flow loss, moment loss, noise, or weight penalty.');
disp('Fitting window only. No validation or test evaluation.');

previous_A = scales.mu+scales.sigma.*observed_histories(end-d+1:end,:);
previous_B = applyOperators(previous_A,observed_states);
frozen_A = repmat(previous_A(:,1),1,H);
frozen_B = advanceStates(frozen_A,C.initial);

baseline_metrics = [fitMetrics(previous_A,previous_B,C,scales,reference_spectra); ...
    fitMetrics(frozen_A,frozen_B,C,scales,reference_spectra)];

baseline_table = array2table(baseline_metrics,'VariableNames', ...
    {'operator_RMSE','scaled_operator_RMSE','relative_operator_error', ...
    'spectrum_RMSE','error_B'});
baseline_table = addvars(baseline_table,protocol_names, ...
    'Before',1,'NewVariableNames','protocol')

models = cell(2,n_seeds,n_checkpoints);
forecasts = cell(2,n_seeds,n_checkpoints,2);
completed = false(n_seeds,1);
log_values = zeros(0,13);
statuses = strings(0,1);
max_baseline_difference = 0;
max_saved_forecast_difference = 0;
max_objective_difference = 0;
max_first_step_difference = 0;
context_gradient_relative_error = NaN;

results_file = 'kolmogorov_flow_24_operator_context_results.mat';

for j = 1:n_seeds

    % Preserve the original local weights and initialize the added branch at zero.
    parameters = networkParameters(reference_models{j,1},width,p);
    parameters.G = dlarray(zeros(width,d));
    assert(parameterCount(parameters) == parameter_counts(2));

    if j == 1
        context_gradient_relative_error = checkContextGradient( ...
            parameters,dlHistories,dlTargets,scales.delta)
    end

    state = lbfgsState(HistorySize=20);
    iteration = 0;
    stopped = false;
    reason = "active";
    loss_function = @(P) dlfeval( ...
        @contextLoss,P,dlHistories,dlTargets,scales.delta);

    fprintf('Training operator context, seed %d...\n',seeds(j));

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
                reason = "small gradient";
            elseif diagnostics(3) < 1e-12
                stopped = true;
                reason = "small step";
            end

            if mod(iteration,100) == 0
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

        for k = 1:2

            use_context = k == 2;

            if k == 1
                current = networkParameters(reference_models{j,c},width,p);
                row = find(reference_log(:,1) == width ...
                    & reference_log(:,2) == 1 ...
                    & reference_log(:,3) == seeds(j) ...
                    & reference_log(:,4) == budget);
                assert(isscalar(row));
                current_iteration = reference_log(row,5);
                current_objective = reference_log(row,6);
                current_gradient = reference_log(row,7);
                current_status = reference_statuses(row);
            else
                current = parameters;
                current_iteration = iteration;
                current_objective = objective;
                current_gradient = gradient_norm;
                current_status = status;
            end

            assert(parameterCount(current) == parameter_counts(k));

            [observed_A,~] = predictContext( ...
                current,observed_histories,scales,use_context);
            observed_B = applyOperators(observed_A,observed_states);
            [autonomous_A,autonomous_B] = forecastContext( ...
                current,C,scales,use_context);

            metrics = [fitMetrics(observed_A,observed_B,C,scales,reference_spectra); ...
                fitMetrics(autonomous_A,autonomous_B,C,scales,reference_spectra)];

            difference = max(relativeDifference( ...
                observed_A(:,1),autonomous_A(:,1)), ...
                relativeDifference(observed_B(:,1),autonomous_B(:,1)));
            max_first_step_difference = max(max_first_step_difference,difference);
            assert(max_first_step_difference < 1e-8);

            difference = relativeDifference(metrics(1,2)^2,current_objective);
            max_objective_difference = max(max_objective_difference,difference);
            assert(max_objective_difference < 1e-8);

            if budget == 0
                max_baseline_difference = max(max_baseline_difference, ...
                    max(abs(metrics(:)-baseline_metrics(:))));
                assert(max_baseline_difference < 1e-8);
            end

            if k == 1
                old_observed = reference_forecasts{j,c,1};
                old_autonomous = reference_forecasts{j,c,2};
                difference = max([ ...
                    relativeDifference(observed_A,old_observed.operators), ...
                    relativeDifference(observed_B,old_observed.states), ...
                    relativeDifference(autonomous_A,old_autonomous.operators), ...
                    relativeDifference(autonomous_B,old_autonomous.states)]);
                max_saved_forecast_difference = max( ...
                    max_saved_forecast_difference,difference);
                assert(max_saved_forecast_difference < 1e-8);
            else
                fprintf(['  Budget %d, updates %d: observed operator %.4g, ' ...
                    'autonomous operator %.4g (%s)\n'],budget,iteration, ...
                    metrics(1,3),metrics(2,3),status);
            end

            models{k,j,c} = current;
            forecasts{k,j,c,1} = struct( ...
                'operators',observed_A,'states',observed_B);
            forecasts{k,j,c,2} = struct( ...
                'operators',autonomous_A,'states',autonomous_B);

            for protocol = 1:2
                below = metrics(protocol,3) <= relative_operator_tolerance;
                log_values(end+1,:) = [k,protocol,seeds(j),budget, ...
                    current_iteration,current_objective,current_gradient, ...
                    metrics(protocol,:),below];
                statuses(end+1,1) = current_status;
            end
        end
    end

    completed(j) = true;
    save(results_file,'source_file','C','Y','observed_histories', ...
        'observed_states','reference_spectra','scales','seeds', ...
        'sample_iterations','origin_snapshot','H','r','w','p','width', ...
        'n_fit','model_names','parameter_counts','parameter_table', ...
        'relative_operator_tolerance','protocol_names','baseline_table', ...
        'models','forecasts','completed','log_values','statuses', ...
        'max_baseline_difference','max_saved_forecast_difference', ...
        'max_objective_difference','max_first_step_difference', ...
        'context_gradient_relative_error','-v7.3');
end

model = model_names(log_values(:,1));
protocol = protocol_names(log_values(:,2));
seed_table = array2table(log_values(:,3:end),'VariableNames', ...
    {'seed','iteration_budget','actual_iteration', ...
    'training_objective','gradient_norm','operator_RMSE', ...
    'scaled_operator_RMSE','relative_operator_error', ...
    'spectrum_RMSE','error_B','below_operator_tolerance'});
seed_table = addvars(seed_table,model,protocol,'Before',1);
seed_table.status = statuses;

summary_values = zeros(0,11);
for c = 1:n_checkpoints
    for k = 1:2
        for protocol = 1:2

            rows = log_values(:,1) == k & log_values(:,2) == protocol ...
                & log_values(:,4) == sample_iterations(c);
            values = log_values(rows,:);
            assert(size(values,1) == n_seeds);

            spread = Inf;
            if all(isfinite(values(:,10)))
                spread = std(values(:,10));
            end

            summary_values(end+1,:) = [k,protocol,sample_iterations(c), ...
                n_seeds,mean(values(:,6)),mean(values(:,9)), ...
                mean(values(:,10)),spread,mean(values(:,11)), ...
                mean(values(:,12)),sum(values(:,13))];
        end
    end
end

model = model_names(summary_values(:,1));
protocol = protocol_names(summary_values(:,2));
summary_table = array2table(summary_values(:,3:end),'VariableNames', ...
    {'iteration_budget','n_seeds','training_objective', ...
    'scaled_operator_RMSE','relative_operator_error', ...
    'std_relative_operator_error','spectrum_RMSE','error_B', ...
    'n_below_operator_tolerance'});
summary_table = addvars(summary_table,model,protocol,'Before',1);

final_summary_table = summary_table( ...
    summary_table.iteration_budget == sample_iterations(end),:)

final_seed_table = seed_table( ...
    seed_table.iteration_budget == sample_iterations(end), ...
    {'model','protocol','seed','actual_iteration','status', ...
    'training_objective','gradient_norm', ...
    'relative_operator_error','spectrum_RMSE','error_B'})

max_baseline_difference
max_saved_forecast_difference
max_objective_difference
max_first_step_difference

save(results_file,'seed_table','summary_table', ...
    'final_summary_table','final_seed_table','-append');

disp('Results saved. Creating MATLAB plots...');

plot_names = [model_names;"Previous-operator baseline"];

figure
for protocol = 1:2
    subplot(2,1,protocol)
    hold on
    for k = 1:2
        rows = summary_table.model == model_names(k) ...
            & summary_table.protocol == protocol_names(protocol);
        plot(sample_iterations, ...
            summary_table.relative_operator_error(rows),'o-')
    end
    plot([sample_iterations(1),sample_iterations(end)], ...
        repmat(baseline_metrics(protocol,3),1,2),'k--')
    hold off
    xlabel('Iteration budget')
    ylabel('Relative operator error')
    title(protocol_names(protocol))
    legend(plot_names,'Location','best')
end

figure
for protocol = 1:2
    subplot(2,1,protocol)
    hold on
    for k = 1:2
        rows = summary_table.model == model_names(k) ...
            & summary_table.protocol == protocol_names(protocol);
        plot(sample_iterations,summary_table.spectrum_RMSE(rows),'o-')
    end
    plot([sample_iterations(1),sample_iterations(end)], ...
        repmat(baseline_metrics(protocol,4),1,2),'k--')
    hold off
    xlabel('Iteration budget')
    ylabel('Full-spectrum RMSE')
    title(protocol_names(protocol))
    legend(plot_names,'Location','best')
end

disp('Code 24 finished. Fitting-window context comparison only.');
disp('error_B measures reduced POD coefficients, not full fields.');
disp('Context and parameter count changed together.');


function [loss,gradients] = contextLoss(P,histories,targets,delta)
    loss = contextObjective(P,histories,targets,delta);
    gradients = dlgradient(loss,P);
end


function loss = contextObjective(P,histories,targets,delta)
    prediction = nextContext(P,histories,delta,true);
    loss = mean(((prediction-targets)./delta).^2,'all');
end


function difference = checkContextGradient(P,histories,targets,delta)
    % Use a separate probe with a nonzero output layer; do not change training weights.
    shape = size(P.G);
    P.v = dlarray(0.01*cos(1:size(P.W,1)));
    P.G = dlarray(1e-3*reshape(sin(1:prod(shape)),shape));
    direction = reshape(cos(1:prod(shape)),shape);
    direction = direction/norm(direction(:));

    [~,gradients] = dlfeval(@contextLoss,P,histories,targets,delta);
    values = double(extractdata(gradients.G));
    analytic = sum(values(:).*direction(:));

    step = 1e-4;
    plus = P;
    minus = P;
    plus.G = P.G+step*direction;
    minus.G = P.G-step*direction;
    a = scalarValue(dlfeval(@contextObjective,plus,histories,targets,delta));
    b = scalarValue(dlfeval(@contextObjective,minus,histories,targets,delta));
    numerical = (a-b)/(2*step);
    difference = abs(analytic-numerical)/max([1,abs(analytic),abs(numerical)]);
    assert(isfinite(difference) && difference < 1e-5, ...
        'Context gradient check failed.');
end


function next_Z = nextContext(P,history,delta,use_context)
    d = length(delta);
    n = size(history,2);
    width = size(P.W,1);
    features = entryFeatures(history,delta);
    hidden = P.W*features+P.b;

    if use_context
        % Project context once per history, then share it across matrix entries.
        context = P.G*history(end-d+1:end,:);
        hidden = reshape(hidden,width,d,n)+reshape(context,width,1,n);
        hidden = reshape(hidden,width,d*n);
    end

    changes = reshape(P.v*tanh(hidden)+P.a,d,n);
    next_Z = history(end-d+1:end,:)+delta.*changes;
end


function [A,next_Z] = predictContext(P,history,scales,use_context)
    next_Z = double(extractdata( ...
        nextContext(P,dlarray(history),scales.delta,use_context)));
    A = scales.mu+scales.sigma.*next_Z;
end


function [operators,states] = forecastContext(P,C,scales,use_context)
    history = C.history;
    state = C.initial;
    d = length(scales.mu);
    r = size(state,1);
    H = size(C.A,2);
    operators = NaN(d,H);
    states = NaN(r,H);

    for h = 1:H
        [A,next_Z] = predictContext(P,history,scales,use_context);
        if any(~isfinite(A(:)))
            return
        end
        operators(:,h) = A;
        state = applyOperators(A,state);
        states(:,h) = state;
        history = [history(d+1:end,:);next_Z];
    end
end


function P = networkParameters(net,width,p)
    L = net.Learnables;
    names = string(L.Parameter);
    layers = string(L.Layer);
    hidden = find(names == "Weights" & cellfun( ...
        @(x) isequal(size(x),[width,p]),L.Value));
    output = find(names == "Weights" & cellfun( ...
        @(x) isequal(size(x),[1,width]),L.Value));
    assert(isscalar(hidden) && isscalar(output));
    hidden_bias = find(names == "Bias" & layers == layers(hidden));
    output_bias = find(names == "Bias" & layers == layers(output));
    assert(isscalar(hidden_bias) && isscalar(output_bias));

    P.W = dlarray(double(extractdata(L.Value{hidden})));
    P.b = dlarray(double(extractdata(L.Value{hidden_bias})));
    P.v = dlarray(double(extractdata(L.Value{output})));
    P.a = dlarray(double(extractdata(L.Value{output_bias})));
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


function features = entryFeatures(history,delta)
    d = length(delta);
    p = size(history,1)/d;
    changes = (history(d+1:end,:)-history(1:end-d,:)) ...
        ./repmat(delta,p-1,1);
    grouped = [history(end-d+1:end,:);changes];
    features = reshape( ...
        permute(reshape(grouped,d,p,[]),[2 1 3]),p,[]);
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
            if matching(column) == 0
                break
            end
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