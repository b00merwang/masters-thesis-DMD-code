clear; clc; close all;

source_file = 'kolmogorov_flow_21_memorization_results.mat';
assert(isfile(source_file),'Run Kolmogorov Code 21 first.');

S = load(source_file,'C','Y','reference_spectra','scales', ...
    'models','forecasts','log_values','statuses','completed','seeds', ...
    'sample_iterations','origin_snapshot','H','r','w','p','width', ...
    'n_fit','relative_operator_tolerance');

C = S.C;
Y = S.Y;
scales = S.scales;
reference_spectra = S.reference_spectra;
seeds = S.seeds;
sample_iterations = S.sample_iterations;
origin_snapshot = S.origin_snapshot;
H = S.H; r = S.r; w = S.w; p = S.p; width = S.width;
n_fit = S.n_fit;
relative_operator_tolerance = S.relative_operator_tolerance;

n_seeds = length(seeds);
n_checkpoints = length(sample_iterations);
d = r*r;
parameter_count = (p+1)*width+(width+1);

assert(all(S.completed(1,:)));
assert(sample_iterations(1) == 0 && origin_snapshot+H <= n_fit);
assert(H == 20 && p == 5 && width == 8 && size(Y,3) == H);

% Reuse Code 21's operator-only autonomous training.
reference_models = reshape(S.models(1,:,:),n_seeds,n_checkpoints);
reference_forecasts = reshape(S.forecasts(1,:,:),n_seeds,n_checkpoints);
reference_log = S.log_values;
reference_statuses = S.statuses;
clear S

training_names = ["Observed histories";"Autonomous histories"];
protocol_names = ["Observed one-step";"Autonomous 20"];

% Build each observed history using only earlier fitting operators.
observed_histories = zeros(d*p,H);
history = C.history;
for h = 1:H
    observed_histories(:,h) = history;
    history = [history(d+1:end,:);Y(:,:,h)];
end

true_B = reshape(C.B,r,H);
observed_states = [C.initial,true_B(:,1:end-1)];
targets = reshape(Y,d,H);
dlHistories = dlarray(observed_histories);
dlTargets = dlarray(targets);

origin_snapshot
target_snapshot_range = [origin_snapshot+1,origin_snapshot+H]
parameter_count
n_observed_predictions = H
relative_operator_tolerance

disp('Training the observed-history control only.');
disp('Autonomous-history checkpoints are reused from Code 21.');
disp('Both use operator loss, no moments, no noise, and no weight penalty.');
disp('Observed one-step evaluation resets histories and states each step.');
disp('Autonomous evaluation receives observations only at its origin.');
disp('All targets are fitting snapshots. No validation or test evaluation.');

% A separate previous-operator baseline for each evaluation protocol.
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
max_saved_objective_difference = 0;
max_initialization_difference = 0;
max_first_step_difference = 0;

results_file = 'kolmogorov_flow_22_observed_history_results.mat';

for j = 1:n_seeds

    net = reference_models{j,1};
    assert(sum(cellfun(@numel,net.Learnables.Value)) == parameter_count);

    state = lbfgsState(HistorySize=20);
    iteration = 0;
    stopped = false;
    reason = "active";
    loss_function = @(model) dlfeval( ...
        @observedLoss,model,dlHistories,dlTargets,scales.delta);

    fprintf('Observed-history training, seed %d...\n',seeds(j));

    for c = 1:n_checkpoints

        budget = sample_iterations(c);

        while iteration < budget && ~stopped

            [candidate,state] = lbfgsupdate(net,loss_function,state, ...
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

            net = candidate;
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

        [loss,gradients] = loss_function(net);
        objective = scalarValue(loss);
        gradient_norm = gradientNorm(gradients);
        status = reason;
        if ~stopped
            status = "budget reached";
        end

        % Both policies are scored with both evaluation protocols.
        for policy = 1:2

            if policy == 1
                current_net = net;
                current_iteration = iteration;
                current_objective = objective;
                current_gradient = gradient_norm;
                current_status = status;
            else
                current_net = reference_models{j,c};
                row = find(reference_log(:,1) == 1 ...
                    & reference_log(:,2) == seeds(j) ...
                    & reference_log(:,3) == budget);
                assert(isscalar(row));
                current_iteration = reference_log(row,4);
                current_objective = reference_log(row,5);
                current_gradient = reference_log(row,6);
                current_status = reference_statuses(row);
            end

            if budget == 0
                difference = norm(weightValues(current_net) ...
                    -weightValues(reference_models{j,1}));
                max_initialization_difference = max( ...
                    max_initialization_difference,difference);
                assert(max_initialization_difference < 1e-12);
            end

            [observed_A,~] = predictShared( ...
                current_net,observed_histories,scales);
            observed_B = applyOperators(observed_A,observed_states);
            [autonomous_A,autonomous_B] = forecastShared(current_net,C,scales);

            metrics = [fitMetrics(observed_A,observed_B,C,scales,reference_spectra); ...
                fitMetrics(autonomous_A,autonomous_B,C,scales,reference_spectra)];

            difference = max(relativeDifference( ...
                observed_A(:,1),autonomous_A(:,1)), ...
                relativeDifference(observed_B(:,1),autonomous_B(:,1)));
            max_first_step_difference = max(max_first_step_difference,difference);
            assert(max_first_step_difference < 1e-8);

            if budget == 0
                max_baseline_difference = max(max_baseline_difference, ...
                    max(abs(metrics(:)-baseline_metrics(:))));
                assert(max_baseline_difference < 1e-8);
            end

            if policy == 2
                old = reference_forecasts{j,c};
                difference = max(relativeDifference(autonomous_A,old.operators), ...
                    relativeDifference(autonomous_B,old.states));
                max_saved_forecast_difference = max( ...
                    max_saved_forecast_difference,difference);
                assert(max_saved_forecast_difference < 1e-8);

                difference = relativeDifference(metrics(2,2)^2,current_objective);
                max_saved_objective_difference = max( ...
                    max_saved_objective_difference,difference);
                assert(max_saved_objective_difference < 1e-8);
            else
                difference = relativeDifference(metrics(1,2)^2,current_objective);
                assert(difference < 1e-8);
                fprintf(['  Budget %d, updates %d: observed operator %.4g, ' ...
                    'autonomous operator %.4g (%s)\n'],budget,iteration, ...
                    metrics(1,3),metrics(2,3),status);
            end

            models{policy,j,c} = current_net;
            forecasts{policy,j,c,1} = struct( ...
                'operators',observed_A,'states',observed_B);
            forecasts{policy,j,c,2} = struct( ...
                'operators',autonomous_A,'states',autonomous_B);

            for protocol = 1:2
                below = metrics(protocol,3) <= relative_operator_tolerance;
                log_values(end+1,:) = [policy,protocol,seeds(j),budget, ...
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
        'n_fit','parameter_count','relative_operator_tolerance', ...
        'training_names','protocol_names','baseline_table', ...
        'models','forecasts','completed','log_values','statuses', ...
        'max_baseline_difference','max_saved_forecast_difference', ...
        'max_saved_objective_difference','max_initialization_difference', ...
        'max_first_step_difference','-v7.3');
end

training = training_names(log_values(:,1));
protocol = protocol_names(log_values(:,2));
seed_table = array2table(log_values(:,3:end),'VariableNames', ...
    {'seed','iteration_budget','actual_iteration','training_objective', ...
    'gradient_norm','operator_RMSE','scaled_operator_RMSE', ...
    'relative_operator_error','spectrum_RMSE','error_B', ...
    'below_operator_tolerance'});
seed_table = addvars(seed_table,training,protocol,'Before',1);
seed_table.status = statuses;

summary_values = zeros(0,11);
for c = 1:n_checkpoints
    for policy = 1:2
        for protocol = 1:2

            rows = log_values(:,1) == policy & log_values(:,2) == protocol ...
                & log_values(:,4) == sample_iterations(c);
            values = log_values(rows,:);
            assert(size(values,1) == n_seeds);

            spread = Inf;
            if all(isfinite(values(:,10)))
                spread = std(values(:,10));
            end

            summary_values(end+1,:) = [policy,protocol,sample_iterations(c), ...
                n_seeds,mean(values(:,6)),mean(values(:,9)), ...
                mean(values(:,10)),spread,mean(values(:,11)), ...
                mean(values(:,12)),sum(values(:,13))];
        end
    end
end

training = training_names(summary_values(:,1));
protocol = protocol_names(summary_values(:,2));
summary_table = array2table(summary_values(:,3:end),'VariableNames', ...
    {'iteration_budget','n_seeds','training_objective', ...
    'scaled_operator_RMSE','relative_operator_error', ...
    'std_relative_operator_error','spectrum_RMSE','error_B', ...
    'n_below_operator_tolerance'});
summary_table = addvars(summary_table,training,protocol,'Before',1);

final_summary_table = summary_table( ...
    summary_table.iteration_budget == sample_iterations(end),:)

final_seed_table = seed_table( ...
    seed_table.iteration_budget == sample_iterations(end), ...
    {'training','protocol','seed','actual_iteration','status', ...
    'training_objective','gradient_norm', ...
    'relative_operator_error','spectrum_RMSE','error_B'})

max_baseline_difference
max_saved_forecast_difference
max_saved_objective_difference
max_initialization_difference
max_first_step_difference

save(results_file,'seed_table','summary_table', ...
    'final_summary_table','final_seed_table','-append');

disp('Results saved. Creating MATLAB plots...');

figure
for protocol = 1:2
    subplot(2,1,protocol)
    hold on
    for policy = 1:2
        rows = summary_table.training == training_names(policy) ...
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
    legend([training_names;"Previous-operator baseline"],'Location','best')
end

figure
for protocol = 1:2
    subplot(2,1,protocol)
    hold on
    for policy = 1:2
        rows = summary_table.training == training_names(policy) ...
            & summary_table.protocol == protocol_names(protocol);
        plot(sample_iterations,summary_table.spectrum_RMSE(rows),'o-')
    end
    plot([sample_iterations(1),sample_iterations(end)], ...
        repmat(baseline_metrics(protocol,4),1,2),'k--')
    hold off
    xlabel('Iteration budget')
    ylabel('Full-spectrum RMSE')
    title(protocol_names(protocol))
    legend([training_names;"Previous-operator baseline"],'Location','best')
end

disp('Code 22 finished. Fitting-window diagnostic only.');
disp('Observed one-step results use observations before each prediction.');
disp('error_B measures reduced POD coefficients, not full fields.');


function [loss,gradients] = observedLoss(net,histories,targets,delta)
    prediction = nextNormalized(net,histories,delta);
    loss = mean(((prediction-targets)./delta).^2,'all');
    gradients = dlgradient(loss,net.Learnables);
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


function value = gradientNorm(gradients)
    values = zeros(0,1);
    for k = 1:height(gradients)
        current = double(extractdata(gradients.Value{k}));
        values = [values;current(:)];
    end
    value = norm(values);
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

function values = weightValues(net)
    values = zeros(0,1);
    for k = 1:height(net.Learnables)
        current = double(extractdata(net.Learnables.Value{k}));
        values = [values;current(:)];
    end
end

function next_Z = nextNormalized(net,history,delta)
    d = length(delta);
    features = dlarray(entryFeatures(history,delta),"CB");
    changes = reshape(stripdims(forward(net,features)),d,[]);
    next_Z = history(end-d+1:end,:)+delta.*changes;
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

function [A,next_Z] = predictShared(net,history,scales)
    next_Z = double(extractdata( ...
        nextNormalized(net,dlarray(history),scales.delta)));
    A = scales.mu+scales.sigma.*next_Z;
end

function [operators,states] = forecastShared(net,V,scales)
    history = V.history;
    state = V.initial;
    d = length(scales.mu);
    r = size(state,1);
    n = size(state,2);
    H = size(V.A,2);
    operators = NaN(d,H,n);
    states = NaN(r,H,n);
    for h = 1:H
        [A,next_Z] = predictShared(net,history,scales);
        if any(~isfinite(A(:)))
            return
        end

        operators(:,h,:) = reshape(A,d,1,n);
        state = applyOperators(A,state);
        states(:,h,:) = reshape(state,r,1,n);
        history = [history(d+1:end,:);next_Z];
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

function spectra = operatorSpectra(operators)
    r = round(sqrt(size(operators,1)));
    flat = reshape(operators,r*r,[]);
    spectra = complex(zeros(r,size(flat,2)));
    for k = 1:size(flat,2)
        spectra(:,k) = eig(reshape(flat(:,k),r,r));
    end

    spectra = reshape(spectra,r,size(operators,2),size(operators,3));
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