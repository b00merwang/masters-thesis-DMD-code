clear; clc; close all;

source_file = 'kolmogorov_flow_19_training_horizon_results.mat';
assert(isfile(source_file),'Run Kolmogorov Code 19 first.');

% Fix one fitting window before examining its forecast errors.
origin_snapshot = 200;
H = 20;
sample_iterations = [0 1 10 40 80 200 500 1000];
relative_operator_tolerance = 1e-3;

S = load(source_file,'D','models','sample_iterations','seeds', ...
    'scales','r','w','p','width','n_fit','moment_settings','moment_weight');

D = S.D;
scales = S.scales;
settings = S.moment_settings;
r = S.r; w = S.w; p = S.p; width = S.width;
n_fit = S.n_fit;
seeds = S.seeds;

zero_index = find(S.sample_iterations == 0);
assert(isscalar(zero_index));
initial_models = S.models(2,:,zero_index);

training_names = ["Operator only";"Operator + moments"];
moment_weights = [0,S.moment_weight];

% Remove regularization and augmentation for this fitting-only diagnostic.
weight_decay = 0;
history_noise = 0;

d = r*r;
column = origin_snapshot-w-p+1;
columns = column+(0:H-1);

assert(column >= 1 && columns(end) <= size(D.fit_A,2));
assert(origin_snapshot+H <= n_fit);
assert(p == 5 && width == 8 && settings.r == r);
assert(moment_weights(2) > 0 && isfinite(moment_weights(2)));

C.history = D.fit_X(:,column);
C.initial = D.fit_B0(:,column);
C.A = reshape(D.fit_A(:,columns),d,H,1);
C.B = reshape(D.fit_B1(:,columns),r,H,1);
C.moments = momentFeatures(reshape(C.A,d,[]),settings);
reference_spectra = operatorSpectra(C.A);

Y = reshape((D.fit_A(:,columns)-scales.mu)./scales.sigma,d,1,H);
T = reshape(C.moments,settings.order,1,H);

dlHistory = dlarray(C.history);
dlTargets = dlarray(Y);
dlMoments = dlarray(T);

n_seeds = length(seeds);
n_checkpoints = length(sample_iterations);
parameter_count = (p+1)*width+(width+1);

origin_snapshot
target_snapshot_range = [origin_snapshot+1,origin_snapshot+H]
parameter_count
weight_decay
history_noise
relative_operator_tolerance

training = training_names;
moment_weight = moment_weights(:);
loss_table = table(training,moment_weight)

disp('One clean fitting window. All forecasts are autonomous for 20 steps.');
disp('No validation or test forecasts are evaluated.');
disp('The tolerance below concerns operator error; spectra are scored separately.');

% Baselines on this same fitting window.
last_A = scales.mu+scales.sigma.*C.history(end-d+1:end,:);
frozen_A = repmat(last_A,1,H);
frozen_B = advanceStates(frozen_A,C.initial);
actual_B = advanceStates(C.A,C.initial);

frozen_metrics = memoryMetrics( ...
    frozen_A,frozen_B,C,scales,settings,reference_spectra);
actual_metrics = memoryMetrics( ...
    C.A,actual_B,C,scales,settings,reference_spectra);

persistent_B = repmat(C.initial,1,H);
persistence_error = norm(persistent_B(:)-C.B(:))/norm(C.B(:));

method = ["Frozen DMD";"Reduced-flow persistence"; ...
    "Actual operators (diagnostic)"];

baseline_table = array2table( ...
    [frozen_metrics;NaN(1,5),persistence_error;actual_metrics], ...
    'VariableNames',{'operator_RMSE','scaled_operator_RMSE', ...
    'relative_operator_error','spectrum_RMSE','moment_RMSE','error_B'});
baseline_table = addvars(baseline_table,method,'Before',1)

models = cell(2,n_seeds,n_checkpoints);
forecasts = cell(2,n_seeds,n_checkpoints);
completed = false(2,n_seeds);
log_values = zeros(0,13);
statuses = strings(0,1);
max_initialization_difference = 0;
max_baseline_difference = 0;

clear S D
results_file = 'kolmogorov_flow_21_memorization_results.mat';

for j = 1:n_seeds
    for policy = 1:2

        net = initial_models{j};
        assert(sum(cellfun(@numel,net.Learnables.Value)) == parameter_count);

        if policy == 2
            max_initialization_difference = max( ...
                max_initialization_difference, ...
                norm(weightValues(net)-weightValues(models{1,j,1})));
            assert(max_initialization_difference < 1e-12);
        end

        beta = moment_weights(policy);
        state = lbfgsState(HistorySize=20);
        iteration = 0;
        stopped = false;
        reason = "active";

        loss_function = @(model) dlfeval(@memoryLoss,model, ...
            dlHistory,dlTargets,dlMoments,scales,settings,beta);

        fprintf('Memorization: %s, seed %d...\n',training_names(policy),seeds(j));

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

            [current_loss,gradients] = loss_function(net);
            objective = scalarValue(current_loss);
            gradient_norm = gradientNorm(gradients);

            [A,B] = forecastShared(net,C,scales);
            metrics = memoryMetrics(A,B,C,scales,settings,reference_spectra);

            if budget == 0
                max_baseline_difference = max(max_baseline_difference, ...
                    max(abs(metrics-frozen_metrics)));
                assert(max_baseline_difference < 1e-8);
            end

            status = reason;
            if ~stopped
                status = "budget reached";
            end

            below_tolerance = metrics(3) <= relative_operator_tolerance;

            log_values(end+1,:) = [policy,seeds(j),budget,iteration, ...
                objective,gradient_norm,metrics,below_tolerance];
            statuses(end+1,1) = status;

            models{policy,j,c} = net;
            forecasts{policy,j,c} = struct('operators',A,'states',B);

            fprintf(['  Budget %d, updates %d: loss %.4g, ' ...
                'relative operator %.4g, spectrum %.4g (%s)\n'], ...
                budget,iteration,objective,metrics(3),metrics(4),status);
        end

        completed(policy,j) = true;

        save(results_file,'source_file','origin_snapshot','H','columns', ...
            'C','Y','T','reference_spectra','scales','settings', ...
            'training_names','moment_weights','seeds','r','w','p','width', ...
            'n_fit','sample_iterations','relative_operator_tolerance', ...
            'weight_decay','history_noise','parameter_count','baseline_table', ...
            'models','forecasts','completed','log_values','statuses', ...
            'max_initialization_difference','max_baseline_difference','-v7.3');
    end
end

training = training_names(log_values(:,1));

seed_table = array2table(log_values(:,2:end), ...
    'VariableNames',{'seed','iteration_budget','actual_iteration', ...
    'objective','gradient_norm','operator_RMSE','scaled_operator_RMSE', ...
    'relative_operator_error','spectrum_RMSE','moment_RMSE','error_B', ...
    'below_operator_tolerance'});
seed_table = addvars(seed_table,training,'Before',1);
seed_table.status = statuses;

summary_values = zeros(0,10);

for c = 1:n_checkpoints
    for policy = 1:2

        rows = log_values(:,1) == policy ...
            & log_values(:,3) == sample_iterations(c);
        current = log_values(rows,:);
        assert(size(current,1) == n_seeds);

        spread = Inf;
        if all(isfinite(current(:,9)))
            spread = std(current(:,9));
        end

        summary_values(end+1,:) = [policy,sample_iterations(c),n_seeds, ...
            mean(current(:,5)),mean(current(:,8)),mean(current(:,9)), ...
            spread,mean(current(:,10)),mean(current(:,12)),sum(current(:,13))];
    end
end

training = training_names(summary_values(:,1));
summary_table = array2table(summary_values(:,2:end), ...
    'VariableNames',{'iteration_budget','n_seeds','objective', ...
    'scaled_operator_RMSE','relative_operator_error', ...
    'std_relative_operator_error','spectrum_RMSE','error_B', ...
    'n_below_operator_tolerance'});
summary_table = addvars(summary_table,training,'Before',1);

final_summary_table = summary_table( ...
    summary_table.iteration_budget == sample_iterations(end),:)

final_seed_table = seed_table( ...
    seed_table.iteration_budget == sample_iterations(end), ...
    {'training','seed','actual_iteration','status','objective', ...
    'gradient_norm','relative_operator_error','spectrum_RMSE', ...
    'error_B','below_operator_tolerance'})

max_initialization_difference
max_baseline_difference

save(results_file,'seed_table','summary_table', ...
    'final_summary_table','final_seed_table','-append');

disp('Memorization results saved. Creating MATLAB plots...');

figure
for metric = 1:2

    subplot(2,1,metric)
    hold on

    for policy = 1:2
        rows = summary_table.training == training_names(policy);
        if metric == 1
            y = summary_table.relative_operator_error(rows);
        else
            y = summary_table.spectrum_RMSE(rows);
        end
        plot(sample_iterations,y,'o-')
    end

    if metric == 1
        plot([sample_iterations(1),sample_iterations(end)], ...
            repmat(frozen_metrics(3),1,2),'k--')
        ylabel('Relative operator error')
        title('One-window memorization: mean errors across seeds')
    else
        plot([sample_iterations(1),sample_iterations(end)], ...
            repmat(frozen_metrics(4),1,2),'k--')
        ylabel('Full-spectrum RMSE')
    end

    hold off
    xlabel('Iteration budget')
    legend([training_names;"Frozen DMD"],'Location','best')
end

figure
hold on
for policy = 1:2
    rows = summary_table.training == training_names(policy);
    losses = summary_table.objective(rows);
    plot(sample_iterations,losses/losses(1),'o-')
end
hold off
xlabel('Iteration budget')
ylabel('Objective / initial objective')
title('Each loss is normalized by its own initial value')
legend(training_names,'Location','best')

disp('Code 21 finished. Fitting-only memorization diagnostic.');
disp('error_B refers to reduced POD coefficients.');
disp('A small-window result does not establish generalization to other times.');


function [loss,gradients] = memoryLoss(net,history,Y,T,scales,settings,beta)

    H = size(Y,3);
    d = length(scales.delta);
    loss = 0;

    for step = 1:H

        next_Z = nextNormalized(net,history,scales.delta);
        loss = loss+mean( ...
            ((next_Z-Y(:,:,step))./scales.delta).^2,'all')/H;

        if beta > 0
            A = scales.mu+scales.sigma.*next_Z;
            moments = momentFeatures(A,settings);
            loss = loss+beta*mean( ...
                ((moments-T(:,:,step))./settings.error_scale).^2,'all')/H;
        end

        history = [history(d+1:end,:);next_Z];
    end

    gradients = dlgradient(loss,net.Learnables);
end


function value = gradientNorm(gradients)
    values = zeros(0,1);
    for k = 1:height(gradients)
        current = double(extractdata(gradients.Value{k}));
        values = [values;current(:)];
    end
    value = norm(values);
end


function metrics = memoryMetrics(A,B,C,scales,settings,reference)

    difference = A-C.A;
    scaled = difference./(scales.sigma.*scales.delta);
    errors = matchedSpectrumErrors(A,reference);
    moments = momentFeatures(reshape(A,size(A,1),[]),settings);
    moment_errors = (moments-C.moments)./settings.error_scale;

    metrics = [rmsValue(difference),rmsValue(scaled), ...
        norm(difference(:))/norm(C.A(:)),rmsValue(errors), ...
        rmsValue(moment_errors),norm(B(:)-C.B(:))/norm(C.B(:))];
    metrics(~isfinite(metrics)) = Inf;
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


function moments = momentFeatures(A,settings)

    if isa(A,'dlarray')
        A = stripdims(A);
    end

    r = settings.r;
    M = (reshape(A,r,r,[])-eye(r))/settings.matrix_scale;
    power = M;
    flat = reshape(power,r*r,[]);
    moments = sum(flat(1:r+1:r*r,:),1)/r;

    for k = 2:settings.order
        power = pagemtimes(power,M);
        flat = reshape(power,r*r,[]);
        moments = [moments;sum(flat(1:r+1:r*r,:),1)/r];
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