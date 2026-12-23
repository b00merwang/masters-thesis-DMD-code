clear; clc; close all;

source_file = 'kolmogorov_flow_14_shared_nn_results.mat';
assert(isfile(source_file),'Run Kolmogorov Code 14 first.');

S = load(source_file,'D','V','scales','noise','r','w','p','width', ...
    'seeds','l2','history_noise','n_fit','n_train','n_test','dt', ...
    'previously_explored_record','origins','H','unresolved_energy', ...
    'baseline_table','models','sample_iterations');

D = S.D;
V = S.V;
scales = S.scales;

r = S.r;
w = S.w;
p = S.p;
width = S.width;

seeds = S.seeds;
l2 = S.l2;
history_noise = S.history_noise;

n_fit = S.n_fit;
n_train = S.n_train;
n_test = S.n_test;

dt = S.dt;
previously_explored_record = S.previously_explored_record;

origins = S.origins;
H = S.H;

unresolved_energy = S.unresolved_energy;
baseline_table = S.baseline_table;

zero_index = find(S.sample_iterations == 0,1);
assert(~isempty(zero_index));

initial_models = reshape(S.models(1,:,zero_index),[],1);

d = r*r;
sequence_length = 5;

sample_iterations = [0 1 10 20 40 80];
horizons = [1 5 10 20];

training_names = ["One-step";"Recursive-5"];

n_fitting_operator_times = size(D.fit_A,2);
n_sequences = n_fitting_operator_times-sequence_length+1;

assert(n_sequences > 0 && p == 5 && width == 8);
assert(n_fitting_operator_times == n_fit-w-p);
assert(H == max(horizons) && all(origins+H <= n_train));

% Both methods receive the same five targets in each fitting window.
clean_history = D.fit_X(:,1:n_sequences);
noise = S.noise(:,1:n_sequences);

X_aug = [clean_history, ...
    clean_history+noise,clean_history-noise];

Z_targets = (D.fit_A-scales.mu)./scales.sigma;

target_windows = zeros(d,3*n_sequences,sequence_length);

for step = 1:sequence_length

    columns = step:step+n_sequences-1;

    target_windows(:,:,step) = ...
        repmat(Z_targets(:,columns),1,3);

end

dlHistory = dlarray(X_aug);
dlTargets = dlarray(target_windows);

fitting_origin_snapshots = w+p+(0:n_sequences-1);

last_fitting_target_snapshot = ...
    fitting_origin_snapshots(end)+sequence_length;

assert(last_fitting_target_snapshot == n_fit);

n_fitting_sequences = n_sequences

n_augmented_sequences = size(X_aug,2)

parameter_count = (p+1)*width+(width+1)

fitting_origin_snapshot_range = ...
    [fitting_origin_snapshots(1),fitting_origin_snapshots(end)]

last_fitting_target_snapshot

assert(parameter_count == 57);

disp('Both methods use the same five targets and initial weights.');
disp('One-step resets its history to observed fitting operators.');
disp('Recursive-5 feeds predictions back through all five steps.');
disp('Both losses contain operator error and the same weight penalty.');

reference_spectra = operatorSpectra(V.A);

previous_fit = ...
    scales.mu+scales.sigma.*D.fit_X(end-d+1:end,:);

previous_val = ...
    scales.mu+scales.sigma.*D.val_X(end-d+1:end,:);

previous_one_step = [ ...
    rmsValue(previous_fit-D.fit_A), ...
    rmsValue(previous_val-D.val_A)];

n_seeds = length(seeds);
n_checkpoints = length(sample_iterations);
n_horizons = length(horizons);

models = cell(2,n_seeds,n_checkpoints);
forecasts = cell(2,n_seeds,n_checkpoints);

actual_iterations = zeros(2,n_seeds,n_checkpoints);
solver_status = strings(2,n_seeds,n_checkpoints);

learning_values = zeros(0,8);
forecast_values = zeros(0,8);

max_baseline_difference = 0;
max_initialization_difference = 0;

results_file = 'kolmogorov_flow_15_shared_rollout_results.mat';

clear S

for j = 1:n_seeds

    initial_net = initial_models{j};

    assert(~isempty(initial_net));

    assert(sum(cellfun(@numel,initial_net.Learnables.Value)) ...
        == parameter_count);

    for policy = 1:2

        net = initial_net;
        state = lbfgsState(HistorySize=20);

        recursive = policy == 2;

        loss_function = @(model) dlfeval(@sequenceLoss,model, ...
            dlHistory,dlTargets,scales.delta,l2,recursive);

        iteration = 0;
        stopped = false;
        reason = "active";

        fprintf('Training %s, seed %d...\n', ...
            training_names(policy),seeds(j));

        for c = 1:n_checkpoints

            budget = sample_iterations(c);

            while iteration < budget && ~stopped

                [candidate,state] = lbfgsupdate( ...
                    net,loss_function,state, ...
                    LineSearchMethod="strong-wolfe", ...
                    MaxNumLineSearchIterations=40, ...
                    NumLossFunctionOutputs=2);

                diagnostics = [ ...
                    scalarValue(state.Loss), ...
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

                net = candidate;
                iteration = iteration+1;

                if diagnostics(2) < 1e-9 || diagnostics(3) < 1e-12
                    stopped = true;
                    reason = "converged";
                end

            end

            models{policy,j,c} = net;
            actual_iterations(policy,j,c) = iteration;
            solver_status(policy,j,c) = reason;

            if budget == 0 && policy == 2

                paired = models{1,j,c};

                for k = 1:height(net.Learnables)

                    a = double(extractdata( ...
                        net.Learnables.Value{k}));

                    b = double(extractdata( ...
                        paired.Learnables.Value{k}));

                    max_initialization_difference = max( ...
                        max_initialization_difference, ...
                        max(abs(a(:)-b(:))));

                end

            end

            % Common one-step diagnostics use observed histories.
            fit_A = predictShared(net,D.fit_X,scales);
            val_A = predictShared(net,D.val_X,scales);

            fit_error = fit_A-D.fit_A;
            val_error = val_A-D.val_A;

            entry_scale = scales.sigma.*scales.delta;

            one_step = [ ...
                rmsValue(fit_error), ...
                rmsValue(val_error), ...
                rmsValue(fit_error./entry_scale), ...
                rmsValue(val_error./entry_scale)];

            learning_values(end+1,:) = [ ...
                policy,seeds(j),budget,iteration,one_step];

            % Both methods forecast autonomously during validation.
            [operators,states] = forecastShared(net,V,scales);

            spectrum_errors = matchedSpectrumErrors( ...
                operators,reference_spectra);

            forecasts{policy,j,c} = struct( ...
                'operators',operators, ...
                'states',states, ...
                'spectrum_errors',spectrum_errors);

            for h = 1:n_horizons

                steps = horizons(h);

                metrics = [ ...
                    rmsValue(operators(:,1:steps,:) ...
                        -V.A(:,1:steps,:)), ...
                    rmsValue(spectrum_errors(:,1:steps,:)), ...
                    fieldError(states,V,unresolved_energy,steps)];

                forecast_values(end+1,:) = [ ...
                    policy,seeds(j),budget,iteration,steps,metrics];

                if budget == 0

                    row = baseline_table.steps == steps;
                    assert(sum(row) == 1);

                    reference = [ ...
                        baseline_table.frozen_operator_RMSE(row), ...
                        baseline_table.frozen_spectrum_RMSE(row), ...
                        baseline_table.frozen_preserved_error_Q(row)];

                    max_baseline_difference = max( ...
                        max_baseline_difference, ...
                        max(abs(metrics-reference)));

                end

            end

            if budget == 0

                max_baseline_difference = max( ...
                    max_baseline_difference, ...
                    max(abs(one_step(1:2)-previous_one_step)));

            end

            fprintf(['  Budget %d, updates %d: ' ...
                'validation operator %.4g, ' ...
                '20-step spectrum %.4g, field %.4g (%s)\n'], ...
                budget,iteration,one_step(2), ...
                metrics(2),metrics(3),reason);

        end

    end

    % Save every seed, including runs that stopped early.
    save(results_file, ...
        'source_file','models','forecasts', ...
        'actual_iterations','solver_status','learning_values', ...
        'forecast_values','r','w','p','width','seeds','l2', ...
        'history_noise','sequence_length','sample_iterations', ...
        'horizons','training_names','n_fitting_sequences', ...
        'n_augmented_sequences','parameter_count', ...
        'fitting_origin_snapshots','last_fitting_target_snapshot', ...
        'D','V','scales','noise','origins','H','unresolved_energy', ...
        'n_fit','n_train','n_test','dt','previously_explored_record', ...
        'baseline_table','max_baseline_difference', ...
        'max_initialization_difference','-v7.3');

end

assert(max_baseline_difference < 1e-8);
assert(max_initialization_difference < 1e-12);

training = training_names(learning_values(:,1));

learning_seed_table = array2table(learning_values(:,2:end), ...
    'VariableNames', ...
    {'seed','iteration_budget','actual_iteration', ...
    'fit_operator_RMSE','val_operator_RMSE', ...
    'fit_scaled_operator_RMSE','val_scaled_operator_RMSE'});

learning_seed_table = addvars( ...
    learning_seed_table,training,'Before',1);

training = training_names(forecast_values(:,1));

seed_table = array2table(forecast_values(:,2:end), ...
    'VariableNames', ...
    {'seed','iteration_budget','actual_iteration','steps', ...
    'operator_RMSE','spectrum_RMSE','preserved_error_Q'});

seed_table = addvars(seed_table,training,'Before',1);

summary_values = zeros(0,11);
learning_summary = zeros(0,6);

for c = 1:n_checkpoints

    for policy = 1:2

        selected = learning_values(:,1) == policy ...
            & learning_values(:,3) == sample_iterations(c);

        learning_summary(end+1,:) = [ ...
            policy,sample_iterations(c), ...
            mean(learning_values(selected,5:8),1)];

        for h = 1:n_horizons

            selected = forecast_values(:,1) == policy ...
                & forecast_values(:,3) == sample_iterations(c) ...
                & forecast_values(:,5) == horizons(h);

            values = forecast_values(selected,:);
            row = baseline_table.steps == horizons(h);

            spectrum_better = values(:,7) ...
                < baseline_table.frozen_spectrum_RMSE(row)-1e-10;

            flow_better = values(:,8) ...
                < baseline_table.frozen_preserved_error_Q(row)-1e-10;

            persistence_better = values(:,8) ...
                < baseline_table.persistence_error_Q(row)-1e-10;

            spread = Inf;

            if all(isfinite(values(:,8)))
                spread = std(values(:,8));
            end

            summary_values(end+1,:) = [ ...
                policy,sample_iterations(c),horizons(h), ...
                size(values,1),sum(values(:,4) > 0), ...
                mean(values(:,6:8),1),spread, ...
                sum(spectrum_better & flow_better), ...
                sum(persistence_better)];

        end

    end

end

training = training_names(learning_summary(:,1));

learning_table = array2table(learning_summary(:,2:end), ...
    'VariableNames', ...
    {'iteration_budget','mean_fit_operator_RMSE', ...
    'mean_val_operator_RMSE','mean_fit_scaled_operator_RMSE', ...
    'mean_val_scaled_operator_RMSE'});

learning_table = addvars(learning_table,training,'Before',1)

training = training_names(summary_values(:,1));

horizon_summary_table = array2table(summary_values(:,2:end), ...
    'VariableNames', ...
    {'iteration_budget','steps','n_seeds','n_trained_seeds', ...
    'mean_operator_RMSE','mean_spectrum_RMSE', ...
    'mean_preserved_error_Q','std_preserved_error_Q', ...
    'n_better_both','n_better_persistence'});

horizon_summary_table = addvars( ...
    horizon_summary_table,training,'Before',1);

summary_table = horizon_summary_table( ...
    horizon_summary_table.steps == H,:)

horizon_table = horizon_summary_table( ...
    horizon_summary_table.iteration_budget == sample_iterations(end),:)

% Compare matching seeds directly at the 20-step horizon.
paired_values = zeros(n_checkpoints,6);

for c = 1:n_checkpoints

    selected = forecast_values(:,3) == sample_iterations(c) ...
        & forecast_values(:,5) == H;

    one = sortrows(forecast_values(selected ...
        & forecast_values(:,1) == 1,:),2);

    five = sortrows(forecast_values(selected ...
        & forecast_values(:,1) == 2,:),2);

    assert(isequal(one(:,2),five(:,2)) ...
        && size(one,1) == n_seeds);

    improved = five(:,6:8) < one(:,6:8)-1e-10;

    paired_values(c,:) = [ ...
        sample_iterations(c),size(one,1), ...
        sum(improved,1), ...
        sum(improved(:,2) & improved(:,3))];

end

paired_table = array2table(paired_values,'VariableNames', ...
    {'iteration_budget','n_paired_seeds','n_better_operator', ...
    'n_better_spectrum','n_better_field','n_better_both'})

max_baseline_difference
max_initialization_difference

save(results_file, ...
    'learning_seed_table','seed_table','learning_table', ...
    'horizon_summary_table','summary_table','horizon_table', ...
    'paired_table','-append');

disp('Results saved. Creating MATLAB plots...');

figure

for metric = 1:2

    subplot(2,1,metric)
    hold on

    for policy = 1:2

        rows = summary_table.training == training_names(policy);

        if metric == 1
            values = summary_table.mean_spectrum_RMSE(rows);
        else
            values = summary_table.mean_preserved_error_Q(rows);
        end

        plot(summary_table.iteration_budget(rows),values,'o-')

    end

    if metric == 1

        yline(baseline_table.frozen_spectrum_RMSE(end),'k--')
        ylabel('Spectrum RMSE')
        title('20-step autonomous validation')

        legend([training_names;"Frozen DMD"],'Location','best')

    else

        yline(baseline_table.frozen_preserved_error_Q(end),'k--')
        yline(baseline_table.persistence_error_Q(end),'k:')

        set(gca,'YScale','log')
        ylabel('Relative field error')

        legend([training_names;"Frozen DMD";"Field persistence"], ...
            'Location','best')

    end

    hold off
    xlabel('Iteration budget')

end

figure

for metric = 1:3

    subplot(3,1,metric)
    hold on

    for policy = 1:2

        rows = horizon_table.training == training_names(policy);

        if metric == 1
            values = horizon_table.mean_operator_RMSE(rows);
        elseif metric == 2
            values = horizon_table.mean_spectrum_RMSE(rows);
        else
            values = horizon_table.mean_preserved_error_Q(rows);
        end

        plot(horizons,values,'o-')

    end

    if metric == 1

        plot(horizons,baseline_table.frozen_operator_RMSE,'k--')
        ylabel('Operator RMSE')

        title(sprintf('Iteration budget %d',sample_iterations(end)))

        legend([training_names;"Frozen DMD"],'Location','best')

    elseif metric == 2

        plot(horizons,baseline_table.frozen_spectrum_RMSE,'k--')
        ylabel('Spectrum RMSE')

        legend([training_names;"Frozen DMD"],'Location','best')

    else

        plot(horizons,baseline_table.frozen_preserved_error_Q,'k--')
        plot(horizons,baseline_table.persistence_error_Q,'k:')

        ylabel('Relative field error')

        legend([training_names;"Frozen DMD";"Field persistence"], ...
            'Location','best')

    end

    hold off
    xlabel('Forecast steps')

end

disp('Code 15 finished. Matched operator-only training; validation only.');
disp('All checkpoints and seeds are retained; no best model was selected.');
disp('One-step uses observed history at every training step.');
disp('Recursive-5 uses predictions throughout each fitting rollout.');


function [loss,gradients] = sequenceLoss( ...
    net,history,Y,delta,l2,recursive)

    sequence_length = size(Y,3);
    loss = 0;

    for step = 1:sequence_length

        next_Z = nextNormalized(net,history,delta);
        target = Y(:,:,step);

        loss = loss ...
            +mean(((next_Z-target)./delta).^2,'all') ...
            /sequence_length;

        d = length(delta);

        if recursive
            history = [history(d+1:end,:);next_Z];
        else
            history = [history(d+1:end,:);target];
        end

    end

    for k = 1:height(net.Learnables)

        if strcmp(net.Learnables.Parameter{k},'Weights')

            loss = loss ...
                +0.5*l2*sum(net.Learnables.Value{k}.^2,'all');

        end

    end

    gradients = dlgradient(loss,net.Learnables);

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

    spectra = reshape( ...
        spectra,r,size(operators,2),size(operators,3));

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


function value = fieldError(states,V,unresolved,steps)

    difference = states(:,1:steps,:)-V.B(:,1:steps,:);

    if any(~isfinite(difference(:)))
        value = Inf;
        return
    end

    value = sqrt((sum(difference.^2,'all') ...
        +sum(unresolved(:,1:steps,:),'all')) ...
        /sum(V.field_energy(:,1:steps,:),'all'));

    if ~isfinite(value)
        value = Inf;
    end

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

                    value = cost(current_row,j-1) ...
                        -u(current_row+1)-v(j);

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