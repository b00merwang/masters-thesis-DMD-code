clear; clc; close all;

data_file = 'kolmogorov_flow_05_nn_diagnostic_results.mat';
baseline_file = 'kolmogorov_flow_04_nn_results.mat';
residual_file = 'kolmogorov_flow_12_residual_preservation_results.mat';
comparison_file = 'kolmogorov_flow_13_nn_comparison_results.mat';

assert(isfile(data_file) && isfile(baseline_file) ...
    && isfile(residual_file) && isfile(comparison_file), ...
    'Run Kolmogorov Codes 4, 5, 12, and 13 first.');

S = load(data_file,'D','V','scales','noise','r','w','p','width', ...
    'seeds','l2','history_noise','n_fit','n_train','n_test', ...
    'dt','previously_explored_record');

F = load(baseline_file,'origins','frozen_A','frozen_B');

R = load(residual_file,'unresolved_change_squared_error', ...
    'field_energy','origins','r','w','n_fit','n_train');

C = load(comparison_file,'baseline_table','nn_summary_table', ...
    'r','w','origins');

D = S.D;
V = S.V;
scales = S.scales;
noise = S.noise;

r = S.r;
w = S.w;
p = S.p;
seeds = S.seeds;

l2 = S.l2;
history_noise = S.history_noise;

n_fit = S.n_fit;
n_train = S.n_train;
n_test = S.n_test;

dt = S.dt;
previously_explored_record = S.previously_explored_record;
origins = F.origins;

d = r*r;
H = size(V.A,2);
n_origins = size(V.A,3);

width = 8;
sample_iterations = [0 1 10 20 40 80];
horizons = [1 5 10 20];

training_names = ["Operator only";"Operator + flow"];

assert(p == 5 && H == max(horizons));
assert(R.r == r && C.r == r && R.w == w && C.w == w);
assert(R.n_fit == n_fit && R.n_train == n_train);
assert(isequal(origins(:),R.origins(:)));
assert(isequal(origins(:),C.origins(:)));
assert(all(origins+H <= n_train));
assert(scales.field > 0);

unresolved_energy = permute( ...
    R.unresolved_change_squared_error(1,:,:),[1 3 2]);

saved_energy = reshape(R.field_energy',1,H,n_origins);

assert(norm(saved_energy(:)-V.field_energy(:)) ...
    /max(1,norm(V.field_energy(:))) < 1e-10);

% Same augmented fitting histories, targets, and scales as before.
X_aug = [D.fit_X,D.fit_X+noise,D.fit_X-noise];

last_Z = X_aug(end-d+1:end,:);
target_Z = (D.fit_A-scales.mu)./scales.sigma;

target_change = ...
    (repmat(target_Z,1,3)-last_Z)./scales.delta;

% Each column represents one entry's five history features.
dlX = dlarray(entryFeatures(X_aug,scales.delta),"CB");
dlY = dlarray(target_change);

dlLast = dlarray(last_Z);
dlB0 = dlarray(repmat(D.fit_B0,1,3));
dlB1 = dlarray(repmat(D.fit_B1,1,3));

baseline_table = C.baseline_table;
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

n_fitting_operator_times = size(D.fit_A,2)

parameter_count = (p+1)*width+(width+1)

original_parameter_count = ...
    (d*p+1)*S.width+(S.width+1)*d

assert(parameter_count == 57);

disp('One shared NN is applied to all standardized matrix entries.');
disp('Entry histories come from the same fitting times and are correlated.');
disp('Training settings and normalization are retained from the larger NN.');
disp('Fixed iteration budgets are used; no best checkpoint is selected.');

results_file = 'kolmogorov_flow_14_shared_nn_results.mat';

for j = 1:n_seeds

    rng(seeds(j));

    layers = [
        featureInputLayer(p,Normalization="none")
        fullyConnectedLayer(width)
        tanhLayer
        fullyConnectedLayer(1,WeightsInitializer="zeros", ...
            BiasInitializer="zeros")];

    initial_net = dlupdate(@double,dlnetwork(layers));

    count = sum(cellfun(@numel,initial_net.Learnables.Value));
    assert(count == parameter_count);

    for policy = 1:2

        net = initial_net;
        state = lbfgsState(HistorySize=20);

        use_flow = policy == 2;

        loss_function = @(model) dlfeval(@sharedLoss,model, ...
            dlX,dlY,dlLast,dlB0,dlB1,scales,l2,use_flow);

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

            % Stopped runs retain their last accepted weights.
            % Keep these seeds and record their actual update counts.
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

    % Save progress after each seed.
    save(results_file, ...
        'data_file','baseline_file','residual_file', ...
        'comparison_file','models','forecasts','actual_iterations', ...
        'solver_status','learning_values','forecast_values', ...
        'r','w','p','width','seeds','sample_iterations','horizons', ...
        'training_names','l2','history_noise','parameter_count', ...
        'original_parameter_count','n_fitting_operator_times', ...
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

% Compare the final iteration budget with the larger NN.
% Results from every budget remain available.
comparison_iteration_budget = sample_iterations(end)

comparison_values = zeros(4,9);

for policy = 1:2

    old_row = C.nn_summary_table.training == training_names(policy) ...
        & C.nn_summary_table.iteration == comparison_iteration_budget ...
        & C.nn_summary_table.steps == H;

    new_row = summary_table.training == training_names(policy) ...
        & summary_table.iteration_budget == comparison_iteration_budget;

    assert(sum(old_row) == 1 && sum(new_row) == 1);

    old = C.nn_summary_table(old_row,:);
    new = summary_table(new_row,:);

    comparison_values(policy,:) = [ ...
        1,policy,old.n_seeds, ...
        old.mean_operator_RMSE,old.mean_spectrum_RMSE, ...
        old.mean_preserved_error_Q,old.std_preserved_error_Q, ...
        old.n_better_both,old.n_better_persistence];

    comparison_values(2+policy,:) = [ ...
        2,policy,new.n_seeds, ...
        new.mean_operator_RMSE,new.mean_spectrum_RMSE, ...
        new.mean_preserved_error_Q,new.std_preserved_error_Q, ...
        new.n_better_both,new.n_better_persistence];

end

architectures = ["Large NN";"Shared NN"];

architecture = architectures(comparison_values(:,1));
training = training_names(comparison_values(:,2));

comparison_table = array2table(comparison_values(:,3:end), ...
    'VariableNames', ...
    {'n_seeds','operator_RMSE','spectrum_RMSE', ...
    'preserved_error_Q','std_field_error_Q', ...
    'n_better_both','n_better_persistence'});

comparison_table = addvars( ...
    comparison_table,architecture,training,'Before',1)

max_baseline_difference
max_initialization_difference

save(results_file, ...
    'learning_seed_table','seed_table','learning_table', ...
    'horizon_summary_table','summary_table','comparison_table', ...
    'comparison_iteration_budget','-append');

disp('Results saved. Creating MATLAB plots...');

figure

for policy = 1:2

    rows = learning_table.training == training_names(policy);

    subplot(2,1,policy)

    plot(learning_table.iteration_budget(rows), ...
        [learning_table.mean_fit_scaled_operator_RMSE(rows), ...
        learning_table.mean_val_scaled_operator_RMSE(rows)],'o-')

    xlabel('Iteration budget')
    ylabel('Scaled one-step operator RMSE')
    title(training_names(policy)+": shared NN")

    legend('Fitting','Validation','Location','best')

end

figure

for metric = 1:3

    subplot(3,1,metric)
    hold on

    for policy = 1:2

        rows = summary_table.training == training_names(policy);

        if metric == 1
            values = summary_table.mean_operator_RMSE(rows);
        elseif metric == 2
            values = summary_table.mean_spectrum_RMSE(rows);
        else
            values = summary_table.mean_preserved_error_Q(rows);
        end

        plot(summary_table.iteration_budget(rows),values,'o-')

    end

    if metric == 1

        yline(baseline_table.frozen_operator_RMSE(end),'k--')

        ylabel('Operator RMSE')
        title('20-step validation: shared NN')

        legend([training_names;"Frozen DMD"],'Location','best')

    elseif metric == 2

        yline(baseline_table.frozen_spectrum_RMSE(end),'k--')

        ylabel('Spectrum RMSE')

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

disp('Code 14 finished. New shared NNs; validation only.');
disp('Iteration 0 is the previous-operator baseline.');
disp('Actual solver updates and stopping status are saved for every seed.');
disp('All checkpoints are retained; no best model was selected.');


function features = entryFeatures(history,delta)

    d = length(delta);
    p = size(history,1)/d;

    changes = (history(d+1:end,:)-history(1:end-d,:)) ...
        ./repmat(delta,p-1,1);

    grouped = [history(end-d+1:end,:);changes];

    % Entry varies fastest, followed by operator time.
    features = reshape( ...
        permute(reshape(grouped,d,p,[]),[2 1 3]),p,[]);

end


function [loss,gradients] = sharedLoss( ...
    net,X,Y,last_Z,B0,B1,scales,l2,use_flow)

    d = length(scales.mu);

    changes = reshape(stripdims(forward(net,X)),d,[]);

    loss = mean((changes-Y).^2,'all');

    if use_flow

        mu = dlarray(scales.mu);
        sigma = dlarray(scales.sigma);
        delta = dlarray(scales.delta);

        A = mu+sigma.*(last_Z+delta.*changes);

        predicted_B = applyOperators(A,B0);

        loss = loss ...
            +mean((predicted_B-B1).^2,'all')/scales.field;

    end

    for k = 1:height(net.Learnables)

        if strcmp(net.Learnables.Parameter{k},'Weights')

            loss = loss ...
                +0.5*l2*sum(net.Learnables.Value{k}.^2,'all');

        end

    end

    gradients = dlgradient(loss,net.Learnables);

end


function [A,next_Z] = predictShared(net,history,scales)

    d = length(scales.mu);

    features = dlarray( ...
        entryFeatures(history,scales.delta),"CB");

    changes = reshape( ...
        double(extractdata(forward(net,features))),d,[]);

    next_Z = history(end-d+1:end,:)+scales.delta.*changes;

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