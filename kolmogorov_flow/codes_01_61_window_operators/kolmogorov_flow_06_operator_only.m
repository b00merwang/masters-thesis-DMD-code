clear; clc; close all;

source_file = 'kolmogorov_flow_05_nn_diagnostic_results.mat';
assert(isfile(source_file),'Run Kolmogorov Code 5 first.');

S = load(source_file,'D','V','scales','noise','r','w','p','width','seeds', ...
    'n_fit','n_train','n_test','l2','history_noise','sample_iterations', ...
    'horizons','models','completed','one_step_table','rollout_table', ...
    'baseline_horizon_table','dt','previously_explored_record');

D = S.D; V = S.V; scales = S.scales;
r = S.r; w = S.w; p = S.p; width = S.width;
seeds = S.seeds; noise = S.noise;
n_fit = S.n_fit; n_train = S.n_train; n_test = S.n_test;
l2 = S.l2; history_noise = S.history_noise;
sample_iterations = S.sample_iterations;
horizons = S.horizons;
baseline_horizon_table = S.baseline_horizon_table;
joint_one_step = S.one_step_table;
joint_rollout = S.rollout_table;
dt = S.dt;
previously_explored_record = S.previously_explored_record;

zero_index = find(sample_iterations == 0,1);
assert(~isempty(zero_index) && all(S.completed(:,zero_index)));
initial_models = S.models(:,zero_index);
clear S

d = r*r;
H = size(V.A,2);
n_seeds = length(seeds);
n_checkpoints = length(sample_iterations);
n_horizons = length(horizons);

% Same fitting examples, noise, targets, and scales as Code 5.
X_aug = [D.fit_X,D.fit_X+noise,D.fit_X-noise];
last_Z = X_aug(end-d+1:end,:);
target_Z = (D.fit_A-scales.mu)./scales.sigma;
target_change = (repmat(target_Z,1,3)-last_Z)./scales.delta;
dlX = dlarray(makeFeatures(X_aug,scales.delta),"CB");
dlY = dlarray(target_change,"CB");

models = cell(n_seeds,n_checkpoints);
forecasts = cell(n_seeds,n_checkpoints);
completed = false(n_seeds,n_checkpoints);
one_step_data = NaN(n_seeds*n_checkpoints,9);
rollout_data = NaN(n_seeds*n_checkpoints*n_horizons,11);
initialization_difference = zeros(n_seeds,1);
first_step_difference = NaN(n_seeds,n_checkpoints);

results_file = 'kolmogorov_flow_06_operator_only_results.mat';

n_fitting_examples = size(D.fit_X,2)
n_augmented_examples = size(X_aug,2)
parameter_count = (d*p+1)*width+(width+1)*d

disp('Training loss: scaled operator MSE + the same weight penalty.');
disp('Flow errors are measured, but do not enter training.');
disp('Fixed checkpoints only. No test evaluation or model selection.');

for j = 1:n_seeds

    rng(seeds(j));
    layers = [
        featureInputLayer(d*p,Normalization="none")
        fullyConnectedLayer(width)
        tanhLayer
        fullyConnectedLayer(d,WeightsInitializer="zeros", ...
            BiasInitializer="zeros")];

    net = dlupdate(@double,dlnetwork(layers));

    % Verify identical starting weights for the paired seed.
    previous_net = initial_models{j};
    for k = 1:height(net.Learnables)
        current = double(extractdata(net.Learnables.Value{k}));
        previous = double(extractdata(previous_net.Learnables.Value{k}));
        initialization_difference(j) = max(initialization_difference(j), ...
            max(abs(current(:)-previous(:))));
    end
    assert(initialization_difference(j) < 1e-12, ...
        'Initial weights differ from Code 5.');

    state = lbfgsState(HistorySize=20);
    loss_function = @(model) dlfeval(@operatorLoss,model,dlX,dlY,l2);
    last_iteration = 0;
    stopped = false;

    fprintf('Operator-only training: seed %d of %d...\n',seeds(j),n_seeds);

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

        fit_A = predictOperators(net,D.fit_X,scales);
        observed_A = predictOperators(net,D.val_X,scales);

        [fit_stats,~] = oneStepMetrics(fit_A, ...
            D.fit_A,D.fit_B0,D.fit_B1,scales);
        [val_stats,reset_states] = oneStepMetrics(observed_A, ...
            D.val_A,D.val_B0,D.val_B1,scales);

        observed_A = reshape(observed_A,d,H,[]);
        reset_states = reshape(reset_states,r,H,[]);
        observed_states = advanceStates(observed_A,V.initial);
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
            'First-step predictions disagree: check the indexing.');

        row = (j-1)*n_checkpoints+c;
        one_step_data(row,:) = [seeds(j),requested_iteration, ...
            fit_stats(1),val_stats(1),fit_stats(2),val_stats(2), ...
            fit_stats(3),val_stats(3),fieldError(reset_states,V,H)];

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

        models{j,c} = net;
        forecasts{j,c} = struct('observed_A',observed_A, ...
            'reset_states',reset_states,'observed_states',observed_states, ...
            'recursive_A',recursive_A,'recursive_B',recursive_B);
        completed(j,c) = true;

        fprintf('  Iteration %d: fit operator %.4g, validation operator %.4g, rollout Q %.4g\n', ...
            requested_iteration,fit_stats(1),val_stats(1), ...
            fieldError(recursive_B,V,H));

        if stopped
            break
        end
    end

    save(results_file,'source_file','models','forecasts','completed', ...
        'one_step_data','rollout_data','sample_iterations','horizons', ...
        'initialization_difference','first_step_difference', ...
        'r','w','p','width','seeds','scales','V','D','l2','noise', ...
        'history_noise','n_fit','n_train','n_test','dt', ...
        'baseline_horizon_table','previously_explored_record','-v7.3');
end

one_step_names = {'seed','iteration','fit_operator_RMSE','val_operator_RMSE', ...
    'fit_scaled_operator_RMSE','val_scaled_operator_RMSE', ...
    'fit_error_B','val_error_B','val_error_Q'};
rollout_names = {'seed','iteration','steps','observed_operator_RMSE', ...
    'recursive_operator_RMSE','reset_state_error_B','observed_history_error_B', ...
    'recursive_error_B','reset_state_error_Q','observed_history_error_Q', ...
    'recursive_error_Q'};

one_step_data = one_step_data(~isnan(one_step_data(:,1)),:);
rollout_data = rollout_data(~isnan(rollout_data(:,1)),:);
one_step_table = array2table(one_step_data,'VariableNames',one_step_names);
rollout_table = array2table(rollout_data,'VariableNames',rollout_names);

summary = NaN(n_checkpoints,9);
for c = 1:n_checkpoints
    rows = one_step_data(:,2) == sample_iterations(c);
    summary(c,1:2) = [sample_iterations(c),sum(rows)];
    if any(rows)
        summary(c,3:end) = mean(one_step_data(rows,3:end),1);
    end
end
one_step_summary_table = array2table(summary,'VariableNames', ...
    [{'iteration','n_seeds'},one_step_names(3:end)])

% Compare only matching seeds at matching iterations.
% Both methods use the same metrics and validation forecast origins.
training_names = ["Operator only";"Operator + flow"];
comparison_values = NaN(2*n_checkpoints,9);
row = 0;

for c = 1:n_checkpoints

    iteration = sample_iterations(c);
    current_seeds = one_step_table.seed(one_step_table.iteration == iteration);
    previous_seeds = joint_one_step.seed(joint_one_step.iteration == iteration);
    paired_seeds = intersect(current_seeds,previous_seeds);

    for method = 1:2

        row = row+1;
        comparison_values(row,1:3) = [method,iteration,length(paired_seeds)];
        if isempty(paired_seeds)
            continue
        end

        if method == 1
            T = one_step_table;
            R = rollout_table;
        else
            T = joint_one_step;
            R = joint_rollout;
        end

        selected_T = T.iteration == iteration & ismember(T.seed,paired_seeds);
        selected_R = R.iteration == iteration & R.steps == H ...
            & ismember(R.seed,paired_seeds);
        assert(sum(selected_T) == length(paired_seeds) ...
            && sum(selected_R) == length(paired_seeds));

        comparison_values(row,4:9) = [mean(T.val_operator_RMSE(selected_T)), ...
            mean(T.val_scaled_operator_RMSE(selected_T)), ...
            mean(T.val_error_B(selected_T)), ...
            mean(R.recursive_operator_RMSE(selected_R)), ...
            mean(R.recursive_error_B(selected_R)), ...
            mean(R.recursive_error_Q(selected_R))];
    end
end

training = training_names(comparison_values(:,1));
comparison_table = array2table(comparison_values(:,2:end),'VariableNames', ...
    {'iteration','n_paired_seeds','val_operator_RMSE', ...
    'val_scaled_operator_RMSE','val_one_step_error_B', ...
    'val_recursive_operator_RMSE','val_recursive_error_B', ...
    'val_recursive_error_Q'});
comparison_table = addvars(comparison_table,training,'Before',1)

% Initial zero-output networks must reproduce the previous baseline.
current = one_step_table(one_step_table.iteration == 0,:);
previous = joint_one_step(joint_one_step.iteration == 0,:);
current = sortrows(current,'seed');
previous = sortrows(previous,'seed');
assert(isequal(current.seed,previous.seed));
columns = {'fit_operator_RMSE','val_operator_RMSE', ...
    'fit_error_B','val_error_B','val_error_Q'};
difference = current{:,columns}-previous{:,columns};
baseline_reproduction_difference = max(abs(difference(:)))
max_initialization_difference = max(initialization_difference)
max_first_step_relative_difference = max(first_step_difference(:),[],'omitnan')
assert(baseline_reproduction_difference < 1e-10);

save(results_file,'one_step_table','rollout_table','one_step_summary_table', ...
    'comparison_table','training_names','joint_one_step','joint_rollout', ...
    'baseline_reproduction_difference','max_initialization_difference', ...
    'max_first_step_relative_difference','-append');

disp('Results saved. Creating MATLAB plots...');

figure
subplot(2,1,1)
plot(one_step_summary_table.iteration, ...
    [one_step_summary_table.fit_scaled_operator_RMSE, ...
    one_step_summary_table.val_scaled_operator_RMSE],'o-')
xlabel('Training iteration')
ylabel('Scaled one-step operator RMSE')
legend('Fitting','Validation')

subplot(2,1,2)
plot(one_step_summary_table.iteration, ...
    [one_step_summary_table.fit_error_B,one_step_summary_table.val_error_B],'o-')
xlabel('Training iteration')
ylabel('Relative one-step coefficient error')
legend('Fitting','Validation')

figure
for method = 1:2
    selected = comparison_table.training == training_names(method);
    subplot(2,1,1)
    hold on
    plot(comparison_table.iteration(selected), ...
        comparison_table.val_scaled_operator_RMSE(selected),'o-')
    subplot(2,1,2)
    hold on
    plot(comparison_table.iteration(selected), ...
        comparison_table.val_recursive_error_Q(selected),'o-')
end
subplot(2,1,1)
hold off
xlabel('Training iteration')
ylabel('Validation operator RMSE (scaled)')
legend(training_names)

subplot(2,1,2)
yline(baseline_horizon_table.frozen_error_Q(end),'--')
yline(baseline_horizon_table.persistence_error_Q(end),':')
hold off
xlabel('Training iteration')
ylabel('20-step validation field error')
legend([training_names;"Frozen DMD";"Field persistence"])

disp('Code 6 finished. Operator-only control; no test evaluation.');


function features = makeFeatures(history,delta)
    d = length(delta);
    p = size(history,1)/d;
    changes = (history(d+1:end,:)-history(1:end-d,:)) ...
        ./repmat(delta,p-1,1);
    features = [history(end-d+1:end,:);changes];
end


function states = applyOperators(A,previous)
    r = size(previous,1);
    states = reshape(sum(reshape(A,r,r,[]) ...
        .*reshape(previous,1,r,[]),2),r,[]);
end


function [loss,gradients] = operatorLoss(net,X,Y,l2)
    changes = forward(net,X);
    loss = mean((changes-Y).^2,'all');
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
        sqrt(mean(scaled.^2,'all')),norm(states-B1,'fro')/norm(B1,'fro')];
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