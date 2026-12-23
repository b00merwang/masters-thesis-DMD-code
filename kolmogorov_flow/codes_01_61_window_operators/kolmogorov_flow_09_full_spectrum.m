clear; clc; close all;

data_file = 'kolmogorov_flow_04_nn_results.mat';
joint_file = 'kolmogorov_flow_05_nn_diagnostic_results.mat';
operator_file = 'kolmogorov_flow_06_operator_only_results.mat';
change_file = 'kolmogorov_flow_08_change_svd_results.mat';
assert(isfile(data_file) && isfile(joint_file) ...
    && isfile(operator_file) && isfile(change_file), ...
    'Run Kolmogorov Codes 4, 5, 6, and 8 first.');

S = load(data_file,'A','B','V','origins','r','w','n_fit','n_train', ...
    'n_test','frozen_A','frozen_B','actual_B','frozen_metrics', ...
    'persistence_error','dt','previously_explored_record');
J = load(joint_file,'forecasts','completed','seeds','sample_iterations', ...
    'rollout_table','V','scales','r','w');
O = load(operator_file,'forecasts','completed','seeds','sample_iterations', ...
    'rollout_table','V','scales','r','w');
C = load(change_file,'q_values','diagnostic_operators','diagnostic_states', ...
    'anchored_comparison_table','anchors','origins','r','w');

A = S.A; B = S.B; V = S.V;
r = S.r; w = S.w; origins = S.origins;
n_fit = S.n_fit; n_train = S.n_train; n_test = S.n_test;
dt = S.dt;
previously_explored_record = S.previously_explored_record;
d = r*r;
H = size(V.A,2);
n_origins = size(V.A,3);

assert(J.r == r && O.r == r && C.r == r);
assert(J.w == w && O.w == w && C.w == w);
assert(isequal(J.V.A,V.A) && isequal(O.V.A,V.A));
assert(isequal(J.V.B,V.B) && isequal(O.V.B,V.B));
assert(isequal(J.V.initial,V.initial) && isequal(O.V.initial,V.initial));
assert(isequaln(J.scales,O.scales));
assert(isequal(C.origins,origins) && isequal(C.anchors,A(:,origins-w)));

% Discrete-time eigenvalues: the physical snapshot interval is unconfirmed.
reference_spectra = operatorSpectra(V.A);
assert(all(isfinite(reference_spectra(:))));

% Matching is independent at each step; it does not track mode identities.
test_values = reference_spectra(:,1,1);
[~,test_errors] = matchSpectrum(test_values(end:-1:1),test_values);
permutation_check = rmsValue(test_errors)
assert(permutation_check < 1e-12);

validation_indices = n_fit-w+1:size(A,2);
assert(isequal(A(:,validation_indices),reshape(V.A,d,[])));

previous_A = reshape(A(:,validation_indices-1),d,H,n_origins);
previous_B = B(:,w+validation_indices-1);
previous_states = applyOperators(reshape(previous_A,d,[]),previous_B);
previous_states = reshape(previous_states,r,H,n_origins);

[previous_metrics,previous_errors,previous_spectra] = ...
    measureForecast(previous_A,previous_states,V,reference_spectra);
[frozen_metrics,frozen_errors,frozen_spectra] = ...
    measureForecast(S.frozen_A,S.frozen_B,V,reference_spectra);
[actual_metrics,~,~] = ...
    measureForecast(V.A,S.actual_B,V,reference_spectra);

method = ["Previous operator (one-step)";"Frozen DMD (autonomous)"; ...
    "Actual operators (diagnostic)";"Field persistence"];
baseline_values = [previous_metrics;frozen_metrics;actual_metrics; ...
    NaN,NaN,NaN,S.persistence_error];
baseline_table = array2table(baseline_values,'VariableNames', ...
    {'spectrum_RMSE','spectral_radius_RMSE','operator_RMSE','field_error_Q'});
baseline_table = addvars(baseline_table,method,'Before',1)

baseline_reproduction_difference = max(abs( ...
    [frozen_metrics(3),frozen_metrics(2),frozen_metrics(4)]-S.frozen_metrics))
assert(baseline_reproduction_difference < 1e-10);
clear S

% Each spectral RMSE pools all 18 eigenvalues, 20 steps, and four origins.
% Errors are complex-plane distances after optimal one-to-one matching.
% Summary tables then average the individual seed RMSEs.
training_names = ["Operator only";"Operator + flow"];
sets = {O,J};
iterations = intersect(O.sample_iterations,J.sample_iterations);
seeds = intersect(O.seeds,J.seeds);
horizons = [1 5 10 20];
assert(H == max(horizons));

seed_results = NaN(2*length(iterations)*length(seeds),10);
horizon_results = NaN(2*length(iterations)*length(seeds)*length(horizons),7);
spectral_details = cell(2,length(seeds),length(iterations));
paired_seed_sets = cell(length(iterations),1);
reproduction_differences = [];
row = 0;
hrow = 0;

disp('Evaluating saved NN checkpoints. No training is performed.');

for c = 1:length(iterations)

    iteration = iterations(c);
    op_index = find(O.sample_iterations == iteration,1);
    joint_index = find(J.sample_iterations == iteration,1);
    paired_seeds = intersect(O.seeds(O.completed(:,op_index)), ...
        J.seeds(J.completed(:,joint_index)));
    paired_seed_sets{c} = paired_seeds;

    for policy = 1:2

        current = sets{policy};
        checkpoint = find(current.sample_iterations == iteration,1);

        for j = 1:length(paired_seeds)

            seed = paired_seeds(j);
            seed_index = find(current.seeds == seed,1);
            shared_index = find(seeds == seed,1);
            F = current.forecasts{seed_index,checkpoint};

            [one_step,one_errors,one_spectra] = measureForecast( ...
                F.observed_A,F.reset_states,V,reference_spectra);
            [recursive,recursive_errors,recursive_spectra] = measureForecast( ...
                F.recursive_A,F.recursive_B,V,reference_spectra);

            row = row+1;
            seed_results(row,:) = [policy,seed,iteration,one_step(1), ...
                recursive(1),recursive(2),recursive(3),recursive(4), ...
                sum(any(~isfinite(one_errors),1),'all'), ...
                sum(any(~isfinite(recursive_errors),1),'all')];

            spectral_details{policy,shared_index,c} = struct( ...
                'one_step_errors',one_errors,'recursive_errors',recursive_errors, ...
                'one_step_spectra',one_spectra,'recursive_spectra',recursive_spectra);

            for h = 1:length(horizons)
                steps = horizons(h);
                hrow = hrow+1;
                horizon_results(hrow,:) = [policy,seed,iteration,steps, ...
                    rmsValue(one_errors(:,1:steps,:)), ...
                    rmsValue(recursive_errors(:,1:steps,:)), ...
                    fieldError(F.recursive_B,V,steps)];
            end

            % New spectral scoring must not change old operator/flow metrics.
            R = current.rollout_table;
            selected = R.seed == seed & R.iteration == iteration & R.steps == H;
            assert(sum(selected) == 1);
            old = [R.recursive_operator_RMSE(selected),R.recursive_error_Q(selected)];
            reproduction_differences(end+1) = relativeDifference( ...
                recursive(3:4),old);

        end
    end

    fprintf('Finished iteration %d: %d paired seeds.\n',iteration,length(paired_seeds));
end

seed_results = seed_results(1:row,:);
horizon_results = horizon_results(1:hrow,:);
assert(row > 0,'No paired saved checkpoints were found.');

training = training_names(seed_results(:,1));
nn_seed_table = array2table(seed_results(:,2:end),'VariableNames', ...
    {'seed','iteration','one_step_spectrum_RMSE','recursive_spectrum_RMSE', ...
    'recursive_radius_RMSE','recursive_operator_RMSE','recursive_field_error_Q', ...
    'invalid_one_step_frames','invalid_recursive_frames'});
nn_seed_table = addvars(nn_seed_table,training,'Before',1);

summary = NaN(2*length(iterations),9);
row = 0;
for c = 1:length(iterations)
    for policy = 1:2
        row = row+1;
        selected = seed_results(:,1) == policy & seed_results(:,3) == iterations(c);
        summary(row,1:3) = [policy,iterations(c),sum(selected)];
        if any(selected)
            values = seed_results(selected,:);
            summary(row,4:9) = [mean(values(:,4)),mean(values(:,5)), ...
                std(values(:,5)),mean(values(:,8)), ...
                sum(values(:,5) < frozen_metrics(1)-1e-10), ...
                sum(values(:,4) < previous_metrics(1)-1e-10)];
        end
    end
end

training = training_names(summary(:,1));
nn_summary_table = array2table(summary(:,2:end),'VariableNames', ...
    {'iteration','n_paired_seeds','mean_one_step_spectrum_RMSE', ...
    'mean_recursive_spectrum_RMSE','std_recursive_spectrum_RMSE', ...
    'mean_recursive_field_error_Q','n_better_frozen_recursive', ...
    'n_better_previous_one_step'});
nn_summary_table = addvars(nn_summary_table,training,'Before',1)

% Fixed display example: latest available paired iteration, first paired seed.
available = find(~cellfun(@isempty,paired_seed_sets));
example_c = available(end);
example_iteration = iterations(example_c);
example_seed = paired_seed_sets{example_c}(1);
example_seed_index = find(seeds == example_seed,1);
example_origin_snapshot = origins(1);
example_step = H;

summary = zeros(2*length(horizons),7);
row = 0;
for policy = 1:2
    for h = 1:length(horizons)
        row = row+1;
        selected = horizon_results(:,1) == policy ...
            & horizon_results(:,3) == example_iteration ...
            & horizon_results(:,4) == horizons(h);
        summary(row,:) = [policy,example_iteration,horizons(h),sum(selected), ...
            mean(horizon_results(selected,5:7),1)];
    end
end
training = training_names(summary(:,1));
nn_horizon_table = array2table(summary(:,2:end),'VariableNames', ...
    {'iteration','steps','n_paired_seeds','mean_one_step_spectrum_RMSE', ...
    'mean_recursive_spectrum_RMSE','mean_recursive_field_error_Q'});
nn_horizon_table = addvars(nn_horizon_table,training,'Before',1)

% Future-change projections are diagnostics, not forecasts from a learner.
change_values = zeros(length(C.q_values),5);
change_spectral_details = cell(length(C.q_values),1);
change_reproduction_difference = 0;

for j = 1:length(C.q_values)

    [values,errors,spectra] = measureForecast(C.diagnostic_operators{j}, ...
        C.diagnostic_states{j},V,reference_spectra);
    change_values(j,:) = [C.q_values(j),values];
    change_spectral_details{j} = struct('errors',errors,'spectra',spectra);

    old = C.anchored_comparison_table;
    selected = old.q == C.q_values(j);
    assert(sum(selected) == 1);
    change_reproduction_difference = max(change_reproduction_difference, ...
        relativeDifference(values([3 2 4]), ...
        [old.anchored_operator_RMSE(selected), ...
        old.anchored_spectral_radius_RMSE(selected),old.anchored_error_Q(selected)]));

    fprintf('Matched spectra for measured-change diagnostic q = %d.\n',C.q_values(j));
end

change_spectrum_table = array2table(change_values,'VariableNames', ...
    {'q','spectrum_RMSE','spectral_radius_RMSE','operator_RMSE','field_error_Q'})

zero_row = change_spectrum_table.q == 0;
zero_change_spectrum_difference = ...
    abs(change_spectrum_table.spectrum_RMSE(zero_row)-frozen_metrics(1))
max_NN_reproduction_difference = max(reproduction_differences)
change_reproduction_difference
assert(zero_change_spectrum_difference < 1e-10 ...
    && max_NN_reproduction_difference < 1e-9 ...
    && change_reproduction_difference < 1e-9);

results_file = 'kolmogorov_flow_09_full_spectrum_results.mat';
save(results_file,'data_file','joint_file','operator_file','change_file', ...
    'baseline_table','nn_seed_table','nn_summary_table','nn_horizon_table', ...
    'change_spectrum_table','spectral_details','change_spectral_details', ...
    'reference_spectra','previous_spectra','frozen_spectra', ...
    'previous_errors','frozen_errors','horizon_results','iterations', ...
    'seeds','horizons','training_names','paired_seed_sets', ...
    'example_c','example_iteration','example_seed','example_seed_index', ...
    'example_origin_snapshot','example_step','permutation_check', ...
    'baseline_reproduction_difference','zero_change_spectrum_difference', ...
    'max_NN_reproduction_difference','change_reproduction_difference', ...
    'r','w','n_fit','n_train','n_test','dt','previously_explored_record');

disp('Results saved. Creating MATLAB plots...');

figure
for policy = 1:2
    selected = nn_summary_table.training == training_names(policy);
    subplot(2,1,1)
    hold on
    plot(nn_summary_table.iteration(selected), ...
        nn_summary_table.mean_one_step_spectrum_RMSE(selected),'o-')
    subplot(2,1,2)
    hold on
    plot(nn_summary_table.iteration(selected), ...
        nn_summary_table.mean_recursive_spectrum_RMSE(selected),'o-')
end
subplot(2,1,1)
yline(previous_metrics(1),'--')
hold off
xlabel('Training iteration')
ylabel('One-step spectrum RMSE')
legend([training_names;"Previous operator"])

subplot(2,1,2)
yline(frozen_metrics(1),'--')
hold off
xlabel('Training iteration')
ylabel('20-step spectrum RMSE')
legend([training_names;"Frozen DMD"])

figure
subplot(2,1,1)
plot(change_spectrum_table.q,change_spectrum_table.spectrum_RMSE,'o-')
hold on
yline(frozen_metrics(1),'--')
hold off
xlabel('Number of change coefficients')
ylabel('Spectrum RMSE')
legend('Measured-change diagnostic','Frozen DMD')

subplot(2,1,2)
plot(change_spectrum_table.q,change_spectrum_table.field_error_Q,'o-')
hold on
yline(frozen_metrics(4),'--')
hold off
xlabel('Number of change coefficients')
ylabel('Relative field error')
legend('Measured-change diagnostic','Frozen DMD')

figure
theta = linspace(0,2*pi,101);
for policy = 1:2
    detail = spectral_details{policy,example_seed_index,example_c};
    prediction = detail.recursive_spectra(:,example_step,1);
    reference = reference_spectra(:,example_step,1);
    frozen = frozen_spectra(:,example_step,1);

    subplot(1,2,policy)
    plot(cos(theta),sin(theta),'--')
    hold on
    plot(real(reference),imag(reference),'o')
    plot(real(frozen),imag(frozen),'x')
    plot(real(prediction),imag(prediction),'+')
    hold off
    axis equal
    xlabel('Real part')
    ylabel('Imaginary part')
    title(sprintf('%s, seed %d, iteration %d', ...
        training_names(policy),example_seed,example_iteration))
    legend('Unit circle','Actual','Frozen DMD','NN')
end

disp('Code 9 finished. Full-spectrum validation; no retraining or test evaluation.');


function spectra = operatorSpectra(operators)
    r = round(sqrt(size(operators,1)));
    matrices = reshape(operators,r*r,[]);
    spectra = complex(NaN(r,size(matrices,2)));
    for k = 1:size(matrices,2)
        if all(isfinite(matrices(:,k)))
            spectra(:,k) = eig(reshape(matrices(:,k),r,r));
        end
    end
    spectra = reshape(spectra,r,size(operators,2),size(operators,3));
end


function [metrics,errors,matched] = measureForecast(operators,states,V,reference)
    prediction = operatorSpectra(operators);
    r = size(reference,1);
    reference_flat = reshape(reference,r,[]);
    prediction_flat = reshape(prediction,r,[]);
    errors = Inf(size(reference_flat));
    matched = complex(NaN(size(reference_flat)));

    for k = 1:size(reference_flat,2)
        [matched(:,k),errors(:,k)] = ...
            matchSpectrum(prediction_flat(:,k),reference_flat(:,k));
    end

    errors = reshape(errors,size(reference));
    matched = reshape(matched,size(reference));
    radius_error = max(abs(prediction),[],1)-max(abs(reference),[],1);
    metrics = [rmsValue(errors),rmsValue(radius_error), ...
        rmsValue(operators-V.A),fieldError(states,V,size(V.A,2))];
end


function [matched,errors] = matchSpectrum(prediction,reference)
    prediction = prediction(:);
    reference = reference(:);
    n = length(reference);
    matched = complex(NaN(n,1));
    errors = Inf(n,1);
    if any(~isfinite(prediction)) || any(~isfinite(reference))
        return
    end

    % Normalize costs to keep the assignment calculation finite.
    scale = max([1;abs(prediction);abs(reference)]);
    if ~isfinite(scale), return; end
    cost = abs(reference/scale-prediction.'/scale).^2;
    assignment = minimumAssignment(cost);
    matched = prediction(assignment);
    errors = scale*abs(matched/scale-reference/scale);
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


function states = applyOperators(A,previous)
    r = size(previous,1);
    states = reshape(sum(reshape(A,r,r,[]) ...
        .*reshape(previous,1,r,[]),2),r,[]);
end


function value = rmsValue(values)
    if any(~isfinite(values(:)))
        value = Inf;
    else
        value = norm(values(:))/sqrt(numel(values));
    end
end


function value = fieldError(states,V,steps)
    difference = states(:,1:steps,:)-V.B(:,1:steps,:);
    value = sqrt((sum(difference.^2,'all') ...
        +sum(V.projection_energy(:,1:steps,:),'all')) ...
        /sum(V.field_energy(:,1:steps,:),'all'));
    if ~isfinite(value), value = Inf; end
end


function value = relativeDifference(current,previous)
    if any(isfinite(current) ~= isfinite(previous))
        value = Inf;
        return
    end
    finite = isfinite(current) & isfinite(previous);
    value = 0;
    if any(finite)
        value = max(abs(current(finite)-previous(finite)) ...
            ./max(1,abs(previous(finite))));
    end
end