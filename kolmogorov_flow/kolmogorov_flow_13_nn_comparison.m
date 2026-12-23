clear; clc; close all;

data_file = 'kolmogorov_flow_04_nn_results.mat';
joint_file = 'kolmogorov_flow_05_nn_diagnostic_results.mat';
operator_file = 'kolmogorov_flow_06_operator_only_results.mat';
spectrum_file = 'kolmogorov_flow_09_full_spectrum_results.mat';
residual_file = 'kolmogorov_flow_12_residual_preservation_results.mat';

assert(isfile(data_file) && isfile(joint_file) ...
    && isfile(operator_file) && isfile(spectrum_file) ...
    && isfile(residual_file), ...
    'Run Kolmogorov Codes 4, 5, 6, 9, and 12 first.');

S = load(data_file,'V','frozen_A','frozen_B','origins', ...
    'r','w','n_fit','n_train','n_test','dt', ...
    'previously_explored_record');

J = load(joint_file,'forecasts','completed','seeds', ...
    'sample_iterations','V','r','w');

O = load(operator_file,'forecasts','completed','seeds', ...
    'sample_iterations','V','r','w');

K = load(spectrum_file,'spectral_details','frozen_errors', ...
    'iterations','seeds','paired_seed_sets','training_names', ...
    'nn_seed_table','r','w','n_fit','n_train');

R = load(residual_file,'unresolved_change_squared_error', ...
    'field_energy','horizon_table','basis_names','origins', ...
    'r','w','n_fit','n_train');

V = S.V;

r = S.r;
w = S.w;

origins = S.origins;

n_fit = S.n_fit;
n_train = S.n_train;
n_test = S.n_test;

dt = S.dt;
previously_explored_record = S.previously_explored_record;

H = size(V.A,2);
n_origins = size(V.A,3);

horizons = [1 5 10 20];

training_names = K.training_names;
sets = {O,J};
iterations = K.iterations;

% Display iteration 1 without selecting a best model.
% Every available checkpoint is evaluated and saved.
display_iteration = 1;

assert(H == max(horizons) && any(iterations == display_iteration));

assert(isequal(training_names, ...
    ["Operator only";"Operator + flow"]));

assert(J.r == r && O.r == r && K.r == r && R.r == r);
assert(J.w == w && O.w == w && K.w == w && R.w == w);

assert(K.n_fit == n_fit && R.n_fit == n_fit);
assert(K.n_train == n_train && R.n_train == n_train);

assert(isequal(origins(:),R.origins(:)));
assert(isequal(J.V.A,V.A) && isequal(O.V.A,V.A));
assert(isequal(J.V.B,V.B) && isequal(O.V.B,V.B));

assert(isequal(J.V.initial,V.initial) ...
    && isequal(O.V.initial,V.initial));

% Code 12: basis x origin x step.
% V: component x step x origin.
unresolved_energy = permute( ...
    R.unresolved_change_squared_error(1,:,:),[1 3 2]);

saved_field_energy = reshape(R.field_energy',1,H,n_origins);

assert(norm(saved_field_energy(:)-V.field_energy(:)) ...
    /max(1,norm(V.field_energy(:))) < 1e-10);

n_horizons = length(horizons);

baseline_values = zeros(n_horizons,7);
max_reproduction_difference = 0;

for h = 1:n_horizons

    steps = horizons(h);

    [standard_error,preserved_error] = fieldErrors( ...
        S.frozen_B,V,unresolved_energy,steps);

    persistence_error = sqrt( ...
        sum(V.persistence_energy(:,1:steps,:),'all') ...
        /sum(V.field_energy(:,1:steps,:),'all'));

    old_fixed = R.horizon_table.basis == R.basis_names(1) ...
        & R.horizon_table.steps == steps;

    old_recent = R.horizon_table.basis == R.basis_names(2) ...
        & R.horizon_table.steps == steps;

    assert(sum(old_fixed) == 1 && sum(old_recent) == 1);

    reference = [ ...
        R.horizon_table.standard_error_Q(old_fixed), ...
        R.horizon_table.preserved_error_Q(old_fixed), ...
        R.horizon_table.persistence_error_Q(old_fixed)];

    max_reproduction_difference = max( ...
        max_reproduction_difference, ...
        relativeDifference( ...
        [standard_error,preserved_error,persistence_error], ...
        reference));

    baseline_values(h,:) = [ ...
        steps, ...
        rmsValue(S.frozen_A(:,1:steps,:)-V.A(:,1:steps,:)), ...
        rmsValue(K.frozen_errors(:,1:steps,:)), ...
        standard_error, ...
        preserved_error, ...
        persistence_error, ...
        R.horizon_table.preserved_error_Q(old_recent)];

end

baseline_table = array2table(baseline_values,'VariableNames', ...
    {'steps','frozen_operator_RMSE','frozen_spectrum_RMSE', ...
    'frozen_standard_error_Q','frozen_preserved_error_Q', ...
    'persistence_error_Q','recent_basis_DMD_error_Q'})

% Reuse the matched full-spectrum errors from Code 9.
% Weights, predicted operators, and reduced forecasts remain fixed.
seed_values = zeros(0,8);

disp('Evaluating saved NN checkpoints with the preserved residual...');

for c = 1:length(iterations)

    iteration = iterations(c);
    paired_seeds = K.paired_seed_sets{c};

    for policy = 1:2

        current = sets{policy};

        checkpoint = find( ...
            current.sample_iterations == iteration);

        assert(isscalar(checkpoint));

        for j = 1:length(paired_seeds)

            seed = paired_seeds(j);

            seed_index = find(current.seeds == seed);
            spectral_seed = find(K.seeds == seed);

            assert(isscalar(seed_index) && isscalar(spectral_seed));
            assert(current.completed(seed_index,checkpoint));

            F = current.forecasts{seed_index,checkpoint};

            spectra = K.spectral_details{policy,spectral_seed,c};

            assert(~isempty(F) && ~isempty(spectra));

            for h = 1:n_horizons

                steps = horizons(h);

                operator_error = rmsValue( ...
                    F.recursive_A(:,1:steps,:)-V.A(:,1:steps,:));

                spectrum_error = rmsValue( ...
                    spectra.recursive_errors(:,1:steps,:));

                [standard_error,preserved_error] = fieldErrors( ...
                    F.recursive_B,V,unresolved_energy,steps);

                seed_values(end+1,:) = [ ...
                    policy,seed,iteration,steps, ...
                    operator_error,spectrum_error, ...
                    standard_error,preserved_error];

            end

            % Reproduce the old full-horizon metrics.
            old = K.nn_seed_table.training == training_names(policy) ...
                & K.nn_seed_table.seed == seed ...
                & K.nn_seed_table.iteration == iteration;

            assert(sum(old) == 1);

            reference = [ ...
                K.nn_seed_table.recursive_operator_RMSE(old), ...
                K.nn_seed_table.recursive_spectrum_RMSE(old), ...
                K.nn_seed_table.recursive_field_error_Q(old)];

            max_reproduction_difference = max( ...
                max_reproduction_difference, ...
                relativeDifference( ...
                [operator_error,spectrum_error,standard_error], ...
                reference));

        end

    end

    fprintf('Finished iteration %d: %d paired seeds.\n', ...
        iteration,length(paired_seeds));

end

assert(~isempty(seed_values),'No paired forecasts were found.');

training = training_names(seed_values(:,1));

seed_table = array2table(seed_values(:,2:end),'VariableNames', ...
    {'seed','iteration','steps','operator_RMSE','spectrum_RMSE', ...
    'standard_error_Q','preserved_error_Q'});

seed_table = addvars(seed_table,training,'Before',1);

% Average individual seed metrics.
% These means are not ensemble forecasts.
summary_values = zeros(0,11);

for c = 1:length(iterations)

    for policy = 1:2

        for h = 1:n_horizons

            selected = seed_values(:,1) == policy ...
                & seed_values(:,3) == iterations(c) ...
                & seed_values(:,4) == horizons(h);

            if ~any(selected)
                continue
            end

            values = seed_values(selected,:);

            spectrum_better = ...
                values(:,6) < baseline_values(h,3)-1e-10;

            flow_better = ...
                values(:,8) < baseline_values(h,5)-1e-10;

            persistence_better = ...
                values(:,8) < baseline_values(h,6)-1e-10;

            spread = Inf;

            if all(isfinite(values(:,8)))
                spread = std(values(:,8));
            end

            summary_values(end+1,:) = [ ...
                policy,iterations(c),horizons(h), ...
                size(values,1), ...
                mean(values(:,5:8),1), ...
                spread, ...
                sum(spectrum_better & flow_better), ...
                sum(persistence_better)];

        end

    end

end

training = training_names(summary_values(:,1));

nn_summary_table = array2table(summary_values(:,2:end), ...
    'VariableNames', ...
    {'iteration','steps','n_seeds','mean_operator_RMSE', ...
    'mean_spectrum_RMSE','mean_standard_error_Q', ...
    'mean_preserved_error_Q','std_preserved_error_Q', ...
    'n_better_both','n_better_persistence'});

nn_summary_table = addvars(nn_summary_table,training,'Before',1);

% Better on both means:
% lower spectrum error AND lower preserved-field error than frozen DMD.
horizon_table = nn_summary_table( ...
    nn_summary_table.iteration == display_iteration, ...
    {'training','steps','n_seeds','mean_operator_RMSE', ...
    'mean_spectrum_RMSE','mean_preserved_error_Q', ...
    'std_preserved_error_Q','n_better_both','n_better_persistence'})

checkpoint_table = nn_summary_table( ...
    nn_summary_table.steps == H,:)

max_reproduction_difference

assert(max_reproduction_difference < 1e-9);

% Save before plotting.
results_file = 'kolmogorov_flow_13_nn_comparison_results.mat';

save(results_file, ...
    'data_file','joint_file','operator_file', ...
    'spectrum_file','residual_file','r','w','origins','horizons', ...
    'H','n_fit','n_train','n_test','dt','previously_explored_record', ...
    'training_names','iterations','display_iteration','baseline_table', ...
    'seed_table','nn_summary_table','horizon_table','checkpoint_table', ...
    'max_reproduction_difference');

disp('Results saved. Creating MATLAB plots...');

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

        plot(horizons,baseline_values(:,2),'k--')

        ylabel('Operator RMSE')

        title(sprintf('Saved NN checkpoint: iteration %d', ...
            display_iteration))

        legend([training_names;"Frozen DMD"],'Location','best')

    elseif metric == 2

        plot(horizons,baseline_values(:,3),'k--')

        ylabel('Spectrum RMSE')

        legend([training_names;"Frozen DMD"],'Location','best')

    else

        plot(horizons,baseline_values(:,5),'k--')
        plot(horizons,baseline_values(:,6),'k:')

        ylabel('Relative field error')

        legend([training_names;"Frozen DMD";"Field persistence"], ...
            'Location','best')

    end

    hold off
    xlabel('Forecast steps')

end

figure
hold on

for policy = 1:2

    rows = checkpoint_table.training == training_names(policy);

    plot(checkpoint_table.iteration(rows), ...
        checkpoint_table.mean_preserved_error_Q(rows),'o-')

end

yline(baseline_values(end,5),'k--')
yline(baseline_values(end,6),'k:')

hold off

set(gca,'YScale','log')

xlabel('Training iteration')
ylabel('Relative field error')
title('20-step forecasts with preserved residual')

legend([training_names;"Frozen DMD";"Field persistence"], ...
    'Location','best')

disp('Code 13 finished. Saved checkpoints; validation only.');
disp('Iteration 0 is the frozen-DMD baseline, not a trained NN.');
disp('All checkpoint results are saved; no best model was selected.');


function value = rmsValue(values)

    if any(~isfinite(values(:)))
        value = Inf;
    else
        value = norm(values(:))/sqrt(numel(values));
    end

end


function [standard,preserved] = fieldErrors(states,V,unresolved,steps)

    difference = states(:,1:steps,:)-V.B(:,1:steps,:);

    if any(~isfinite(difference(:)))

        standard = Inf;
        preserved = Inf;
        return

    end

    coefficient_error = sum(difference.^2,'all');
    energy = sum(V.field_energy(:,1:steps,:),'all');

    standard = sqrt((coefficient_error ...
        +sum(V.projection_energy(:,1:steps,:),'all'))/energy);

    preserved = sqrt((coefficient_error ...
        +sum(unresolved(:,1:steps,:),'all'))/energy);

    if ~isfinite(standard)
        standard = Inf;
    end

    if ~isfinite(preserved)
        preserved = Inf;
    end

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