clear; clc; close all;

source_file = 'kolmogorov_flow_15_shared_rollout_results.mat';
assert(isfile(source_file),'Run Kolmogorov Code 15 first.');

% Keep the networks and normalization fixed.
checkpoint_budget = 80;
training_method = "One-step";
alphas = [0 0.1 0.25 0.5 0.75 1];
horizons = [1 5 10 20];
selection_steps = 20;

S = load(source_file,'models','forecasts','actual_iterations', ...
    'sample_iterations','training_names','seeds','scales','V', ...
    'unresolved_energy','baseline_table','origins','r','w','p', ...
    'n_fit','n_train','n_test','dt','previously_explored_record');

checkpoint = find(S.sample_iterations == checkpoint_budget);
policy = find(S.training_names == training_method);
assert(isscalar(checkpoint) && isscalar(policy));

models = S.models(policy,:,checkpoint);
saved_forecasts = S.forecasts(policy,:,checkpoint);
actual_iterations = S.actual_iterations(policy,:,checkpoint);

seeds = S.seeds;
scales = S.scales;
V = S.V;
origins = S.origins;
unresolved_energy = S.unresolved_energy;
old_baseline = S.baseline_table;

r = S.r;
w = S.w;
p = S.p;
n_fit = S.n_fit;
n_train = S.n_train;
n_test = S.n_test;
dt = S.dt;
previously_explored_record = S.previously_explored_record;

d = r*r;
H = size(V.A,2);
n_origins = size(V.A,3);
n_seeds = length(seeds);
n_alphas = length(alphas);
n_horizons = length(horizons);

assert(H == selection_steps && H == max(horizons));
assert(length(origins) == n_origins);
assert(all(origins(:) >= n_fit));
assert(all(origins(:)+H <= n_train));
assert(isequal(size(unresolved_energy),size(V.field_energy)));
assert(all(diff(alphas) > 0) && alphas(1) == 0 && alphas(end) == 1);
assert(all(isfinite(V.history(:))) && all(isfinite(V.A(:))));

clear S

selection_rule = "Mean 20-step full-spectrum validation RMSE across seeds";

disp('Using the fixed One-step networks at iteration budget 80.');
disp('One correction strength is selected across all five seeds.');
disp('Selection uses spectrum error; flow errors are reported separately.');
disp('Alpha 0 is frozen DMD. Alpha 1 is the original NN.');

weights_before = cell(1,n_seeds);

for j = 1:n_seeds
    assert(~isempty(models{j}));
    weights_before{j} = weightValues(models{j});
end

reference_spectra = operatorSpectra(V.A);

% Alpha 0 requires no network evaluation.
[frozen_A,frozen_B] = dampedForecast([],V,scales,0);
frozen_errors = matchedSpectrumErrors(frozen_A,reference_spectra);

baseline_values = zeros(n_horizons,5);
max_baseline_reproduction_difference = 0;

for h = 1:n_horizons

    lead = horizons(h);

    metrics = scoreForecast(frozen_A,frozen_B,frozen_errors, ...
        V,unresolved_energy,lead);

    persistence = sqrt(sum(V.persistence_energy(:,1:lead,:),'all') ...
        /sum(V.field_energy(:,1:lead,:),'all'));

    baseline_values(h,:) = [lead,metrics,persistence];

    row = find(old_baseline.steps == lead);
    assert(isscalar(row));

    old_metrics = [old_baseline.frozen_operator_RMSE(row), ...
        old_baseline.frozen_spectrum_RMSE(row), ...
        old_baseline.frozen_preserved_error_Q(row), ...
        old_baseline.persistence_error_Q(row)];

    max_baseline_reproduction_difference = max( ...
        max_baseline_reproduction_difference, ...
        max(abs([metrics,persistence]-old_metrics)));

end

assert(max_baseline_reproduction_difference < 1e-8);

baseline_table = array2table(baseline_values, ...
    'VariableNames',{'steps','operator_RMSE','spectrum_RMSE', ...
    'field_error_Q','persistence_error_Q'})

forecasts = cell(n_alphas,n_seeds);

% Metrics: operator RMSE, matched-spectrum RMSE, relative field error.
scores = zeros(n_alphas,n_seeds,n_horizons,3);
max_original_reproduction_difference = 0;

for a = 1:n_alphas

    alpha = alphas(a);

    for j = 1:n_seeds

        if alpha == 0

            operators = frozen_A;
            states = frozen_B;
            spectrum_errors = frozen_errors;

        else

            [operators,states] = dampedForecast( ...
                models{j},V,scales,alpha);

            spectrum_errors = matchedSpectrumErrors( ...
                operators,reference_spectra);

        end

        forecasts{a,j} = struct( ...
            'operators',operators, ...
            'states',states, ...
            'spectrum_errors',spectrum_errors);

        for h = 1:n_horizons

            metrics = scoreForecast(operators,states,spectrum_errors, ...
                V,unresolved_energy,horizons(h));

            scores(a,j,h,:) = reshape(metrics,1,1,1,3);

        end

        if alpha == 1

            old = saved_forecasts{j};

            max_original_reproduction_difference = max( ...
                max_original_reproduction_difference, ...
                max(relativeDifference(operators,old.operators), ...
                    relativeDifference(states,old.states)));

        end
    end

    fprintf('Finished alpha = %.2f, all %d seeds.\n',alpha,n_seeds);

end

assert(max_original_reproduction_difference < 1e-9);

max_model_weight_difference = 0;

for j = 1:n_seeds

    max_model_weight_difference = max( ...
        max_model_weight_difference, ...
        max(abs(weightValues(models{j})-weights_before{j})));

end

assert(max_model_weight_difference == 0);

% Retain all seeds, including any nonfinite forecasts.
summary_values = zeros(n_alphas*n_horizons,10);

for a = 1:n_alphas
    for h = 1:n_horizons

        values = reshape(scores(a,:,h,:),n_seeds,3);
        baseline = baseline_values(h,2:4);
        persistence = baseline_values(h,5);
        row = (a-1)*n_horizons+h;

        summary_values(row,:) = [alphas(a),horizons(h), ...
            summarizeScores(values,baseline,persistence)];

    end
end

summary_table = array2table(summary_values, ...
    'VariableNames',{'alpha','steps','operator_RMSE', ...
    'spectrum_RMSE','std_spectrum_RMSE','field_error_Q', ...
    'std_field_error_Q','n_better_spectrum','n_better_both', ...
    'n_better_persistence'});

strength_table = summary_table( ...
    summary_table.steps == selection_steps,:)

% Select alpha using validation spectra only.
% Ties favor the smaller correction.
selection_scores = strength_table.spectrum_RMSE;
best_score = min(selection_scores);
assert(isfinite(best_score));

tolerance = 1e-12*max(1,abs(best_score));
selected_index = find(selection_scores <= best_score+tolerance,1);
selected_alpha = alphas(selected_index)

selected_horizon_table = summary_table( ...
    summary_table.alpha == selected_alpha,:)

if selected_alpha == 0

    disp('Frozen DMD had the lowest validation spectrum error.');

else

    fprintf('Selected alpha = %.2f using validation spectra.\n', ...
        selected_alpha);

end

selected_values = reshape( ...
    scores(selected_index,:,horizons == selection_steps,:),n_seeds,3);

seed = seeds(:);

selected_seed_table = array2table(selected_values, ...
    'VariableNames',{'operator_RMSE','spectrum_RMSE','field_error_Q'});

selected_seed_table = addvars(selected_seed_table,seed,'Before',1)

max_baseline_reproduction_difference
max_original_reproduction_difference
max_model_weight_difference

results_file = 'kolmogorov_flow_17_damped_validation_results.mat';

save(results_file,'source_file','checkpoint_budget','training_method', ...
    'models','actual_iterations','seeds','scales','V','origins', ...
    'unresolved_energy','r','w','p','n_fit','n_train','n_test','dt', ...
    'previously_explored_record','alphas','horizons','selection_steps', ...
    'selection_rule','selected_alpha','selected_index','selection_scores', ...
    'reference_spectra','forecasts','scores','baseline_table', ...
    'summary_table','strength_table','selected_horizon_table', ...
    'selected_seed_table','weights_before', ...
    'max_baseline_reproduction_difference', ...
    'max_original_reproduction_difference', ...
    'max_model_weight_difference','-v7.3');

disp('Validation results saved. Creating MATLAB plots...');

figure

subplot(2,1,1)
plot(alphas,strength_table.spectrum_RMSE,'o-')
hold on
plot([alphas(1) alphas(end)], ...
    repmat(strength_table.spectrum_RMSE(1),1,2),'k--')
hold off
xlabel('Correction strength alpha')
ylabel('Spectrum RMSE')
title('20-step validation: mean error across seeds')
legend('NN with scaled changes','Frozen DMD','Location','best')

subplot(2,1,2)
plot(alphas,strength_table.field_error_Q,'o-')
hold on
plot([alphas(1) alphas(end)], ...
    repmat(strength_table.field_error_Q(1),1,2),'k--')
plot([alphas(1) alphas(end)], ...
    repmat(baseline_table.persistence_error_Q(end),1,2),'k:')
hold off
xlabel('Correction strength alpha')
ylabel('Relative field error')
legend('NN with scaled changes','Frozen DMD', ...
    'Field persistence','Location','best')

original_table = summary_table(summary_table.alpha == 1,:);

figure

subplot(2,1,1)
plot(horizons,selected_horizon_table.spectrum_RMSE,'o-')
hold on
plot(horizons,original_table.spectrum_RMSE,'s--')
plot(horizons,baseline_table.spectrum_RMSE,'k--')
hold off
xlabel('Forecast steps')
ylabel('Spectrum RMSE')
title(sprintf('Validation-selected alpha = %.2f',selected_alpha))
legend('Selected alpha','Original NN','Frozen DMD','Location','best')

subplot(2,1,2)
plot(horizons,selected_horizon_table.field_error_Q,'o-')
hold on
plot(horizons,original_table.field_error_Q,'s--')
plot(horizons,baseline_table.field_error_Q,'k--')
plot(horizons,baseline_table.persistence_error_Q,'k:')
hold off
xlabel('Forecast steps')
ylabel('Relative field error')
legend('Selected alpha','Original NN','Frozen DMD', ...
    'Field persistence','Location','best')

disp('Code 17 finished. Validation only; no retraining or test evaluation.');
disp('Selecting alpha does not establish performance on new observations.');


function [operators,states] = dampedForecast(net,V,scales,alpha)

    history = V.history;
    state = V.initial;

    d = length(scales.mu);
    r = size(state,1);
    n = size(state,2);
    H = size(V.A,2);

    operators = NaN(d,H,n);
    states = NaN(r,H,n);

    for h = 1:H

        last_Z = history(end-d+1:end,:);

        if alpha == 0

            next_Z = last_Z;
            A = scales.mu+scales.sigma.*next_Z;

        else

            [A,next_Z] = predictShared(net,history,scales);

            if alpha < 1

                next_Z = last_Z+alpha*(next_Z-last_Z);
                A = scales.mu+scales.sigma.*next_Z;

            end
        end

        if any(~isfinite(A(:)))
            return
        end

        operators(:,h,:) = reshape(A,d,1,n);

        state = applyOperators(A,state);
        states(:,h,:) = reshape(state,r,1,n);

        history = [history(d+1:end,:);next_Z];

    end
end


function metrics = scoreForecast(A,B,spectrum_errors,V,unresolved,h)

    metrics = [rmsValue(A(:,1:h,:)-V.A(:,1:h,:)), ...
        rmsValue(spectrum_errors(:,1:h,:)), ...
        fieldError(B,V,unresolved,h)];

end


function values = summarizeScores(metrics,baseline,persistence)

    spread_spectrum = Inf;
    spread_field = Inf;

    if all(isfinite(metrics(:,2)))
        spread_spectrum = std(metrics(:,2));
    end

    if all(isfinite(metrics(:,3)))
        spread_field = std(metrics(:,3));
    end

    better_spectrum = metrics(:,2) < baseline(2)-1e-10;
    better_field = metrics(:,3) < baseline(3)-1e-10;

    values = [mean(metrics(:,1)),mean(metrics(:,2)), ...
        spread_spectrum,mean(metrics(:,3)),spread_field, ...
        sum(better_spectrum),sum(better_spectrum & better_field), ...
        sum(metrics(:,3) < persistence-1e-10)];

end


function values = weightValues(net)

    values = zeros(0,1);

    for k = 1:height(net.Learnables)

        current = double(extractdata(net.Learnables.Value{k}));
        values = [values;current(:)];

    end
end


function value = relativeDifference(current,previous)

    assert(isequal(size(current),size(previous)));

    if any(isfinite(current(:)) ~= isfinite(previous(:)))
        value = Inf;
        return
    end

    finite = isfinite(current) & isfinite(previous);

    value = norm(current(finite)-previous(finite)) ...
        /max(1,norm(previous(finite)));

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


function assignment = minimumAssignment(cost)

    % Minimum-cost one-to-one assignment.
    % Index 1 is a dummy column.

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