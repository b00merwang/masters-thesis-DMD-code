clear; clc; close all;

model_file = 'kinematic_irrational_long_08_recursive_training_results.mat';
assert(isfile(model_file),'Run Code 8 first.');

S = load(model_file,'source_file','models','completed','seeds', ...
    'training_names','selected_iteration','scales','p','w','origins', ...
    'last_fit_snapshot','last_train_snapshot','validation_horizon', ...
    'validation','metrics','ensemble_A','ensemble_B');

assert(all(S.completed(:)) ...
    && all(~cellfun(@isempty,S.models(:))), ...
    'Finish all ten training runs in Code 8 first.');

assert(isfield(S,'ensemble_A'), ...
    'Finish the final evaluation in Code 8 first.');

reference_file = S.source_file;

assert(isfile(reference_file), ...
    'The saved Code 2 results file is missing.');

T = load(reference_file,'A_train','B','Q','spatial_modes','t','dt', ...
    'last_fit_snapshot','last_train_snapshot','n_fitting_operators', ...
    'validation_origins','w','history_length');

% Keep fitting and validation observations only.
A = T.A_train;
P = T.spatial_modes;

B = T.B(:,1:T.last_train_snapshot);
Q = T.Q(:,1:T.last_train_snapshot);
t = T.t(1:T.last_train_snapshot);

dt = T.dt;

models = S.models;
seeds = S.seeds(:);
training_names = S.training_names;

selected_iteration = S.selected_iteration;
scales = S.scales;

p = S.p;
w = S.w;
origins = S.origins(:);

selection_horizon = S.validation_horizon;

validation = S.validation;
stored_metrics = S.metrics;

stored_ensemble_A = S.ensemble_A;
stored_ensemble_B = S.ensemble_B;

assert(isequal(origins,T.validation_origins(:)));
assert(w == T.w && p == T.history_length);

assert(S.last_fit_snapshot == T.last_fit_snapshot);
assert(S.last_train_snapshot == T.last_train_snapshot);

assert(isequaln(P,validation.P));

fit_A = A(:,1:T.n_fitting_operators);

assert(isequaln(scales.mu,mean(fit_A,2)) ...
    && isequaln(scales.sigma,std(fit_A,0,2)), ...
    'The DMD reference file does not match these models.');

n_origins = length(origins);
n_seeds = length(seeds);

steps = T.last_train_snapshot-origins;
start_time = reshape(t(origins),[],1);

assert(all(steps > selection_horizon));

% Check that the initial data match Code 8.
Z = (A-scales.mu)./scales.sigma;

for q = 1:n_origins

    origin = origins(q);
    index = origin-w;

    history = Z(:,index-p+1:index);

    assert(isequaln(history(:),validation.history(:,q)));

    assert(isequaln( ...
        B(:,origin),validation.initial_state(:,q)));

    assert(isequaln( ...
        A(:,index+1:index+selection_horizon), ...
        validation.A(:,:,q)));

    assert(isequaln( ...
        Q(:,origin+1:origin+selection_horizon), ...
        validation.Q(:,:,q)));

end

clear S T fit_A Z

start_time
forecast_steps = steps
forecast_durations = steps*dt

seed_A = cell(n_seeds,2);
seed_B = cell(n_seeds,2);

ensemble_A = cell(2,1);
ensemble_B = cell(2,1);

seed_metrics = Inf(n_seeds,3,2,n_origins);
ensemble_metrics = Inf(n_origins,3,2);

metrics_at_20 = Inf(n_seeds,3,2);
ensemble_reproduction = zeros(2,1);

reference_A = cell(n_origins,1);
reference_Q = cell(n_origins,1);

frozen_A = cell(n_origins,1);
frozen_B = cell(n_origins,1);

persistence_Q = cell(n_origins,1);
diagnostic_B = cell(n_origins,1);

frozen_metrics = Inf(n_origins,3);
persistence_errors = Inf(n_origins,1);
diagnostic_errors = Inf(n_origins,1);

for q = 1:n_origins

    origin = origins(q);
    H = steps(q);
    index = origin-w;

    reference_A{q} = A(:,index+1:index+H);
    reference_Q{q} = Q(:,origin+1:origin+H);

    frozen_A{q} = repmat(A(:,index),1,H);

    frozen_B{q} = advanceStates( ...
        frozen_A{q},B(:,origin));

    persistence_Q{q} = repmat(Q(:,origin),1,H);

    % Future operators: diagnostic only.
    diagnostic_B{q} = advanceStates( ...
        reference_A{q},B(:,origin));

    frozen_metrics(q,:) = measureErrors( ...
        frozen_A{q},reference_A{q}, ...
        frozen_B{q},reference_Q{q},P);

    persistence_errors(q) = relativeError( ...
        persistence_Q{q},reference_Q{q});

    diagnostic_errors(q) = relativeError( ...
        P*diagnostic_B{q},reference_Q{q});

end

disp(['Evaluating the fixed Code 8 checkpoints ' ...
    'over full validation rollouts...']);

for c = 1:2

    for j = 1:n_seeds

        [seed_A{j,c},seed_B{j,c}] = forecastModels( ...
            models(j,c),validation.history, ...
            validation.initial_state,steps,scales);

        for q = 1:n_origins

            H = steps(q);

            seed_metrics(j,:,c,q) = measureErrors( ...
                seed_A{j,c}(:,1:H,q),reference_A{q}, ...
                seed_B{j,c}(:,1:H,q),reference_Q{q},P);

        end

        % The first 20 steps should reproduce Code 8.
        metrics_at_20(j,:,c) = measureForecast( ...
            seed_A{j,c}(:,1:selection_horizon,:), ...
            seed_B{j,c}(:,1:selection_horizon,:), ...
            validation);

        fprintf('Finished %s, seed %d.\n', ...
            training_names(c),seeds(j));

    end

    % Average next-operator predictions at each step.
    % Feed that average back into the shared predicted history.
    [ensemble_A{c},ensemble_B{c}] = forecastModels( ...
        models(:,c),validation.history, ...
        validation.initial_state,steps,scales);

    for q = 1:n_origins

        H = steps(q);

        ensemble_metrics(q,:,c) = measureErrors( ...
            ensemble_A{c}(:,1:H,q),reference_A{q}, ...
            ensemble_B{c}(:,1:H,q),reference_Q{q},P);

    end

    difference_A = ensemble_A{c}(:,1:selection_horizon,:) ...
        - stored_ensemble_A{c};

    difference_B = ensemble_B{c}(:,1:selection_horizon,:) ...
        - stored_ensemble_B{c};

    ensemble_reproduction(c) = max( ...
        [abs(difference_A(:));abs(difference_B(:))]);

end

max_20_step_metric_difference = ...
    max(abs(metrics_at_20(:)-stored_metrics(:)))

max_20_step_ensemble_difference = ...
    max(ensemble_reproduction)

% Equal-weight averages over the three validation origins.
mean_seed_metrics = mean(seed_metrics,4);

operator_errors = reshape( ...
    mean_seed_metrics(:,1,:),n_seeds,2);

spectrum_errors = reshape( ...
    mean_seed_metrics(:,2,:),n_seeds,2);

field_errors = reshape( ...
    mean_seed_metrics(:,3,:),n_seeds,2);

validation_seed_table = table( ...
    repelem(training_names,n_seeds),repmat(seeds,2,1), ...
    selected_iteration(:),operator_errors(:), ...
    spectrum_errors(:),field_errors(:), ...
    'VariableNames',{'training','seed','selected_iteration', ...
    'operator_RMSE','spectrum_RMSE','relative_field_error'})

origin_table = table( ...
    start_time,steps,ensemble_metrics(:,3,1), ...
    ensemble_metrics(:,3,2),frozen_metrics(:,3), ...
    persistence_errors,diagnostic_errors, ...
    'VariableNames',{'start_time','steps', ...
    'one_step_field_error','recursive5_field_error', ...
    'frozen_field_error','persistence_field_error', ...
    'actual_operator_field_error'})

summary = NaN(7,3);

for c = 1:2

    summary(2*c-1,:) = mean(mean_seed_metrics(:,:,c),1);
    summary(2*c,:) = mean(ensemble_metrics(:,:,c),1);

end

summary(5,:) = mean(frozen_metrics,1);
summary(6,:) = [NaN,NaN,mean(persistence_errors)];
summary(7,:) = [0,0,mean(diagnostic_errors)];

method = [
    "One-step: NN mean"
    "One-step: ensemble"
    "Recursive-5: NN mean"
    "Recursive-5: ensemble"
    "Frozen DMD"
    "Field persistence"
    "Actual operators (diagnostic)"];

validation_summary_table = table( ...
    method,summary(:,1),summary(:,2),summary(:,3), ...
    'VariableNames',{'method','operator_RMSE', ...
    'spectrum_RMSE','relative_field_error'})

% Score only steps 21:H, continuing the existing forecasts.
tail_values = Inf(3*n_origins,3);

for q = 1:n_origins

    tail = selection_horizon+1:steps(q);

    for c = 1:2

        row = (q-1)*3+c;

        tail_values(row,:) = measureErrors( ...
            ensemble_A{c}(:,tail,q),reference_A{q}(:,tail), ...
            ensemble_B{c}(:,tail,q),reference_Q{q}(:,tail),P);

    end

    tail_values(q*3,:) = measureErrors( ...
        frozen_A{q}(:,tail),reference_A{q}(:,tail), ...
        frozen_B{q}(:,tail),reference_Q{q}(:,tail),P);

end

tail_methods = [
    "One-step ensemble"
    "Recursive-5 ensemble"
    "Frozen DMD"];

tail_table = table( ...
    repelem(start_time,3), ...
    repelem(steps-selection_horizon,3), ...
    repmat(tail_methods,n_origins,1), ...
    tail_values(:,1),tail_values(:,2),tail_values(:,3), ...
    'VariableNames',{'origin_time','extra_steps','method', ...
    'operator_RMSE','spectrum_RMSE','relative_field_error'})

baseline = mean(frozen_metrics,1);

tolerance = ...
    1e-10*max(ones(1,3),abs(baseline));

seed_statistics_table = table( ...
    training_names,std(field_errors,0,1)', ...
    max(field_errors,[],1)', ...
    sum(operator_errors < baseline(1)-tolerance(1),1)', ...
    sum(spectrum_errors < baseline(2)-tolerance(2),1)', ...
    sum(field_errors < baseline(3)-tolerance(3),1)', ...
    sum(field_errors < mean(persistence_errors)-1e-10,1)', ...
    'VariableNames',{'training','std_field_error', ...
    'worst_field_error','n_better_operator', ...
    'n_better_spectrum','n_better_frozen_field', ...
    'n_better_field_persistence'})

% Cumulative field-error curves for each starting time.
error_curves = cell(n_origins,1);

for q = 1:n_origins

    H = steps(q);
    curves = Inf(H,5);

    for h = 1:H

        reference = reference_Q{q}(:,1:h);

        curves(h,1) = relativeError( ...
            P*ensemble_B{1}(:,1:h,q),reference);

        curves(h,2) = relativeError( ...
            P*ensemble_B{2}(:,1:h,q),reference);

        curves(h,3) = relativeError( ...
            P*frozen_B{q}(:,1:h),reference);

        curves(h,4) = relativeError( ...
            persistence_Q{q}(:,1:h),reference);

        curves(h,5) = relativeError( ...
            P*diagnostic_B{q}(:,1:h),reference);

    end

    error_curves{q} = curves;

end

results_file = ...
    'kinematic_irrational_long_09_full_validation_results.mat';

save(results_file,'model_file','reference_file', ...
    'training_names','seeds','selected_iteration', ...
    'origins','start_time','steps','dt','selection_horizon', ...
    'validation_seed_table','origin_table', ...
    'validation_summary_table','tail_table', ...
    'seed_statistics_table','seed_metrics','ensemble_metrics', ...
    'frozen_metrics','persistence_errors','diagnostic_errors', ...
    'seed_A','seed_B','ensemble_A','ensemble_B', ...
    'reference_A','reference_Q','frozen_A','frozen_B', ...
    'diagnostic_B','error_curves', ...
    'max_20_step_metric_difference', ...
    'max_20_step_ensemble_difference');

% Field-error growth at each validation origin.
figure

for q = 1:n_origins

    subplot(n_origins,1,q)

    lines = plot((1:steps(q))*dt,error_curves{q});

    hold on
    xline(selection_horizon*dt,':')
    hold off

    xlabel('Forecast duration')
    ylabel('Relative field error')
    title(sprintf('Start time %.2f',start_time(q)))

    if q == 1

        legend(lines,'One-step ensemble','Recursive-5 ensemble', ...
            'Frozen DMD','Field persistence', ...
            'Actual operators (diagnostic)')

    end

end

% Spectral evolution at the first validation origin.
times = t(origins(1)+1:origins(1)+steps(1));

selection_end_time = ...
    t(origins(1))+selection_horizon*dt;

actual_stats = spectrumStats(reference_A{1});

one_step_stats = spectrumStats( ...
    ensemble_A{1}(:,1:steps(1),1));

recursive_stats = spectrumStats( ...
    ensemble_A{2}(:,1:steps(1),1));

frozen_stats = spectrumStats(frozen_A{1});

figure

for k = 1:2

    subplot(2,1,k)

    lines = plot(times,[actual_stats(k,:); ...
        one_step_stats(k,:);recursive_stats(k,:); ...
        frozen_stats(k,:)]');

    hold on
    xline(selection_end_time,':')
    hold off

    xlabel('Time')

    if k == 1

        ylabel('Spectral radius')

        legend(lines,'Actual','One-step ensemble', ...
            'Recursive-5 ensemble','Frozen DMD')

    else

        ylabel('Maximum absolute imaginary part')

    end

end

% Flow coefficients at the first validation origin.
actual_B = P'*reference_Q{1};

figure

for k = 1:2

    subplot(2,1,k)

    lines = plot(times,[actual_B(k,:); ...
        ensemble_B{1}(k,1:steps(1),1); ...
        ensemble_B{2}(k,1:steps(1),1); ...
        frozen_B{1}(k,:)]');

    hold on
    xline(selection_end_time,':')
    hold off

    xlabel('Time')
    ylabel(sprintf('POD coefficient %d',k))

    if k == 1

        legend(lines,'Actual','One-step ensemble', ...
            'Recursive-5 ensemble','Frozen DMD')

    end

end

disp('Code 9 finished. Fixed checkpoints; validation only.');


function next_Z = nextNormalized(net,history,delta)

    p = size(history,1)/4;

    change_scale = dlarray(repmat(delta,p-1,1),"CB");

    changes = (history(5:end,:)-history(1:end-4,:)) ...
        ./change_scale;

    features = [history(end-3:end,:);changes];

    next_Z = history(end-3:end,:) ...
        + dlarray(delta,"CB").*forward(net,features);

end


function states = applyOperators(A,previous)

    row1 = A(1,:).*previous(1,:) ...
        + A(3,:).*previous(2,:);

    row2 = A(2,:).*previous(1,:) ...
        + A(4,:).*previous(2,:);

    states = [row1;row2];

end


function [operators,states] = forecastModels( ...
        models,history,state,steps,scales)

    n = size(history,2);
    assert(numel(steps) == n);

    operators = NaN(4,max(steps),n);
    states = NaN(2,max(steps),n);

    for h = 1:max(steps)

        % Stop each forecast at its validation endpoint.
        active = find(h <= steps);
        count = numel(active);

        next_values = zeros(4,count,numel(models));

        dlHistory = dlarray(history(:,active),"CB");

        for j = 1:numel(models)

            output = nextNormalized( ...
                models{j},dlHistory,scales.delta);

            next_values(:,:,j) = double(extractdata(output));

        end

        next_Z = mean(next_values,3);

        A = scales.mu+scales.sigma.*next_Z;

        state(:,active) = applyOperators(A,state(:,active));

        operators(:,h,active) = reshape(A,4,1,count);
        states(:,h,active) = reshape(state(:,active),2,1,count);

        history(:,active) = [history(5:end,active);next_Z];

    end

end


function states = advanceStates(operators,state)

    states = zeros(2,size(operators,2));

    for h = 1:size(operators,2)

        state = applyOperators(operators(:,h),state);
        states(:,h) = state;

    end

end


function metrics = measureErrors( ...
        prediction,reference,states,Q_reference,P)

    metrics = [Inf,Inf,Inf];

    if all(isfinite(prediction(:)))

        difference = prediction-reference;

        metrics(1) = sqrt(mean(difference(:).^2));
        metrics(2) = spectrumRMSE(prediction,reference);

    end

    if all(isfinite(states(:)))

        metrics(3) = relativeError(P*states,Q_reference);

    end

end


function metrics = measureForecast( ...
        operators,states,validation)

    values = Inf(size(operators,3),3);

    for q = 1:size(operators,3)

        values(q,:) = measureErrors( ...
            operators(:,:,q),validation.A(:,:,q), ...
            states(:,:,q),validation.Q(:,:,q),validation.P);

    end

    metrics = mean(values,1);

end


function value = relativeError(prediction,reference)

    assert(isequal(size(prediction),size(reference)), ...
        'Predicted and reference fields must have the same size.');

    if any(~isfinite(prediction(:)))

        value = Inf;

    else

        value = norm(prediction-reference,'fro') ...
            /norm(reference,'fro');

    end

end


function value = spectrumRMSE(prediction,reference)

    total = 0;

    for h = 1:size(reference,2)

        a = eig(reshape(prediction(:,h),2,2));
        b = eig(reshape(reference(:,h),2,2));

        total = total+min( ...
            sum(abs(a-b).^2),sum(abs(a-flipud(b)).^2));

    end

    value = sqrt(total/(2*size(reference,2)));

end


function statistics = spectrumStats(operators)

    statistics = NaN(2,size(operators,2));

    for h = 1:size(operators,2)

        if all(isfinite(operators(:,h)))

            values = eig(reshape(operators(:,h),2,2));

            statistics(:,h) = [
                max(abs(values))
                max(abs(imag(values)))];

        end

    end

end