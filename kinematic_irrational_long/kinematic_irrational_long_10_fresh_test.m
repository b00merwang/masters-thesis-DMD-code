clear; clc; close all;

frozen_file = 'kinematic_irrational_long_10_frozen_models.mat';

if isfile(frozen_file)

    % Repeated runs reuse the original frozen models and settings.
    load(frozen_file);

    disp('Using the saved frozen models and test settings.');

else

    model_file = ...
        'kinematic_irrational_long_08_recursive_training_results.mat';

    assert(isfile(model_file),'Run Code 8 first.');

    S = load(model_file,'source_file','models','completed','seeds', ...
        'training_names','selected_iteration','scales','p','w', ...
        'validation');

    assert(all(S.completed(:)) ...
        && all(~cellfun(@isempty,S.models(:))), ...
        'Finish all ten training runs in Code 8 first.');

    assert(isequal(S.training_names,["One-step";"Recursive-5"]));

    reference_file = S.source_file;

    D = load(reference_file,'source_file','spatial_modes', ...
        'A_train','B','t','dt','w','history_length', ...
        'n_fitting_operators','last_fit_snapshot');

    flow_file = D.source_file;

    flow = load(flow_file,'A1','A2','omega1','omega2', ...
        'phi1','phi2','g1','g2');

    models = S.models;
    seeds = S.seeds(:);
    training_names = S.training_names;

    selected_iteration = S.selected_iteration;
    scales = S.scales;

    p = S.p;
    w = S.w;

    P = D.spatial_modes;
    dt = D.dt;

    assert(w == D.w && p == D.history_length);
    assert(isequaln(P,S.validation.P));

    fit_A = D.A_train(:,1:D.n_fitting_operators);

    assert(isequaln(scales.mu,mean(fit_A,2)) ...
        && isequaln(scales.sigma,std(fit_A,0,2)), ...
        'The DMD reference does not match these checkpoints.');

    % Check that the saved parameters reproduce the fitting flow.
    fit_t = D.t(1:D.last_fit_snapshot);

    fit_c1 = flow.A1*(cos(flow.omega1*fit_t)+flow.phi1);
    fit_c2 = flow.A2*(cos(flow.omega2*fit_t)+flow.phi2);

    fit_B = P'*(flow.g1*fit_c1+flow.g2*fit_c2);

    original_B = D.B(:,1:D.last_fit_snapshot);

    assert(norm(fit_B-original_B,'fro') ...
        /norm(original_B,'fro') < 1e-12, ...
        'The saved flow parameters do not reproduce the fitting data.');

    % Fix the protocol before generating new observations.
    protocol.old_record_end = D.t(end);

    protocol.origin_times = ...
        protocol.old_record_end+[0;1.5;3;4.5];

    protocol.forecast_steps = 59;
    protocol.horizons = [1 5 10 20 35 42 59];

    protocol.primary_spectral_method = 1;
    protocol.flow_comparison_method = 2;

    assert(abs(protocol.old_record_end-12) < 1e-12);

    assert(all(abs(protocol.origin_times/dt ...
        - round(protocol.origin_times/dt)) < 1e-9));

    save(frozen_file,'model_file','reference_file','flow_file', ...
        'models','seeds','training_names','selected_iteration', ...
        'scales','p','w','P','dt','flow','protocol');

    clear S D fit_A fit_t fit_c1 fit_c2 fit_B original_B

end

H = protocol.forecast_steps;
horizons = protocol.horizons;

origin_times = protocol.origin_times;

n_origins = length(origin_times);
n_seeds = length(seeds);

% Include enough past context for the first forecast.
origin_ticks = round(origin_times/dt);

first_tick = min(origin_ticks)-(w+p-1);
last_tick = max(origin_ticks)+H;

t_new = (first_tick:last_tick)*dt;

origins = origin_ticks-first_tick+1;

c1 = flow.A1*(cos(flow.omega1*t_new)+flow.phi1);
c2 = flow.A2*(cos(flow.omega2*t_new)+flow.phi2);

Q_new = flow.g1*c1+flow.g2*c2;

% Apply the original fitted spatial basis.
B_new = P'*Q_new;

projection_error = ...
    norm(Q_new-P*B_new,'fro')/norm(Q_new,'fro');

% Same sliding-window DMD calculation as before.
n_windows = length(t_new)-w;

A_new = zeros(4,n_windows);

differences = zeros(1,n_windows);
window_condition = zeros(1,n_windows);

for k = 1:n_windows

    X = B_new(:,k:k+w-1);
    Y = B_new(:,k+1:k+w);

    [Uk,Sk,Vk] = svd(X,'econ');

    Ur = Uk(:,1:2);
    Sr = Sk(1:2,1:2);
    Vr = Vk(:,1:2);

    assert(Sr(2,2) > max(size(X))*eps(Sr(1,1)), ...
        'Fresh-data window %d does not have numerical rank 2.',k);

    A_local = Ur'*Y*Vr/Sr;

    A_window = Ur*A_local*Ur';
    A_direct = Y/X;

    A_new(:,k) = A_window(:);

    differences(k) = norm(A_window-A_direct,'fro');

    window_condition(k) = Sr(1,1)/Sr(2,2);

end

% Four rolling-origin forecasts from the same flow.
history = zeros(4*p,n_origins);
initial_state = zeros(2,n_origins);

reference_A = zeros(4,H,n_origins);

reference_Q = zeros(size(Q_new,1),H,n_origins);

frozen_A = zeros(4,H,n_origins);

persistence_Q = zeros(size(Q_new,1),H,n_origins);

target_indices = zeros(H,n_origins);

for q = 1:n_origins

    origin = origins(q);
    index = origin-w;

    assert(index >= p && origin+H <= length(t_new));

    % Input operators use observations available at this starting time.
    observed_A = A_new(:,index-p+1:index);

    normalized = (observed_A-scales.mu)./scales.sigma;

    history(:,q) = normalized(:);

    initial_state(:,q) = B_new(:,origin);

    reference_A(:,:,q) = A_new(:,index+1:index+H);

    reference_Q(:,:,q) = Q_new(:,origin+1:origin+H);

    frozen_A(:,:,q) = repmat(observed_A(:,end),1,H);

    persistence_Q(:,:,q) = repmat(Q_new(:,origin),1,H);

    target_indices(:,q) = (origin+1:origin+H)';

end

% Every scored target is after the original record.
assert(all(t_new(target_indices(:)) > protocol.old_record_end));

% The four scored forecast intervals do not overlap.
assert(numel(unique(target_indices(:))) == H*n_origins);

start_time = reshape(t_new(origins),[],1)

forecast_steps = H
forecast_duration = H*dt

first_new_target_time = min(t_new(target_indices(:)))
last_new_target_time = max(t_new(target_indices(:)))

projection_error
max_difference = max(differences)
max_window_condition = max(window_condition)

primary_spectral_method = ...
    training_names(protocol.primary_spectral_method)

flow_comparison_method = ...
    training_names(protocol.flow_comparison_method)

seed_A = cell(n_seeds,2);
seed_B = cell(n_seeds,2);

ensemble_A = cell(2,1);
ensemble_B = cell(2,1);

seed_metrics = Inf(n_seeds,3,2,n_origins);
ensemble_metrics = Inf(n_origins,3,2);

disp('Evaluating frozen models on the new future targets...');

for c = 1:2

    for j = 1:n_seeds

        [seed_A{j,c},seed_B{j,c}] = forecastModels( ...
            models(j,c),history,initial_state,H,scales);

        for q = 1:n_origins

            seed_metrics(j,:,c,q) = measureErrors( ...
                seed_A{j,c}(:,:,q),reference_A(:,:,q), ...
                seed_B{j,c}(:,:,q),reference_Q(:,:,q),P);

        end

        fprintf('Finished %s, seed %d.\n', ...
            training_names(c),seeds(j));

    end

    % Average next-operator predictions before each feedback step.
    [ensemble_A{c},ensemble_B{c}] = forecastModels( ...
        models(:,c),history,initial_state,H,scales);

    for q = 1:n_origins

        ensemble_metrics(q,:,c) = measureErrors( ...
            ensemble_A{c}(:,:,q),reference_A(:,:,q), ...
            ensemble_B{c}(:,:,q),reference_Q(:,:,q),P);

    end

end

frozen_B = advanceStates(frozen_A,initial_state);

% Future operators: diagnostic only.
diagnostic_B = advanceStates(reference_A,initial_state);

frozen_metrics = Inf(n_origins,3);
persistence_errors = Inf(n_origins,1);
diagnostic_errors = Inf(n_origins,1);

for q = 1:n_origins

    frozen_metrics(q,:) = measureErrors( ...
        frozen_A(:,:,q),reference_A(:,:,q), ...
        frozen_B(:,:,q),reference_Q(:,:,q),P);

    persistence_errors(q) = relativeError( ...
        persistence_Q(:,:,q),reference_Q(:,:,q));

    diagnostic_errors(q) = relativeError( ...
        P*diagnostic_B(:,:,q),reference_Q(:,:,q));

end

mean_seed_metrics = mean(seed_metrics,4);

operator_errors = reshape( ...
    mean_seed_metrics(:,1,:),n_seeds,2);

spectrum_errors = reshape( ...
    mean_seed_metrics(:,2,:),n_seeds,2);

field_errors = reshape( ...
    mean_seed_metrics(:,3,:),n_seeds,2);

test_seed_table = table( ...
    repelem(training_names,n_seeds),repmat(seeds,2,1), ...
    selected_iteration(:),operator_errors(:), ...
    spectrum_errors(:),field_errors(:), ...
    'VariableNames',{'training','seed','selected_iteration', ...
    'operator_RMSE','spectrum_RMSE','relative_field_error'})

origin_table = table( ...
    start_time,ensemble_metrics(:,2,1),frozen_metrics(:,2), ...
    ensemble_metrics(:,3,1),ensemble_metrics(:,3,2), ...
    frozen_metrics(:,3),persistence_errors,diagnostic_errors, ...
    'VariableNames',{'start_time','one_step_spectrum_RMSE', ...
    'frozen_spectrum_RMSE','one_step_field_error', ...
    'recursive5_field_error','frozen_field_error', ...
    'persistence_field_error','actual_operator_field_error'})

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
    "One-step: ensemble (primary spectra)"
    "Recursive-5: NN mean"
    "Recursive-5: ensemble (flow comparison)"
    "Frozen DMD"
    "Field persistence"
    "Actual operators (diagnostic)"];

test_summary_table = table( ...
    method,summary(:,1),summary(:,2),summary(:,3), ...
    'VariableNames',{'method','operator_RMSE', ...
    'spectrum_RMSE','relative_field_error'})

% Every horizon uses the same four starting times.
field_horizon = zeros(n_origins,length(horizons),5);
spectrum_horizon = zeros(n_origins,length(horizons),3);

for q = 1:n_origins

    for k = 1:length(horizons)

        h = horizons(k);

        reference = reference_Q(:,1:h,q);

        field_horizon(q,k,:) = reshape([ ...
            relativeError(P*ensemble_B{1}(:,1:h,q),reference), ...
            relativeError(P*ensemble_B{2}(:,1:h,q),reference), ...
            relativeError(P*frozen_B(:,1:h,q),reference), ...
            relativeError(persistence_Q(:,1:h,q),reference), ...
            relativeError(P*diagnostic_B(:,1:h,q),reference)],1,1,5);

        spectrum_horizon(q,k,:) = reshape([ ...
            spectrumRMSE(ensemble_A{1}(:,1:h,q), ...
                reference_A(:,1:h,q)), ...
            spectrumRMSE(ensemble_A{2}(:,1:h,q), ...
                reference_A(:,1:h,q)), ...
            spectrumRMSE(frozen_A(:,1:h,q), ...
                reference_A(:,1:h,q))],1,1,3);

    end

end

mean_fields = reshape( ...
    mean(field_horizon,1),length(horizons),5);

mean_spectra = reshape( ...
    mean(spectrum_horizon,1),length(horizons),3);

horizon_table = table( ...
    horizons',horizons'*dt,mean_fields(:,1), ...
    mean_fields(:,2),mean_fields(:,3), ...
    mean_fields(:,4),mean_fields(:,5), ...
    'VariableNames',{'steps','duration','one_step_field_error', ...
    'recursive5_field_error','frozen_field_error', ...
    'persistence_field_error','actual_operator_field_error'})

spectrum_horizon_table = table( ...
    horizons',mean_spectra(:,1),mean_spectra(:,2), ...
    mean_spectra(:,3),'VariableNames', ...
    {'steps','one_step_spectrum_RMSE', ...
    'recursive5_spectrum_RMSE','frozen_spectrum_RMSE'})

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

results_file = ...
    'kinematic_irrational_long_10_fresh_test_results.mat';

save(results_file,'frozen_file','protocol','training_names', ...
    'seeds','selected_iteration','start_time','H','horizons','dt', ...
    'projection_error','max_difference','max_window_condition', ...
    't_new','A_new','B_new','P','test_seed_table','origin_table', ...
    'test_summary_table','horizon_table','spectrum_horizon_table', ...
    'seed_statistics_table','seed_metrics','ensemble_metrics', ...
    'seed_A','seed_B','ensemble_A','ensemble_B', ...
    'reference_A','reference_Q','frozen_A','frozen_B', ...
    'diagnostic_B','persistence_errors','diagnostic_errors', ...
    'field_horizon','spectrum_horizon');

% Errors versus forecast duration.
figure

subplot(2,1,1)

plot(horizons*dt,mean_fields)

xlabel('Forecast duration')
ylabel('Relative field error')

legend('One-step ensemble','Recursive-5 ensemble', ...
    'Frozen DMD','Field persistence', ...
    'Actual operators (diagnostic)')

subplot(2,1,2)

plot(horizons*dt,mean_spectra)

xlabel('Forecast duration')
ylabel('Spectrum RMSE')

legend('One-step ensemble','Recursive-5 ensemble','Frozen DMD')

% Spectral evolution at the first new starting time.
times = t_new(origins(1)+1:origins(1)+H);

actual_stats = spectrumStats(reference_A(:,:,1));
one_step_stats = spectrumStats(ensemble_A{1}(:,:,1));
recursive_stats = spectrumStats(ensemble_A{2}(:,:,1));
frozen_stats = spectrumStats(frozen_A(:,:,1));

figure

for k = 1:2

    subplot(2,1,k)

    plot(times,[actual_stats(k,:);one_step_stats(k,:); ...
        recursive_stats(k,:);frozen_stats(k,:)]')

    xlabel('Time')

    if k == 1
        ylabel('Spectral radius')
    else
        ylabel('Maximum absolute imaginary part')
    end

end

legend('Actual','One-step ensemble', ...
    'Recursive-5 ensemble','Frozen DMD')

% Flow coefficients at the same starting time.
actual_B = P'*reference_Q(:,:,1);

figure

for k = 1:2

    subplot(2,1,k)

    plot(times,[actual_B(k,:);ensemble_B{1}(k,:,1); ...
        ensemble_B{2}(k,:,1);frozen_B(k,:,1)]')

    xlabel('Time')
    ylabel(sprintf('POD coefficient %d',k))

end

legend('Actual','One-step ensemble', ...
    'Recursive-5 ensemble','Frozen DMD')

disp('Code 10 finished. Fresh future-test results saved.');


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
        models,history,state,H,scales)

    n = size(history,2);

    operators = NaN(4,H,n);
    states = NaN(2,H,n);

    for h = 1:H

        next_values = zeros(4,n,numel(models));

        dlHistory = dlarray(history,"CB");

        for j = 1:numel(models)

            output = nextNormalized( ...
                models{j},dlHistory,scales.delta);

            next_values(:,:,j) = double(extractdata(output));

        end

        next_Z = mean(next_values,3);

        A = scales.mu+scales.sigma.*next_Z;

        state = applyOperators(A,state);

        operators(:,h,:) = reshape(A,4,1,n);
        states(:,h,:) = reshape(state,2,1,n);

        history = [history(5:end,:);next_Z];

    end

end


function states = advanceStates(operators,state)

    H = size(operators,2);
    n = size(operators,3);

    states = zeros(2,H,n);

    for h = 1:H

        A = reshape(operators(:,h,:),4,n);

        state = applyOperators(A,state);

        states(:,h,:) = reshape(state,2,1,n);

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

    if any(~isfinite(prediction(:)))
        value = Inf;
        return
    end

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