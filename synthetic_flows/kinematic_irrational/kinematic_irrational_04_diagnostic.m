clear; clc; close all;

source_file = 'kinematic_irrational_03_nn_results.mat';
assert(isfile(source_file),'Run irrational-flow Code 3 first.');

S = load(source_file,'data','models','settings','seeds', ...
    'val_metrics','training_logs');

data = S.data;
models = S.models;
seeds = S.seeds(:);
H = S.settings.horizon;

assert(all(~cellfun(@isempty,models)), ...
    'At least one seed has no saved network.');

m = size(data.A,1);
p = data.p;
n_seeds = length(seeds);

fit_end = data.origins(1);
n_fit = fit_end-data.first_end+1;
n_sequences = n_fit-p-H+1;

validation_horizons = data.last_snapshot-data.origins;

% Rebuild the original clean fitting sequences.
z_fit = (data.A(:,1:n_fit)-data.mu)./data.sigma;

X = zeros(m*p,n_sequences);
Y = zeros(m*H,n_sequences);

B0 = zeros(2,n_sequences);
BY = zeros(2*H,n_sequences);

fitting_origins = zeros(n_sequences,1);

for k = 1:n_sequences

    history = z_fit(:,k:k+p-1);
    target = z_fit(:,k+p:k+p+H-1);

    X(:,k) = history(:);
    Y(:,k) = target(:);

    origin = data.first_end+k+p-2;
    assert(origin+H <= fit_end);

    fitting_origins(k) = origin;
    B0(:,k) = data.B(:,origin);

    states = data.B(:,origin+1:origin+H);
    BY(:,k) = states(:);

end

n_clean_fitting_sequences = n_sequences

fitting_input_origin_time_range = ...
    (fitting_origins([1 end])-1)'*data.dt

validation_origin_times = (data.origins-1)*data.dt

validation_horizons

% Compare fitting and validation at matching forecast lengths.
fit_metrics = zeros(n_seeds,3);
full_fit_metrics = zeros(n_seeds,3);
val_metrics = zeros(n_seeds,3);

for j = 1:n_seeds

    fprintf('Evaluating saved seed %d...\n',seeds(j));

    [fit_metrics(j,:),full_fit_metrics(j,:)] = fittingMetrics( ...
        models{j},X,Y,B0,BY,data,H,validation_horizons);

    val_metrics(j,:) = validateModels(models(j),data,H);

end

comparison_table = table(seeds,fit_metrics(:,1),val_metrics(:,1), ...
    fit_metrics(:,2),val_metrics(:,2),fit_metrics(:,3),val_metrics(:,3), ...
    'VariableNames',{'seed','fit_operator_RMSE','val_operator_RMSE', ...
    'fit_normalized_operator_RMSE','val_normalized_operator_RMSE', ...
    'fit_relative_field_error','val_relative_field_error'})

full_horizon_fitting_table = table(seeds,full_fit_metrics(:,1), ...
    full_fit_metrics(:,3),'VariableNames', ...
    {'seed','fit_59_step_operator_RMSE','fit_59_step_field_error'})

max_reproduction_difference = ...
    max(abs(val_metrics(:)-S.val_metrics(:)))

% Validation baselines at the same origins and forecast lengths.
baseline_errors = zeros(length(data.origins),3);

for q = 1:length(data.origins)

    origin = data.origins(q);
    index = origin-data.first_end+1;
    horizon = data.last_snapshot-origin;

    reference = data.Q(:,origin+1:data.last_snapshot);

    persistence = repmat(data.Q(:,origin),1,horizon);

    frozen_matrices = repmat(data.A(:,index),1,horizon);

    frozen = advanceFlow( ...
        frozen_matrices,data.B(:,origin),data.P);

    actual_matrices = data.A(:,index+1:end);

    actual = advanceFlow( ...
        actual_matrices,data.B(:,origin),data.P);

    baseline_errors(q,:) = [ ...
        norm(persistence-reference,'fro')/norm(reference,'fro'), ...
        norm(frozen-reference,'fro')/norm(reference,'fro'), ...
        norm(actual-reference,'fro')/norm(reference,'fro')];

end

method = ["Field persistence";"Frozen DMD"; ...
    "Actual validation operators (diagnostic)"];

baseline_table = table(method,mean(baseline_errors,1)', ...
    'VariableNames',{'method','mean_relative_field_error'})

persistence_error = mean(baseline_errors(:,1));

% Inspect logged checkpoints.
% Earlier network weights were not saved.
best_logged_score = zeros(n_seeds,1);
score_stage_horizon = zeros(n_seeds,1);
score_global_iteration = zeros(n_seeds,1);

best_logged_field_error = zeros(n_seeds,1);
field_stage_horizon = zeros(n_seeds,1);

for j = 1:n_seeds

    log = S.training_logs{j};

    rows = find(isfinite(log.validation_score));

    assert(~isempty(rows), ...
        'Seed %d has no finite validation log.',seeds(j));

    [best_logged_score(j),k] = min(log.validation_score(rows));

    row = rows(k);

    score_stage_horizon(j) = log.field_horizon(row);
    score_global_iteration(j) = log.iteration(row);

    rows = find(isfinite(log.validation_field_error));

    [best_logged_field_error(j),k] = ...
        min(log.validation_field_error(rows));

    field_stage_horizon(j) = log.field_horizon(rows(k));

end

kept_score = val_metrics(:,2)+val_metrics(:,3);

checkpoint_table = table(seeds,kept_score,best_logged_score, ...
    score_stage_horizon,score_global_iteration,val_metrics(:,3), ...
    best_logged_field_error,field_stage_horizon, ...
    'VariableNames',{'seed','kept_score','best_logged_score', ...
    'score_stage_horizon','score_global_iteration', ...
    'kept_field_error','best_logged_field_error','field_stage_horizon'})

% Compare validation inputs with clean fitting inputs.
change_scale = repmat(data.delta,p-1,1);

fit_features = [X(end-m+1:end,:); ...
    (X(m+1:end,:)-X(1:end-m,:))./change_scale];

feature_min = min(fit_features,[],2);
feature_max = max(fit_features,[],2);

nearest_fitting_origin = zeros(length(data.origins),1);
nearest_feature_RMSE = zeros(length(data.origins),1);
fraction_outside_clean_range = zeros(length(data.origins),1);

for q = 1:length(data.origins)

    index = data.origins(q)-data.first_end+1;

    history = data.A(:,index-p+1:index);
    history = (history-data.mu)./data.sigma;
    history = history(:);

    features = [history(end-m+1:end); ...
        (history(m+1:end)-history(1:end-m))./change_scale];

    distances = sqrt(mean((fit_features-features).^2,1));

    [nearest_feature_RMSE(q),k] = min(distances);

    nearest_fitting_origin(q) = fitting_origins(k);

    fraction_outside_clean_range(q) = ...
        mean(features < feature_min | features > feature_max);

end

history_table = table(data.origins(:), ...
    (data.origins(:)-1)*data.dt, ...
    (nearest_fitting_origin-1)*data.dt,nearest_feature_RMSE, ...
    fraction_outside_clean_range,'VariableNames', ...
    {'validation_origin','validation_time','nearest_fitting_time', ...
    'nearest_clean_feature_RMSE','fraction_outside_clean_range'})

save('kinematic_irrational_04_diagnostic_results.mat', ...
    'source_file','comparison_table','full_horizon_fitting_table', ...
    'baseline_table','checkpoint_table','history_table', ...
    'fit_metrics','full_fit_metrics','val_metrics','baseline_errors', ...
    'fitting_input_origin_time_range','validation_horizons', ...
    'max_reproduction_difference');

figure

subplot(1,2,1)

plot(seeds,[fit_metrics(:,1),val_metrics(:,1)],'-o')

xlabel('Random seed')
ylabel('Operator RMSE')
legend('Clean fitting','Validation')
title('Matched forecast lengths')

subplot(1,2,2)

plot(seeds,[fit_metrics(:,3),val_metrics(:,3)],'-o')
hold on
yline(persistence_error,'--')
hold off

xlabel('Random seed')
ylabel('Relative field error')
legend('Clean fitting','Validation','Validation persistence')
title('Matched forecast lengths')

figure

plot(seeds,[val_metrics(:,3),best_logged_field_error],'-o')
hold on
yline(persistence_error,'--')
hold off

xlabel('Random seed')
ylabel('Mean validation relative field error')
legend('Saved model','Lowest logged error','Field persistence')
title('Checkpoint diagnostic: earlier weights were not saved')

disp('Irrational-flow Code 4 finished.')


function [matched,full] = fittingMetrics( ...
        net,X,Y,B0,BY,data,H,horizons)

    prediction = directBlock( ...
        net,dlarray(X,"CB"),data.delta,H);

    prediction = double(extractdata(prediction));

    state = B0;

    error_energy = zeros(1,size(X,2));
    reference_energy = zeros(1,size(X,2));
    field_error = zeros(H,1);

    % The spatial basis is orthonormal, so coefficient norms give
    % reconstructed-field norms. Projection error is near roundoff.
    for h = 1:H

        A = data.mu+data.sigma.*prediction((h-1)*4+1:h*4,:);

        state = [
            A(1,:).*state(1,:)+A(3,:).*state(2,:)
            A(2,:).*state(1,:)+A(4,:).*state(2,:)];

        reference = BY((h-1)*2+1:h*2,:);

        error_energy = error_energy+sum((state-reference).^2,1);

        reference_energy = reference_energy ...
            + sum(reference.^2,1);

        field_error(h) = ...
            mean(sqrt(error_energy./max(reference_energy,eps)));

    end

    steps = [horizons,H];
    metrics = zeros(length(steps),3);

    for q = 1:length(steps)

        h = steps(q);

        normalized = prediction(1:4*h,:)-Y(1:4*h,:);
        physical = repmat(data.sigma,h,1).*normalized;

        metrics(q,:) = [
            sqrt(mean(physical(:).^2)), ...
            sqrt(mean(normalized(:).^2)), ...
            field_error(h)];

    end

    matched = mean(metrics(1:end-1,:),1);
    full = metrics(end,:);

end


function prediction = directBlock(net,history,delta,horizon)

    m = length(delta);
    p = size(history,1)/m;

    change_scale = dlarray(repmat(delta,p-1,1),"CB");

    changes = ...
        (history(m+1:end,:)-history(1:end-m,:))./change_scale;

    features = [history(end-m+1:end,:);changes];

    scale = dlarray(repmat(delta,horizon,1),"CB");
    last_rows = repmat((m*p-m+1:m*p)',horizon,1);

    prediction = history(last_rows,:)+scale.*forward(net,features);

end


function prediction = forecastOperators( ...
        models,history,horizon,data,block_horizon)

    history = (history-data.mu)./data.sigma;
    history = history(:);

    values = zeros(4*block_horizon,length(models));

    for j = 1:length(models)

        output = directBlock(models{j}, ...
            dlarray(history,"CB"),data.delta,block_horizon);

        values(:,j) = double(extractdata(output));

    end

    prediction = reshape(mean(values,2),4,block_horizon);

    prediction = data.mu ...
        + data.sigma.*prediction(:,1:horizon);

end


function Q_prediction = advanceFlow(matrices,state,P)

    coefficients = zeros(2,size(matrices,2));

    for h = 1:size(matrices,2)

        state = reshape(matrices(:,h),2,2)*state;
        coefficients(:,h) = state;

    end

    Q_prediction = P*coefficients;

end


function metrics = validateModels(models,data,block_horizon)

    errors = zeros(length(data.origins),3);

    for q = 1:length(data.origins)

        origin = data.origins(q);
        index = origin-data.first_end+1;

        history = data.A(:,index-data.p+1:index);

        prediction = forecastOperators(models,history, ...
            data.last_snapshot-origin,data,block_horizon);

        difference = prediction-data.A(:,index+1:end);
        normalized = difference./data.sigma;

        Q_prediction = advanceFlow( ...
            prediction,data.B(:,origin),data.P);

        reference = data.Q(:,origin+1:data.last_snapshot);

        errors(q,:) = [
            sqrt(mean(difference(:).^2)), ...
            sqrt(mean(normalized(:).^2)), ...
            norm(Q_prediction-reference,'fro')/norm(reference,'fro')];

    end

    metrics = mean(errors,1);
    metrics(~isfinite(metrics)) = Inf;

end