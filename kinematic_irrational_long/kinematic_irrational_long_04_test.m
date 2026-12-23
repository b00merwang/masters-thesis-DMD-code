clear; clc; close all;

source_file = 'kinematic_irrational_long_03_nn_results.mat';
assert(isfile(source_file),'Run long-record Code 3 first.');

S = load(source_file,'source_file','data','models','seeds', ...
    'policies','settings','selected_iteration','completed', ...
    'validation_summary_table');

assert(isfield(S,'validation_summary_table') && all(S.completed), ...
    'Finish all five seeds in Code 3 first.');

assert(all(~cellfun(@isempty,S.models),'all'), ...
    'At least one checkpoint is missing.');

data = S.data;
models = S.models;
seeds = S.seeds(:);
policies = S.policies;
selected_iteration = S.selected_iteration;

H = S.settings.horizon;

% Fixed before examining test results.
primary_policy = 1;
control_policy = 2;

assert(isequal(policies,["All stages";"Final stage"]));
assert(H == 59);

reference_file = S.source_file;

assert(isfile(reference_file), ...
    'The saved DMD results file is missing.');

T = load(reference_file,'A_sequence','B','Q','t', ...
    'spatial_modes','test_origins');

assert(isequaln(data.P,T.spatial_modes) ...
    && isequaln(data.A,T.A_sequence(:,1:size(data.A,2))), ...
    'The DMD reference file does not match the trained model.');

origins = T.test_origins(:);

start_time = reshape(T.t(origins),[],1);
dt = data.dt;

n_origins = length(origins);
n_seeds = length(seeds);

assert(all(origins >= data.last_snapshot));
assert(all(origins+H <= size(T.Q,2)));

% These forecasts overlap and are not independent trials.
% Summary metrics average equally over the four origins.
start_time

forecast_steps = H
forecast_duration = H*dt

seed_operator = zeros(n_seeds,n_origins,2);
seed_spectrum = zeros(n_seeds,n_origins,2);
seed_field = zeros(n_seeds,n_origins,2);

ensemble_operator = zeros(n_origins,2);
ensemble_spectrum = zeros(n_origins,2);
ensemble_field = zeros(n_origins,2);

frozen_operator = zeros(n_origins,1);
frozen_spectrum = zeros(n_origins,1);
frozen_field = zeros(n_origins,1);

persistence_field = zeros(n_origins,1);
actual_operator_field = zeros(n_origins,1);

A_predictions = zeros(4,H,n_seeds,2,n_origins);

ensemble_operators = cell(n_origins,2);
ensemble_fields = cell(n_origins,2);

reference_operators = cell(n_origins,1);
reference_fields = cell(n_origins,1);
frozen_fields = cell(n_origins,1);

% Prefixes of the same fixed 59-step forecasts.
horizons = [10 20 35 42 59];

field_horizon = zeros(n_origins,length(horizons),5);
spectrum_horizon = zeros(n_origins,length(horizons),3);

disp('Evaluating fixed models on the held-out test data...')

for q = 1:n_origins

    origin = origins(q);
    index = origin-data.first_end+1;

    % Input history ends at the forecast origin.
    history = T.A_sequence(:,index-data.p+1:index);
    initial_state = T.B(:,origin);

    A_reference = T.A_sequence(:,index+1:index+H);
    Q_reference = T.Q(:,origin+1:origin+H);

    reference_operators{q} = A_reference;
    reference_fields{q} = Q_reference;

    for c = 1:2

        for j = 1:n_seeds

            A_prediction = forecastOperators( ...
                models(j,c),history,H,data,H);

            A_predictions(:,:,j,c,q) = A_prediction;

            [seed_operator(j,q,c),seed_spectrum(j,q,c), ...
                seed_field(j,q,c)] = forecastErrors( ...
                A_prediction,A_reference,Q_reference, ...
                initial_state,data.P);

        end

        % Average predicted matrices, then compute spectra and flow.
        A_ensemble = forecastOperators( ...
            models(:,c),history,H,data,H);

        [ensemble_operator(q,c),ensemble_spectrum(q,c), ...
            ensemble_field(q,c),Q_ensemble] = forecastErrors( ...
            A_ensemble,A_reference,Q_reference, ...
            initial_state,data.P);

        ensemble_operators{q,c} = A_ensemble;
        ensemble_fields{q,c} = Q_ensemble;

    end

    frozen_A = repmat(T.A_sequence(:,index),1,H);

    [frozen_operator(q),frozen_spectrum(q),frozen_field(q), ...
        Q_frozen] = forecastErrors( ...
        frozen_A,A_reference,Q_reference, ...
        initial_state,data.P);

    Q_persistence = repmat(T.Q(:,origin),1,H);

    persistence_field(q) = ...
        relativeError(Q_persistence,Q_reference);

    % Actual future operators are used only as a diagnostic.
    Q_actual = advanceFlow(A_reference,initial_state,data.P);

    actual_operator_field(q) = ...
        relativeError(Q_actual,Q_reference);

    frozen_fields{q} = Q_frozen;

    % Score prefixes without supplying new observations.
    for k = 1:length(horizons)

        h = horizons(k);
        reference = Q_reference(:,1:h);

        field_horizon(q,k,:) = reshape([ ...
            relativeError(ensemble_fields{q,1}(:,1:h),reference), ...
            relativeError(ensemble_fields{q,2}(:,1:h),reference), ...
            relativeError(Q_frozen(:,1:h),reference), ...
            relativeError(Q_persistence(:,1:h),reference), ...
            relativeError(Q_actual(:,1:h),reference)],1,1,5);

        spectrum_horizon(q,k,:) = reshape([ ...
            spectrumRMSE(ensemble_operators{q,1}(:,1:h), ...
                A_reference(:,1:h)), ...
            spectrumRMSE(ensemble_operators{q,2}(:,1:h), ...
                A_reference(:,1:h)), ...
            spectrumRMSE(frozen_A(:,1:h), ...
                A_reference(:,1:h))],1,1,3);

    end

    fprintf('Finished test origin %d of %d.\n',q,n_origins);

end

% Average each seed's errors over the forecast origins.
mean_seed_operator = reshape(mean(seed_operator,2),n_seeds,2);
mean_seed_spectrum = reshape(mean(seed_spectrum,2),n_seeds,2);
mean_seed_field = reshape(mean(seed_field,2),n_seeds,2);

test_seed_table = table(repelem(policies,n_seeds), ...
    repmat(seeds,2,1),selected_iteration(:), ...
    mean_seed_operator(:),mean_seed_spectrum(:),mean_seed_field(:), ...
    'VariableNames',{'policy','seed','selected_iteration', ...
    'operator_RMSE','spectrum_RMSE','relative_field_error'})

origin_table = table(start_time,ensemble_spectrum(:,1), ...
    frozen_spectrum,ensemble_field(:,1),ensemble_field(:,2), ...
    frozen_field,persistence_field,actual_operator_field, ...
    'VariableNames',{'start_time','primary_spectrum_RMSE', ...
    'frozen_spectrum_RMSE','primary_field_error','control_field_error', ...
    'frozen_field_error','persistence_field_error', ...
    'actual_operator_field_error'})

summary = NaN(7,3);

for c = 1:2

    summary(2*c-1,:) = [
        mean(mean_seed_operator(:,c)), ...
        mean(mean_seed_spectrum(:,c)), ...
        mean(mean_seed_field(:,c))];

    summary(2*c,:) = [
        mean(ensemble_operator(:,c)), ...
        mean(ensemble_spectrum(:,c)), ...
        mean(ensemble_field(:,c))];

end

summary(5,:) = [
    mean(frozen_operator), ...
    mean(frozen_spectrum), ...
    mean(frozen_field)];

summary(6,:) = [NaN,NaN,mean(persistence_field)];

summary(7,:) = [0,0,mean(actual_operator_field)];

method = [
    "All stages: NN mean"
    "All stages: ensemble (primary)"
    "Final stage: NN mean"
    "Final stage: ensemble (control)"
    "Frozen DMD"
    "Field persistence"
    "Actual operators (diagnostic)"];

test_summary_table = table(method,summary(:,1), ...
    summary(:,2),summary(:,3),'VariableNames', ...
    {'method','operator_RMSE','spectrum_RMSE','relative_field_error'})

% Compare each seed's mean field error over the four origins.
% Count numerical ties separately.
comparison_tolerance = 1e-10;

frozen_mean = mean(frozen_field);
persistence_mean = mean(persistence_field);

frozen_tolerance = ...
    comparison_tolerance*max(1,abs(frozen_mean));

persistence_tolerance = ...
    comparison_tolerance*max(1,abs(persistence_mean));

seed_statistics_table = table( ...
    policies,std(mean_seed_field,0,1)', ...
    max(mean_seed_field,[],1)', ...
    sum(mean_seed_field<frozen_mean-frozen_tolerance,1)', ...
    sum(abs(mean_seed_field-frozen_mean)<=frozen_tolerance,1)', ...
    sum(mean_seed_field<persistence_mean-persistence_tolerance,1)', ...
    'VariableNames',{'policy','std_across_seeds','worst_seed_error', ...
    'n_better_than_frozen','n_tied_with_frozen', ...
    'n_better_than_persistence'})

average_field_horizon = squeeze(mean(field_horizon,1));
average_spectrum_horizon = squeeze(mean(spectrum_horizon,1));

horizon_table = table(horizons(:),horizons(:)*dt, ...
    average_spectrum_horizon(:,1),average_spectrum_horizon(:,3), ...
    average_field_horizon(:,1),average_field_horizon(:,2), ...
    average_field_horizon(:,3),average_field_horizon(:,4), ...
    average_field_horizon(:,5),'VariableNames', ...
    {'steps','duration','primary_spectrum_RMSE','frozen_spectrum_RMSE', ...
    'primary_field_error','control_field_error','frozen_field_error', ...
    'persistence_field_error','actual_operator_field_error'})

save('kinematic_irrational_long_04_test_results.mat', ...
    'source_file','reference_file','primary_policy','control_policy', ...
    'data','seeds','policies','selected_iteration','H','origins', ...
    'start_time','dt','horizons','A_predictions', ...
    'ensemble_operators','ensemble_fields','reference_operators', ...
    'reference_fields','frozen_fields', ...
    'seed_operator','seed_spectrum','seed_field', ...
    'ensemble_operator','ensemble_spectrum','ensemble_field', ...
    'frozen_operator','frozen_spectrum','frozen_field', ...
    'persistence_field','actual_operator_field', ...
    'test_seed_table','origin_table','test_summary_table', ...
    'seed_statistics_table','horizon_table','comparison_tolerance');

% Mean errors versus forecast lead time.
figure

subplot(2,1,1)

plot(horizons*dt,average_field_horizon(:,1:4))

xlabel('Forecast lead time')
ylabel('Mean relative field error')
legend('Primary ensemble','Final-stage ensemble', ...
    'Frozen DMD','Field persistence')

subplot(2,1,2)

plot(horizons*dt,average_spectrum_horizon)

xlabel('Forecast lead time')
ylabel('Mean spectrum RMSE')
legend('Primary ensemble','Final-stage ensemble','Frozen DMD')

% Focus plots use the first planned test origin.
focus = 1;

origin = origins(focus);
index = origin-data.first_end+1;

plot_time = T.t(origin:origin+H);
initial_A = T.A_sequence(:,index);

reference_A = [initial_A,reference_operators{focus}];

primary_A = [
    initial_A,ensemble_operators{focus,primary_policy}];

frozen_A = repmat(initial_A,1,H+1);

reference_stats = spectrumStats(reference_A);
primary_stats = spectrumStats(primary_A);
frozen_stats = spectrumStats(frozen_A);

% Statistics of the unordered eigenvalue sets.
labels = {
    'Minimum real part'
    'Maximum real part'
    'Maximum absolute imaginary part'};

figure

for k = 1:3

    subplot(3,1,k)

    plot(plot_time,[reference_stats(k,:)', ...
        primary_stats(k,:)',frozen_stats(k,:)'])

    xlabel('Time')
    ylabel(labels{k})

    if k == 1
        legend('Reference DMD','Primary ensemble','Frozen DMD')
    end

end

% Flow evolution in the fixed spatial basis.
reference_B = T.B(:,origin:origin+H);

primary_B = [T.B(:,origin), ...
    data.P'*ensemble_fields{focus,primary_policy}];

frozen_B = [T.B(:,origin), ...
    data.P'*frozen_fields{focus}];

figure

for k = 1:2

    subplot(2,1,k)

    plot(plot_time,[reference_B(k,:)', ...
        primary_B(k,:)',frozen_B(k,:)'])

    xlabel('Time')
    ylabel(sprintf('POD coefficient %d',k))
    legend('Reference flow','Primary ensemble','Frozen DMD')

end

disp('Long-record Code 4 finished.')


function [operator_RMSE,spectrum_RMSE,field_error,Q_prediction] = ...
        forecastErrors(prediction,reference_A,reference_Q,state,P)

    if any(~isfinite(prediction(:)))

        operator_RMSE = Inf;
        spectrum_RMSE = Inf;
        field_error = Inf;
        Q_prediction = NaN(size(reference_Q));

        return

    end

    difference = prediction-reference_A;

    operator_RMSE = sqrt(mean(difference(:).^2));
    spectrum_RMSE = spectrumRMSE(prediction,reference_A);

    Q_prediction = advanceFlow(prediction,state,P);
    field_error = relativeError(Q_prediction,reference_Q);

end


function value = relativeError(prediction,reference)

    if any(~isfinite(prediction(:)))
        value = Inf;
        return
    end

    value = norm(prediction-reference,'fro') ...
        /max(norm(reference,'fro'),eps);

end


function statistics = spectrumStats(matrices)

    values = zeros(2,size(matrices,2));

    for h = 1:size(matrices,2)

        values(:,h) = eig(reshape(matrices(:,h),2,2));

    end

    statistics = [
        min(real(values),[],1)
        max(real(values),[],1)
        max(abs(imag(values)),[],1)];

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
            sum(abs(a-b).^2), ...
            sum(abs(a-flipud(b)).^2));

    end

    value = sqrt(total/(2*size(reference,2)));

end