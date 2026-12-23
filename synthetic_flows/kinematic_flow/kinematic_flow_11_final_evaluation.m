clear; clc; close all;

source_file = 'kinematic_flow_10_capacity_results.mat';

assert(isfile(source_file),'Run Code 10 first.');

S = load(source_file,'source_file','data','models','seeds', ...
    'settings','selected_case','selected_width');

assert(isfield(S,'selected_case'), ...
    'Finish Code 10 before running this evaluation.');

if S.selected_case == 0
    disp('Validation selected persistence.')
    return
end

data = S.data;
models = S.models(:,S.selected_case);
seeds = S.seeds(:);

selected_width = S.selected_width

block_horizon = S.settings.horizon;
n_seeds = length(seeds);

test_source = S.source_file;
T = load(test_source,'test');

assert(isfield(T,'test'), ...
    'The source file has no saved test references.');

test = T.test;

% Generate one complete forecast from the fixed models.
disp('Generating test forecasts...')

history = data.A(:,end-data.p+1:end);

A_predictions = zeros(4,block_horizon,n_seeds);

for j = 1:n_seeds

    A_predictions(:,:,j) = forecastOperators( ...
        models(j),history,block_horizon,data,block_horizon);

end

A_ensemble = forecastOperators( ...
    models,history,block_horizon,data,block_horizon);

test_origin = data.last_snapshot;
dt = median(diff(test.t_test));

assert(abs(test.t_test(1)-test_origin*dt) < 1e-8, ...
    'Snapshot times do not match a time grid starting at zero.');

% Known period, used only for diagnostics.
period = 2;
period_steps = round(period/dt);

assert(abs(period_steps*dt-period) < 1e-8);

horizons = [10 20 35 42 59];

assert(horizons(end) == size(test.A_test,2));

n_horizons = length(horizons);

NN_field = zeros(n_seeds,n_horizons);
NN_operator = zeros(n_seeds,n_horizons);
NN_spectrum = zeros(n_seeds,n_horizons);

ensemble_error = zeros(n_horizons,1);
persistence_error = zeros(n_horizons,1);
frozen_DMD_error = zeros(n_horizons,1);
actual_operator_error = zeros(n_horizons,1);

ensemble_operator_RMSE = zeros(n_horizons,1);
ensemble_spectrum_RMSE = zeros(n_horizons,1);
frozen_operator_RMSE = zeros(n_horizons,1);
frozen_spectrum_RMSE = zeros(n_horizons,1);

n_better_than_persistence = zeros(n_horizons,1);

% Evaluate prefixes of the same 59-step forecast.
disp('Calculating test errors by forecast horizon...')

for q = 1:n_horizons

    H = horizons(q);

    reference = test.Q_test(:,1:H);
    A_reference = test.A_test(:,1:H);

    for j = 1:n_seeds

        A = A_predictions(:,1:H,j);

        Q_prediction = advanceFlow( ...
            A,test.B_test_initial,data.P);

        NN_field(j,q) = relativeError( ...
            Q_prediction,reference);

        difference = A-A_reference;

        NN_operator(j,q) = sqrt(mean(difference(:).^2));

        NN_spectrum(j,q) = spectrumRMSE(A,A_reference);

    end

    % Ensemble.
    A = A_ensemble(:,1:H);

    Q_prediction = advanceFlow( ...
        A,test.B_test_initial,data.P);

    ensemble_error(q) = relativeError( ...
        Q_prediction,reference);

    difference = A-A_reference;

    ensemble_operator_RMSE(q) = ...
        sqrt(mean(difference(:).^2));

    ensemble_spectrum_RMSE(q) = ...
        spectrumRMSE(A,A_reference);

    % Baselines and actual-operator diagnostic.
    A_frozen = repmat(data.A(:,end),1,H);

    Q_frozen = advanceFlow( ...
        A_frozen,test.B_test_initial,data.P);

    Q_persistence = data.Q(:,end)*ones(1,H);

    Q_actual = advanceFlow( ...
        A_reference,test.B_test_initial,data.P);

    frozen_DMD_error(q) = relativeError( ...
        Q_frozen,reference);

    persistence_error(q) = relativeError( ...
        Q_persistence,reference);

    actual_operator_error(q) = relativeError( ...
        Q_actual,reference);

    difference = A_frozen-A_reference;

    frozen_operator_RMSE(q) = ...
        sqrt(mean(difference(:).^2));

    frozen_spectrum_RMSE(q) = ...
        spectrumRMSE(A_frozen,A_reference);

    n_better_than_persistence(q) = ...
        sum(NN_field(:,q)<persistence_error(q));

end

steps = horizons(:);
duration = steps*dt;

mean_NN_error = mean(NN_field,1)';
std_NN_error = std(NN_field,0,1)';

horizon_table = table( ...
    steps,duration,mean_NN_error,std_NN_error, ...
    ensemble_error,persistence_error,frozen_DMD_error, ...
    actual_operator_error,n_better_than_persistence)

operator_horizon_table = table( ...
    steps,mean(NN_operator,1)',ensemble_operator_RMSE, ...
    frozen_operator_RMSE,mean(NN_spectrum,1)', ...
    ensemble_spectrum_RMSE,frozen_spectrum_RMSE, ...
    'VariableNames',{'steps','mean_NN_operator_RMSE', ...
    'ensemble_operator_RMSE','frozen_operator_RMSE', ...
    'mean_NN_spectrum_RMSE','ensemble_spectrum_RMSE', ...
    'frozen_spectrum_RMSE'})

% Full 59-step results for every seed.
test_seed_table = table( ...
    seeds,NN_operator(:,end),NN_spectrum(:,end), ...
    NN_field(:,end), ...
    'VariableNames',{'seed','operator_RMSE', ...
    'spectrum_RMSE','relative_field_error'})

method = [ ...
    "NN mean over seeds";
    "NN ensemble";
    "Frozen DMD";
    "Field persistence";
    "Actual operators (diagnostic)"];

summary = [ ...
    mean(NN_operator(:,end)), ...
        mean(NN_spectrum(:,end)),mean_NN_error(end);
    ensemble_operator_RMSE(end), ...
        ensemble_spectrum_RMSE(end),ensemble_error(end);
    frozen_operator_RMSE(end), ...
        frozen_spectrum_RMSE(end),frozen_DMD_error(end);
    NaN,NaN,persistence_error(end);
    0,0,actual_operator_error(end)];

test_summary_table = table( ...
    method,summary(:,1),summary(:,2),summary(:,3), ...
    'VariableNames',{'method','operator_RMSE', ...
    'spectrum_RMSE','relative_field_error'})

std_test_field_error = std_NN_error(end)
worst_test_field_error = max(NN_field(:,end))

% Find a fitting example with the same phase as the test origin.
fit_end = data.origins(1);
matching_origin = test_origin;

while matching_origin+block_horizon > fit_end
    matching_origin = matching_origin-period_steps;
end

assert(matching_origin >= data.first_end+data.p-1, ...
    'No same-phase fitting example has enough preceding history.');

matching_index = matching_origin-data.first_end+1;

matching_history = data.A(:, ...
    matching_index-data.p+1:matching_index);

test_history = data.A(:,end-data.p+1:end);

matching_targets = data.A(:, ...
    matching_index+1:matching_index+block_horizon);

history_repeat_difference = relativeError( ...
    matching_history,test_history)

target_repeat_difference = relativeError( ...
    matching_targets,test.A_test)

state_repeat_difference = relativeError( ...
    data.B(:,matching_origin),test.B_test_initial)

% Compare phases using a fixed 20-step forecast length.
% These fitting and validation replays are diagnostics.
% A fitting replay has its evaluated targets inside the fitting prefix;
% it need not be an original full 59-step fitting example.
fitting_phase_origins = period_steps+1 + ...
    round(period_steps*[0; 0.25; 0.5; 0.75]);

assert(all(fitting_phase_origins+20 <= fit_end));

origins = [ ...
    matching_origin;
    fitting_phase_origins;
    data.origins(:);
    test_origin];

n_fitting_replays = 1+length(fitting_phase_origins);

origin_kind = [ ...
    repmat("Fitting replay",n_fitting_replays,1);
    repmat("Validation replay",length(data.origins),1);
    "Test origin"];

start_time = (origins-1)*dt;
phase_fraction = mod(start_time,period)/period;

phase_fraction(abs(phase_fraction-1)<1e-10) = 0;

phase_steps = 20;

Q_all = [data.Q,test.Q_test];
A_all = [data.A,test.A_test];

n_origins = length(origins);

phase_seed_errors = zeros(n_origins,n_seeds);
phase_ensemble_error = zeros(n_origins,1);
phase_persistence_error = zeros(n_origins,1);
phase_actual_error = zeros(n_origins,1);

disp('Checking phase diagnostics...')

for q = 1:n_origins

    origin = origins(q);
    index = origin-data.first_end+1;

    history = data.A(:,index-data.p+1:index);

    reference = Q_all(:,origin+1:origin+phase_steps);
    A_reference = A_all(:,index+1:index+phase_steps);

    initial_B = data.B(:,origin);

    for j = 1:n_seeds

        A = forecastOperators( ...
            models(j),history,phase_steps,data,block_horizon);

        Q_prediction = advanceFlow(A,initial_B,data.P);

        phase_seed_errors(q,j) = relativeError( ...
            Q_prediction,reference);

    end

    A = forecastOperators( ...
        models,history,phase_steps,data,block_horizon);

    Q_prediction = advanceFlow(A,initial_B,data.P);

    Q_persistence = data.Q(:,origin)*ones(1,phase_steps);

    Q_actual = advanceFlow(A_reference,initial_B,data.P);

    phase_ensemble_error(q) = relativeError( ...
        Q_prediction,reference);

    phase_persistence_error(q) = relativeError( ...
        Q_persistence,reference);

    phase_actual_error(q) = relativeError( ...
        Q_actual,reference);

end

phase_table = table( ...
    origin_kind,origins,start_time,phase_fraction, ...
    repmat(phase_steps,n_origins,1), ...
    mean(phase_seed_errors,2),std(phase_seed_errors,0,2), ...
    phase_ensemble_error,phase_persistence_error, ...
    phase_actual_error, ...
    'VariableNames',{'origin_kind','origin_snapshot', ...
    'start_time','phase_fraction','steps','mean_NN_error', ...
    'std_NN_error','ensemble_error','persistence_error', ...
    'actual_operator_error'})

% Compare the full fitting replay with the full test forecast.
reference = data.Q(:, ...
    matching_origin+1:matching_origin+block_horizon);

fitting_replay_errors = zeros(n_seeds,1);
prediction_repeat_difference = zeros(n_seeds,1);

for j = 1:n_seeds

    A = forecastOperators( ...
        models(j),matching_history,block_horizon, ...
        data,block_horizon);

    Q_prediction = advanceFlow( ...
        A,data.B(:,matching_origin),data.P);

    fitting_replay_errors(j) = relativeError( ...
        Q_prediction,reference);

    prediction_repeat_difference(j) = relativeError( ...
        A,A_predictions(:,:,j));

end

A = forecastOperators( ...
    models,matching_history,block_horizon,data,block_horizon);

Q_prediction = advanceFlow( ...
    A,data.B(:,matching_origin),data.P);

matching_ensemble_error = relativeError( ...
    Q_prediction,reference);

max_prediction_repeat_difference = ...
    max(prediction_repeat_difference)

repeat_table = table( ...
    ["Fitting replay";"Test forecast"], ...
    [matching_origin;test_origin], ...
    ([matching_origin;test_origin]-1)*dt, ...
    [mean(fitting_replay_errors);mean_NN_error(end)], ...
    [std(fitting_replay_errors);std_NN_error(end)], ...
    [matching_ensemble_error;ensemble_error(end)], ...
    'VariableNames',{'origin_kind','origin_snapshot', ...
    'start_time','mean_NN_error','std_NN_error','ensemble_error'})

% Save all numerical results before creating figures.
output_folder = fullfile(pwd,'kinematic_flow_11_final_evaluation');

if ~isfolder(output_folder)
    mkdir(output_folder);
end

writetable(test_seed_table, ...
    fullfile(output_folder,'test_seed_errors.csv'));

writetable(test_summary_table, ...
    fullfile(output_folder,'test_summary.csv'));

writetable(horizon_table, ...
    fullfile(output_folder,'horizon_errors.csv'));

writetable(operator_horizon_table, ...
    fullfile(output_folder,'operator_horizon_errors.csv'));

writetable(phase_table, ...
    fullfile(output_folder,'phase_errors.csv'));

writetable(repeat_table, ...
    fullfile(output_folder,'same_phase_replay.csv'));

save(fullfile(output_folder,'final_results.mat'), ...
    'source_file','test_source','selected_width','seeds', ...
    'test_origin','block_horizon','std_test_field_error', ...
    'worst_test_field_error','test','A_predictions','A_ensemble', ...
    'test_seed_table','test_summary_table','dt','period', ...
    'horizon_table','operator_horizon_table','phase_table', ...
    'repeat_table','NN_field','NN_operator','NN_spectrum', ...
    'phase_seed_errors','fitting_replay_errors', ...
    'history_repeat_difference','target_repeat_difference', ...
    'state_repeat_difference','max_prediction_repeat_difference');

fprintf('Saved final evaluation and six CSV tables in:\n%s\n', ...
    output_folder);

% Plot 1: field forecast errors.
figure
plot(steps,[mean_NN_error,ensemble_error,persistence_error, ...
    frozen_DMD_error,actual_operator_error])
xlabel('Forecast steps')
ylabel('Relative field error')
legend('NN mean','NN ensemble','Field persistence','Frozen DMD', ...
    'Actual operators (diagnostic)')
title('Test field forecast error')

% Plot 2: operator forecast errors.
figure
plot(steps,[mean(NN_operator,1)',ensemble_operator_RMSE, ...
    frozen_operator_RMSE])
xlabel('Forecast steps')
ylabel('Operator RMSE')
legend('NN mean','NN ensemble','Frozen DMD')
title('Test operator forecast error')

% Plot 3: spectrum forecast errors.
figure
plot(steps,[mean(NN_spectrum,1)',ensemble_spectrum_RMSE, ...
    frozen_spectrum_RMSE])
xlabel('Forecast steps')
ylabel('Spectrum RMSE')
legend('NN mean','NN ensemble','Frozen DMD')
title('Test spectrum forecast error')

% Plot 4: phase comparison.
figure
bar([phase_table.mean_NN_error,phase_table.ensemble_error, ...
    phase_table.persistence_error])

labels = strings(n_origins,1);

short_names = [ ...
    repmat("Fit",n_fitting_replays,1);
    repmat("Val",length(data.origins),1);
    "Test"];

for q = 1:n_origins

    labels(q) = sprintf('%s %.2f', ...
        short_names(q),phase_fraction(q));

end

xticks(1:n_origins)
xticklabels(labels)
xlabel('Origin phase (fraction of period)')
ylabel('Relative field error over 20 steps')
legend('NN mean','NN ensemble','Field persistence')
title('Phase diagnostics: fitting and validation replays are diagnostic')

disp('Code 11 finished.')


function prediction = directBlock(net,history,delta,horizon)

    m = length(delta);
    p = size(history,1)/m;

    change_scale = dlarray(repmat(delta,p-1,1),"CB");

    changes = ...
        (history(m+1:end,:)-history(1:end-m,:))./change_scale;

    features = [history(end-m+1:end,:);changes];

    scale = dlarray(repmat(delta,horizon,1),"CB");
    last_rows = repmat((m*p-m+1:m*p)',horizon,1);

    prediction = ...
        history(last_rows,:)+scale.*forward(net,features);

end


function prediction = forecastOperators( ...
    models,history,horizon,data,block_horizon)

    history = (history-data.mu)./data.sigma;
    history = history(:);

    values = zeros(4*block_horizon,length(models));

    for j = 1:length(models)

        output = directBlock( ...
            models{j},dlarray(history,"CB"), ...
            data.delta,block_horizon);

        values(:,j) = double(extractdata(output));

    end

    prediction = reshape(mean(values,2),4,block_horizon);

    prediction = ...
        data.mu+data.sigma.*prediction(:,1:horizon);

end


function Q_prediction = advanceFlow(matrices,state,P)

    coefficients = zeros(2,size(matrices,2));

    for h = 1:size(matrices,2)

        state = reshape(matrices(:,h),2,2)*state;
        coefficients(:,h) = state;

    end

    Q_prediction = P*coefficients;

end


function value = relativeError(prediction,reference)

    value = norm(prediction-reference,'fro') / ...
        max(norm(reference,'fro'),eps);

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

        total = total + min( ...
            sum(abs(a-b).^2), ...
            sum(abs(a-flipud(b)).^2));

    end

    value = sqrt(total/(2*size(reference,2)));

end