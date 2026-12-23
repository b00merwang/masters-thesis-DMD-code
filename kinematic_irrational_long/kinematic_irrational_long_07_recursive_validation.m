clear; clc; close all;

model_file = 'kinematic_irrational_long_06_flow_loss_results.mat';
assert(isfile(model_file),'Run Code 6 first.');

S = load(model_file,'source_file','models','completed','seeds', ...
    'training_names','selected_iteration','mu','sigma','delta', ...
    'p','w','basis_cutoff_time','training_cutoff_time', ...
    'predictions','val_targets');

assert(all(S.completed(:)) ...
    && all(~cellfun(@isempty,S.models(:))), ...
    'Finish all ten training runs in Code 6 first.');

reference_file = S.source_file;

assert(isfile(reference_file), ...
    'The saved Code 2 results file is missing.');

T = load(reference_file,'A_train','B','Q','spatial_modes','t','dt', ...
    'last_fit_snapshot','last_train_snapshot','n_fitting_operators', ...
    'validation_origins','w','history_length');

% Keep fitting and validation data only.
A = T.A_train;
P = T.spatial_modes;

B = T.B(:,1:T.last_train_snapshot);
Q = T.Q(:,1:T.last_train_snapshot);
t = T.t(1:T.last_train_snapshot);

dt = T.dt;
origins = T.validation_origins(:);
last_snapshot = T.last_train_snapshot;

models = S.models;
seeds = S.seeds(:);
training_names = S.training_names;
selected_iteration = S.selected_iteration;

mu = S.mu;
sigma = S.sigma;
delta = S.delta;

p = S.p;
w = S.w;

one_step_predictions = S.predictions;
one_step_targets = S.val_targets;

assert(w == T.w && p == T.history_length);
assert(S.basis_cutoff_time == t(T.last_fit_snapshot));
assert(S.training_cutoff_time == t(last_snapshot));

% Check that these operators match the saved models.
fit_A = A(:,1:T.n_fitting_operators);

assert(isequaln(mu,mean(fit_A,2)) ...
    && isequaln(sigma,std(fit_A,0,2)), ...
    'The saved DMD reference does not match these models.');

clear S T fit_A

n_origins = length(origins);
n_seeds = length(seeds);

steps = last_snapshot-origins;
start_time = reshape(t(origins),[],1);

% Every horizon uses all three validation origins.
horizons = [1 5 10 20];

assert(all(horizons <= min(steps)));
assert(all(origins-w >= p));

start_time
forecast_steps = steps
forecast_durations = steps*dt

seed_metrics = Inf(n_seeds,3,2,n_origins);
ensemble_metrics = Inf(n_origins,3,2);

frozen_metrics = Inf(n_origins,3);
persistence_errors = Inf(n_origins,1);
diagnostic_errors = Inf(n_origins,1);

seed_operators = cell(n_origins,n_seeds,2);
seed_fields = cell(n_origins,n_seeds,2);

ensemble_operators = cell(n_origins,2);
ensemble_fields = cell(n_origins,2);

reference_operators = cell(n_origins,1);
reference_fields = cell(n_origins,1);
frozen_fields = cell(n_origins,1);

field_horizon = Inf(n_origins,length(horizons),5);
spectrum_horizon = Inf(n_origins,length(horizons),3);

seed_field_horizon = Inf( ...
    n_seeds,n_origins,length(horizons));

first_step_difference = NaN(n_seeds,2,n_origins);

disp('Evaluating fixed models in autonomous validation rollouts...');

for q = 1:n_origins

    origin = origins(q);
    H = steps(q);
    index = origin-w;

    % Observations enter only at this starting time.
    history = A(:,index-p+1:index);
    initial_state = B(:,origin);

    % Future validation data are used for scoring.
    A_reference = A(:,index+1:index+H);
    Q_reference = Q(:,origin+1:origin+H);

    reference_operators{q} = A_reference;
    reference_fields{q} = Q_reference;

    one_step_column = find(one_step_targets == index+1,1);
    assert(~isempty(one_step_column));

    for c = 1:2

        for j = 1:n_seeds

            A_prediction = recursiveOperators( ...
                models(j,c),history,H,mu,sigma,delta);

            % The first prediction should reproduce Code 6.
            previous_prediction = ...
                one_step_predictions(:,one_step_column,j,c);

            first_step_difference(j,c,q) = ...
                max(abs(A_prediction(:,1)-previous_prediction));

            Q_prediction = advanceFlow( ...
                A_prediction,initial_state,P);

            seed_metrics(j,:,c,q) = measureErrors( ...
                A_prediction,A_reference, ...
                Q_prediction,Q_reference);

            seed_operators{q,j,c} = A_prediction;
            seed_fields{q,j,c} = Q_prediction;

        end

        % Average next-operator predictions at each step.
        % Feed the average back into a shared predicted history.
        A_ensemble = recursiveOperators( ...
            models(:,c),history,H,mu,sigma,delta);

        Q_ensemble = advanceFlow( ...
            A_ensemble,initial_state,P);

        ensemble_metrics(q,:,c) = measureErrors( ...
            A_ensemble,A_reference,Q_ensemble,Q_reference);

        ensemble_operators{q,c} = A_ensemble;
        ensemble_fields{q,c} = Q_ensemble;

    end

    % Frozen DMD baseline.
    frozen_A = repmat(history(:,end),1,H);

    Q_frozen = advanceFlow(frozen_A,initial_state,P);

    frozen_metrics(q,:) = measureErrors( ...
        frozen_A,A_reference,Q_frozen,Q_reference);

    % Field persistence baseline.
    Q_persistence = repmat(Q(:,origin),1,H);

    persistence_errors(q) = ...
        relativeError(Q_persistence,Q_reference);

    % Future operators are used here for a diagnostic only.
    Q_actual = advanceFlow(A_reference,initial_state,P);

    diagnostic_errors(q) = ...
        relativeError(Q_actual,Q_reference);

    frozen_fields{q} = Q_frozen;

    % Evaluate prefixes of the same autonomous forecasts.
    for k = 1:length(horizons)

        h = horizons(k);
        reference = Q_reference(:,1:h);

        field_horizon(q,k,:) = reshape([ ...
            relativeError( ...
                ensemble_fields{q,1}(:,1:h),reference), ...
            relativeError( ...
                ensemble_fields{q,2}(:,1:h),reference), ...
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

        for j = 1:n_seeds

            seed_field_horizon(j,q,k) = relativeError( ...
                seed_fields{q,j,2}(:,1:h),reference);

        end

    end

    fprintf('Finished validation origin %d of %d.\n', ...
        q,n_origins);

end

% Average equally over the three overlapping validation origins.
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
    ensemble_metrics(:,2,2),frozen_metrics(:,2), ...
    'VariableNames',{'start_time','steps', ...
    'operator_only_field_error','joint_field_error', ...
    'frozen_field_error','persistence_field_error', ...
    'actual_operator_field_error','joint_spectrum_RMSE', ...
    'frozen_spectrum_RMSE'})

summary = NaN(7,3);

for c = 1:2

    summary(2*c-1,:) = mean(mean_seed_metrics(:,:,c),1);
    summary(2*c,:) = mean(ensemble_metrics(:,:,c),1);

end

summary(5,:) = mean(frozen_metrics,1);

summary(6,:) = [NaN,NaN,mean(persistence_errors)];
summary(7,:) = [0,0,mean(diagnostic_errors)];

method = [
    "Operator only: NN mean"
    "Operator only: ensemble"
    "Operator + flow: NN mean"
    "Operator + flow: ensemble"
    "Frozen DMD"
    "Field persistence"
    "Actual operators (diagnostic)"];

validation_summary_table = table( ...
    method,summary(:,1),summary(:,2),summary(:,3), ...
    'VariableNames',{'method','operator_RMSE', ...
    'spectrum_RMSE','relative_field_error'})

mean_fields = reshape( ...
    mean(field_horizon,1),length(horizons),5);

mean_spectra = reshape( ...
    mean(spectrum_horizon,1),length(horizons),3);

seed_horizon_means = reshape( ...
    mean(seed_field_horizon,2),n_seeds,length(horizons));

horizon_table = table( ...
    horizons',horizons'*dt,mean_fields(:,1), ...
    mean(seed_horizon_means,1)', ...
    std(seed_horizon_means,0,1)', ...
    mean_fields(:,2),mean_fields(:,3), ...
    mean_fields(:,4),mean_fields(:,5), ...
    'VariableNames',{'steps','duration', ...
    'operator_only_ensemble_field_error', ...
    'joint_mean_field_error','joint_std_field_error', ...
    'joint_ensemble_field_error','frozen_field_error', ...
    'persistence_field_error','actual_operator_field_error'})

spectrum_horizon_table = table( ...
    horizons',mean_spectra(:,1),mean_spectra(:,2), ...
    mean_spectra(:,3),'VariableNames', ...
    {'steps','operator_only_spectrum_RMSE', ...
    'joint_spectrum_RMSE','frozen_spectrum_RMSE'})

tolerance = 1e-10*max(1,abs(summary(5,3)));

seed_statistics_table = table( ...
    training_names,std(field_errors,0,1)', ...
    max(field_errors,[],1)', ...
    sum(field_errors < summary(5,3)-tolerance,1)', ...
    sum(abs(field_errors-summary(5,3)) <= tolerance,1)', ...
    sum(field_errors < summary(6,3)-1e-10,1)', ...
    'VariableNames',{'training','std_field_error', ...
    'worst_field_error','n_better_than_frozen', ...
    'n_tied_with_frozen','n_better_than_persistence'})

max_first_step_difference = max(first_step_difference(:))

results_file = ...
    'kinematic_irrational_long_07_recursive_validation_results.mat';

save(results_file,'model_file','reference_file', ...
    'training_names','seeds','selected_iteration', ...
    'origins','steps','start_time','dt','horizons', ...
    'validation_seed_table','origin_table', ...
    'validation_summary_table','horizon_table', ...
    'spectrum_horizon_table','seed_statistics_table', ...
    'seed_metrics','ensemble_metrics','frozen_metrics', ...
    'persistence_errors','diagnostic_errors', ...
    'field_horizon','spectrum_horizon','seed_field_horizon', ...
    'seed_operators','seed_fields', ...
    'first_step_difference','max_first_step_difference', ...
    'ensemble_operators','ensemble_fields', ...
    'reference_operators','reference_fields','frozen_fields');

% Error growth at common forecast horizons.
figure

subplot(2,1,1)

plot(horizons*dt,mean_fields(:,2:5))

xlabel('Forecast duration')
ylabel('Relative field error')

legend('Operator + flow ensemble','Frozen DMD', ...
    'Field persistence','Actual operators (diagnostic)')

subplot(2,1,2)

plot(horizons*dt,mean_spectra(:,[2 3]))

xlabel('Forecast duration')
ylabel('Spectrum RMSE')

legend('Operator + flow ensemble','Frozen DMD')

% Spectral evolution at the first validation origin.
actual_stats = spectrumStats(reference_operators{1});
NN_stats = spectrumStats(ensemble_operators{1,2});

frozen_A = repmat(A(:,origins(1)-w),1,steps(1));
frozen_stats = spectrumStats(frozen_A);

times = t(origins(1)+1:origins(1)+steps(1));

figure

subplot(2,1,1)

plot(times,[actual_stats(1,:); ...
    NN_stats(1,:);frozen_stats(1,:)]')

xlabel('Time')
ylabel('Spectral radius')

legend('Actual','Operator + flow ensemble','Frozen DMD')

subplot(2,1,2)

plot(times,[actual_stats(2,:); ...
    NN_stats(2,:);frozen_stats(2,:)]')

xlabel('Time')
ylabel('Maximum absolute imaginary part')

% Flow coefficients at the same origin.
actual_B = P'*reference_fields{1};
NN_B = P'*ensemble_fields{1,2};
frozen_B = P'*frozen_fields{1};

figure

for k = 1:2

    subplot(2,1,k)

    plot(times,[actual_B(k,:);NN_B(k,:);frozen_B(k,:)]')

    xlabel('Time')
    ylabel(sprintf('POD coefficient %d',k))

end

legend('Actual','Operator + flow ensemble','Frozen DMD')

disp('Code 7 finished. Models were fixed; validation only.');


function prediction = recursiveOperators( ...
        models,history,H,mu,sigma,delta)

    % Only predicted operators update this history.
    history = (history-mu)./sigma;

    prediction = NaN(4,H);
    p = size(history,2);

    for h = 1:H

        values = history(:);

        changes = (values(5:end)-values(1:end-4)) ...
            ./repmat(delta,p-1,1);

        features = [values(end-3:end);changes];

        dlX = dlarray(features,"CB");

        outputs = zeros(4,numel(models));

        for j = 1:numel(models)

            outputs(:,j) = double(extractdata( ...
                forward(models{j},dlX)));

        end

        next_Z = history(:,end)+delta.*mean(outputs,2);
        next_A = mu+sigma.*next_Z;

        if any(~isfinite(next_A))
            return
        end

        prediction(:,h) = next_A;

        history = [history(:,2:end),next_Z];

    end

end


function Q_prediction = advanceFlow(operators,state,P)

    coefficients = NaN(2,size(operators,2));

    for h = 1:size(operators,2)

        state = reshape(operators(:,h),2,2)*state;

        if any(~isfinite(state))
            break
        end

        coefficients(:,h) = state;

    end

    Q_prediction = P*coefficients;

end


function metrics = measureErrors( ...
        prediction,reference,Q_prediction,Q_reference)

    if any(~isfinite(prediction(:)))

        metrics = [
            Inf,Inf,relativeError(Q_prediction,Q_reference)];

        return

    end

    difference = prediction-reference;

    metrics = [
        sqrt(mean(difference(:).^2)), ...
        spectrumRMSE(prediction,reference), ...
        relativeError(Q_prediction,Q_reference)];

end


function value = relativeError(prediction,reference)

    assert(isequal(size(prediction),size(reference)), ...
        'Predicted and reference fields must have the same size.');

    if any(~isfinite(prediction(:)))

        value = Inf;

    else

        value = norm(prediction-reference,'fro') ...
            /max(norm(reference,'fro'),eps);

    end

end


function value = spectrumRMSE(prediction,reference)

    if any(~isfinite(prediction(:)))
        value = Inf;
        return
    end

    total = 0;

    for k = 1:size(reference,2)

        a = eig(reshape(prediction(:,k),2,2));
        b = eig(reshape(reference(:,k),2,2));

        total = total+min( ...
            sum(abs(a-b).^2),sum(abs(a-flipud(b)).^2));

    end

    value = sqrt(total/(2*size(reference,2)));

end


function statistics = spectrumStats(matrices)

    statistics = NaN(2,size(matrices,2));

    for k = 1:size(matrices,2)

        if all(isfinite(matrices(:,k)))

            values = eig(reshape(matrices(:,k),2,2));

            statistics(:,k) = [
                max(abs(values))
                max(abs(imag(values)))];

        end

    end

end