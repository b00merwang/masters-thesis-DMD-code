clear; clc; close all;

source_file = 'kinematic_irrational_03_nn_results.mat';
assert(isfile(source_file),'Run irrational-flow Code 3 first.');

S = load(source_file,'data','settings');
data = S.data;

dt = data.dt;
p = data.p;
block_horizon = S.settings.horizon;
fit_end = data.origins(1);

assert(size(data.B,1) == 2 && size(data.A,1) == 4, ...
    'This block expects rank 2.');

% Use the same clean fitting histories that the NN received.
fitting_origins = ...
    (data.first_end+p-1:fit_end-block_horizon)';

n_candidate_histories = length(fitting_origins)

assert(n_candidate_histories > 0, ...
    'No fitting histories are available.');

fit_features = zeros(4*p,n_candidate_histories);

for k = 1:n_candidate_histories

    index = fitting_origins(k)-data.first_end+1;
    history = data.A(:,index-p+1:index);

    fit_features(:,k) = makeFeatures(history,data);

end

n_origins = length(data.origins);

validation_time = (data.origins(:)-1)*dt;
matched_fitting_time = zeros(n_origins,1);
steps = data.last_snapshot-data.origins(:);

history_feature_RMSE = zeros(n_origins,1);
history_operator_RMSE = zeros(n_origins,1);

future_operator_RMSE = zeros(n_origins,1);
future_normalized_operator_RMSE = zeros(n_origins,1);
future_spectrum_RMSE = zeros(n_origins,1);

nearest_history_field_error = zeros(n_origins,1);
frozen_DMD_field_error = zeros(n_origins,1);
persistence_field_error = zeros(n_origins,1);
actual_operator_field_error = zeros(n_origins,1);

validation_histories = cell(n_origins,1);
matched_histories = cell(n_origins,1);

validation_futures = cell(n_origins,1);
matched_futures = cell(n_origins,1);

operator_error = cell(n_origins,1);
spectrum_error = cell(n_origins,1);
field_error = cell(n_origins,1);

for q = 1:n_origins

    origin = data.origins(q);
    index = origin-data.first_end+1;
    horizon = steps(q);

    history = data.A(:,index-p+1:index);
    features = makeFeatures(history,data);

    % Select the match using past inputs only.
    distances = sqrt(mean((fit_features-features).^2,1));

    [history_feature_RMSE(q),k] = min(distances);

    matched_origin = fitting_origins(k);
    matched_index = matched_origin-data.first_end+1;

    assert(matched_origin+block_horizon <= fit_end);

    matched_fitting_time(q) = (matched_origin-1)*dt;

    matched_history = ...
        data.A(:,matched_index-p+1:matched_index);

    actual_future = ...
        data.A(:,index+1:index+horizon);

    % Copy future operators from the matched fitting example.
    matched_future = ...
        data.A(:,matched_index+1:matched_index+horizon);

    difference = history-matched_history;

    history_operator_RMSE(q) = ...
        sqrt(mean(difference(:).^2));

    difference = matched_future-actual_future;
    normalized = difference./data.sigma;

    future_operator_RMSE(q) = ...
        sqrt(mean(difference(:).^2));

    future_normalized_operator_RMSE(q) = ...
        sqrt(mean(normalized(:).^2));

    operator_error{q} = sqrt(mean(normalized.^2,1));

    spectrum_error{q} = ...
        spectrumErrors(matched_future,actual_future);

    future_spectrum_RMSE(q) = ...
        sqrt(mean(spectrum_error{q}.^2));

    % Every flow forecast starts from the same validation state.
    initial_state = data.B(:,origin);
    reference = data.Q(:,origin+1:origin+horizon);

    nearest_flow = ...
        advanceFlow(matched_future,initial_state,data.P);

    frozen_matrices = repmat(data.A(:,index),1,horizon);

    frozen_flow = ...
        advanceFlow(frozen_matrices,initial_state,data.P);

    persistence = repmat(data.Q(:,origin),1,horizon);

    % Actual validation operators are used only as a diagnostic.
    actual_flow = ...
        advanceFlow(actual_future,initial_state,data.P);

    nearest_history_field_error(q) = ...
        norm(nearest_flow-reference,'fro')/norm(reference,'fro');

    frozen_DMD_field_error(q) = ...
        norm(frozen_flow-reference,'fro')/norm(reference,'fro');

    persistence_field_error(q) = ...
        norm(persistence-reference,'fro')/norm(reference,'fro');

    actual_operator_field_error(q) = ...
        norm(actual_flow-reference,'fro')/norm(reference,'fro');

    field_error{q} = sqrt(sum((nearest_flow-reference).^2,1) ...
        ./max(sum(reference.^2,1),eps));

    validation_histories{q} = history;
    matched_histories{q} = matched_history;

    validation_futures{q} = actual_future;
    matched_futures{q} = matched_future;

end

history_future_table = table( ...
    validation_time,matched_fitting_time,steps, ...
    history_feature_RMSE,history_operator_RMSE, ...
    future_operator_RMSE,future_normalized_operator_RMSE, ...
    future_spectrum_RMSE)

field_comparison_table = table( ...
    validation_time,nearest_history_field_error, ...
    frozen_DMD_field_error,persistence_field_error, ...
    actual_operator_field_error)

mean_nearest_history_field_error = mean(nearest_history_field_error)

mean_frozen_DMD_field_error = mean(frozen_DMD_field_error)

mean_persistence_field_error = mean(persistence_field_error)

mean_actual_operator_field_error = mean(actual_operator_field_error)

save('kinematic_irrational_05_history_futures_results.mat', ...
    'source_file','dt','p','fitting_origins', ...
    'history_future_table','field_comparison_table', ...
    'validation_histories','matched_histories', ...
    'validation_futures','matched_futures', ...
    'operator_error','spectrum_error','field_error');

% Show the first validation history and its matched fitting sequence.
focus = 1;

relative_time = (-(p-1):steps(focus))*dt;

observed = [ ...
    validation_histories{focus},validation_futures{focus}];

matched = [ ...
    matched_histories{focus},matched_futures{focus}];

figure

for i = 1:2
    for j = 1:2

        entry = i+(j-1)*2;

        subplot(2,2,(i-1)*2+j)

        lines = plot(relative_time, ...
            [observed(entry,:)',matched(entry,:)']);

        hold on
        xline(0,'--')
        hold off

        xlabel('Time relative to forecast origin')
        ylabel(sprintf('Atilde(%d,%d)',i,j))
        legend(lines,'Validation','Closest fitting')

    end
end

sgtitle(sprintf('Validation t=%.2f; closest fitting t=%.2f', ...
    validation_time(focus),matched_fitting_time(focus)))

% Compare future differences at each lead time.
labels = cell(n_origins,1);

for q = 1:n_origins

    labels{q} = sprintf('Origin t=%.2f',validation_time(q));

end

figure

subplot(3,1,1)

for q = 1:n_origins
    plot((1:steps(q))*dt,operator_error{q})
    hold on
end

hold off

xlabel('Forecast lead time')
ylabel('Normalized operator RMSE')
legend(labels)
title('Difference between matched future operators')

subplot(3,1,2)

for q = 1:n_origins
    plot((1:steps(q))*dt,spectrum_error{q})
    hold on
end

hold off

xlabel('Forecast lead time')
ylabel('Spectrum RMSE')
title('Difference between matched future eigenvalue sets')

subplot(3,1,3)

for q = 1:n_origins
    plot((1:steps(q))*dt,field_error{q})
    hold on
end

hold off

xlabel('Forecast lead time')
ylabel('Relative field error')
title('Copied fitting operators applied to the validation state')

disp('Irrational-flow Code 5 finished.')


function features = makeFeatures(history,data)

    history = (history-data.mu)./data.sigma;
    history = history(:);

    m = length(data.mu);
    scale = repmat(data.delta,data.p-1,1);

    changes = ...
        (history(m+1:end)-history(1:end-m))./scale;

    features = [history(end-m+1:end);changes];

end


function Q_prediction = advanceFlow(matrices,state,P)

    coefficients = zeros(2,size(matrices,2));

    for h = 1:size(matrices,2)

        state = reshape(matrices(:,h),2,2)*state;
        coefficients(:,h) = state;

    end

    Q_prediction = P*coefficients;

end


function errors = spectrumErrors(prediction,reference)

    errors = zeros(1,size(reference,2));

    for h = 1:size(reference,2)

        a = eig(reshape(prediction(:,h),2,2));
        b = eig(reshape(reference(:,h),2,2));

        % Match unordered eigenvalue sets at each time.
        squared_error = min( ...
            sum(abs(a-b).^2), ...
            sum(abs(a-flipud(b)).^2));

        errors(h) = sqrt(squared_error/2);

    end

end