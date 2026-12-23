clear; clc; close all;

source_file = 'kinematic_irrational_long_02_dmd_results.mat';
scale_file = 'kinematic_irrational_long_06_flow_loss_results.mat';

assert(isfile(source_file) && isfile(scale_file), ...
    'Run Codes 2 and 6 first.');

S = load(source_file,'A_train','B','Q','spatial_modes','t','dt', ...
    'r','w','history_length','n_fitting_operators', ...
    'last_fit_snapshot','last_train_snapshot','validation_origins');

C = load(scale_file,'mu','sigma','delta','field_scale','p','w');

assert(S.r == 2 && S.w == 5 && S.history_length == 25);
assert(C.w == S.w && C.p == S.history_length);

A = S.A_train;
B = S.B(:,1:S.last_train_snapshot);
Q = S.Q(:,1:S.last_train_snapshot);

P = S.spatial_modes;
t = S.t(1:S.last_train_snapshot);
dt = S.dt;

p = S.history_length;
w = S.w;

n_fit_operators = S.n_fitting_operators;
last_fit_snapshot = S.last_fit_snapshot;
last_train_snapshot = S.last_train_snapshot;

origins = S.validation_origins(:);

mu = C.mu;
sigma = C.sigma;
delta = C.delta;
field_scale = C.field_scale;

assert(isequaln(mu,mean(A(:,1:n_fit_operators),2)) ...
    && isequaln(sigma,std(A(:,1:n_fit_operators),0,2)), ...
    'Code 6 scales do not match these DMD results.');

Z = (A-mu)./sigma;

assert(isequaln(delta, ...
    std(diff(Z(:,1:n_fit_operators),1,2),0,2)));

assert(field_scale > 0 && isfinite(field_scale));

clear S C

width = 64;
seeds = (1:5)';

training_horizons = [1 5];

training_names = [
    "One-step"
    "Recursive-5"];

fitting_horizon = max(training_horizons);
validation_horizon = 20;

max_iterations = 600;
validation_every = 10;
patience = 100;

l2 = 1e-6;
history_noise = 0.01;

scales.mu = mu;
scales.sigma = sigma;
scales.delta = delta;
scales.field = field_scale;

% Both methods use the same starting histories.
n_sequences = n_fit_operators-p-fitting_horizon+1;

assert(n_sequences > 0);

X = zeros(4*p,n_sequences);
Y = zeros(4*fitting_horizon,n_sequences);

B0 = zeros(2,n_sequences);
BY = zeros(2*fitting_horizon,n_sequences);

fit_origins = zeros(1,n_sequences);

for k = 1:n_sequences

    history = Z(:,k:k+p-1);
    targets = Z(:,k+p:k+p+fitting_horizon-1);

    origin = w+k+p-1;

    assert(origin+fitting_horizon <= last_fit_snapshot);

    states = B(:,origin+1:origin+fitting_horizon);

    X(:,k) = history(:);
    Y(:,k) = targets(:);

    B0(:,k) = B(:,origin);
    BY(:,k) = states(:);

    fit_origins(k) = origin;

end

% Fixed noise augmentation, shared by both methods.
rng(100);

noise = history_noise*randn(size(X));

dlX = dlarray([X,X+noise,X-noise],"CB");
dlY = dlarray(repmat(Y,1,3),"CB");

dlB0 = dlarray(repmat(B0,1,3),"CB");
dlBY = dlarray(repmat(BY,1,3),"CB");

% Validation begins with observations, then uses predictions only.
n_origins = length(origins);

validation.history = zeros(4*p,n_origins);
validation.initial_state = zeros(2,n_origins);

validation.A = zeros(4,validation_horizon,n_origins);
validation.B = zeros(2,validation_horizon,n_origins);

validation.Q = zeros( ...
    size(Q,1),validation_horizon,n_origins);

validation.P = P;

for q = 1:n_origins

    origin = origins(q);
    index = origin-w;

    assert(origin+validation_horizon <= last_train_snapshot);

    history = Z(:,index-p+1:index);

    validation.history(:,q) = history(:);
    validation.initial_state(:,q) = B(:,origin);

    validation.A(:,:,q) = ...
        A(:,index+1:index+validation_horizon);

    validation.B(:,:,q) = ...
        B(:,origin+1:origin+validation_horizon);

    validation.Q(:,:,q) = ...
        Q(:,origin+1:origin+validation_horizon);

end

n_fitting_sequences = n_sequences
n_augmented_sequences = size(dlX,2)

fitting_origin_time_range = t(fit_origins([1 end]))

last_fitting_target_time = ...
    t(max(fit_origins)+fitting_horizon)

validation_origin_times = reshape(t(origins),[],1)

validation_forecast_duration = validation_horizon*dt

parameter_count = (4*p+1)*width+(width+1)*4

% Baselines at the same 20-step validation horizons.
last_A = A(:,origins-w);

frozen_A = repmat( ...
    reshape(last_A,4,1,n_origins),1,validation_horizon,1);

frozen_B = advanceStates( ...
    frozen_A,validation.initial_state);

[baseline_score,~] = validationScore( ...
    frozen_A,frozen_B,validation,scales);

frozen_metrics = measureForecast( ...
    frozen_A,frozen_B,validation);

% Actual future operators: diagnostic only.
diagnostic_B = advanceStates( ...
    validation.A,validation.initial_state);

diagnostic_metrics = measureForecast( ...
    validation.A,diagnostic_B,validation);

persistence_errors = zeros(n_origins,1);

for q = 1:n_origins

    reference = validation.Q(:,:,q);

    persistence = repmat( ...
        Q(:,origins(q)),1,validation_horizon);

    persistence_errors(q) = ...
        norm(persistence-reference,'fro')/norm(reference,'fro');

end

persistence_error = mean(persistence_errors);

n_seeds = length(seeds);

models = cell(n_seeds,2);
logs = cell(n_seeds,2);

completed = false(n_seeds,2);
selected_iteration = zeros(n_seeds,2);
selected_score = Inf(n_seeds,2);

metrics = Inf(n_seeds,3,2);

results_file = ...
    'kinematic_irrational_long_08_recursive_training_results.mat';

disp('Both methods use operator + flow loss.');

disp(['Checkpoints use the same ' ...
    '20-step autonomous validation score.']);

disp(['Selected iteration 0 means ' ...
    'the frozen-operator baseline was kept.']);

for c = 1:2

    R = training_horizons(c);

    for j = 1:n_seeds

        rng(seeds(j));

        layers = [
            featureInputLayer(4*p,Normalization="none")
            fullyConnectedLayer(width)
            tanhLayer
            fullyConnectedLayer(4,WeightsInitializer="zeros", ...
                BiasInitializer="zeros")];

        net = dlupdate(@double,dlnetwork(layers));

        best_net = net;
        best_score = baseline_score;

        values = [0,NaN,baseline_score,frozen_metrics(3)];

        state = lbfgsState(HistorySize=20);

        loss_function = @(model) dlfeval( ...
            @recursiveLoss,model,dlX,dlY,dlB0,dlBY, ...
            scales,R,l2);

        fprintf('Training %s, seed %d...\n', ...
            training_names(c),seeds(j));

        for iteration = 1:max_iterations

            [net,state] = lbfgsupdate( ...
                net,loss_function,state, ...
                LineSearchMethod="strong-wolfe", ...
                MaxNumLineSearchIterations=40, ...
                NumLossFunctionOutputs=2);

            loss = scalarValue(state.Loss);
            gradient = scalarValue(state.GradientsNorm);
            step = scalarValue(state.StepNorm);

            if any(~isfinite([loss,gradient,step]))

                disp(['Nonfinite solver state; ' ...
                    'keeping the best earlier model.']);

                break

            end

            stop = string(state.LineSearchStatus) == "failed" ...
                || gradient < 1e-9 || step < 1e-12;

            if iteration == 1 ...
                    || mod(iteration,validation_every) == 0 ...
                    || iteration == max_iterations || stop

                [candidate_A,candidate_B] = ...
                    forecastModels({net},validation,scales);

                [score,field_error] = validationScore( ...
                    candidate_A,candidate_B,validation,scales);

                values(end+1,:) = ...
                    [iteration,loss,score,field_error];

                if isfinite(score) && score < best_score

                    best_net = net;
                    best_score = score;

                    selected_iteration(j,c) = iteration;

                end

                if iteration == 1 || mod(iteration,50) == 0

                    fprintf(['  Iteration %d, score %.4g, ' ...
                        'field error %.4g\n'], ...
                        iteration,score,field_error);

                end

            end

            if stop
                break
            end

            if iteration-selected_iteration(j,c) >= patience

                fprintf(['  Stopped after %d iterations ' ...
                    'without validation improvement.\n'],patience);

                break

            end

        end

        models{j,c} = best_net;
        selected_score(j,c) = best_score;
        logs{j,c} = values;

        [best_A,best_B] = forecastModels( ...
            {best_net},validation,scales);

        metrics(j,:,c) = measureForecast( ...
            best_A,best_B,validation);

        completed(j,c) = true;

        save(results_file,'source_file','scale_file', ...
            'models','logs','completed','seeds', ...
            'training_names','training_horizons', ...
            'selected_iteration','selected_score','metrics', ...
            'mu','sigma','delta','field_scale', ...
            'p','w','width','fitting_horizon','validation_horizon', ...
            'max_iterations','validation_every','patience', ...
            'l2','history_noise','noise','fit_origins', ...
            'last_fit_snapshot','last_train_snapshot', ...
            'origins','dt','validation','scales');

    end

end

operator_errors = reshape(metrics(:,1,:),n_seeds,2);
spectrum_errors = reshape(metrics(:,2,:),n_seeds,2);
field_errors = reshape(metrics(:,3,:),n_seeds,2);

validation_seed_table = table( ...
    repelem(training_names,n_seeds),repmat(seeds,2,1), ...
    selected_iteration(:),selected_score(:), ...
    operator_errors(:),spectrum_errors(:),field_errors(:), ...
    'VariableNames',{'training','seed','selected_iteration', ...
    'validation_score','operator_RMSE','spectrum_RMSE', ...
    'relative_field_error'})

ensemble_A = cell(2,1);
ensemble_B = cell(2,1);

summary = NaN(7,3);

for c = 1:2

    [ensemble_A{c},ensemble_B{c}] = forecastModels( ...
        models(:,c),validation,scales);

    summary(2*c-1,:) = mean(metrics(:,:,c),1);

    summary(2*c,:) = measureForecast( ...
        ensemble_A{c},ensemble_B{c},validation);

end

summary(5,:) = frozen_metrics;
summary(6,:) = [NaN,NaN,persistence_error];
summary(7,:) = diagnostic_metrics;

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

tolerance = ...
    1e-10*max(ones(1,3),abs(frozen_metrics));

seed_statistics_table = table( ...
    training_names,std(field_errors,0,1)', ...
    max(field_errors,[],1)', ...
    sum(operator_errors < ...
        frozen_metrics(1)-tolerance(1),1)', ...
    sum(spectrum_errors < ...
        frozen_metrics(2)-tolerance(2),1)', ...
    sum(field_errors < ...
        frozen_metrics(3)-tolerance(3),1)', ...
    sum(field_errors < persistence_error-1e-10,1)', ...
    'VariableNames',{'training','std_field_error', ...
    'worst_field_error','n_better_operator', ...
    'n_better_spectrum','n_better_frozen_field', ...
    'n_better_field_persistence'})

save(results_file,'validation_seed_table', ...
    'validation_summary_table','seed_statistics_table', ...
    'ensemble_A','ensemble_B','frozen_A','frozen_B', ...
    'frozen_metrics','diagnostic_metrics', ...
    'persistence_error','-append');

% Field error across seeds.
figure

plot(seeds,field_errors,'o-')

hold on
yline(frozen_metrics(3),'--')
yline(persistence_error,':')
hold off

xlabel('Seed')
ylabel('20-step relative field error')

legend('One-step training','Recursive-5 training', ...
    'Frozen DMD','Field persistence')

% Spectral evolution at the first validation origin.
times = t(origins(1)+1:origins(1)+validation_horizon);

actual_stats = spectrumStats(validation.A(:,:,1));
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

% Flow coefficients at the same origin.
figure

for k = 1:2

    subplot(2,1,k)

    plot(times,[validation.B(k,:,1); ...
        ensemble_B{1}(k,:,1);ensemble_B{2}(k,:,1); ...
        frozen_B(k,:,1)]')

    xlabel('Time')
    ylabel(sprintf('POD coefficient %d',k))

end

legend('Actual','One-step ensemble', ...
    'Recursive-5 ensemble','Frozen DMD')

disp(['Code 8 finished. Models selected using ' ...
    '20-step validation; no test evaluation.']);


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


function [loss,gradients] = recursiveLoss( ...
        net,history,Y,state,BY,scales,R,l2)

    mu = dlarray(scales.mu,"CB");
    sigma = dlarray(scales.sigma,"CB");
    delta = dlarray(scales.delta,"CB");

    loss = 0;

    for h = 1:R

        next_Z = nextNormalized(net,history,scales.delta);

        target_Z = Y((h-1)*4+1:h*4,:);

        operator_loss = mean( ...
            ((next_Z-target_Z)./delta).^2,'all');

        A_prediction = mu+sigma.*next_Z;

        state = applyOperators(A_prediction,state);

        target_state = BY((h-1)*2+1:h*2,:);

        field_loss = mean( ...
            (state-target_state).^2,'all')/scales.field;

        loss = loss+(operator_loss+field_loss)/R;

        % Feed predictions back.
        % Gradients pass through the complete rollout.
        history = [history(5:end,:);next_Z];

    end

    for k = 1:height(net.Learnables)

        if strcmp(net.Learnables.Parameter{k},'Weights')

            loss = loss+0.5*l2*sum( ...
                net.Learnables.Value{k}.^2,'all');

        end

    end

    gradients = dlgradient(loss,net.Learnables);

end


function [operators,states] = forecastModels( ...
        models,validation,scales)

    history = validation.history;
    state = validation.initial_state;

    H = size(validation.A,2);
    n = size(history,2);

    operators = NaN(4,H,n);
    states = NaN(2,H,n);

    for h = 1:H

        next_values = zeros(4,n,numel(models));

        for j = 1:numel(models)

            output = nextNormalized( ...
                models{j},dlarray(history,"CB"),scales.delta);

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


function [score,field_error] = validationScore( ...
        operators,states,validation,scales)

    if any(~isfinite(operators(:))) ...
            || any(~isfinite(states(:)))

        score = Inf;
        field_error = Inf;

        return

    end

    n = size(operators,3);

    scores = zeros(n,1);
    fields = zeros(n,1);

    for q = 1:n

        difference = ...
            (operators(:,:,q)-validation.A(:,:,q)) ...
            ./(scales.sigma.*scales.delta);

        state_difference = ...
            states(:,:,q)-validation.B(:,:,q);

        scores(q) = mean(difference.^2,'all') ...
            + mean(state_difference.^2,'all')/scales.field;

        Q_prediction = validation.P*states(:,:,q);
        Q_reference = validation.Q(:,:,q);

        fields(q) = norm(Q_prediction-Q_reference,'fro') ...
            /norm(Q_reference,'fro');

    end

    score = mean(scores);
    field_error = mean(fields);

end


function metrics = measureForecast( ...
        operators,states,validation)

    values = Inf(size(operators,3),3);

    for q = 1:size(operators,3)

        A = operators(:,:,q);
        reference = validation.A(:,:,q);

        if all(isfinite(A(:)))

            difference = A-reference;

            values(q,1) = sqrt(mean(difference(:).^2));
            values(q,2) = spectrumRMSE(A,reference);

        end

        coefficients = states(:,:,q);

        if all(isfinite(coefficients(:)))

            Q_prediction = validation.P*coefficients;
            Q_reference = validation.Q(:,:,q);

            values(q,3) = norm(Q_prediction-Q_reference,'fro') ...
                /norm(Q_reference,'fro');

        end

    end

    metrics = mean(values,1);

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


function value = scalarValue(value)

    if isa(value,'dlarray')
        value = extractdata(value);
    end

    value = double(value);

end