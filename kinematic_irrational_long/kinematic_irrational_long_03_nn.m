clear; clc; close all;

source_file = 'kinematic_irrational_long_02_dmd_results.mat';
assert(isfile(source_file),'Run long-record Code 2 first.');

S = load(source_file,'A_train','B','Q','spatial_modes','r','w', ...
    'history_length','forecast_horizon','last_fit_snapshot', ...
    'last_train_snapshot','validation_origins','dt', ...
    'validation_baseline_table');

assert(S.r == 2 && S.w == 5 && S.history_length == 25, ...
    'This block expects rank 2, w = 5, and history length 25.');

% Fitting and validation data only.
data.A = S.A_train;
data.P = S.spatial_modes;
data.B = S.B(:,1:S.last_train_snapshot);
data.Q = S.Q(:,1:S.last_train_snapshot);

data.p = S.history_length;
data.first_end = S.w+1;
data.last_snapshot = S.last_train_snapshot;
data.origins = S.validation_origins;
data.dt = S.dt;
data.w = S.w;

baseline = S.validation_baseline_table;
H = S.forecast_horizon;

clear S

width = 64;
seeds = (1:5)';
policies = ["All stages";"Final stage"];

settings.horizon = H;
settings.stages = [1 10 20 35 H];
settings.budgets = [300 300 100 100 400];
settings.flow_weight = 1;
settings.l2 = 1e-6;
settings.validation_every = 10;
settings.include_initial_checkpoint = true;

history_noise = 0.01;

m = 4;
p = data.p;

fit_end = data.origins(1);
n_fitting_operators = fit_end-data.first_end+1;
n_sequences = n_fitting_operators-p-H+1;

assert(H == 59 && n_sequences > 0);
assert(max(data.last_snapshot-data.origins) <= H);

% Normalization uses fitting operators only.
A_fit = data.A(:,1:n_fitting_operators);

data.mu = mean(A_fit,2);
data.sigma = std(A_fit,0,2);

assert(all(data.sigma > 0));

z_fit = (A_fit-data.mu)./data.sigma;
data.delta = std(diff(z_fit,1,2),0,2);

assert(all(data.delta > 0));

X = zeros(m*p,n_sequences);
Y = zeros(m*H,n_sequences);

B0 = zeros(2,n_sequences);
BY = zeros(2*H,n_sequences);

for k = 1:n_sequences

    history = z_fit(:,k:k+p-1);
    target = z_fit(:,k+p:k+p+H-1);

    X(:,k) = history(:);
    Y(:,k) = target(:);

    origin = data.first_end+k+p-2;

    assert(origin+H <= fit_end);

    B0(:,k) = data.B(:,origin);

    states = data.B(:,origin+1:origin+H);
    BY(:,k) = states(:);

end

% Same fixed positive/negative noise augmentation as before.
rng(100);

noise = history_noise*randn(size(X));

dlX = dlarray([X,X+noise,X-noise],"CB");
dlY = dlarray(repmat(Y,1,3),"CB");

dlB0 = dlarray(repmat(B0,1,3),"CB");
dlBY = dlarray(repmat(BY,1,3),"CB");

width
n_fitting_operators
n_sequences

training_examples = size(dlX,2)
history_length = p
forecast_horizon = H
validation_horizons = data.last_snapshot-data.origins
parameter_count = (m*p+m*H+1)*width+m*H

disp('Checkpoint score: normalized operator RMSE + relative field error.')
disp('Iteration 0 means the untrained frozen-operator prediction.')

n_seeds = length(seeds);

models = cell(n_seeds,2);
val_metrics = Inf(n_seeds,4,2);

selected_iteration = NaN(n_seeds,2);
selected_horizon = NaN(n_seeds,2);

training_logs = cell(n_seeds,1);
stage_logs = cell(n_seeds,1);

completed = false(n_seeds,1);

results_file = fullfile(pwd, ...
    'kinematic_irrational_long_03_nn_results.mat');

% Resume completed seeds if this script is rerun.
if isfile(results_file)

    C = load(results_file);

    assert(isequaln(C.data,data) && isequal(C.width,width) ...
        && isequal(C.seeds,seeds) && isequal(C.policies,policies) ...
        && isequaln(C.settings,settings) && isequaln(C.noise,noise), ...
        'The saved run uses different data or settings.');

    models = C.models;
    val_metrics = C.val_metrics;

    selected_iteration = C.selected_iteration;
    selected_horizon = C.selected_horizon;

    training_logs = C.training_logs;
    stage_logs = C.stage_logs;
    completed = C.completed;

    clear C

end

for j = 1:n_seeds

    if completed(j)
        fprintf('Reusing completed seed %d.\n',seeds(j));
        continue
    end

    [seed_models,seed_metrics,seed_iterations,seed_horizons, ...
        training_logs{j},stage_logs{j}] = trainOne( ...
        width,seeds(j),dlX,dlY,dlB0,dlBY,data,settings);

    models(j,:) = seed_models;

    selected_iteration(j,:) = seed_iterations;
    selected_horizon(j,:) = seed_horizons;

    for c = 1:2
        val_metrics(j,:,c) = seed_metrics(c,:);
    end

    completed(j) = true;

    save(results_file,'source_file','data','baseline','width','seeds', ...
        'policies','settings','history_noise','noise','models', ...
        'val_metrics','selected_iteration','selected_horizon', ...
        'training_logs','stage_logs','completed');

end

% Metrics:
% 1. Operator RMSE
% 2. Normalized operator RMSE
% 3. Relative field error
% 4. Spectrum RMSE

operator_errors = reshape(val_metrics(:,1,:),n_seeds,2);
field_errors = reshape(val_metrics(:,3,:),n_seeds,2);
spectrum_errors = reshape(val_metrics(:,4,:),n_seeds,2);

validation_seed_table = table( ...
    repelem(policies,n_seeds),repmat(seeds,2,1), ...
    selected_iteration(:),selected_horizon(:), ...
    operator_errors(:),spectrum_errors(:),field_errors(:), ...
    'VariableNames',{'policy','seed','global_iteration','field_stage', ...
    'operator_RMSE','spectrum_RMSE','relative_field_error'})

ensemble_metrics = Inf(2,4);

for c = 1:2

    if all(~cellfun(@isempty,models(:,c))) ...
            && all(isfinite(val_metrics(:,:,c)),'all')

        ensemble_metrics(c,:) = validateModels(models(:,c),data,H);

    end

end

summary = NaN(7,3);

for c = 1:2

    summary(2*c-1,:) = mean(val_metrics(:,[1 4 3],c),1);
    summary(2*c,:) = ensemble_metrics(c,[1 4 3]);

end

frozen_field = mean(baseline.frozen_field_error);
persistence_field = mean(baseline.persistence_field_error);
frozen_spectrum = mean(baseline.frozen_spectrum_RMSE);

summary(5,:) = [
    mean(baseline.frozen_operator_RMSE), ...
    frozen_spectrum,frozen_field];

summary(6,:) = [NaN,NaN,persistence_field];

summary(7,:) = [
    0,0,mean(baseline.actual_operator_field_error)];

method = [
    "All stages: NN mean"
    "All stages: NN ensemble"
    "Final stage: NN mean"
    "Final stage: NN ensemble"
    "Frozen DMD"
    "Field persistence"
    "Actual operators (diagnostic)"];

validation_summary_table = table(method,summary(:,1), ...
    summary(:,2),summary(:,3),'VariableNames', ...
    {'method','operator_RMSE','spectrum_RMSE','relative_field_error'})

seed_statistics_table = table( ...
    policies,std(field_errors,0,1)', ...
    max(field_errors,[],1)', ...
    sum(field_errors<frozen_field,1)', ...
    sum(field_errors<persistence_field,1)', ...
    'VariableNames',{'policy','std_field_error','worst_field_error', ...
    'n_better_than_frozen','n_better_than_persistence'})

save(results_file,'validation_seed_table','validation_summary_table', ...
    'seed_statistics_table','ensemble_metrics','-append');

figure

subplot(2,1,1)

plot(seeds,field_errors,'o-')

hold on
yline(frozen_field,'--')
yline(persistence_field,':')
hold off

xlabel('Random seed')
ylabel('Validation relative field error')
legend('All stages','Final stage','Frozen DMD','Field persistence')

subplot(2,1,2)

plot(seeds,spectrum_errors,'o-')

hold on
yline(frozen_spectrum,'--')
hold off

xlabel('Random seed')
ylabel('Validation spectrum RMSE')
legend('All stages','Final stage','Frozen DMD')

figure

for j = 1:n_seeds

    log = training_logs{j};

    plot(log.iteration,log.validation_field_error)
    hold on

end

yline(frozen_field,'--')
yline(persistence_field,':')

hold off

xlabel('Training iteration')
ylabel('Validation relative field error')
legend('Seed 1','Seed 2','Seed 3','Seed 4','Seed 5', ...
    'Frozen DMD','Field persistence')

disp('Long-record Code 3 finished.')


function [best,metrics,kept_iteration,kept_horizon, ...
        log_table,stage_table] = trainOne( ...
        width,seed,dlX,dlY,dlB0,dlBY,data,settings)

    rng(seed);

    input_size = size(dlX,1);
    H = settings.horizon;

    layers = [
        featureInputLayer(input_size,Normalization="none")
        fullyConnectedLayer(width)
        tanhLayer
        fullyConnectedLayer(4*H, ...
            WeightsInitializer="zeros",BiasInitializer="zeros")];

    net = dlupdate(@double,dlnetwork(layers));

    best = cell(1,2);
    metrics = Inf(2,4);
    best_score = [Inf Inf];

    kept_iteration = NaN(1,2);
    kept_horizon = NaN(1,2);

    total_iteration = 0;
    values = zeros(0,7);

    stages = settings.stages(:);
    iterations = zeros(length(stages),1);

    reasons = repmat("Not reached",length(stages),1);
    statuses = strings(length(stages),1);

    gradients = NaN(length(stages),1);
    steps = NaN(length(stages),1);
    initial_loss = NaN(length(stages),1);
    final_loss = NaN(length(stages),1);

    scales.mu = data.mu;
    scales.sigma = data.sigma;
    scales.delta = data.delta;

    failed = false;

    % The initialized model predicts a frozen operator.
    if settings.include_initial_checkpoint

        initial = validateModels({net},data,H);
        score = initial(2)+initial(3);

        values(end+1,:) = [
            0,0,NaN,NaN,score,initial(3),initial(4)];

        if isfinite(score)

            best{1} = net;
            metrics(1,:) = initial;
            best_score(1) = score;

            kept_iteration(1) = 0;
            kept_horizon(1) = 0;

        end

    end

    fprintf('Training width %d, seed %d...\n',width,seed);

    for stage = 1:length(stages)

        h = stages(stage);

        state = lbfgsState(HistorySize=20);

        loss_function = @(model) dlfeval(@directLoss, ...
            model,dlX,dlY,dlB0,dlBY,H,h,scales, ...
            settings.flow_weight,settings.l2);

        initial_loss(stage) = scalarValue(loss_function(net));

        if ~isfinite(initial_loss(stage))

            reasons(stage) = "Nonfinite initial loss";
            final_loss(stage) = initial_loss(stage);

            fprintf('  Horizon %d: nonfinite initial loss.\n',h);
            break

        end

        reason = "";

        for k = 1:settings.budgets(stage)

            [net,state] = lbfgsupdate(net,loss_function,state, ...
                LineSearchMethod="strong-wolfe", ...
                MaxNumLineSearchIterations=40, ...
                NumLossFunctionOutputs=4);

            total_iteration = total_iteration+1;

            loss = scalarValue(state.Loss);
            gradient = scalarValue(state.GradientsNorm);
            step = scalarValue(state.StepNorm);
            status = string(state.LineSearchStatus);

            if any(~isfinite([loss,gradient,step]))

                reason = "Nonfinite solver state";
                failed = true;

            elseif status == "failed"

                reason = "Line search failed";

            elseif gradient < 1e-9

                reason = "Gradient tolerance";

            elseif step < 1e-12

                reason = "Step tolerance";

            end

            iterations(stage) = k;
            gradients(stage) = gradient;
            steps(stage) = step;
            statuses(stage) = status;
            final_loss(stage) = loss;

            if ~failed && (k == 1 ...
                    || mod(k,settings.validation_every) == 0 ...
                    || k == settings.budgets(stage) || reason ~= "")

                current = validateModels({net},data,H);
                current_score = current(2)+current(3);

                op_loss = scalarValue( ...
                    state.AdditionalLossFunctionOutputs{1});

                field_loss = scalarValue( ...
                    state.AdditionalLossFunctionOutputs{2});

                values(end+1,:) = [
                    total_iteration,h,op_loss,field_loss, ...
                    current_score,current(3),current(4)];

                eligible = [true,stage == length(stages)];

                for c = 1:2

                    if eligible(c) && isfinite(current_score) ...
                            && current_score < best_score(c)

                        best{c} = net;
                        metrics(c,:) = current;

                        kept_iteration(c) = total_iteration;
                        kept_horizon(c) = h;

                        best_score(c) = current_score;

                    end

                end

                if k == 1 || mod(k,50) == 0 || reason ~= ""

                    fprintf(['  Horizon %d, iteration %d, ' ...
                        'validation field %.4g, spectrum RMSE %.4g\n'], ...
                        h,k,current(3),current(4));

                end

            end

            if reason ~= ""
                break
            end

        end

        if reason == ""
            reason = "Iteration limit";
        end

        reasons(stage) = reason;

        fprintf('  Stopped: %s; gradient %.3g; step %.3g\n', ...
            reason,gradient,step);

        if failed
            break
        end

    end

    log_table = array2table(values,'VariableNames', ...
        {'iteration','field_horizon','operator_loss','field_loss', ...
        'validation_score','validation_field_error', ...
        'validation_spectrum_RMSE'});

    stage_table = table(stages,iterations,reasons,statuses, ...
        gradients,steps,initial_loss,final_loss, ...
        'VariableNames',{'field_horizon','iterations','stop_reason', ...
        'line_search_status','gradient_norm','step_norm', ...
        'initial_loss','final_loss'});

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


function [loss,gradients,operator_loss,field_loss] = directLoss( ...
        net,history,targets,state,state_targets, ...
        horizon,field_horizon,scales,alpha,l2)

    prediction = directBlock(net,history,scales.delta,horizon);

    scale = dlarray(repmat(scales.delta,horizon,1),"CB");

    operator_loss = mean(((prediction-targets)./scale).^2,'all');

    mu = dlarray(scales.mu,"CB");
    sigma = dlarray(scales.sigma,"CB");

    field_loss = 0;

    for h = 1:field_horizon

        A = mu+sigma.*prediction((h-1)*4+1:h*4,:);

        state = [
            A(1,:).*state(1,:)+A(3,:).*state(2,:)
            A(2,:).*state(1,:)+A(4,:).*state(2,:)];

        reference = state_targets((h-1)*2+1:h*2,:);

        field_loss = field_loss ...
            + mean(sum((state-reference).^2,1) ...
            ./(sum(reference.^2,1)+eps),'all')/field_horizon;

    end

    loss = operator_loss+alpha*field_loss;

    for k = 1:height(net.Learnables)

        if strcmp(net.Learnables.Parameter{k},'Weights')

            loss = loss ...
                + 0.5*l2*sum(net.Learnables.Value{k}.^2,'all');

        end

    end

    gradients = dlgradient(loss,net.Learnables);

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

    errors = zeros(length(data.origins),4);

    for q = 1:length(data.origins)

        origin = data.origins(q);
        index = origin-data.first_end+1;

        history = data.A(:,index-data.p+1:index);

        prediction = forecastOperators(models,history, ...
            data.last_snapshot-origin,data,block_horizon);

        reference_A = data.A(:,index+1:end);

        difference = prediction-reference_A;
        normalized = difference./data.sigma;

        Q_prediction = advanceFlow( ...
            prediction,data.B(:,origin),data.P);

        reference = data.Q(:,origin+1:data.last_snapshot);

        errors(q,:) = [
            sqrt(mean(difference(:).^2)), ...
            sqrt(mean(normalized(:).^2)), ...
            norm(Q_prediction-reference,'fro')/norm(reference,'fro'), ...
            spectrumRMSE(prediction,reference_A)];

    end

    metrics = mean(errors,1);
    metrics(~isfinite(metrics)) = Inf;

end


function value = scalarValue(value)

    if isa(value,'dlarray')
        value = extractdata(value);
    end

    if isempty(value)
        value = NaN;
    end

    value = double(value);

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