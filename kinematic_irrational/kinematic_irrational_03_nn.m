clear; clc; close all;

source_file = 'kinematic_irrational_02_dmd_results.mat';
assert(isfile(source_file),'Run irrational-flow Code 2 first.');

S = load(source_file,'A_train','B','Q','spatial_modes','r','w', ...
    'history_length','last_fit_snapshot','last_train_snapshot','dt');

assert(S.r == 2 && S.w == 5 && S.history_length == 25, ...
    'This block expects rank 2, w = 5, and history length 25.');

% Keep fitting and validation data in the training structure.
data.A = S.A_train;
data.P = S.spatial_modes;
data.B = S.B(:,1:S.last_train_snapshot);
data.Q = S.Q(:,1:S.last_train_snapshot);

data.p = S.history_length;
data.first_end = S.w+1;
data.last_snapshot = S.last_train_snapshot;

data.origins = S.last_fit_snapshot + ...
    [0 floor((S.last_train_snapshot-S.last_fit_snapshot)/4) ...
    floor((S.last_train_snapshot-S.last_fit_snapshot)/2)];

data.dt = S.dt;
data.w = S.w;

clear S

width = 64;
seeds = (1:5)';

settings.horizon = 59;
settings.stages = [1 10 20 35 59];
settings.budgets = [300 300 100 100 400];
settings.flow_weight = 1;
settings.l2 = 1e-6;
settings.validation_every = 10;

history_noise = 0.01;

m = 4;
p = data.p;
H = settings.horizon;

fit_end = data.origins(1);
n_fitting_operators = fit_end-data.first_end+1;
n_sequences = n_fitting_operators-p-H+1;

assert(n_sequences > 0,'Not enough fitting data.');
assert(max(data.last_snapshot-data.origins) <= H);

% Calculate normalization using fitting operators only.
A_fit = data.A(:,1:n_fitting_operators);

data.mu = mean(A_fit,2);
data.sigma = std(A_fit,0,2);

assert(all(data.sigma > 0),'A fitting entry is constant.');

z_fit = (A_fit-data.mu)./data.sigma;
data.delta = std(diff(z_fit,1,2),0,2);

assert(all(data.delta > 0),'A fitting increment scale is zero.');

% Build histories and their future operator and flow targets.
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

    assert(origin+H <= fit_end, ...
        'A fitting target crossed into validation.');

    B0(:,k) = data.B(:,origin);

    states = data.B(:,origin+1:origin+H);
    BY(:,k) = states(:);

end

% Fixed noise and its negative are shared across seeds.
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

% Save each completed seed so rerunning can resume.
results_file = fullfile(pwd,'kinematic_irrational_03_nn_results.mat');

n_seeds = length(seeds);

models = cell(n_seeds,1);
completed = false(n_seeds,1);
val_metrics = Inf(n_seeds,3);

selected_iteration = zeros(n_seeds,1);
training_logs = cell(n_seeds,1);
stage_logs = cell(n_seeds,1);

if isfile(results_file)

    C = load(results_file);

    assert(isequaln(C.data,data) && isequal(C.width,width) ...
        && isequal(C.seeds,seeds) && isequaln(C.settings,settings) ...
        && isequaln(C.noise,noise), ...
        'The saved run uses different data or settings.');

    models = C.models;
    completed = C.completed;
    val_metrics = C.val_metrics;

    selected_iteration = C.selected_iteration;
    training_logs = C.training_logs;
    stage_logs = C.stage_logs;

    clear C

end

for j = 1:n_seeds

    if completed(j)
        fprintf('Reusing completed seed %d.\n',seeds(j));
        continue
    end

    [models{j},val_metrics(j,:),selected_iteration(j), ...
        training_logs{j},stage_logs{j}] = trainOne( ...
        width,seeds(j),dlX,dlY,dlB0,dlBY,data,settings);

    completed(j) = true;

    save(results_file,'source_file','data','width','seeds','settings', ...
        'history_noise','noise','models','completed','val_metrics', ...
        'selected_iteration','training_logs','stage_logs');

end

validation_seed_table = table(seeds,selected_iteration, ...
    val_metrics(:,1),val_metrics(:,2),val_metrics(:,3), ...
    'VariableNames',{'seed','selected_iteration','operator_RMSE', ...
    'normalized_operator_RMSE','relative_field_error'})

% Persistence over the same validation origins.
errors = zeros(length(data.origins),1);

for q = 1:length(data.origins)

    origin = data.origins(q);

    reference = data.Q(:,origin+1:data.last_snapshot);
    prediction = repmat(data.Q(:,origin),1,size(reference,2));

    errors(q) = norm(prediction-reference,'fro')/norm(reference,'fro');

end

persistence_error = mean(errors);
ensemble_metrics = [Inf Inf Inf];

if all(~cellfun(@isempty,models)) && all(isfinite(val_metrics(:)))
    ensemble_metrics = validateModels(models,data,H);
end

mean_validation_field_error = mean(val_metrics(:,3))
std_validation_field_error = std(val_metrics(:,3))
worst_validation_field_error = max(val_metrics(:,3))

ensemble_validation_field_error = ensemble_metrics(3)
validation_persistence_field_error = persistence_error

n_better_than_persistence = sum(val_metrics(:,3) < persistence_error)

save(results_file,'validation_seed_table','ensemble_metrics', ...
    'persistence_error','mean_validation_field_error', ...
    'std_validation_field_error','worst_validation_field_error','-append');

% Native MATLAB plots.
figure

plot(seeds,val_metrics(:,3),'o')
hold on
yline(persistence_error,'--')

if isfinite(ensemble_metrics(3))
    yline(ensemble_metrics(3),':')
end

hold off

xlabel('Random seed')
ylabel('Mean validation relative field error')
legend('Individual NN','Field persistence','NN ensemble')
title('Irrational flow: validation results')

figure

for j = 1:n_seeds

    log = training_logs{j};

    plot(log.iteration,log.validation_field_error)
    hold on

end

hold off

xlabel('Training iteration')
ylabel('Mean validation relative field error')
legend('Seed 1','Seed 2','Seed 3','Seed 4','Seed 5')
title('Irrational flow: validation during training')

disp('Irrational-flow Code 3 finished.')


function [best,metrics,kept_iteration,log_table,stage_table] = trainOne( ...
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

    best = [];
    metrics = [Inf Inf Inf];
    best_score = Inf;

    kept_iteration = 0;
    total_iteration = 0;
    values = zeros(0,6);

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

    fprintf('Training width %d, seed %d...\n',width,seed);

    for stage = 1:length(stages)

        h = stages(stage);

        state = lbfgsState(HistorySize=20);

        loss_function = @(model) dlfeval(@directLoss,model,dlX,dlY, ...
            dlB0,dlBY,H,h,scales,settings.flow_weight,settings.l2);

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

                values(end+1,:) = [total_iteration,h, ...
                    op_loss,field_loss,current_score,current(3)];

                % Select checkpoints during the full-horizon stage.
                if stage == length(stages) ...
                        && isfinite(current_score) ...
                        && current_score < best_score

                    best = net;
                    metrics = current;
                    kept_iteration = k;
                    best_score = current_score;

                end

                if k == 1 || mod(k,50) == 0 || reason ~= ""

                    fprintf(['  Horizon %d, iteration %d, ' ...
                        'validation field error %.4g\n'], ...
                        h,k,current(3));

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
        'validation_score','validation_field_error'});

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


function value = scalarValue(value)

    if isa(value,'dlarray')
        value = extractdata(value);
    end

    if isempty(value)
        value = NaN;
    end

    value = double(value);

end