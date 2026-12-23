clear; clc; close all;

source_file = 'kinematic_flow_08_gradual_nn_results.mat';

assert(isfile(source_file), ...
    'Put the saved results from Code 8 in the Current Folder.');

S = load(source_file,'data','models','seeds','validation_seed_table', ...
    'forecast_horizon','flow_horizons','iteration_budget', ...
    'flow_weight','l2','noise','selected_iteration', ...
    'training_logs','stage_summary_table');

data = S.data;
seeds = S.seeds(:);

widths = [16 32 64];

settings.horizon = S.forecast_horizon;
settings.stages = S.flow_horizons;
settings.budgets = S.iteration_budget;
settings.flow_weight = S.flow_weight;
settings.l2 = S.l2;
settings.validation_every = 10;

assert(size(data.B,1) == 2 && settings.horizon == 59);

m = length(data.mu);
p = data.p;

fit_end = data.origins(1);
n_fit = fit_end-data.first_end+1;
n_sequences = n_fit-p-settings.horizon+1;

assert(m == 4 && n_sequences > 0, ...
    'This comparison expects four operator entries and enough fitting history.');

widths
n_sequences
forecast_horizon = settings.horizon
field_loss_horizons = settings.stages
total_iteration_budget = sum(settings.budgets)

% Build fitting examples using the same fitting prefix as Code 8.
z = (data.A(:,1:n_fit)-data.mu)./data.sigma;

X = zeros(m*p,n_sequences);
Y = zeros(m*settings.horizon,n_sequences);
B0 = zeros(2,n_sequences);
BY = zeros(2*settings.horizon,n_sequences);

for k = 1:n_sequences

    history = z(:,k:k+p-1);
    target = z(:,k+p:k+p+settings.horizon-1);

    X(:,k) = history(:);
    Y(:,k) = target(:);

    origin = data.first_end+k+p-2;

    assert(origin+settings.horizon <= fit_end);

    B0(:,k) = data.B(:,origin);

    states = data.B(:,origin+1:origin+settings.horizon);
    BY(:,k) = states(:);

end

% Reuse the same input perturbations as Code 8.
noise = S.noise(:,1:n_sequences);

dlX = dlarray([X,X+noise,X-noise],"CB");
dlY = dlarray(repmat(Y,1,3),"CB");
dlB0 = dlarray(repmat(B0,1,3),"CB");
dlBY = dlarray(repmat(BY,1,3),"CB");

n_seeds = length(seeds);
n_widths = length(widths);

models = cell(n_seeds,n_widths);

% Reuse all five saved 16-unit models.
models(:,1) = S.models(:,2);

completed = false(n_seeds,n_widths);
completed(:,1) = true;

val_metrics = Inf(n_seeds,3,n_widths);

selected_iteration = zeros(n_seeds,n_widths);
selected_iteration(:,1) = S.selected_iteration(:);

training_logs = cell(n_seeds,n_widths);
training_logs(:,1) = S.training_logs;

stage_logs = cell(n_seeds,n_widths);

source_validation = S.validation_seed_table;

for j = 1:n_seeds

    stage_logs{j,1} = S.stage_summary_table( ...
        S.stage_summary_table.seed == seeds(j),:);

    row = find( ...
        source_validation.method == "Gradual direct NN" ...
        & source_validation.seed == seeds(j),1);

    assert(~isempty(row), ...
        'A saved 16-unit validation result is missing.');

    val_metrics(j,:,1) = [ ...
        source_validation.operator_RMSE(row), ...
        source_validation.normalized_operator_RMSE(row), ...
        source_validation.relative_field_error(row)];

end

% Resume a previous capacity run if one exists.
results_file = fullfile(pwd,'kinematic_flow_10_capacity_results.mat');

if isfile(results_file)

    C = load(results_file);

    assert( ...
        isequal(C.widths,widths) ...
        && isequal(C.seeds,seeds) ...
        && isequaln(C.settings,settings) ...
        && isequaln(C.data,data) ...
        && isequaln(C.noise,noise) ...
        && isequaln(C.source_validation,source_validation), ...
        'The saved capacity run uses different data or settings.');

    models = C.models;
    completed = C.completed;
    val_metrics = C.val_metrics;
    selected_iteration = C.selected_iteration;
    training_logs = C.training_logs;
    stage_logs = C.stage_logs;

end

fprintf('Reusing %d saved 16-unit models.\n',n_seeds);

fprintf(['Training up to %d new models; ' ...
    'completed models are reused on rerun.\n'], ...
    n_seeds*(n_widths-1));

% Train widths 32 and 64.
for c = 2:n_widths

    for j = 1:n_seeds

        if completed(j,c)

            fprintf('Reusing width %d, seed %d.\n', ...
                widths(c),seeds(j));

            continue

        end

        [models{j,c},val_metrics(j,:,c), ...
            selected_iteration(j,c),training_logs{j,c}, ...
            stage_logs{j,c}] = trainOne( ...
            widths(c),seeds(j),dlX,dlY,dlB0,dlBY,data,settings);

        completed(j,c) = true;

        save(results_file, ...
            'source_file','source_validation','data','seeds','widths', ...
            'settings','noise','models','completed','val_metrics', ...
            'selected_iteration','training_logs','stage_logs');

    end

end

% Evaluate clean fitting examples.
fit_metrics = Inf(n_seeds,3,n_widths);
ensemble_metrics = Inf(n_widths,3);

for c = 1:n_widths

    for j = 1:n_seeds

        if ~isempty(models{j,c})

            fit_metrics(j,:,c) = fittingMetrics( ...
                models{j,c},X,Y,B0,BY,data,settings.horizon);

        end

    end

    if all(isfinite(val_metrics(:,3,c)))

        ensemble_metrics(c,:) = validateModels( ...
            models(:,c),data,settings.horizon);

    end

end

fit_loss = reshape(fit_metrics(:,1,:),n_seeds,n_widths);
fit_operator = reshape(fit_metrics(:,2,:),n_seeds,n_widths);
fit_field = reshape(fit_metrics(:,3,:),n_seeds,n_widths);

val_operator = reshape(val_metrics(:,1,:),n_seeds,n_widths);
val_field = reshape(val_metrics(:,3,:),n_seeds,n_widths);

parameter_counts = ...
    (m*p+m*settings.horizon+1)*widths(:)+m*settings.horizon;

fitting_table = table( ...
    widths(:),parameter_counts,mean(fit_loss,1)', ...
    mean(fit_operator,1)',mean(fit_field,1)', ...
    std(fit_field,0,1)', ...
    'VariableNames',{'width','parameters', ...
    'mean_fit_operator_loss','mean_fit_operator_RMSE', ...
    'mean_fit_field_error','std_fit_field_error'})

capacity_seed_table = table( ...
    repelem(widths(:),n_seeds),repmat(seeds,n_widths,1), ...
    fit_loss(:),fit_operator(:),fit_field(:), ...
    val_operator(:),val_field(:), ...
    'VariableNames',{'width','seed','fit_operator_loss', ...
    'fit_operator_RMSE','fit_field_error', ...
    'validation_operator_RMSE','validation_field_error'})

% Validation persistence baseline.
errors = zeros(length(data.origins),1);

for q = 1:length(data.origins)

    origin = data.origins(q);

    reference = data.Q(:,origin+1:data.last_snapshot);

    prediction = data.Q(:,origin)*ones(1,size(reference,2));

    errors(q) = norm(prediction-reference,'fro') / ...
        norm(reference,'fro');

end

persistence_error = mean(errors);

% Select using validation results.
method = ["Field persistence";"Width "+string(widths(:))];

mean_seed_error = [persistence_error;mean(val_field,1)'];
std_seed_error = [0;std(val_field,0,1)'];
worst_seed_error = [persistence_error;max(val_field,[],1)'];
ensemble_error = [persistence_error;ensemble_metrics(:,3)];

risk_score = mean_seed_error+std_seed_error;

eligible = [true; ...
    all(isfinite(val_field),1)' ...
    & risk_score(2:end)<persistence_error ...
    & ensemble_error(2:end)<persistence_error];

score = risk_score;
score(~eligible) = Inf;

validation_table = table( ...
    method,mean_seed_error,std_seed_error,worst_seed_error, ...
    ensemble_error,risk_score,eligible)

[~,choice] = min(score);

selected_case = choice-1;
selected_width = 0;

if selected_case > 0
    selected_width = widths(selected_case);
end

selected_width

save(results_file, ...
    'fit_metrics','fitting_table','capacity_seed_table', ...
    'validation_table','selected_case','selected_width', ...
    'ensemble_metrics','-append');

% Save tables before plotting.
output_folder = fullfile(pwd,'kinematic_flow_10_capacity');

if ~isfolder(output_folder)
    mkdir(output_folder);
end

writetable(fitting_table, ...
    fullfile(output_folder,'fitting_summary.csv'));

writetable(capacity_seed_table, ...
    fullfile(output_folder,'capacity_seed_results.csv'));

writetable(validation_table, ...
    fullfile(output_folder,'validation_summary.csv'));

fprintf('Saved capacity comparison in:\n%s\n',results_file);

% Plot 1: fitting loss.
figure
plot(widths,mean(fit_loss,1),'-o')
xlabel('Hidden units')
ylabel('Mean clean fitting operator loss')
title('Fitting loss versus network width')

% Plot 2: validation errors for individual seeds.
figure
plot(seeds,val_field,'o')
hold on
yline(persistence_error,'k--')
hold off
xlabel('Random seed')
ylabel('Mean validation field error')
legend('Width 16','Width 32','Width 64','Field persistence')
title('Validation error for each seed')

% Plot 3: mean and standard deviation across seeds.
figure
errorbar(widths,mean(val_field,1),std(val_field,0,1),'o-')
hold on
yline(persistence_error,'k--')
hold off
xlabel('Hidden units')
ylabel('Mean validation field error')
legend('NN mean with one standard deviation','Field persistence')
title('Validation error versus network width')

disp('Code 10 finished.')


function [best,metrics,kept_iteration,log_table,stage_table] = ...
    trainOne(width,seed,dlX,dlY,dlB0,dlBY,data,settings)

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

        loss_function = @(model) dlfeval( ...
            @directLoss,model,dlX,dlY,dlB0,dlBY,H,h, ...
            scales,settings.flow_weight,settings.l2);

        initial_loss(stage) = scalarValue(loss_function(net));

        if ~isfinite(initial_loss(stage))

            reasons(stage) = "Nonfinite initial loss";
            final_loss(stage) = initial_loss(stage);

            fprintf('  Horizon %d: nonfinite initial loss.\n',h);

            break

        end

        reason = "";

        for k = 1:settings.budgets(stage)

            [net,state] = lbfgsupdate( ...
                net,loss_function,state, ...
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
                    || k == settings.budgets(stage) ...
                    || reason ~= "")

                current = validateModels({net},data,H);

                current_score = current(2)+current(3);

                op_loss = scalarValue( ...
                    state.AdditionalLossFunctionOutputs{1});

                field_loss = scalarValue( ...
                    state.AdditionalLossFunctionOutputs{2});

                values(end+1,:) = [ ...
                    total_iteration,h,op_loss,field_loss, ...
                    current_score,current(3)];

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

    log_table = array2table(values, ...
        'VariableNames',{'iteration','field_horizon', ...
        'operator_loss','field_loss','validation_score', ...
        'validation_field_error'});

    stage_table = table( ...
        stages,iterations,reasons,statuses,gradients,steps, ...
        initial_loss,final_loss, ...
        'VariableNames',{'field_horizon','iterations', ...
        'stop_reason','line_search_status','gradient_norm', ...
        'step_norm','initial_loss','final_loss'});

end


function metrics = fittingMetrics(net,X,Y,B0,BY,data,H)

    prediction = directBlock( ...
        net,dlarray(X,"CB"),data.delta,H);

    prediction = double(extractdata(prediction));

    difference = prediction-Y;

    operator_loss = mean( ...
        (difference./repmat(data.delta,H,1)).^2,'all');

    physical_error = repmat(data.sigma,H,1).*difference;

    operator_RMSE = sqrt(mean(physical_error.^2,'all'));

    state = B0;

    error_energy = zeros(1,size(X,2));
    reference_energy = error_energy;

    for h = 1:H

        A = data.mu+data.sigma.*prediction((h-1)*4+1:h*4,:);

        state = [ ...
            A(1,:).*state(1,:)+A(3,:).*state(2,:);
            A(2,:).*state(1,:)+A(4,:).*state(2,:)];

        reference = BY((h-1)*2+1:h*2,:);

        error_energy = error_energy+sum((state-reference).^2,1);
        reference_energy = reference_energy+sum(reference.^2,1);

    end

    field_error = mean(sqrt( ...
        error_energy./max(reference_energy,eps)));

    metrics = [operator_loss,operator_RMSE,field_error];

    metrics(~isfinite(metrics)) = Inf;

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

    prediction = ...
        history(last_rows,:)+scale.*forward(net,features);

end


function [loss,gradients,operator_loss,field_loss] = directLoss( ...
    net,history,targets,state,state_targets,horizon, ...
    field_horizon,scales,alpha,l2)

    prediction = directBlock(net,history,scales.delta,horizon);

    scale = dlarray(repmat(scales.delta,horizon,1),"CB");

    operator_loss = mean( ...
        ((prediction-targets)./scale).^2,'all');

    mu = dlarray(scales.mu,"CB");
    sigma = dlarray(scales.sigma,"CB");

    field_loss = 0;

    for h = 1:field_horizon

        A = mu+sigma.*prediction((h-1)*4+1:h*4,:);

        state = [ ...
            A(1,:).*state(1,:)+A(3,:).*state(2,:);
            A(2,:).*state(1,:)+A(4,:).*state(2,:)];

        reference = state_targets((h-1)*2+1:h*2,:);

        field_loss = field_loss + ...
            mean(sum((state-reference).^2,1) ...
            ./(sum(reference.^2,1)+eps),'all')/field_horizon;

    end

    loss = operator_loss+alpha*field_loss;

    for k = 1:height(net.Learnables)

        if strcmp(net.Learnables.Parameter{k},'Weights')

            loss = loss + ...
                0.5*l2*sum(net.Learnables.Value{k}.^2,'all');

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


function metrics = validateModels(models,data,block_horizon)

    errors = zeros(length(data.origins),3);

    for q = 1:length(data.origins)

        origin = data.origins(q);
        index = origin-data.first_end+1;

        history = data.A(:,index-data.p+1:index);

        prediction = forecastOperators( ...
            models,history,data.last_snapshot-origin, ...
            data,block_horizon);

        difference = prediction-data.A(:,index+1:end);
        normalized = difference./data.sigma;

        Q_prediction = advanceFlow( ...
            prediction,data.B(:,origin),data.P);

        reference = data.Q(:,origin+1:data.last_snapshot);

        errors(q,:) = [ ...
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