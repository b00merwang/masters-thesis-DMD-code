clear; clc; close all;

source_file = 'kinematic_flow_07_direct_nn_results.mat';
assert(isfile(source_file),'Put the saved results from script 07 in the Current Folder.');
S = load(source_file,'models','data','seeds','validation_seed_table', ...
    'forecast_horizon','flow_horizons','iteration_budget','flow_weight','l2','noise');
data = S.data;
seeds = S.seeds(:);
m = length(data.mu);
p = data.p;
assert(size(data.B,1) == 2 && m == 4,'This script expects rank 2.');

% Same direct NN, fitting data, normalization, noise, and five seeds.
% Change the field-loss schedule and record why each stage stops.
forecast_horizon = S.forecast_horizon;
assert(forecast_horizon == 59,'This schedule expects a 59-step output block.');
flow_horizons = [1 10 20 35 forecast_horizon];
iteration_budget = [300 300 100 100 400];
assert(sum(iteration_budget) == sum(S.iteration_budget), ...
    'The total iteration budgets must match.');
flow_weight = S.flow_weight;
l2 = S.l2;
validation_every = 10;
assert(max(data.last_snapshot-data.origins) <= forecast_horizon);

fit_end = data.origins(1);
n_fitting_operators = fit_end-data.first_end+1;
n_sequences = n_fitting_operators-p-forecast_horizon+1;
assert(n_sequences > 0,'Not enough fitting data for this forecast horizon.');
z_fit = (data.A(:,1:n_fitting_operators)-data.mu)./data.sigma;
X_fit = zeros(m*p,n_sequences);
Y_fit = zeros(m*forecast_horizon,n_sequences);
B_initial = zeros(2,n_sequences);
B_targets = zeros(2*forecast_horizon,n_sequences);

for k = 1:n_sequences
    history = z_fit(:,k:k+p-1);
    targets = z_fit(:,k+p:k+p+forecast_horizon-1);
    X_fit(:,k) = history(:);
    Y_fit(:,k) = targets(:);
    history_end = data.first_end+k+p-2;
    assert(history_end+forecast_horizon <= fit_end, ...
        'A fitting target crossed into validation.');
    B_initial(:,k) = data.B(:,history_end);
    states = data.B(:,history_end+1:history_end+forecast_horizon);
    B_targets(:,k) = states(:);
end

% Reuse exactly the fitting-history perturbations from script 07.
noise = S.noise(:,1:n_sequences);
X_fit = [X_fit,X_fit+noise,X_fit-noise];
Y_fit = repmat(Y_fit,1,3);
B_initial = repmat(B_initial,1,3);
B_targets = repmat(B_targets,1,3);
dlX = dlarray(X_fit,"CB");
dlY = dlarray(Y_fit,"CB");
dlB0 = dlarray(B_initial,"CB");
dlBtargets = dlarray(B_targets,"CB");
scales.mu = data.mu;
scales.sigma = data.sigma;
scales.delta = data.delta;

n_sequences
training_examples = size(X_fit,2)
input_size = m*p
output_size = m*forecast_horizon
previous_flow_horizons = S.flow_horizons
flow_horizons
iteration_budget
total_iteration_budget = sum(iteration_budget)
forecast_horizon
validation_horizons = data.last_snapshot-data.origins

n_seeds = length(seeds);
n_stages = length(flow_horizons);
models = cell(n_seeds,2);
models(:,1) = S.models(:,2);
selected_iteration = zeros(n_seeds,1);
val_metrics = Inf(n_seeds,3,2);
training_logs = cell(n_seeds,1);

% One row per seed and stage, including stages that are not reached.
stage_seed = repelem(seeds,n_stages);
stage_horizon = repmat(flow_horizons(:),n_seeds,1);
stage_budget = repmat(iteration_budget(:),n_seeds,1);
stage_iterations = zeros(n_seeds*n_stages,1);
stage_reason = repmat("Not reached",n_seeds*n_stages,1);
stage_status = strings(n_seeds*n_stages,1);
stage_gradient = NaN(n_seeds*n_stages,1);
stage_step = NaN(n_seeds*n_stages,1);
stage_initial_loss = NaN(n_seeds*n_stages,1);
stage_final_loss = NaN(n_seeds*n_stages,1);

for j = 1:n_seeds
    row = find(S.validation_seed_table.method == "Direct NN" ...
        & S.validation_seed_table.seed == seeds(j),1);
    assert(~isempty(row),'A saved direct-NN result is missing.');
    val_metrics(j,:,1) = [S.validation_seed_table.operator_RMSE(row), ...
        S.validation_seed_table.normalized_operator_RMSE(row), ...
        S.validation_seed_table.relative_field_error(row)];

    rng(seeds(j));
    layers = [
        featureInputLayer(m*p,Normalization="none")
        fullyConnectedLayer(16)
        tanhLayer
        fullyConnectedLayer(m*forecast_horizon, ...
            WeightsInitializer="zeros",BiasInitializer="zeros")];
    net = dlupdate(@double,dlnetwork(layers));
    if j == 1
        parameter_count = sum(cellfun(@numel,net.Learnables.Value))
    end
    best_score = Inf;
    total_iteration = 0;
    log_values = zeros(0,8);
    numerical_failure = false;
    fprintf('Training gradual direct NN, seed %d...\n',seeds(j));

    for stage = 1:n_stages
        field_horizon = flow_horizons(stage);
        row = (j-1)*n_stages+stage;
        state = lbfgsState(HistorySize=20);
        loss_function = @(model) dlfeval(@directLoss,model,dlX,dlY, ...
            dlB0,dlBtargets,forecast_horizon,field_horizon,scales,flow_weight,l2);
        stage_initial_loss(row) = scalarValue(loss_function(net));
        if ~isfinite(stage_initial_loss(row))
            stage_reason(row) = "Nonfinite initial loss";
            stage_final_loss(row) = stage_initial_loss(row);
            fprintf('  Field horizon %d: nonfinite initial loss.\n',field_horizon);
            break
        end
        stop_reason = "";

        for iteration = 1:iteration_budget(stage)
            [net,state] = lbfgsupdate(net,loss_function,state, ...
                LineSearchMethod="strong-wolfe",MaxNumLineSearchIterations=40, ...
                NumLossFunctionOutputs=4);
            total_iteration = total_iteration+1;
            total_loss = scalarValue(state.Loss);
            operator_loss = scalarValue(state.AdditionalLossFunctionOutputs{1});
            field_loss = scalarValue(state.AdditionalLossFunctionOutputs{2});
            gradient_norm = scalarValue(state.GradientsNorm);
            step_norm = scalarValue(state.StepNorm);
            line_status = string(state.LineSearchStatus);

            if any(~isfinite([total_loss,gradient_norm,step_norm]))
                stop_reason = "Nonfinite solver state";
                numerical_failure = true;
            elseif line_status == "failed"
                stop_reason = "Line search failed";
            elseif gradient_norm < 1e-9
                stop_reason = "Gradient tolerance";
            elseif step_norm < 1e-12
                stop_reason = "Step tolerance";
            end
            stopped = stop_reason ~= "";

            stage_iterations(row) = iteration;
            stage_status(row) = line_status;
            stage_gradient(row) = gradient_norm;
            stage_step(row) = step_norm;
            stage_final_loss(row) = total_loss;

            if ~numerical_failure && (iteration == 1 ...
                    || mod(iteration,validation_every) == 0 ...
                    || iteration == iteration_budget(stage) || stopped)
                metrics = validateModels({net},data,forecast_horizon);
                score = metrics(2)+metrics(3);
                log_values(end+1,:) = [total_iteration,field_horizon,operator_loss, ...
                    field_loss,gradient_norm,step_norm,score,metrics(3)];

                % Keep the same checkpoint rule: full-horizon stage only.
                if stage == n_stages && isfinite(score) && score < best_score
                    best_score = score;
                    models{j,2} = net;
                    selected_iteration(j) = iteration;
                    val_metrics(j,:,2) = metrics;
                end
                if iteration == 1 || mod(iteration,50) == 0 || stopped
                    fprintf(['  Field horizon %d, iteration %d, operator loss %.4g, ' ...
                        'field loss %.4g, validation field error %.4g\n'], ...
                        field_horizon,iteration,operator_loss,field_loss,metrics(3));
                end
            end
            if stopped
                break
            end
        end

        if stop_reason == ""
            stop_reason = "Iteration limit";
        end
        stage_reason(row) = stop_reason;
        fprintf('  Stopped: %s; line search: %s; gradient %.3g; step %.3g\n', ...
            stop_reason,stage_status(row),stage_gradient(row),stage_step(row));
        if numerical_failure
            break
        end
    end

    training_logs{j} = array2table(log_values,'VariableNames', ...
        {'iteration','field_horizon','operator_loss','field_loss', ...
        'gradient_norm','step_norm','validation_score','validation_field_error'});
    fprintf('Kept final-stage iteration %d.\n',selected_iteration(j));
end

stage_summary_table = table(stage_seed,stage_horizon,stage_iterations,stage_budget, ...
    stage_reason,stage_status,stage_gradient,stage_step,stage_initial_loss, ...
    stage_final_loss,'VariableNames',{'seed','field_horizon','iterations','budget', ...
    'stop_reason','line_search_status','gradient_norm','step_norm', ...
    'initial_loss','final_loss'})

names = ["Previous direct NN";"Gradual direct NN"];
val_operator = reshape(val_metrics(:,1,:),n_seeds,2);
val_normalized = reshape(val_metrics(:,2,:),n_seeds,2);
val_field = reshape(val_metrics(:,3,:),n_seeds,2);
validation_seed_table = table(repelem(names,n_seeds),repmat(seeds,2,1), ...
    val_operator(:),val_normalized(:),val_field(:),'VariableNames', ...
    {'method','seed','operator_RMSE','normalized_operator_RMSE','relative_field_error'})

baseline_errors = zeros(length(data.origins),1);
for q = 1:length(data.origins)
    origin = data.origins(q);
    reference = data.Q(:,origin+1:data.last_snapshot);
    prediction = data.Q(:,origin)*ones(1,size(reference,2));
    baseline_errors(q) = norm(prediction-reference,'fro')/norm(reference,'fro');
end
persistence_error = mean(baseline_errors);
ensemble_metrics = Inf(2,3);
for c = 1:2
    if all(isfinite(val_field(:,c)))
        ensemble_metrics(c,:) = validateModels(models(:,c),data,forecast_horizon);
    end
end
method = ["Field persistence";names];
mean_seed_error = [persistence_error;mean(val_field,1)'];
std_seed_error = [0;std(val_field,0,1)'];
worst_seed_error = [persistence_error;max(val_field,[],1)'];
ensemble_error = [persistence_error;ensemble_metrics(:,3)];
risk_score = mean_seed_error+std_seed_error;
eligible = [true;all(isfinite(val_field),1)' ...
    & risk_score(2:end)<persistence_error & ensemble_error(2:end)<persistence_error];
selection_score = risk_score;
selection_score(~eligible) = Inf;
validation_table = table(method,mean_seed_error,std_seed_error, ...
    worst_seed_error,ensemble_error,risk_score,eligible)
[~,choice] = min(selection_score);
selected_method = method(choice)

results_file = fullfile(pwd,'kinematic_flow_08_gradual_nn_results.mat');
save(results_file,'source_file','models','data','seeds','forecast_horizon', ...
    'flow_horizons','iteration_budget','flow_weight','l2','noise','n_sequences', ...
    'parameter_count','selected_iteration','training_logs','stage_summary_table', ...
    'validation_seed_table','validation_table','selected_method');

figure
semilogy(seeds,val_field,'o-')
hold on
yline(persistence_error,'k--')
hold off
xlabel('Random seed')
ylabel('Mean validation field error')
legend('Previous direct NN','Gradual direct NN','Field persistence')

if choice == 1
    fprintf('Validation selected persistence. Saved results; no new test forecasts.\n');
    return
end

% Read test references only after model selection using validation.
test_source = 'kinematic_flow_04_nn_windows_results.mat';
test = load(test_source,'A_test','Q_test','B_test_initial','t_test');
horizon = size(test.A_test,2);
assert(horizon <= forecast_horizon,'The requested test block exceeds the NN output horizon.');
selected_models = models(:,choice-1);
history = data.A(:,end-p+1:end);
test_metrics = zeros(n_seeds,3);
A_predictions = zeros(m,horizon,n_seeds);
field_curves = zeros(horizon,n_seeds);
reference_norms = max(sqrt(sum(test.Q_test.^2,1)),eps);
for j = 1:n_seeds
    prediction = forecastOperators(selected_models(j),history,horizon,data,forecast_horizon);
    A_predictions(:,:,j) = prediction;
    Q_prediction = advanceFlow(prediction,test.B_test_initial,data.P);
    difference = prediction-test.A_test;
    field_difference = Q_prediction-test.Q_test;
    test_metrics(j,:) = [sqrt(mean(difference(:).^2)), ...
        spectrumRMSE(prediction,test.A_test), ...
        norm(field_difference,'fro')/norm(test.Q_test,'fro')];
    field_curves(:,j) = (sqrt(sum(field_difference.^2,1))./reference_norms)';
end
A_ensemble = forecastOperators(selected_models,history,horizon,data,forecast_horizon);
Q_ensemble = advanceFlow(A_ensemble,test.B_test_initial,data.P);
difference = A_ensemble-test.A_test;
ensemble_test = [sqrt(mean(difference(:).^2)),spectrumRMSE(A_ensemble,test.A_test), ...
    norm(Q_ensemble-test.Q_test,'fro')/norm(test.Q_test,'fro')];
A_frozen = repmat(data.A(:,end),1,horizon);
Q_frozen = advanceFlow(A_frozen,test.B_test_initial,data.P);
difference = A_frozen-test.A_test;
frozen_test = [sqrt(mean(difference(:).^2)),spectrumRMSE(A_frozen,test.A_test), ...
    norm(Q_frozen-test.Q_test,'fro')/norm(test.Q_test,'fro')];
Q_persistence = data.Q(:,end)*ones(1,horizon);
Q_actual = advanceFlow(test.A_test,test.B_test_initial,data.P);
test_seed_table = array2table([seeds,test_metrics],'VariableNames', ...
    {'seed','operator_RMSE','spectrum_RMSE','relative_field_error'})
method = ["Selected NNs: mean over seeds";"Selected NN ensemble"; ...
    "Frozen DMD";"Field persistence";"Actual operators (diagnostic)"];
summary = [mean(test_metrics,1);ensemble_test;frozen_test; ...
    NaN,NaN,norm(Q_persistence-test.Q_test,'fro')/norm(test.Q_test,'fro'); ...
    0,0,norm(Q_actual-test.Q_test,'fro')/norm(test.Q_test,'fro')];
test_summary_table = table(method,summary(:,1),summary(:,2),summary(:,3), ...
    'VariableNames',{'method','operator_RMSE','spectrum_RMSE','relative_field_error'})
std_test_field_error = std(test_metrics(:,3))
worst_test_field_error = max(test_metrics(:,3))
n_better_than_persistence = sum(test_metrics(:,3)<summary(4,3))
save(results_file,'test_source','test','test_seed_table','test_summary_table', ...
    'A_predictions','A_ensemble','Q_ensemble','field_curves','-append');

figure
entry_names = {'A_{11}','A_{21}','A_{12}','A_{22}'};
for k = 1:4
    subplot(2,2,k)
    plot(test.t_test,[test.A_test(k,:);A_ensemble(k,:)]')
    xlabel('Time')
    ylabel(entry_names{k})
    if k == 1
        legend('Actual DMD','Selected NN ensemble')
    end
end

figure
semilogy(test.t_test,max(field_curves,eps))
hold on
semilogy(test.t_test,max(sqrt(sum((Q_ensemble-test.Q_test).^2,1))./reference_norms,eps), ...
    'b','LineWidth',2)
semilogy(test.t_test,max(sqrt(sum((Q_persistence-test.Q_test).^2,1))./reference_norms,eps),'k--')
hold off
xlabel('Time')
ylabel('Relative test field error')
legend('Seed 1','Seed 2','Seed 3','Seed 4','Seed 5','Ensemble','Field persistence')
fprintf('Saved networks and results in:\n%s\n',results_file);

function prediction = directBlock(net,history,delta,horizon)
    m = length(delta);
    p = size(history,1)/m;
    change_scale = dlarray(repmat(delta,p-1,1),"CB");
    changes = (history(m+1:end,:)-history(1:end-m,:))./change_scale;
    features = [history(end-m+1:end,:);changes];
    scale = dlarray(repmat(delta,horizon,1),"CB");
    last_rows = repmat((m*p-m+1:m*p)',horizon,1);
    prediction = history(last_rows,:)+scale.*forward(net,features);
end

function [loss,gradients,operator_loss,field_loss] = directLoss( ...
        net,history,targets,state,state_targets,horizon,field_horizon,scales,alpha,l2)
    prediction = directBlock(net,history,scales.delta,horizon);
    scale = dlarray(repmat(scales.delta,horizon,1),"CB");
    operator_loss = mean(((prediction-targets)./scale).^2,'all');
    mu = dlarray(scales.mu,"CB");
    sigma = dlarray(scales.sigma,"CB");
    field_loss = 0;
    for h = 1:field_horizon
        A = mu+sigma.*prediction((h-1)*4+1:h*4,:);
        state = [A(1,:).*state(1,:)+A(3,:).*state(2,:); ...
            A(2,:).*state(1,:)+A(4,:).*state(2,:)];
        reference = state_targets((h-1)*2+1:h*2,:);
        field_loss = field_loss+mean(sum((state-reference).^2,1) ...
            ./(sum(reference.^2,1)+eps),'all')/field_horizon;
    end
    loss = operator_loss+alpha*field_loss;
    for k = 1:height(net.Learnables)
        if strcmp(net.Learnables.Parameter{k},'Weights')
            loss = loss+0.5*l2*sum(net.Learnables.Value{k}.^2,'all');
        end
    end
    gradients = dlgradient(loss,net.Learnables);
end

function prediction = forecastOperators(models,history,horizon,data,block_horizon)
    history = (history-data.mu)./data.sigma;
    history = history(:);
    values = zeros(4*block_horizon,length(models));
    for j = 1:length(models)
        output = directBlock(models{j},dlarray(history,"CB"),data.delta,block_horizon);
        values(:,j) = double(extractdata(output));
    end
    prediction = reshape(mean(values,2),4,block_horizon);
    prediction = data.mu+data.sigma.*prediction(:,1:horizon);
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
        prediction = forecastOperators(models,history,data.last_snapshot-origin,data,block_horizon);
        difference = prediction-data.A(:,index+1:end);
        normalized = difference./data.sigma;
        Q_prediction = advanceFlow(prediction,data.B(:,origin),data.P);
        reference = data.Q(:,origin+1:data.last_snapshot);
        errors(q,:) = [sqrt(mean(difference(:).^2)),sqrt(mean(normalized(:).^2)), ...
            norm(Q_prediction-reference,'fro')/norm(reference,'fro')];
    end
    metrics = mean(errors,1);
    metrics(~isfinite(metrics)) = Inf;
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
        total = total+min(sum(abs(a-b).^2),sum(abs(a-flipud(b)).^2));
    end
    value = sqrt(total/(2*size(reference,2)));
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