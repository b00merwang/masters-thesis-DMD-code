clear; clc; close all;

source_file = 'kinematic_flow_04_nn_windows_results.mat';
assert(isfile(source_file),'Put the saved results from script 04 in the Current Folder.');
S = load(source_file,'datasets','networks','w_values','seeds','selected_w', ...
    'stage_steps','iteration_budget','l2','training_noise','validation_seed_table');
assert(S.selected_w == 5,'This script expects the saved w = 5 experiment.');
case_index = find(S.w_values == 5,1);
data = S.datasets{case_index};
seeds = S.seeds;
stage_steps = S.stage_steps;
iteration_budget = S.iteration_budget;
l2 = S.l2;

% Controlled change: add a supervised field-rollout loss, with weight 1.
% The data, architecture, initialization seeds, optimizer, and noise match 04.
flow_weight = 1;
validation_every = 10;
m = length(data.mu);
r = size(data.B,1);
p = data.p;
assert(r == 2 && m == 4,'This script requires 2-by-2 operators.');

fit_end = data.origins(1);
n_fitting_operators = fit_end-data.first_end+1;
max_steps = max(stage_steps);
n_sequences = n_fitting_operators-p-max_steps+1;
z_fit = (data.A(:,1:n_fitting_operators)-data.mu)./data.sigma;

X_fit = zeros(m*p,n_sequences);
Y_fit = zeros(m*max_steps,n_sequences);
B_initial = zeros(r,n_sequences);
B_targets = zeros(r*max_steps,n_sequences);

for k = 1:n_sequences
    history = z_fit(:,k:k+p-1);
    targets = z_fit(:,k+p:k+p+max_steps-1);
    X_fit(:,k) = history(:);
    Y_fit(:,k) = targets(:);

    % These flow states all lie inside the fitting prefix.
    history_end = data.first_end+k+p-2;
    assert(history_end+max_steps <= fit_end,'A training target crossed the fitting cutoff.');
    B_initial(:,k) = data.B(:,history_end);
    next_states = data.B(:,history_end+1:history_end+max_steps);
    B_targets(:,k) = next_states(:);
end

% Reuse exactly the fitting-history perturbations from script 04.
noise = S.training_noise;
assert(isequal(size(noise),size(X_fit)),'The saved training noise has a different size.');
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

n_seeds = length(seeds);
models = cell(n_seeds,2);
models(:,1) = S.networks(:,case_index);
selected_iteration = zeros(n_seeds,2);
val_metrics = Inf(n_seeds,3,2);
training_logs = cell(n_seeds,1);

n_sequences
training_examples = size(X_fit,2)
flow_weight

for j = 1:n_seeds
    row = find(S.validation_seed_table.w == 5 ...
        & S.validation_seed_table.seed == seeds(j),1);
    selected_iteration(j,1) = S.validation_seed_table.selected_iteration(row);
    if ~isempty(models{j,1})
        val_metrics(j,:,1) = validateModels(models(j,1),data);
    end

    rng(seeds(j));
    layers = [
        featureInputLayer(m*p,Normalization="none")
        fullyConnectedLayer(16)
        tanhLayer
        fullyConnectedLayer(m,WeightsInitializer="zeros",BiasInitializer="zeros")];
    net = dlupdate(@double,dlnetwork(layers));
    best_score = Inf;
    log_values = [];
    total_iteration = 0;

    fprintf('Training operator + field loss, seed %d...\n',seeds(j));

    for stage = 1:length(stage_steps)
        horizon = stage_steps(stage);
        state = lbfgsState(HistorySize=20);
        loss_function = @(model) dlfeval(@jointLoss,model,dlX,dlY, ...
            dlB0,dlBtargets,horizon,scales,flow_weight,l2);

        for iteration = 1:iteration_budget(stage)
            [net,state] = lbfgsupdate(net,loss_function,state, ...
                LineSearchMethod="strong-wolfe",MaxNumLineSearchIterations=40, ...
                NumLossFunctionOutputs=4);
            total_iteration = total_iteration+1;
            total_loss = double(extractdata(state.Loss));
            operator_loss = double(extractdata(state.AdditionalLossFunctionOutputs{1}));
            field_loss = double(extractdata(state.AdditionalLossFunctionOutputs{2}));
            assert(isfinite(total_loss),'The training loss became nonfinite.');
            stopped = state.LineSearchStatus == "failed" ...
                || state.GradientsNorm < 1e-9 || state.StepNorm < 1e-12;

            if iteration == 1 || mod(iteration,validation_every) == 0 ...
                    || iteration == iteration_budget(stage) || stopped
                metrics = validateModels({net},data);
                score = metrics(2)+metrics(3);
                log_values(end+1,:) = [total_iteration,horizon,total_loss, ...
                    operator_loss,field_loss,score,metrics(3)];

                % Same checkpoint criterion as script 04.
                if stage == length(stage_steps) && isfinite(score) && score < best_score
                    best_score = score;
                    models{j,2} = net;
                    selected_iteration(j,2) = iteration;
                    val_metrics(j,:,2) = metrics;
                end
                if iteration == 1 || mod(iteration,50) == 0 || stopped
                    fprintf(['  Horizon %d, iteration %d, operator loss %.4g, ' ...
                        'field loss %.4g, validation field error %.4g\n'], ...
                        horizon,iteration,operator_loss,field_loss,metrics(3));
                end
            end
            if stopped
                break
            end
        end
    end
    training_logs{j} = array2table(log_values,'VariableNames', ...
        {'iteration','horizon','total_loss','operator_loss','field_loss', ...
        'validation_score','validation_field_error'});
    fprintf('Kept final-stage iteration %d.\n',selected_iteration(j,2));
end

method_names = ["Operator-only NN";"Operator + field NN"];
val_operator = reshape(val_metrics(:,1,:),n_seeds,2);
val_normalized = reshape(val_metrics(:,2,:),n_seeds,2);
val_field = reshape(val_metrics(:,3,:),n_seeds,2);
validation_seed_table = table(repelem(method_names,n_seeds), ...
    repmat(seeds(:),2,1),selected_iteration(:),val_operator(:), ...
    val_normalized(:),val_field(:),'VariableNames', ...
    {'training','seed','selected_iteration','operator_RMSE', ...
    'normalized_operator_RMSE','relative_field_error'})

% Persistence is evaluated over the SAME three validation origins.
persistence_errors = zeros(length(data.origins),1);
for q = 1:length(data.origins)
    origin = data.origins(q);
    reference = data.Q(:,origin+1:data.last_snapshot);
    prediction = data.Q(:,origin)*ones(1,size(reference,2));
    persistence_errors(q) = norm(prediction-reference,'fro')/norm(reference,'fro');
end
persistence_validation_error = mean(persistence_errors);

ensemble_metrics = Inf(2,3);
for c = 1:2
    if all(isfinite(val_field(:,c)))
        ensemble_metrics(c,:) = validateModels(models(:,c),data);
    end
end

method = ["Field persistence";method_names];
mean_seed_error = [persistence_validation_error;mean(val_field,1)'];
std_seed_error = [0;std(val_field,0,1)'];
worst_seed_error = [persistence_validation_error;max(val_field,[],1)'];
ensemble_error = [persistence_validation_error;ensemble_metrics(:,3)];
risk_score = mean_seed_error+std_seed_error;

% Conservative validation gate: both the seed-risk score and ensemble
% field error must beat persistence. No seed is discarded.
eligible = [true;all(isfinite(val_field),1)' ...
    & risk_score(2:end)<persistence_validation_error ...
    & ensemble_error(2:end)<persistence_validation_error];
selection_score = risk_score;
selection_score(~eligible) = Inf;
validation_table = table(method,mean_seed_error,std_seed_error, ...
    worst_seed_error,ensemble_error,risk_score,eligible)
[~,choice] = min(selection_score);
selected_method = method(choice)

results_file = fullfile(pwd,'kinematic_flow_05_flow_loss_results.mat');
save(results_file,'models','data','training_logs','validation_seed_table', ...
    'validation_table','selected_method','selected_iteration','flow_weight', ...
    'stage_steps','iteration_budget','l2','noise','seeds','source_file');

figure
semilogy(seeds,val_field,'o-')
hold on
yline(persistence_validation_error,'k--')
hold off
xlabel('Random seed')
ylabel('Mean validation field error')
legend('Operator-only loss','Operator + field loss','Field persistence')
title('Same fitting data, architecture, and initialization seeds')

figure
for j = 1:n_seeds
    values = training_logs{j};
    subplot(2,1,1)
    semilogy(values.iteration,values.operator_loss)
    hold on
    subplot(2,1,2)
    semilogy(values.iteration,values.field_loss)
    hold on
end
subplot(2,1,1)
hold off
xlabel('Optimizer iteration')
ylabel('Operator training loss')
legend('Seed 1','Seed 2','Seed 3','Seed 4','Seed 5')
subplot(2,1,2)
hold off
xlabel('Optimizer iteration')
ylabel('Relative field training MSE')
legend('Seed 1','Seed 2','Seed 3','Seed 4','Seed 5')

if choice == 1
    fprintf(['Validation selected field persistence. No new test forecasts ' ...
        'were computed.\nSaved the NN comparison in:\n%s\n'],results_file);
    return
end

% Only after the validation gate: read test references and evaluate.
test = load(source_file,'A_test','Q_test','B_test_initial','t_test');
selected_models = models(:,choice-1);
test_history = data.A(:,end-data.p+1:end);
horizon = size(test.A_test,2);
test_metrics = zeros(n_seeds,3);
A_predictions = zeros(m,horizon,n_seeds);
field_error_curves = zeros(horizon,n_seeds);
test_norm = norm(test.Q_test,'fro');
pointwise_norm = sqrt(sum(test.Q_test.^2,1));
for j = 1:n_seeds
    prediction = forecastMatrices(selected_models(j),test_history,horizon,data);
    A_predictions(:,:,j) = prediction;
    Q_prediction = fieldForecast(prediction,test.B_test_initial,data.P);
    error_A = prediction-test.A_test;
    error_Q = Q_prediction-test.Q_test;
    test_metrics(j,:) = [sqrt(mean(error_A(:).^2)), ...
        spectrumRMSE(prediction,test.A_test),norm(error_Q,'fro')/test_norm];
    field_error_curves(:,j) = (sqrt(sum(error_Q.^2,1))./pointwise_norm)';
end
A_ensemble = forecastMatrices(selected_models,test_history,horizon,data);
Q_ensemble = fieldForecast(A_ensemble,test.B_test_initial,data.P);
error_A = A_ensemble-test.A_test;
new_ensemble_metrics = [sqrt(mean(error_A(:).^2)), ...
    spectrumRMSE(A_ensemble,test.A_test), ...
    norm(Q_ensemble-test.Q_test,'fro')/test_norm];
A_frozen = repmat(data.A(:,end),1,horizon);
Q_frozen = fieldForecast(A_frozen,test.B_test_initial,data.P);
error_A = A_frozen-test.A_test;
frozen_metrics = [sqrt(mean(error_A(:).^2)),spectrumRMSE(A_frozen,test.A_test), ...
    norm(Q_frozen-test.Q_test,'fro')/test_norm];
Q_persistence = data.Q(:,end)*ones(1,horizon);
persistence_test_error = norm(Q_persistence-test.Q_test,'fro')/test_norm;
Q_actual = fieldForecast(test.A_test,test.B_test_initial,data.P);
diagnostic_error = norm(Q_actual-test.Q_test,'fro')/test_norm;
test_seed_table = array2table([seeds(:),test_metrics],'VariableNames', ...
    {'seed','operator_RMSE','spectrum_RMSE','relative_field_error'})
method = ["Selected NNs: mean over seeds";"Selected NN ensemble"; ...
    "Frozen DMD";"Field persistence";"Actual operators: diagnostic"];
summary = [mean(test_metrics,1);new_ensemble_metrics;frozen_metrics; ...
    NaN,NaN,persistence_test_error;0,0,diagnostic_error];
test_summary_table = table(method,summary(:,1),summary(:,2),summary(:,3), ...
    'VariableNames',{'method','operator_RMSE','spectrum_RMSE','relative_field_error'})
std_test_field_error = std(test_metrics(:,3))
worst_test_field_error = max(test_metrics(:,3))
n_better_than_persistence = sum(test_metrics(:,3)<persistence_test_error)
save(results_file,'test_seed_table','test_summary_table','A_predictions', ...
    'A_ensemble','Q_ensemble','field_error_curves','test','-append');
figure
semilogy(test.t_test,field_error_curves)
hold on
semilogy(test.t_test,sqrt(sum((Q_ensemble-test.Q_test).^2,1))./pointwise_norm, ...
    'b','LineWidth',2)
semilogy(test.t_test,sqrt(sum((Q_persistence-test.Q_test).^2,1))./pointwise_norm,'k--')
hold off
xlabel('Time')
ylabel('Relative test field error')
legend('Seed 1','Seed 2','Seed 3','Seed 4','Seed 5','Ensemble','Field persistence')
fprintf('Saved networks and results in:\n%s\n',results_file);

function prediction = matrixStep(net,history,delta)
    m = length(delta);
    p = size(history,1)/m;
    scale = dlarray(delta,"CB");
    change_scale = dlarray(repmat(delta,p-1,1),"CB");
    changes = (history(m+1:end,:)-history(1:end-m,:))./change_scale;
    prediction = history(end-m+1:end,:) ...
        + scale.*forward(net,[history(end-m+1:end,:);changes]);
end

function [loss,gradients,operator_loss,field_loss] = jointLoss( ...
        net,history,targets,B_prediction,B_targets,horizon,scales,alpha,l2)
    scale = dlarray(scales.delta,"CB");
    mu = dlarray(scales.mu,"CB");
    sigma = dlarray(scales.sigma,"CB");
    operator_loss = 0;
    field_loss = 0;
    for h = 1:horizon
        prediction = matrixStep(net,history,scales.delta);
        rows = (h-1)*4+1:h*4;
        operator_loss = operator_loss ...
            + mean(((prediction-targets(rows,:))./scale).^2,'all')/horizon;

        % Invert normalization and advance the flow using OWN predictions.
        % Vector order is [A11; A21; A12; A22].
        A = mu+sigma.*prediction;
        B_prediction = [A(1,:).*B_prediction(1,:)+A(3,:).*B_prediction(2,:); ...
            A(2,:).*B_prediction(1,:)+A(4,:).*B_prediction(2,:)];
        state_rows = (h-1)*2+1:h*2;
        reference = B_targets(state_rows,:);

        % P is orthonormal: coefficient error equals projected field error.
        energy = sum(reference.^2,1)+eps;
        field_loss = field_loss + mean(sum((B_prediction-reference).^2,1) ...
            ./energy,'all')/horizon;
        history = [history(5:end,:);prediction];
    end
    loss = operator_loss+alpha*field_loss;
    for k = 1:height(net.Learnables)
        if strcmp(net.Learnables.Parameter{k},'Weights')
            loss = loss+0.5*l2*sum(net.Learnables.Value{k}.^2,'all');
        end
    end
    gradients = dlgradient(loss,net.Learnables);
end

function prediction = forecastMatrices(models,history,horizon,data)
    history = (history-data.mu)./data.sigma;
    history = history(:);
    prediction = zeros(4,horizon);
    for h = 1:horizon
        values = zeros(4,length(models));
        for j = 1:length(models)
            output = matrixStep(models{j},dlarray(history,"CB"),data.delta);
            values(:,j) = double(extractdata(output));
        end
        next = mean(values,2);
        prediction(:,h) = data.mu+data.sigma.*next;
        history = [history(5:end);next];
    end
end

function Q_prediction = fieldForecast(matrices,initial_B,P)
    coefficients = zeros(2,size(matrices,2));
    previous = initial_B;
    for h = 1:size(matrices,2)
        previous = reshape(matrices(:,h),2,2)*previous;
        coefficients(:,h) = previous;
    end
    Q_prediction = P*coefficients;
end

function metrics = validateModels(models,data)
    errors = zeros(length(data.origins),3);
    for q = 1:length(data.origins)
        origin = data.origins(q);
        index = origin-data.first_end+1;
        history = data.A(:,index-data.p+1:index);
        prediction = forecastMatrices(models,history,data.last_snapshot-origin,data);
        difference = prediction-data.A(:,index+1:end);
        normalized = difference./data.sigma;
        Q_prediction = fieldForecast(prediction,data.B(:,origin),data.P);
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