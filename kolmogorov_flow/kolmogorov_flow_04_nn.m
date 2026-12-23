clear; clc; close all;

source_file = 'kolmogorov_flow_03_window_comparison_results.mat';
assert(isfile(source_file),'Run Kolmogorov Code 3 first.');

r = 18;
w = 100;
p = 5;
width = 8;
seeds = (1:5)';

max_iterations = 300;
validation_every = 10;
patience = 80;
l2 = 1e-4;
history_noise = 0.01;

S = load(source_file);
j = find(S.r_values == r,1);
k = find(S.w_values == w,1);
assert(~isempty(j) && ~isempty(k) && ~isempty(S.A_sequences{j,k}));

A = S.A_sequences{j,k};
B = S.B_all(1:r,:);
P = S.P_all(:,1:r);
n_fit = S.n_fit;
n_train = S.n_train;
n_test = S.n_test;
origins = S.origins;
H = S.forecast_steps;
snapshot_file = S.snapshot_file;
dt = S.dt;
previously_explored_record = S.previously_explored_record;

row = S.validation_table.r == r & S.validation_table.w == w;
old_frozen_error = S.validation_table.frozen_error_Q(row);
old_actual_error = S.validation_table.actual_operator_error_Q(row);
clear S

d = r*r;
n_fit_operators = n_fit-w;
assert(size(A,1) == d && size(A,2) == n_train-w);
assert(p < n_fit_operators && all(origins+H <= n_train));

% All normalization uses fitting operators only.
mu = mean(A(:,1:n_fit_operators),2);
sigma = max(std(A(:,1:n_fit_operators),0,2),1e-6);
Z = (A-mu)./sigma;
delta = max(std(diff(Z(:,1:n_fit_operators),1,2),0,2),1e-3);

targets = p+1:n_fit_operators;
X = zeros(d*p,length(targets));

for j = 1:length(targets)
    index = targets(j);
    history = Z(:,index-p:index-1);
    X(:,j) = history(:);
end

previous_snapshots = w+targets-1;
assert(max(previous_snapshots+1) <= n_fit);

% These are noisy copies of the same fitting examples.
rng(100);
noise = history_noise*randn(size(X));
X_aug = [X,X+noise,X-noise];
last_Z = X_aug(end-d+1:end,:);
target_Z = repmat(Z(:,targets),1,3);
target_change = (target_Z-last_Z)./delta;
B0 = repmat(B(:,previous_snapshots),1,3);
B1 = repmat(B(:,previous_snapshots+1),1,3);

initial_A = mu+sigma.*last_Z;
initial_B = applyOperators(initial_A,B0);
initial_operator_loss = mean(target_change.^2,'all');
initial_flow_loss = mean((initial_B-B1).^2,'all');
assert(initial_operator_loss > 0 && initial_flow_loss > 0);

scales.mu = mu;
scales.sigma = sigma;
scales.delta = delta;
scales.field = initial_flow_loss/initial_operator_loss;

dlX = dlarray(makeFeatures(X_aug,delta),"CB");
dlY = dlarray(target_change,"CB");
dlLast = dlarray(last_Z,"CB");
dlB0 = dlarray(B0,"CB");
dlB1 = dlarray(B1,"CB");

% Read validation fields only. No test columns are accessed.
M = matfile(snapshot_file);
Q_val = M.Q(:,n_fit+1:n_train);
Q_origins = M.Q(:,origins);
clear M

residual = Q_val-P*B(:,n_fit+1:n_train);
projection_energy = sum(residual.^2,1);
field_energy = sum(Q_val.^2,1);
clear residual

n_origins = length(origins);
V.history = zeros(d*p,n_origins);
V.initial = B(:,origins);
V.A = zeros(d,H,n_origins);
V.B = zeros(r,H,n_origins);
V.projection_energy = zeros(1,H,n_origins);
V.field_energy = zeros(1,H,n_origins);
V.persistence_energy = zeros(1,H,n_origins);

for q = 1:n_origins
    origin = origins(q);
    index = origin-w;
    history = Z(:,index-p+1:index);
    indices = origin-n_fit+(1:H);

    V.history(:,q) = history(:);
    V.A(:,:,q) = A(:,index+(1:H));
    V.B(:,:,q) = B(:,origin+(1:H));
    V.projection_energy(1,:,q) = projection_energy(indices);
    V.field_energy(1,:,q) = field_energy(indices);
    V.persistence_energy(1,:,q) = ...
        sum((Q_origins(:,q)-Q_val(:,indices)).^2,1);
end
clear Q_val Q_origins

% Frozen DMD and actual-future-operator diagnostics.
frozen_A = repmat(reshape(A(:,origins-w),d,1,n_origins),1,H,1);
frozen_B = advanceStates(frozen_A,V.initial);
actual_B = advanceStates(V.A,V.initial);

frozen_metrics = measureForecast(frozen_A,frozen_B,V);
actual_metrics = measureForecast(V.A,actual_B,V);
persistence_error = sqrt(sum(V.persistence_energy,'all') ...
    /sum(V.field_energy,'all'));

baseline_reproduction_difference = max(abs( ...
    [frozen_metrics(3)-old_frozen_error,actual_metrics(3)-old_actual_error]))
assert(baseline_reproduction_difference < 1e-10, ...
    'These validation forecasts do not reproduce Code 3.');

[baseline_score,~] = validationScore(frozen_A,frozen_B,V,scales);

n_fitting_examples = length(targets)
n_augmented_examples = size(X_aug,2)
history_length = p
parameter_count = (d*p+1)*width+(width+1)*d
validation_origins = origins'
forecast_steps = H

disp('Training uses one-step operator + supervised flow loss.');
disp('Checkpoints use autonomous 20-step validation forecasts.');
disp('Selected iteration 0 means the frozen-DMD baseline was retained.');

n_seeds = length(seeds);
models = cell(n_seeds,1);
logs = cell(n_seeds,1);
completed = false(n_seeds,1);
selected_iteration = zeros(n_seeds,1);
selected_score = Inf(n_seeds,1);
metrics = Inf(n_seeds,3);
predictions_A = NaN(d,H,n_origins,n_seeds);
predictions_B = NaN(r,H,n_origins,n_seeds);

results_file = 'kolmogorov_flow_04_nn_results.mat';

for j = 1:n_seeds

    rng(seeds(j));
    layers = [
        featureInputLayer(d*p,Normalization="none")
        fullyConnectedLayer(width)
        tanhLayer
        fullyConnectedLayer(d,WeightsInitializer="zeros", ...
            BiasInitializer="zeros")];

    net = dlupdate(@double,dlnetwork(layers));
    best_net = net;
    best_score = baseline_score;
    best_iteration = 0;
    values = [0,NaN,baseline_score,frozen_metrics(3)];

    state = lbfgsState(HistorySize=20);
    loss_function = @(model) dlfeval(@modelLoss,model, ...
        dlX,dlY,dlLast,dlB0,dlB1,scales,l2);

    fprintf('Training seed %d of %d...\n',seeds(j),n_seeds);

    for iteration = 1:max_iterations

        [net,state] = lbfgsupdate(net,loss_function,state, ...
            LineSearchMethod="strong-wolfe", ...
            MaxNumLineSearchIterations=40,NumLossFunctionOutputs=2);

        loss = scalarValue(state.Loss);
        gradient = scalarValue(state.GradientsNorm);
        step = scalarValue(state.StepNorm);

        if any(~isfinite([loss,gradient,step]))
            break
        end

        stop = string(state.LineSearchStatus) == "failed" ...
            || gradient < 1e-9 || step < 1e-12;

        if iteration == 1 || mod(iteration,validation_every) == 0 ...
                || iteration == max_iterations || stop

            [candidate_A,candidate_B] = forecastModels({net},V,scales);
            [score,field_error] = validationScore( ...
                candidate_A,candidate_B,V,scales);
            values(end+1,:) = [iteration,loss,score,field_error];

            if isfinite(score) && score < best_score
                best_net = net;
                best_score = score;
                best_iteration = iteration;
            end

            if iteration == 1 || mod(iteration,50) == 0
                fprintf('  Iteration %d: score %.4g, field error %.4g\n', ...
                    iteration,score,field_error);
            end
        end

        if stop || iteration-best_iteration >= patience
            break
        end
    end

    models{j} = best_net;
    logs{j} = values;
    selected_iteration(j) = best_iteration;
    selected_score(j) = best_score;

    [operators,states] = forecastModels({best_net},V,scales);
    predictions_A(:,:,:,j) = operators;
    predictions_B(:,:,:,j) = states;
    metrics(j,:) = measureForecast(operators,states,V);
    completed(j) = true;

    save(results_file,'source_file','models','logs','completed', ...
        'seeds','selected_iteration','selected_score','metrics', ...
        'predictions_A','predictions_B','r','w','p','width','H', ...
        'scales','P','B','A','V','origins','n_fit','n_train','n_test', ...
        'targets','noise','history_noise','l2','max_iterations', ...
        'validation_every','patience','frozen_A','frozen_B', ...
        'actual_B','frozen_metrics','actual_metrics','persistence_error', ...
        'snapshot_file','dt','previously_explored_record','-v7.3');

    fprintf('Kept iteration %d for seed %d.\n',best_iteration,seeds(j));
end

% Average next-operator predictions and feed that average back.
[ensemble_A,ensemble_B] = forecastModels(models,V,scales);
ensemble_metrics = measureForecast(ensemble_A,ensemble_B,V);

validation_seed_table = table(seeds,selected_iteration,selected_score, ...
    metrics(:,1),metrics(:,2),metrics(:,3),'VariableNames', ...
    {'seed','selected_iteration','validation_score','operator_RMSE', ...
    'spectral_radius_RMSE','relative_field_error'})

method = ["NN mean over seeds";"NN ensemble";"Frozen DMD"; ...
    "Field persistence";"Actual operators (diagnostic)"];
summary = [mean(metrics,1);ensemble_metrics;frozen_metrics; ...
    NaN,NaN,persistence_error;actual_metrics];

validation_summary_table = table(method,summary(:,1),summary(:,2), ...
    summary(:,3),'VariableNames',{'method','operator_RMSE', ...
    'spectral_radius_RMSE','relative_field_error'})

std_validation_field_error = std(metrics(:,3))
n_trained_checkpoints = sum(selected_iteration > 0)
n_better_than_frozen = sum(metrics(:,3) < frozen_metrics(3)-1e-10)
n_better_than_field_persistence = sum(metrics(:,3) < persistence_error-1e-10)

save(results_file,'ensemble_A','ensemble_B','ensemble_metrics', ...
    'validation_seed_table','validation_summary_table', ...
    'baseline_reproduction_difference','std_validation_field_error', ...
    'n_trained_checkpoints','n_better_than_frozen', ...
    'n_better_than_field_persistence','-append');

disp('Results saved. Creating MATLAB plots...');

figure
plot(1:H,[fieldCurve(ensemble_B,V);fieldCurve(frozen_B,V); ...
    sqrt(cumsum(sum(V.persistence_energy,3)) ...
    ./cumsum(sum(V.field_energy,3)));fieldCurve(actual_B,V)]')
xlabel('Forecast steps')
ylabel('Relative field error')
legend('NN ensemble','Frozen DMD','Field persistence', ...
    'Actual operators (diagnostic)')

figure
plot(origins(1)+(1:H),[radiusCurve(V.A(:,:,1)); ...
    radiusCurve(ensemble_A(:,:,1));radiusCurve(frozen_A(:,:,1))]')
xlabel('Target snapshot index')
ylabel('Spectral radius')
legend('Actual operators','NN ensemble','Frozen DMD')
title('First validation forecast')

figure
hold on
for j = 1:n_seeds
    plot(logs{j}(:,1),logs{j}(:,4))
end
yline(frozen_metrics(3),'--')
hold off
xlabel('Training iteration')
ylabel('20-step validation field error')
legend(["Seed "+string(seeds);"Frozen DMD"])

disp('Kolmogorov Code 4 finished. Validation only; no test evaluation.');


function features = makeFeatures(history,delta)
    d = length(delta);
    p = size(history,1)/d;
    changes = (history(d+1:end,:)-history(1:end-d,:)) ...
        ./repmat(delta,p-1,1);
    features = [history(end-d+1:end,:);changes];
end


function states = applyOperators(A,previous)
    if isa(A,'dlarray')
        A = stripdims(A);
        previous = stripdims(previous);
    end
    r = size(previous,1);
    products = reshape(A,r,r,[]).*reshape(previous,1,r,[]);
    states = reshape(sum(products,2),r,[]);
end


function [loss,gradients] = modelLoss(net,X,Y,last_Z,B0,B1,scales,l2)
    changes = forward(net,X);
    loss = mean((changes-Y).^2,'all');
    mu = dlarray(scales.mu,"CB");
    sigma = dlarray(scales.sigma,"CB");
    delta = dlarray(scales.delta,"CB");
    A = mu+sigma.*(last_Z+delta.*changes);
    predicted_B = applyOperators(A,B0);
    loss = loss+mean((predicted_B-stripdims(B1)).^2,'all')/scales.field;

    for k = 1:height(net.Learnables)
        if strcmp(net.Learnables.Parameter{k},'Weights')
            loss = loss+0.5*l2*sum(net.Learnables.Value{k}.^2,'all');
        end
    end
    gradients = dlgradient(loss,net.Learnables);
end


function [operators,states] = forecastModels(models,V,scales)
    history = V.history;
    state = V.initial;
    d = length(scales.mu);
    r = size(state,1);
    n = size(state,2);
    H = size(V.A,2);
    operators = NaN(d,H,n);
    states = NaN(r,H,n);

    for h = 1:H
        next_values = zeros(d,n,numel(models));
        features = dlarray(makeFeatures(history,scales.delta),"CB");
        for j = 1:numel(models)
            changes = double(extractdata(forward(models{j},features)));
            next_values(:,:,j) = history(end-d+1:end,:) ...
                +scales.delta.*changes;
        end
        next_Z = mean(next_values,3);
        A = scales.mu+scales.sigma.*next_Z;
        state = applyOperators(A,state);
        if any(~isfinite(A(:))) || any(~isfinite(state(:)))
            return
        end
        operators(:,h,:) = reshape(A,d,1,n);
        states(:,h,:) = reshape(state,r,1,n);
        history = [history(d+1:end,:);next_Z];
    end
end


function states = advanceStates(operators,state)
    r = size(state,1);
    n = size(state,2);
    H = size(operators,2);
    states = zeros(r,H,n);
    for h = 1:H
        state = applyOperators(reshape(operators(:,h,:),r*r,n),state);
        states(:,h,:) = reshape(state,r,1,n);
    end
end


function [score,field_error] = validationScore(operators,states,V,scales)
    score = Inf;
    field_error = Inf;
    if any(~isfinite(operators(:))) || any(~isfinite(states(:)))
        return
    end
    difference = (operators-V.A)./reshape(scales.sigma.*scales.delta,[],1,1);
    state_difference = states-V.B;
    score = mean(difference.^2,'all') ...
        +mean(state_difference.^2,'all')/scales.field;
    field_error = sqrt((sum(state_difference.^2,'all') ...
        +sum(V.projection_energy,'all'))/sum(V.field_energy,'all'));
end


function metrics = measureForecast(operators,states,V)
    metrics = [Inf Inf Inf];
    if any(~isfinite(operators(:))) || any(~isfinite(states(:)))
        return
    end
    difference = operators-V.A;
    operator_RMSE = sqrt(mean(difference.^2,'all'));
    radius_error = zeros(size(operators,2),size(operators,3));
    for q = 1:size(operators,3)
        radius_error(:,q) = (radiusCurve(operators(:,:,q)) ...
            -radiusCurve(V.A(:,:,q)))';
    end
    radius_RMSE = sqrt(mean(radius_error.^2,'all'));
    curve = fieldCurve(states,V);
    metrics = [operator_RMSE,radius_RMSE,curve(end)];
end


function curve = fieldCurve(states,V)
    error_energy = sum((states-V.B).^2,1)+V.projection_energy;
    curve = sqrt(cumsum(sum(error_energy,3)) ...
        ./cumsum(sum(V.field_energy,3)));
end


function values = radiusCurve(operators)
    r = round(sqrt(size(operators,1)));
    values = zeros(1,size(operators,2));
    for h = 1:size(operators,2)
        values(h) = max(abs(eig(reshape(operators(:,h),r,r))));
    end
end


function value = scalarValue(value)
    if isa(value,'dlarray')
        value = extractdata(value);
    end
    value = double(value);
end