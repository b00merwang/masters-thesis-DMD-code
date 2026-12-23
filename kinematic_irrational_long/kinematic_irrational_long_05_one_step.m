clear; clc; close all;

source_file = 'kinematic_irrational_long_02_dmd_results.mat';
assert(isfile(source_file),'Run long-record Code 2 first.');

S = load(source_file,'A_train','n_fitting_operators', ...
    'history_length','last_fit_snapshot','last_train_snapshot', ...
    'B','Q','spatial_modes','t','t_A','r','w');

assert(S.r == 2 && S.w == 5,'This block expects rank 2 and w = 5.');

% Keep fitting and validation data only.
A = S.A_train;
n_fit_operators = S.n_fitting_operators;
p = S.history_length;
P = S.spatial_modes;
B = S.B(:,1:S.last_train_snapshot);
Q = S.Q(:,1:S.last_train_snapshot);
t_A = S.t_A(1:size(A,2));
basis_cutoff_time = S.t(S.last_fit_snapshot);
training_cutoff_time = S.t(S.last_train_snapshot);
w = S.w;
clear S

% Estimate every scale using fitting operators only.
A_fit = A(:,1:n_fit_operators);
mu = mean(A_fit,2);
sigma = std(A_fit,0,2);
assert(all(sigma > 0));

Z = (A-mu)./sigma;
delta = std(diff(Z(:,1:n_fit_operators),1,2),0,2);
assert(all(delta > 0));

fit_targets = p+1:n_fit_operators;
val_targets = n_fit_operators+1:size(A,2);

% Each history ends one operator before its target.
X_fit = zeros(4*p,length(fit_targets));
X_val = zeros(4*p,length(val_targets));

for j = 1:length(fit_targets)
    k = fit_targets(j);
    history = Z(:,k-p:k-1);
    X_fit(:,j) = history(:);
end

for j = 1:length(val_targets)
    k = val_targets(j);
    history = Z(:,k-p:k-1);
    X_val(:,j) = history(:);
end

Y_fit = Z(:,fit_targets);
A_val = A(:,val_targets);

% Validation uses observed histories and observed previous flow states.
% These are separate one-step predictions, not an autonomous rollout.
previous_snapshots = w+val_targets-1;
B_previous = B(:,previous_snapshots);
Q_val = Q(:,previous_snapshots+1);
validation_times = t_A(val_targets);

width = 64;
seeds = (1:5)';
max_iterations = 600;
validation_every = 10;
l2 = 1e-6;
history_noise = 0.01;

% Same fixed positive/negative history-noise augmentation as before.
rng(100);
noise = history_noise*randn(size(X_fit));
X_augmented = [X_fit,X_fit+noise,X_fit-noise];
Y_augmented = repmat(Y_fit,1,3);

features = makeFeatures(X_augmented,delta);
target_changes = (Y_augmented-X_augmented(end-3:end,:))./delta;

dlX = dlarray(features,"CB");
dlY = dlarray(target_changes,"CB");

n_fitting_examples = length(fit_targets)
n_validation_predictions = length(val_targets)
history_length = p
basis_cutoff_time
training_cutoff_time
parameter_count = (4*p+1)*width+(width+1)*4
disp('Checkpoint score: validation RMSE of the scaled operator change.');
disp('Selected iteration 0 means the previous-operator baseline was kept.');

n_seeds = length(seeds);
models = cell(n_seeds,1);
logs = cell(n_seeds,1);
selected_iteration = zeros(n_seeds,1);
predictions = zeros(4,length(val_targets),n_seeds);
seed_metrics = zeros(n_seeds,3);
fit_operator_RMSE = zeros(n_seeds,1);

% Operator persistence repeats the most recently observed operator.
persistence_A = A(:,val_targets-1);
persistence_metrics = measureErrors( ...
    persistence_A,A_val,B_previous,Q_val,P);

change_scale = sigma.*delta;
baseline_difference = (persistence_A-A_val)./change_scale;
baseline_score = sqrt(mean(baseline_difference(:).^2));

results_file = 'kinematic_irrational_long_05_one_step_results.mat';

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
    values = [0,NaN,baseline_score];

    state = lbfgsState(HistorySize=20);
    loss_function = @(model) dlfeval(@oneStepLoss,model,dlX,dlY,l2);

    fprintf('Training one-step NN, seed %d...\n',seeds(j));

    for iteration = 1:max_iterations

        [net,state] = lbfgsupdate(net,loss_function,state, ...
            LineSearchMethod="strong-wolfe", ...
            MaxNumLineSearchIterations=40,NumLossFunctionOutputs=2);

        loss = scalarValue(state.Loss);
        gradient = scalarValue(state.GradientsNorm);
        step = scalarValue(state.StepNorm);

        if any(~isfinite([loss,gradient,step]))
            disp('Nonfinite solver state; keeping the best earlier model.');
            break
        end

        stop = string(state.LineSearchStatus) == "failed" ...
            || gradient < 1e-9 || step < 1e-12;

        if iteration == 1 || mod(iteration,validation_every) == 0 ...
                || iteration == max_iterations || stop

            candidate = predictOperators(net,X_val,mu,sigma,delta);
            difference = (candidate-A_val)./change_scale;
            score = sqrt(mean(difference(:).^2));
            values(end+1,:) = [iteration,loss,score];

            if isfinite(score) && score < best_score
                best_net = net;
                best_score = score;
                selected_iteration(j) = iteration;
            end

            if iteration == 1 || mod(iteration,100) == 0
                fprintf('  Iteration %d, validation change RMSE = %.4g\n', ...
                    iteration,score);
            end

        end

        if stop
            break
        end

    end

    models{j} = best_net;
    logs{j} = values;
    predictions(:,:,j) = predictOperators(best_net,X_val,mu,sigma,delta);
    seed_metrics(j,:) = measureErrors( ...
        predictions(:,:,j),A_val,B_previous,Q_val,P);

    fitted_A = predictOperators(best_net,X_fit,mu,sigma,delta);
    difference = fitted_A-A(:,fit_targets);
    fit_operator_RMSE(j) = sqrt(mean(difference(:).^2));

    save(results_file,'source_file','models','logs','seeds', ...
        'selected_iteration','predictions','seed_metrics', ...
        'fit_operator_RMSE','mu','sigma','delta','width','p','w', ...
        'max_iterations','validation_every','l2','history_noise','noise', ...
        'fit_targets','val_targets','validation_times', ...
        'basis_cutoff_time','training_cutoff_time');

end

validation_seed_table = table(seeds,selected_iteration, ...
    fit_operator_RMSE,seed_metrics(:,1),seed_metrics(:,2),seed_metrics(:,3), ...
    'VariableNames',{'seed','selected_iteration','fitting_operator_RMSE', ...
    'validation_operator_RMSE','validation_spectrum_RMSE', ...
    'relative_one_step_field_error'})

ensemble_A = mean(predictions,3);
ensemble_metrics = measureErrors(ensemble_A,A_val,B_previous,Q_val,P);
diagnostic_metrics = measureErrors(A_val,A_val,B_previous,Q_val,P);

Q_persistence = Q(:,previous_snapshots);
field_persistence_error = norm(Q_persistence-Q_val,'fro')/norm(Q_val,'fro');

method = ["NN mean over seeds";"NN ensemble";"Previous operator"; ...
    "Field persistence";"Actual operators (diagnostic)"];

summary = [mean(seed_metrics,1);ensemble_metrics;persistence_metrics; ...
    NaN,NaN,field_persistence_error;diagnostic_metrics];

validation_summary_table = table(method,summary(:,1),summary(:,2),summary(:,3), ...
    'VariableNames',{'method','operator_RMSE','spectrum_RMSE', ...
    'relative_one_step_field_error'})

std_validation_operator_RMSE = std(seed_metrics(:,1))
std_validation_spectrum_RMSE = std(seed_metrics(:,2))

tolerance = 1e-10*max(1,persistence_metrics(1));
n_better_than_previous_operator = ...
    sum(seed_metrics(:,1) < persistence_metrics(1)-tolerance)
n_tied_with_previous_operator = ...
    sum(abs(seed_metrics(:,1)-persistence_metrics(1)) <= tolerance)

save(results_file,'validation_seed_table','validation_summary_table', ...
    'ensemble_A','A_val','persistence_A','ensemble_metrics', ...
    'persistence_metrics','diagnostic_metrics', ...
    'std_validation_operator_RMSE','std_validation_spectrum_RMSE', ...
    'n_better_than_previous_operator','n_tied_with_previous_operator','-append');

figure
entry_names = {'A11','A21','A12','A22'};
for entry = 1:4
    subplot(2,2,entry)
    plot(validation_times,[A_val(entry,:);ensemble_A(entry,:); ...
        persistence_A(entry,:)]')
    xlabel('Target time')
    ylabel(entry_names{entry})
end
legend('Actual','NN ensemble','Previous operator')

actual_spectrum = spectrumStats(A_val);
NN_spectrum = spectrumStats(ensemble_A);
previous_spectrum = spectrumStats(persistence_A);

figure
subplot(2,1,1)
plot(validation_times,[actual_spectrum(1,:);NN_spectrum(1,:); ...
    previous_spectrum(1,:)]')
xlabel('Target time')
ylabel('Spectral radius')
legend('Actual','NN ensemble','Previous operator')

subplot(2,1,2)
plot(validation_times,[actual_spectrum(2,:);NN_spectrum(2,:); ...
    previous_spectrum(2,:)]')
xlabel('Target time')
ylabel('Maximum absolute imaginary part')

disp('One-step validation finished. No test evaluation was performed.');


function features = makeFeatures(history,delta)
    p = size(history,1)/4;
    changes = (history(5:end,:)-history(1:end-4,:)) ...
        ./repmat(delta,p-1,1);
    features = [history(end-3:end,:);changes];
end


function value = scalarValue(value)
    if isa(value,'dlarray')
        value = extractdata(value);
    end
    value = double(value);
end


function [loss,gradients] = oneStepLoss(net,X,Y,l2)
    prediction = forward(net,X);
    loss = mean((prediction-Y).^2,'all');
    for k = 1:height(net.Learnables)
        if strcmp(net.Learnables.Parameter{k},'Weights')
            loss = loss+0.5*l2*sum(net.Learnables.Value{k}.^2,'all');
        end
    end
    gradients = dlgradient(loss,net.Learnables);
end


function prediction = predictOperators(net,history,mu,sigma,delta)
    features = makeFeatures(history,delta);
    changes = double(extractdata(forward(net,dlarray(features,"CB"))));
    prediction = mu+sigma.*(history(end-3:end,:)+delta.*changes);
end


function metrics = measureErrors(prediction,reference,B_previous,Q_reference,P)
    if any(~isfinite(prediction(:)))
        metrics = [Inf,Inf,Inf];
        return
    end
    difference = prediction-reference;
    operator_RMSE = sqrt(mean(difference(:).^2));
    total = 0;
    for k = 1:size(reference,2)
        a = eig(reshape(prediction(:,k),2,2));
        b = eig(reshape(reference(:,k),2,2));
        total = total+min(sum(abs(a-b).^2),sum(abs(a-flipud(b)).^2));
    end
    spectrum_RMSE = sqrt(total/(2*size(reference,2)));
    % Assign each row separately to avoid bracket-spacing ambiguity.
    B_prediction = zeros(2,size(prediction,2));
    B_prediction(1,:) = prediction(1,:).*B_previous(1,:) ...
        + prediction(3,:).*B_previous(2,:);
    B_prediction(2,:) = prediction(2,:).*B_previous(1,:) ...
        + prediction(4,:).*B_previous(2,:);

    Q_prediction = P*B_prediction;
    assert(isequal(size(Q_prediction),size(Q_reference)), ...
        'Predicted and reference fields must have the same size.');

    field_error = norm(Q_prediction-Q_reference,'fro')/norm(Q_reference,'fro');
    metrics = [operator_RMSE,spectrum_RMSE,field_error];
end


function statistics = spectrumStats(matrices)
    statistics = NaN(2,size(matrices,2));
    for k = 1:size(matrices,2)
        if all(isfinite(matrices(:,k)))
            values = eig(reshape(matrices(:,k),2,2));
            statistics(:,k) = [max(abs(values));max(abs(imag(values)))];
        end
    end
end
