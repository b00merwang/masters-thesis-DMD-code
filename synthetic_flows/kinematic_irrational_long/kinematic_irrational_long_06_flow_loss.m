clear; clc; close all;

source_file = 'kinematic_irrational_long_02_dmd_results.mat';
assert(isfile(source_file),'Run long-record Code 2 first.');

S = load(source_file,'A_train','n_fitting_operators', ...
    'history_length','last_fit_snapshot','last_train_snapshot', ...
    'B','Q','spatial_modes','t','t_A','r','w');

assert(S.r == 2 && S.w == 5, ...
    'This block expects rank 2 and w = 5.');

% Keep fitting and validation data only.
A = S.A_train;
n_fit_operators = S.n_fitting_operators;
p = S.history_length;
w = S.w;

P = S.spatial_modes;
B = S.B(:,1:S.last_train_snapshot);
Q = S.Q(:,1:S.last_train_snapshot);

t_A = S.t_A(1:size(A,2));

basis_cutoff_time = S.t(S.last_fit_snapshot);
training_cutoff_time = S.t(S.last_train_snapshot);

clear S

% Fit normalization using fitting operators only.
mu = mean(A(:,1:n_fit_operators),2);
sigma = std(A(:,1:n_fit_operators),0,2);
assert(all(sigma > 0));

Z = (A-mu)./sigma;

delta = std(diff(Z(:,1:n_fit_operators),1,2),0,2);
assert(all(delta > 0));

fit_targets = p+1:n_fit_operators;
val_targets = n_fit_operators+1:size(A,2);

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

fit_previous_snapshots = w+fit_targets-1;
val_previous_snapshots = w+val_targets-1;

B_fit_previous = B(:,fit_previous_snapshots);
B_fit_next = B(:,fit_previous_snapshots+1);

B_val_previous = B(:,val_previous_snapshots);

Q_val = Q(:,val_previous_snapshots+1);
A_val = A(:,val_targets);

validation_times = t_A(val_targets);

width = 64;
seeds = (1:5)';

field_weights = [0 1];

training_names = [
    "Operator only"
    "Operator + flow"];

max_iterations = 600;
validation_every = 10;

l2 = 1e-6;
history_noise = 0.01;

% Same fitting examples and noise as Code 5.
rng(100);

noise = history_noise*randn(size(X_fit));

X_augmented = [X_fit,X_fit+noise,X_fit-noise];
Y_augmented = repmat(Z(:,fit_targets),1,3);

B_previous_augmented = repmat(B_fit_previous,1,3);
B_next_augmented = repmat(B_fit_next,1,3);

last_Z = X_augmented(end-3:end,:);

target_changes = (Y_augmented-last_Z)./delta;

% Balance the added flow term using fitting data only.
initial_A = mu+sigma.*last_Z;

initial_B = applyOperators( ...
    initial_A,B_previous_augmented);

initial_operator_loss = mean(target_changes.^2,'all');

initial_flow_MSE = mean( ...
    (initial_B-B_next_augmented).^2,'all');

assert(initial_operator_loss > 0 && initial_flow_MSE > 0);

field_scale = initial_flow_MSE/initial_operator_loss;

dlX = dlarray(makeFeatures(X_augmented,delta),"CB");
dlY = dlarray(target_changes,"CB");

dlLast = dlarray(last_Z,"CB");

dlB0 = dlarray(B_previous_augmented,"CB");
dlB1 = dlarray(B_next_augmented,"CB");

scales.mu = mu;
scales.sigma = sigma;
scales.delta = delta;
scales.field = field_scale;

n_fitting_examples = length(fit_targets)
n_validation_predictions = length(val_targets)

history_length = p
parameter_count = (4*p+1)*width+(width+1)*4

field_scale
basis_cutoff_time
training_cutoff_time

disp(['Both runs use the same validation score: ' ...
    'operator loss + scaled flow loss.']);

disp('Iteration 0 means the previous-operator baseline was kept.');

% One-step baselines.
persistence_A = A(:,val_targets-1);

[persistence_metrics,persistence_MSE] = measureErrors( ...
    persistence_A,A_val,B_val_previous,Q_val,P);

scaled_difference = ...
    (persistence_A-A_val)./(sigma.*delta);

baseline_score = mean(scaled_difference.^2,'all') ...
    + persistence_MSE/field_scale;

Q_persistence = Q(:,val_previous_snapshots);

field_persistence_error = ...
    norm(Q_persistence-Q_val,'fro')/norm(Q_val,'fro');

diagnostic_metrics = measureErrors( ...
    A_val,A_val,B_val_previous,Q_val,P);

n_seeds = length(seeds);

models = cell(n_seeds,2);
logs = cell(n_seeds,2);

selected_iteration = zeros(n_seeds,2);
selected_score = Inf(n_seeds,2);

metrics = Inf(n_seeds,3,2);
predictions = NaN(4,length(val_targets),n_seeds,2);

completed = false(n_seeds,2);

results_file = ...
    'kinematic_irrational_long_06_flow_loss_results.mat';

for c = 1:2

    field_weight = field_weights(c);

    for j = 1:n_seeds

        % Paired runs start from identical weights for each seed.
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

        values = [0,NaN,baseline_score,persistence_metrics];

        state = lbfgsState(HistorySize=20);

        loss_function = @(model) dlfeval( ...
            @modelLoss,model,dlX,dlY,dlLast,dlB0,dlB1, ...
            scales,field_weight,l2);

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

                candidate = predictOperators( ...
                    net,X_val,mu,sigma,delta);

                [current,flow_MSE] = measureErrors( ...
                    candidate,A_val,B_val_previous,Q_val,P);

                difference = ...
                    (candidate-A_val)./(sigma.*delta);

                % Same checkpoint score for both training losses.
                score = mean(difference.^2,'all') ...
                    + flow_MSE/field_scale;

                values(end+1,:) = ...
                    [iteration,loss,score,current];

                if isfinite(score) && score < best_score

                    best_net = net;
                    best_score = score;

                    selected_iteration(j,c) = iteration;

                end

                if iteration == 1 || mod(iteration,100) == 0

                    fprintf(['  Iteration %d, score %.4g, ' ...
                        'field error %.4g\n'], ...
                        iteration,score,current(3));

                end

            end

            if stop
                break
            end

        end

        models{j,c} = best_net;
        selected_score(j,c) = best_score;
        logs{j,c} = values;

        predictions(:,:,j,c) = predictOperators( ...
            best_net,X_val,mu,sigma,delta);

        metrics(j,:,c) = measureErrors( ...
            predictions(:,:,j,c),A_val, ...
            B_val_previous,Q_val,P);

        completed(j,c) = true;

        save(results_file,'source_file','models','logs', ...
            'completed','seeds','training_names','field_weights', ...
            'selected_iteration','selected_score', ...
            'metrics','predictions','mu','sigma','delta', ...
            'field_scale','initial_operator_loss','initial_flow_MSE', ...
            'p','w','width','max_iterations','validation_every','l2', ...
            'history_noise','noise','fit_targets','val_targets', ...
            'validation_times','basis_cutoff_time', ...
            'training_cutoff_time');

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
    'relative_one_step_field_error'})

ensemble_A = zeros(4,length(val_targets),2);

ensemble_Q = zeros( ...
    size(Q_val,1),size(Q_val,2),2);

summary = NaN(7,3);

for c = 1:2

    ensemble_A(:,:,c) = mean(predictions(:,:,:,c),3);

    [ensemble_metrics,~,ensemble_Q(:,:,c)] = measureErrors( ...
        ensemble_A(:,:,c),A_val,B_val_previous,Q_val,P);

    summary(2*c-1,:) = mean(metrics(:,:,c),1);
    summary(2*c,:) = ensemble_metrics;

end

summary(5,:) = persistence_metrics;
summary(6,:) = [NaN,NaN,field_persistence_error];
summary(7,:) = diagnostic_metrics;

method = [
    "Operator only: NN mean"
    "Operator only: ensemble"
    "Operator + flow: NN mean"
    "Operator + flow: ensemble"
    "Previous operator"
    "Field persistence"
    "Actual operators (diagnostic)"];

validation_summary_table = table( ...
    method,summary(:,1),summary(:,2),summary(:,3), ...
    'VariableNames',{'method','operator_RMSE', ...
    'spectrum_RMSE','relative_one_step_field_error'})

tolerance = ...
    1e-10*max(ones(1,3),abs(persistence_metrics));

seed_statistics_table = table( ...
    training_names,std(field_errors,0,1)', ...
    sum(operator_errors < ...
        persistence_metrics(1)-tolerance(1),1)', ...
    sum(spectrum_errors < ...
        persistence_metrics(2)-tolerance(2),1)', ...
    sum(field_errors < ...
        persistence_metrics(3)-tolerance(3),1)', ...
    sum(field_errors < field_persistence_error-1e-10,1)', ...
    'VariableNames',{'training','std_field_error', ...
    'n_better_operator','n_better_spectrum', ...
    'n_better_previous_operator_field', ...
    'n_better_field_persistence'})

save(results_file,'validation_seed_table', ...
    'validation_summary_table','seed_statistics_table', ...
    'ensemble_A','ensemble_Q','A_val','Q_val', ...
    'persistence_A','persistence_metrics', ...
    'diagnostic_metrics','-append');

% Operator entries.
entry_names = {'A11','A21','A12','A22'};

figure

for entry = 1:4

    subplot(2,2,entry)

    plot(validation_times,[A_val(entry,:); ...
        ensemble_A(entry,:,1);ensemble_A(entry,:,2); ...
        persistence_A(entry,:)]')

    xlabel('Target time')
    ylabel(entry_names{entry})

end

legend('Actual','Operator only','Operator + flow', ...
    'Previous operator')

% Spectral quantities.
actual_stats = spectrumStats(A_val);
operator_stats = spectrumStats(ensemble_A(:,:,1));
flow_stats = spectrumStats(ensemble_A(:,:,2));
previous_stats = spectrumStats(persistence_A);

figure

for entry = 1:2

    subplot(2,1,entry)

    plot(validation_times,[actual_stats(entry,:); ...
        operator_stats(entry,:);flow_stats(entry,:); ...
        previous_stats(entry,:)]')

    xlabel('Target time')

    if entry == 1
        ylabel('Spectral radius')
    else
        ylabel('Maximum absolute imaginary part')
    end

end

legend('Actual','Operator only','Operator + flow', ...
    'Previous operator')

% One-step field errors at each validation time.
[~,~,previous_Q] = measureErrors( ...
    persistence_A,A_val,B_val_previous,Q_val,P);

field_curves = zeros(4,length(val_targets));

field_curves(1,:) = sqrt( ...
    sum((ensemble_Q(:,:,1)-Q_val).^2,1)./sum(Q_val.^2,1));

field_curves(2,:) = sqrt( ...
    sum((ensemble_Q(:,:,2)-Q_val).^2,1)./sum(Q_val.^2,1));

field_curves(3,:) = sqrt( ...
    sum((previous_Q-Q_val).^2,1)./sum(Q_val.^2,1));

field_curves(4,:) = sqrt( ...
    sum((Q_persistence-Q_val).^2,1)./sum(Q_val.^2,1));

figure

plot(validation_times,field_curves')

xlabel('Target time')
ylabel('Relative one-step field error')

legend('Operator only','Operator + flow', ...
    'Previous operator','Field persistence')

disp(['Code 6 finished. Validation only; ' ...
    'no test evaluation was performed.']);


function features = makeFeatures(history,delta)

    p = size(history,1)/4;

    changes = (history(5:end,:)-history(1:end-4,:)) ...
        ./repmat(delta,p-1,1);

    features = [history(end-3:end,:);changes];

end


function B_prediction = applyOperators(A,B_previous)

    row1 = A(1,:).*B_previous(1,:) ...
        + A(3,:).*B_previous(2,:);

    row2 = A(2,:).*B_previous(1,:) ...
        + A(4,:).*B_previous(2,:);

    B_prediction = [row1;row2];

end


function [loss,gradients] = modelLoss( ...
        net,X,Y,last_Z,B0,B1,scales,weight,l2)

    changes = forward(net,X);

    operator_loss = mean((changes-Y).^2,'all');

    loss = operator_loss;

    if weight > 0

        mu = dlarray(scales.mu,"CB");
        sigma = dlarray(scales.sigma,"CB");
        delta = dlarray(scales.delta,"CB");

        A_prediction = ...
            mu+sigma.*(last_Z+delta.*changes);

        B_prediction = applyOperators(A_prediction,B0);

        field_loss = mean( ...
            (B_prediction-B1).^2,'all')/scales.field;

        loss = loss+weight*field_loss;

    end

    for k = 1:height(net.Learnables)

        if strcmp(net.Learnables.Parameter{k},'Weights')

            loss = loss+0.5*l2*sum( ...
                net.Learnables.Value{k}.^2,'all');

        end

    end

    gradients = dlgradient(loss,net.Learnables);

end


function prediction = predictOperators( ...
        net,history,mu,sigma,delta)

    features = makeFeatures(history,delta);

    changes = double(extractdata( ...
        forward(net,dlarray(features,"CB"))));

    prediction = ...
        mu+sigma.*(history(end-3:end,:)+delta.*changes);

end


function [metrics,flow_MSE,Q_prediction] = measureErrors( ...
        prediction,reference,B_previous,Q_reference,P)

    if any(~isfinite(prediction(:)))

        metrics = [Inf,Inf,Inf];
        flow_MSE = Inf;
        Q_prediction = NaN(size(Q_reference));

        return

    end

    difference = prediction-reference;
    operator_RMSE = sqrt(mean(difference(:).^2));

    total = 0;

    for k = 1:size(reference,2)

        a = eig(reshape(prediction(:,k),2,2));
        b = eig(reshape(reference(:,k),2,2));

        total = total+min( ...
            sum(abs(a-b).^2),sum(abs(a-flipud(b)).^2));

    end

    spectrum_RMSE = sqrt(total/(2*size(reference,2)));

    B_prediction = applyOperators(prediction,B_previous);
    B_reference = P'*Q_reference;

    flow_MSE = mean( ...
        (B_prediction-B_reference).^2,'all');

    Q_prediction = P*B_prediction;

    assert(isequal(size(Q_prediction),size(Q_reference)), ...
        'Predicted and reference fields must have the same size.');

    field_error = norm(Q_prediction-Q_reference,'fro') ...
        /norm(Q_reference,'fro');

    metrics = [operator_RMSE,spectrum_RMSE,field_error];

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


function value = scalarValue(value)

    if isa(value,'dlarray')
        value = extractdata(value);
    end

    value = double(value);

end