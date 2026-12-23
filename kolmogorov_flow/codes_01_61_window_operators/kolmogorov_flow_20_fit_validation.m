clear; clc; close all;

source_file = 'kolmogorov_flow_19_training_horizon_results.mat';
assert(isfile(source_file),'Run Kolmogorov Code 19 first.');

S = load(source_file,'models','forecasts','actual_iterations', ...
    'sample_iterations','training_names','training_lengths','completed', ...
    'D','V','scales','noise','seeds','r','w','p','l2', ...
    'n_fit','n_train','n_test','origins','fitting_origin_snapshots', ...
    'moment_settings','moment_weight','baseline_table');

assert(all(S.completed(:)));

models = S.models;
saved_forecasts = S.forecasts;
actual_iterations = S.actual_iterations;
sample_iterations = S.sample_iterations;
training_names = S.training_names;
training_lengths = S.training_lengths;

D = S.D;
V = S.V;
scales = S.scales;
noise = S.noise;
seeds = S.seeds;

r = S.r;
w = S.w;
p = S.p;
l2 = S.l2;

n_fit = S.n_fit;
n_train = S.n_train;
n_test = S.n_test;

origins = S.origins;
fitting_origins = S.fitting_origin_snapshots;
settings = S.moment_settings;
beta = S.moment_weight;
old_baseline = S.baseline_table;

d = r*r;
H = size(V.A,2);

n_fit_targets = size(D.fit_A,2);
n_val_targets = size(D.val_A,2);
n_sequences = n_fit_targets-H+1;
n_seeds = length(seeds);
n_checkpoints = length(sample_iterations);

assert(H == 20 && sample_iterations(end) == 80);
assert(length(fitting_origins) == n_sequences);
assert(all(fitting_origins+H <= n_fit));
assert(all(origins+H <= n_train));
assert(isequal(reshape(V.A,d,[]),D.val_A));
assert(isequal(reshape(V.B,r,[]),D.val_B1));

% Clean fitting windows used by Code 19.
F.history = D.fit_X(:,1:n_sequences);
F.initial = D.fit_B0(:,1:n_sequences);
F.A = zeros(d,H,n_sequences);
F.B = zeros(r,H,n_sequences);

for h = 1:H

    columns = h:h+n_sequences-1;

    F.A(:,h,:) = reshape( ...
        D.fit_A(:,columns),d,1,n_sequences);

    F.B(:,h,:) = reshape( ...
        D.fit_B1(:,columns),r,1,n_sequences);

end

F.moments = momentFeatures(reshape(F.A,d,[]),settings);
V.moments = momentFeatures(reshape(V.A,d,[]),settings);

fit_spectra = operatorSpectra( ...
    reshape(D.fit_A,d,1,n_fit_targets));

F.spectra = complex(zeros(r,H,n_sequences));

for h = 1:H

    F.spectra(:,h,:) = reshape( ...
        fit_spectra(:,1,h:h+n_sequences-1),r,1,n_sequences);

end

V.spectra = operatorSpectra(V.A);
datasets = {F,V};

% Observed one-step predictions cover all fitting/validation targets.
O{1} = struct( ...
    'history',D.fit_X, ...
    'initial',D.fit_B0, ...
    'A',reshape(D.fit_A,d,1,n_fit_targets), ...
    'B',reshape(D.fit_B1,r,1,n_fit_targets));

O{2} = struct( ...
    'history',D.val_X, ...
    'initial',D.val_B0, ...
    'A',reshape(D.val_A,d,1,n_val_targets), ...
    'B',reshape(D.val_B1,r,1,n_val_targets));

O{1}.spectra = fit_spectra;
O{2}.spectra = reshape(V.spectra,r,1,n_val_targets);

for block = 1:2

    O{block}.moments = momentFeatures( ...
        reshape(O{block}.A,d,[]),settings);

end

% Recreate the actual augmented fitting objective.
X_aug = [F.history,F.history+noise,F.history-noise];

Y_aug = (repmat(F.A,1,1,3)-reshape(scales.mu,d,1,1)) ...
    ./reshape(scales.sigma,d,1,1);

T_aug = repmat( ...
    reshape(F.moments,settings.order,H,n_sequences),1,1,3);

block = ["Fitting";"Validation";"Fitting";"Validation"];

protocol = ["Observed one-step";"Observed one-step"; ...
    "Autonomous";"Autonomous"];

n_origins = [n_fit_targets;n_val_targets; ...
    n_sequences;length(origins)];

steps = [1;1;H;H];

first_target = [w+p+1;n_fit+1; ...
    fitting_origins(1)+1;origins(1)+1];

last_target = [n_fit;n_train; ...
    fitting_origins(end)+H;origins(end)+H];

target_pairs = n_origins.*steps;

coverage_table = table(block,protocol,n_origins,steps, ...
    first_target,last_target,target_pairs)

disp('Fitting rollout windows overlap, so target pairs repeat snapshots.');
disp('Flow errors below refer to reduced POD coefficients B.');

% Baselines for each dataset and protocol.
baseline_values = zeros(2,7);
one_baseline_values = zeros(2,4);
max_baseline_difference = 0;

for block = 1:2

    C = datasets{block};
    n = size(C.initial,2);

    last_A = scales.mu ...
        +scales.sigma.*C.history(end-d+1:end,:);

    frozen_A = repmat(reshape(last_A,d,1,n),1,H,1);
    frozen_B = advanceStates(frozen_A,C.initial);

    errors = matchedSpectrumErrors(frozen_A,C.spectra);

    metrics = commonMetrics( ...
        frozen_A,frozen_B,C,scales,settings,beta);

    persistent_B = repmat(reshape(C.initial,r,1,n),1,H,1);
    actual_B = advanceStates(C.A,C.initial);

    baseline_values(block,:) = [ ...
        metrics(1),rmsValue(errors),metrics(3),metrics(4), ...
        relativeB(persistent_B,C.B), ...
        relativeB(actual_B,C.B),metrics(5)];

    C = O{block};
    n = size(C.initial,2);

    previous_A = reshape(scales.mu ...
        +scales.sigma.*C.history(end-d+1:end,:),d,1,n);

    previous_B = advanceStates(previous_A,C.initial);
    errors = matchedSpectrumErrors(previous_A,C.spectra);

    metrics = commonMetrics( ...
        previous_A,previous_B,C,scales,settings,beta);

    one_baseline_values(block,:) = [ ...
        metrics(1),rmsValue(errors),metrics(3),metrics(4)];

end

row = old_baseline.steps == H;

max_baseline_difference = max(abs(baseline_values(2,1:2) ...
    -[old_baseline.frozen_operator_RMSE(row), ...
      old_baseline.frozen_spectrum_RMSE(row)]));

assert(max_baseline_difference < 1e-8);

block = ["Fitting";"Validation"];

autonomous_baseline_table = array2table(baseline_values, ...
    'VariableNames',{'operator_RMSE','spectrum_RMSE','moment_RMSE', ...
    'frozen_error_B','persistence_error_B','actual_operator_error_B', ...
    'frozen_data_loss'});

autonomous_baseline_table = addvars( ...
    autonomous_baseline_table,block,'Before',1)

one_step_baseline_table = array2table(one_baseline_values, ...
    'VariableNames',{'operator_RMSE','spectrum_RMSE', ...
    'moment_RMSE','error_B'});

method = repmat("Previous operator",2,1);

one_step_baseline_table = addvars( ...
    one_step_baseline_table,method,block,'Before',1)

objective_values = zeros(0,8);
curve_values = zeros(0,5);
one_values = zeros(0,7);
auto_values = zeros(0,7);

max_reproduction_difference = 0;
max_weight_difference = 0;

disp('Evaluating saved checkpoints. No training is performed.');

for c = 1:n_checkpoints
    for policy = 1:2
        for j = 1:n_seeds

            net = models{policy,j,c};
            before = weightValues(net);

            parts = fittingObjective( ...
                net,X_aug,Y_aug,T_aug,scales,settings, ...
                beta,l2,training_lengths(policy));

            objective_values(end+1,:) = [ ...
                policy,seeds(j),sample_iterations(c), ...
                actual_iterations(policy,j,c),parts];

            [fit_A,fit_B] = forecastShared(net,F,scales);
            old = saved_forecasts{policy,j,c};

            fm = commonMetrics( ...
                fit_A,fit_B,F,scales,settings,beta);

            vm = commonMetrics( ...
                old.operators,old.states,V,scales,settings,beta);

            curve_values(end+1,:) = [ ...
                policy,seeds(j),sample_iterations(c),fm(5),vm(5)];

            if c == n_checkpoints

                [check_A,check_B] = forecastShared(net,V,scales);

                max_reproduction_difference = max( ...
                    max_reproduction_difference, ...
                    max(relativeDifference(check_A,old.operators), ...
                        relativeDifference(check_B,old.states)));

                fit_errors = matchedSpectrumErrors(fit_A,F.spectra);

                auto_values(end+1,:) = [ ...
                    policy,seeds(j),1,fm(1), ...
                    rmsValue(fit_errors),fm(3),fm(4)];

                auto_values(end+1,:) = [ ...
                    policy,seeds(j),2,vm(1), ...
                    rmsValue(old.spectrum_errors),vm(3),vm(4)];

                for block = 1:2

                    C = O{block};

                    [A,B] = forecastShared(net,C,scales);
                    errors = matchedSpectrumErrors(A,C.spectra);

                    metrics = commonMetrics( ...
                        A,B,C,scales,settings,beta);

                    one_values(end+1,:) = [ ...
                        policy,seeds(j),block,metrics(1), ...
                        rmsValue(errors),metrics(3),metrics(4)];

                end
            end

            max_weight_difference = max( ...
                max_weight_difference, ...
                max(abs(weightValues(models{policy,j,c})-before)));

        end

        fprintf('Finished budget %d, %s, all seeds.\n', ...
            sample_iterations(c),training_names(policy));

    end
end

assert(max_reproduction_difference < 1e-9);
assert(max_weight_difference == 0);

training = training_names(objective_values(:,1));

objective_seed_table = array2table(objective_values(:,2:end), ...
    'VariableNames',{'seed','iteration_budget','actual_iteration', ...
    'total_objective','operator_loss','moment_loss','weight_penalty'});

objective_seed_table = addvars( ...
    objective_seed_table,training,'Before',1);

objective_summary = zeros(2,4);
curve_summary = zeros(0,5);

for policy = 1:2

    initial = objective_values( ...
        objective_values(:,1) == policy ...
        & objective_values(:,3) == sample_iterations(1),5);

    final = objective_values( ...
        objective_values(:,1) == policy ...
        & objective_values(:,3) == sample_iterations(end),5);

    objective_summary(policy,:) = [ ...
        mean(initial),mean(final), ...
        mean(final)/mean(initial),sum(final < initial)];

    for c = 1:n_checkpoints

        rows = curve_values(:,1) == policy ...
            & curve_values(:,3) == sample_iterations(c);

        curve_summary(end+1,:) = [ ...
            policy,sample_iterations(c), ...
            mean(curve_values(rows,4:5),1),sum(rows)];

    end
end

training = training_names;

objective_table = array2table(objective_summary, ...
    'VariableNames',{'initial_augmented_objective', ...
    'final_augmented_objective','final_over_initial','n_seeds_improved'});

objective_table = addvars(objective_table,training,'Before',1)

training = training_names(curve_summary(:,1));

curve_table = array2table(curve_summary(:,2:end), ...
    'VariableNames',{'iteration_budget','fit_autonomous_data_loss', ...
    'validation_autonomous_data_loss','n_seeds'});

curve_table = addvars(curve_table,training,'Before',1);

one_step_table = comparisonTable( ...
    one_values,training_names,[n_fit_targets,n_val_targets])

autonomous_table = comparisonTable( ...
    auto_values,training_names,[n_sequences,length(origins)])

max_reproduction_difference
max_weight_difference
max_baseline_difference

results_file = 'kolmogorov_flow_20_fit_validation_results.mat';

save(results_file,'source_file','models','actual_iterations', ...
    'sample_iterations','training_names','training_lengths','seeds', ...
    'r','w','p','n_fit','n_train','n_test','origins','fitting_origins', ...
    'scales','settings','beta','l2','noise','D','F','V','O', ...
    'coverage_table','objective_values','curve_values','one_values', ...
    'auto_values','objective_seed_table','objective_table','curve_table', ...
    'one_step_table','autonomous_table','autonomous_baseline_table', ...
    'one_step_baseline_table','max_reproduction_difference', ...
    'max_weight_difference','max_baseline_difference','-v7.3');

disp('Diagnostics saved. Creating MATLAB plots...');

figure

for policy = 1:2

    subplot(2,1,policy)

    rows = curve_table.training == training_names(policy);

    plot(sample_iterations, ...
        curve_table.fit_autonomous_data_loss(rows),'o-')

    hold on

    plot(sample_iterations, ...
        curve_table.validation_autonomous_data_loss(rows),'s-')

    hold off

    xlabel('Iteration budget')
    ylabel('Operator + moment data loss')
    title(training_names(policy))

    legend('Fitting: autonomous 20','Validation: autonomous 20', ...
        'Location','best')

end

figure

hold on

for policy = 1:2

    initial = objective_table.initial_augmented_objective(policy);
    means = zeros(size(sample_iterations));

    for c = 1:n_checkpoints

        rows = objective_values(:,1) == policy ...
            & objective_values(:,3) == sample_iterations(c);

        means(c) = mean(objective_values(rows,5))/initial;

    end

    plot(sample_iterations,means,'o-')

end

hold off

xlabel('Iteration budget')
ylabel('Fitting objective / initial objective')
title('Actual augmented fitting objective, using each training protocol')
legend(training_names,'Location','best')

disp('Code 20 finished. Saved-model diagnostics only.');
disp('No retraining, model selection, or test evaluation was performed.');
disp('Full-spectrum fitting comparisons are reported at the final budget.');
disp('error_B measures reduced-flow error, not full-field error_Q.');


function F = comparisonTable(values,names,counts)

    numbers = zeros(4,6);
    training = strings(4,1);
    block = strings(4,1);
    blocks = ["Fitting";"Validation"];

    for policy = 1:2
        for b = 1:2

            row = (policy-1)*2+b;

            current = values( ...
                values(:,1) == policy & values(:,3) == b,4:7);

            spread = Inf;

            if all(isfinite(current(:,4)))
                spread = std(current(:,4));
            end

            numbers(row,:) = [counts(b),mean(current,1),spread];
            training(row) = names(policy);
            block(row) = blocks(b);

        end
    end

    F = array2table(numbers, ...
        'VariableNames',{'n_forecasts','operator_RMSE', ...
        'spectrum_RMSE','moment_RMSE','error_B','std_error_B'});

    F = addvars(F,training,block,'Before',1);

end


function parts = fittingObjective( ...
    net,history,Y,T,scales,settings,beta,l2,block_length)

    d = length(scales.mu);
    H = size(Y,2);
    n = size(history,2);

    observed = history;
    operator_loss = 0;
    moment_loss = 0;
    penalty = 0;

    for k = 1:height(net.Learnables)

        if strcmp(net.Learnables.Parameter{k},'Weights')

            W = double(extractdata(net.Learnables.Value{k}));
            penalty = penalty+0.5*l2*sum(W.^2,'all');

        end
    end

    for h = 1:H

        [A,next_Z] = predictShared(net,history,scales);

        target = reshape(Y(:,h,:),d,n);
        target_moments = reshape(T(:,h,:),settings.order,n);

        operator_loss = operator_loss ...
            +mean(((next_Z-target)./scales.delta).^2,'all')/H;

        moments = momentFeatures(A,settings);

        moment_loss = moment_loss+mean( ...
            ((moments-target_moments)./settings.error_scale).^2,'all')/H;

        observed = [observed(d+1:end,:);target];

        if mod(h,block_length) == 0 && h < H

            history = observed;

        else

            history = [history(d+1:end,:);next_Z];

        end
    end

    total = operator_loss+beta*moment_loss+penalty;

    parts = [total,operator_loss,moment_loss,penalty];
    parts(~isfinite(parts)) = Inf;

end


function metrics = commonMetrics(A,B,C,scales,settings,beta)

    difference = A-C.A;

    scaled = difference ...
        ./reshape(scales.sigma.*scales.delta,[],1,1);

    moments = momentFeatures(reshape(A,size(A,1),[]),settings);
    moment_errors = (moments-C.moments)./settings.error_scale;

    op = rmsValue(difference);
    scaled_op = rmsValue(scaled);
    moment = rmsValue(moment_errors);

    metrics = [op,scaled_op,moment,relativeB(B,C.B), ...
        scaled_op^2+beta*moment^2];

end


function value = relativeB(B,truth)

    if any(~isfinite(B(:)))

        value = Inf;

    else

        value = norm(B(:)-truth(:))/norm(truth(:));

    end

end


function states = advanceStates(operators,state)

    r = size(state,1);
    n = size(state,2);
    H = size(operators,2);

    states = NaN(r,H,n);

    for h = 1:H

        state = applyOperators( ...
            reshape(operators(:,h,:),r*r,n),state);

        states(:,h,:) = reshape(state,r,1,n);

    end
end


function value = relativeDifference(current,previous)

    assert(isequal(size(current),size(previous)));

    if any(isfinite(current(:)) ~= isfinite(previous(:)))

        value = Inf;
        return

    end

    finite = isfinite(current) & isfinite(previous);

    value = norm(current(finite)-previous(finite)) ...
        /max(1,norm(previous(finite)));

end


function moments = momentFeatures(A,settings)

    if isa(A,'dlarray')
        A = stripdims(A);
    end

    r = settings.r;

    M = (reshape(A,r,r,[])-eye(r))/settings.matrix_scale;

    power = M;
    flat = reshape(power,r*r,[]);

    moments = sum(flat(1:r+1:r*r,:),1)/r;

    for k = 2:settings.order

        power = pagemtimes(power,M);
        flat = reshape(power,r*r,[]);

        moments = [moments;sum(flat(1:r+1:r*r,:),1)/r];

    end
end


function values = weightValues(net)

    values = zeros(0,1);

    for k = 1:height(net.Learnables)

        current = double(extractdata(net.Learnables.Value{k}));
        values = [values;current(:)];

    end
end


function next_Z = nextNormalized(net,history,delta)

    d = length(delta);

    features = dlarray(entryFeatures(history,delta),"CB");
    changes = reshape(stripdims(forward(net,features)),d,[]);

    next_Z = history(end-d+1:end,:)+delta.*changes;

end


function features = entryFeatures(history,delta)

    d = length(delta);
    p = size(history,1)/d;

    changes = (history(d+1:end,:)-history(1:end-d,:)) ...
        ./repmat(delta,p-1,1);

    grouped = [history(end-d+1:end,:);changes];

    features = reshape( ...
        permute(reshape(grouped,d,p,[]),[2 1 3]),p,[]);

end


function [A,next_Z] = predictShared(net,history,scales)

    next_Z = double(extractdata( ...
        nextNormalized(net,dlarray(history),scales.delta)));

    A = scales.mu+scales.sigma.*next_Z;

end


function [operators,states] = forecastShared(net,V,scales)

    history = V.history;
    state = V.initial;

    d = length(scales.mu);
    r = size(state,1);
    n = size(state,2);
    H = size(V.A,2);

    operators = NaN(d,H,n);
    states = NaN(r,H,n);

    for h = 1:H

        [A,next_Z] = predictShared(net,history,scales);

        if any(~isfinite(A(:)))
            return
        end

        operators(:,h,:) = reshape(A,d,1,n);

        state = applyOperators(A,state);
        states(:,h,:) = reshape(state,r,1,n);

        history = [history(d+1:end,:);next_Z];

    end
end


function states = applyOperators(A,previous)

    if isa(A,'dlarray')

        A = stripdims(A);
        previous = stripdims(previous);

    end

    r = size(previous,1);

    states = reshape(sum(reshape(A,r,r,[]) ...
        .*reshape(previous,1,r,[]),2),r,[]);

end


function spectra = operatorSpectra(operators)

    r = round(sqrt(size(operators,1)));
    flat = reshape(operators,r*r,[]);

    spectra = complex(zeros(r,size(flat,2)));

    for k = 1:size(flat,2)
        spectra(:,k) = eig(reshape(flat(:,k),r,r));
    end

    spectra = reshape(spectra,r,size(operators,2),size(operators,3));

end


function errors = matchedSpectrumErrors(operators,reference)

    r = size(reference,1);

    flat = reshape(operators,r*r,[]);
    truth = reshape(reference,r,[]);

    errors = Inf(size(truth));

    for k = 1:size(flat,2)

        if any(~isfinite(flat(:,k)))
            continue
        end

        prediction = eig(reshape(flat(:,k),r,r));
        target = truth(:,k);

        if any(~isfinite(prediction))
            continue
        end

        scale = max([1;abs(prediction);abs(target)]);

        cost = abs(target/scale-prediction.'/scale).^2;
        assignment = minimumAssignment(cost);

        errors(:,k) = scale*abs( ...
            prediction(assignment)/scale-target/scale);

    end

    errors = reshape(errors,size(reference));

end


function value = rmsValue(values)

    if any(~isfinite(values(:)))

        value = Inf;

    else

        value = norm(values(:))/sqrt(numel(values));

    end

end


function assignment = minimumAssignment(cost)

    % Minimum-cost one-to-one assignment.
    % Index 1 is a dummy column.

    n = size(cost,1);

    assert(size(cost,2) == n && all(isfinite(cost(:))));

    u = zeros(n+1,1);
    v = zeros(n+1,1);
    matching = zeros(n+1,1);
    way = zeros(n+1,1);

    for row = 1:n

        matching(1) = row;
        column = 1;

        minimum = Inf(n+1,1);
        used = false(n+1,1);

        while true

            used(column) = true;
            current_row = matching(column);

            delta = Inf;
            next_column = 0;

            for j = 2:n+1

                if ~used(j)

                    value = cost(current_row,j-1)-u(current_row+1)-v(j);

                    if value < minimum(j)

                        minimum(j) = value;
                        way(j) = column;

                    end

                    if minimum(j) < delta

                        delta = minimum(j);
                        next_column = j;

                    end
                end
            end

            for j = 1:n+1

                if used(j)

                    u(matching(j)+1) = u(matching(j)+1)+delta;
                    v(j) = v(j)-delta;

                else

                    minimum(j) = minimum(j)-delta;

                end
            end

            column = next_column;

            if matching(column) == 0
                break
            end

        end

        while column ~= 1

            previous_column = way(column);
            matching(column) = matching(previous_column);
            column = previous_column;

        end
    end

    assignment = zeros(n,1);

    for j = 2:n+1
        assignment(matching(j)) = j-1;
    end

end