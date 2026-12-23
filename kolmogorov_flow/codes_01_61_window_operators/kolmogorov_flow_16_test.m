clear; clc; close all;

model_file = 'kolmogorov_flow_15_shared_rollout_results.mat';
basis_file = 'kolmogorov_flow_04_nn_results.mat';

assert(isfile(model_file) && isfile(basis_file), ...
    'Run Kolmogorov Codes 4 and 15 first.');

% Fix evaluation choices before reading test observations.
checkpoint_budget = 80;
primary_method = "One-step";
horizons = [1 5 10 20];
H = max(horizons);

S = load(model_file,'models','actual_iterations','solver_status', ...
    'sample_iterations','training_names','seeds','scales', ...
    'r','w','p','width','n_fit','n_train','n_test','dt', ...
    'previously_explored_record','V','forecasts');

G = load(basis_file,'P','A','B','scales','r','w', ...
    'n_fit','n_train','n_test','snapshot_file');

checkpoint = find(S.sample_iterations == checkpoint_budget);
assert(isscalar(checkpoint));

models = S.models(:,:,checkpoint);
actual_iterations = S.actual_iterations(:,:,checkpoint);
solver_status = S.solver_status(:,:,checkpoint);
validation_forecasts = S.forecasts(:,:,checkpoint);
validation = S.V;

training_names = S.training_names;
seeds = S.seeds;
scales = S.scales;
r = S.r;
w = S.w;
p = S.p;
width = S.width;
n_fit = S.n_fit;
n_train = S.n_train;
n_test = S.n_test;
dt = S.dt;
previously_explored_record = S.previously_explored_record;

P = G.P;
snapshot_file = G.snapshot_file;
n_total = n_train+n_test;
d = r*r;
n_seeds = length(seeds);
n_horizons = length(horizons);

assert(isequal(training_names,["One-step";"Recursive-5"]));
assert(G.r == r && G.w == w && size(P,2) == r);
assert(G.n_fit == n_fit && G.n_train == n_train && G.n_test == n_test);
assert(isequaln(scales,G.scales));
assert(size(G.B,2) == n_train && size(G.A,2) == n_train-w);
assert(norm(P'*P-eye(r),'fro') < 1e-9);

primary_index = find(training_names == primary_method);
assert(isscalar(primary_index));

test_targets = n_train+1:n_total;
rolling_origins = test_targets-1;
autonomous_origins = n_train:H:n_total-H;
shown_targets = test_targets([1,ceil(n_test/2),end]);

assert(~isempty(autonomous_origins));
assert(all(autonomous_origins+H <= n_total));

% Reproduce the saved validation forecasts before evaluating test data.
weights_before = cell(2,n_seeds);
max_validation_reproduction_difference = 0;

for policy = 1:2
    for j = 1:n_seeds

        assert(~isempty(models{policy,j}));
        weights_before{policy,j} = weightValues(models{policy,j});
        assert(numel(weights_before{policy,j}) == 57);

        [check_A,check_B] = forecastShared( ...
            models{policy,j},validation,scales);

        old = validation_forecasts{policy,j};

        max_validation_reproduction_difference = max( ...
            max_validation_reproduction_difference, ...
            max(relativeDifference(check_A,old.operators), ...
                relativeDifference(check_B,old.states)));

    end
end

assert(max_validation_reproduction_difference < 1e-9);
clear S validation validation_forecasts check_A check_B old

protocol = ["Rolling one-step";"Autonomous blocks"];
n_origins = [length(rolling_origins);length(autonomous_origins)];
steps = [1;H];
first_target = [test_targets(1);autonomous_origins(1)+1];
last_target = [test_targets(end);autonomous_origins(end)+H];
n_scored_frames = [n_test;length(autonomous_origins)*H];

protocol_table = table(protocol,n_origins,steps, ...
    first_target,last_target,n_scored_frames)

if previously_explored_record
    disp('This designated test block belongs to a previously explored record.');
end

disp('The checkpoint, methods, spatial basis, and scales are fixed.');

% Read the test snapshots and their initial observed snapshot.
M = matfile(snapshot_file);
reader_fields = M.reader_fields;
snapshot_indices = M.snapshot_indices;

assert(isequal(reader_fields,[1 3]));
assert(length(snapshot_indices) == n_total);

Q_test = M.Q(:,n_train:n_total);
clear M

assert(size(Q_test,1) == size(P,1) && all(isfinite(Q_test(:))));

B_test = P'*Q_test;

overlap_coefficient_difference = norm( ...
    B_test(:,1)-G.B(:,n_train))/max(1,norm(G.B(:,n_train)));

assert(overlap_coefficient_difference < 1e-10);

B = [G.B,B_test(:,2:end)];
A = [G.A,zeros(d,n_test)];

window_condition = zeros(1,n_test);
difference = zeros(1,n_test);

disp('Extracting test operators with the existing fixed basis...');

for j = 1:n_test

    target = test_targets(j);
    k = target-w;

    X = B(:,k:k+w-1);
    Y = B(:,k+1:k+w);

    [Uk,Sk,Vk] = svd(X,'econ');

    assert(Sk(r,r) > max(size(X))*eps(Sk(1,1)), ...
        'Insufficient DMD window rank at target snapshot %d.',target);

    Atilde = Uk'*Y*Vk/Sk;
    current_A = Uk*Atilde*Uk';

    A(:,k) = current_A(:);
    window_condition(j) = Sk(1,1)/Sk(r,r);
    difference(j) = norm(current_A-Y/X,'fro');

end

max_test_window_condition = max(window_condition)
max_difference = max(difference)

% Keep the original fitting normalization.
Z = (A-scales.mu)./scales.sigma;

rolling = makeProtocol(rolling_origins,1,Z,A, ...
    B_test,Q_test,P,n_train,w,p);

autonomous = makeProtocol(autonomous_origins,H,Z,A, ...
    B_test,Q_test,P,n_train,w,p);

rolling_spectra = operatorSpectra(rolling.A);
autonomous_spectra = operatorSpectra(autonomous.A);

% Rolling baseline: use the latest observed operator.
previous_A = reshape(A(:,rolling_origins-w),d,1,n_test);
previous_B = advanceStates(previous_A,rolling.initial);

previous_spectrum_errors = matchedSpectrumErrors( ...
    previous_A,rolling_spectra);

previous_metrics = scoreAtH(previous_A,previous_B, ...
    previous_spectrum_errors,rolling,1);

rolling_persistence = sqrt(sum(rolling.persistence_energy,'all') ...
    /sum(rolling.field_energy,'all'));

% Future operators are used only for this labeled diagnostic.
actual_rolling_B = advanceStates(rolling.A,rolling.initial);

actual_rolling_metrics = [0,0,fieldError( ...
    actual_rolling_B,rolling,rolling.unresolved_energy,1)];

method = ["Previous operator";"Field persistence"; ...
    "Actual operators (diagnostic)"];

rolling_baseline_table = array2table( ...
    [previous_metrics;NaN,NaN,rolling_persistence;actual_rolling_metrics], ...
    'VariableNames',{'operator_RMSE','spectrum_RMSE','field_error_Q'});

rolling_baseline_table = addvars( ...
    rolling_baseline_table,method,'Before',1)

% Autonomous baseline: freeze the operator within each forecast block.
n_auto = length(autonomous_origins);

frozen_A = repmat( ...
    reshape(A(:,autonomous_origins-w),d,1,n_auto),1,H,1);

frozen_B = advanceStates(frozen_A,autonomous.initial);

frozen_spectrum_errors = matchedSpectrumErrors( ...
    frozen_A,autonomous_spectra);

actual_autonomous_B = advanceStates(autonomous.A,autonomous.initial);

baseline_values = zeros(n_horizons,8);

for h = 1:n_horizons

    lead = horizons(h);

    frozen_metrics = scoreAtH(frozen_A,frozen_B, ...
        frozen_spectrum_errors,autonomous,lead);

    persistence = sqrt( ...
        sum(autonomous.persistence_energy(:,1:lead,:),'all') ...
        /sum(autonomous.field_energy(:,1:lead,:),'all'));

    diagnostic = fieldError(actual_autonomous_B, ...
        autonomous,autonomous.unresolved_energy,lead);

    baseline_values(h,:) = [lead,n_auto,frozen_metrics, ...
        persistence,diagnostic,n_auto*lead];

end

autonomous_baseline_table = array2table(baseline_values, ...
    'VariableNames',{'steps','n_origins','frozen_operator_RMSE', ...
    'frozen_spectrum_RMSE','frozen_field_error_Q', ...
    'persistence_error_Q','actual_operator_error_Q','n_scored_frames'})

clear Q_test G B

rolling_forecasts = cell(2,n_seeds);
autonomous_forecasts = cell(2,n_seeds);

rolling_values = zeros(0,6);
autonomous_values = zeros(0,6);

spectrum_curves = zeros(2,n_seeds,n_test);
field_curves = zeros(2,n_seeds,n_test);

max_first_step_difference = 0;

disp('Evaluating the fixed models on the designated test block...');

for policy = 1:2
    for j = 1:n_seeds

        net = models{policy,j};

        % Observed history is available before each rolling prediction.
        [rolling_A,rolling_B] = forecastShared(net,rolling,scales);

        rolling_errors = matchedSpectrumErrors(rolling_A,rolling_spectra);

        metrics = scoreAtH(rolling_A,rolling_B, ...
            rolling_errors,rolling,1);

        rolling_values(end+1,:) = [policy,seeds(j), ...
            actual_iterations(policy,j),metrics];

        rolling_forecasts{policy,j} = struct( ...
            'operators',rolling_A,'states',rolling_B, ...
            'spectrum_errors',rolling_errors);

        spectrum_curves(policy,j,:) = reshape( ...
            sqrt(mean(rolling_errors.^2,1)),1,1,n_test);

        error_energy = sum((rolling_B-rolling.B).^2,1) ...
            +rolling.unresolved_energy;

        field_curves(policy,j,:) = reshape( ...
            sqrt(error_energy./rolling.field_energy),1,1,n_test);

        % Autonomous forecasts receive no observations after their origins.
        [autonomous_A,autonomous_B] = ...
            forecastShared(net,autonomous,scales);

        autonomous_errors = matchedSpectrumErrors( ...
            autonomous_A,autonomous_spectra);

        autonomous_forecasts{policy,j} = struct( ...
            'operators',autonomous_A,'states',autonomous_B, ...
            'spectrum_errors',autonomous_errors);

        for h = 1:n_horizons

            lead = horizons(h);

            metrics = scoreAtH(autonomous_A,autonomous_B, ...
                autonomous_errors,autonomous,lead);

            autonomous_values(end+1,:) = ...
                [policy,seeds(j),lead,metrics];

        end

        % Matching origins must give the same first prediction.
        for q = 1:n_auto

            index = find(rolling_origins == autonomous_origins(q));
            assert(isscalar(index));

            max_first_step_difference = max( ...
                max_first_step_difference, ...
                max(relativeDifference(autonomous_A(:,1,q), ...
                    rolling_A(:,1,index)), ...
                relativeDifference(autonomous_B(:,1,q), ...
                    rolling_B(:,1,index))));

        end

        fprintf('Finished %s, seed %d.\n',training_names(policy),seeds(j));

    end
end

max_model_weight_difference = 0;

for policy = 1:2
    for j = 1:n_seeds

        max_model_weight_difference = max( ...
            max_model_weight_difference, ...
            max(abs(weightValues(models{policy,j}) ...
                -weights_before{policy,j})));

    end
end

assert(max_model_weight_difference == 0);
assert(max_first_step_difference < 1e-9);

training = training_names(rolling_values(:,1));

rolling_seed_table = array2table(rolling_values(:,2:end), ...
    'VariableNames',{'seed','actual_iteration','operator_RMSE', ...
    'spectrum_RMSE','field_error_Q'});

rolling_seed_table = addvars(rolling_seed_table,training,'Before',1);

training = training_names(autonomous_values(:,1));

autonomous_seed_table = array2table(autonomous_values(:,2:end), ...
    'VariableNames',{'seed','steps','operator_RMSE', ...
    'spectrum_RMSE','field_error_Q'});

autonomous_seed_table = addvars(autonomous_seed_table,training,'Before',1);

rolling_summary = zeros(2,8);
autonomous_summary = zeros(2*n_horizons,9);

for policy = 1:2

    values = rolling_values(rolling_values(:,1) == policy,4:6);

    rolling_summary(policy,:) = summarize( ...
        values,previous_metrics,rolling_persistence);

    for h = 1:n_horizons

        selected = autonomous_values(:,1) == policy ...
            & autonomous_values(:,3) == horizons(h);

        values = autonomous_values(selected,4:6);
        row = (policy-1)*n_horizons+h;

        autonomous_summary(row,:) = [horizons(h),summarize( ...
            values,baseline_values(h,3:5),baseline_values(h,6))];

    end
end

training = training_names;

rolling_summary_table = array2table(rolling_summary, ...
    'VariableNames',{'n_seeds','operator_RMSE','spectrum_RMSE', ...
    'std_spectrum_RMSE','field_error_Q','std_field_error_Q', ...
    'n_better_both','n_better_persistence'});

rolling_summary_table = addvars(rolling_summary_table,training,'Before',1)

training = repelem(training_names,n_horizons);

autonomous_horizon_table = array2table(autonomous_summary, ...
    'VariableNames',{'steps','n_seeds','operator_RMSE','spectrum_RMSE', ...
    'std_spectrum_RMSE','field_error_Q','std_field_error_Q', ...
    'n_better_both','n_better_persistence'});

autonomous_horizon_table = addvars( ...
    autonomous_horizon_table,training,'Before',1)

max_validation_reproduction_difference
max_first_step_difference
max_model_weight_difference
overlap_coefficient_difference

results_file = 'kolmogorov_flow_16_test_results.mat';

save(results_file,'model_file','basis_file','snapshot_file', ...
    'checkpoint_budget','primary_method','models','actual_iterations', ...
    'solver_status','training_names','seeds','scales','P','r','w','p', ...
    'width','n_fit','n_train','n_test','n_total','dt', ...
    'previously_explored_record','reader_fields','snapshot_indices', ...
    'test_targets','rolling_origins','autonomous_origins','H','horizons', ...
    'shown_targets','protocol_table','A','rolling','autonomous', ...
    'rolling_spectra','autonomous_spectra','rolling_forecasts', ...
    'autonomous_forecasts','rolling_seed_table','autonomous_seed_table', ...
    'rolling_baseline_table','autonomous_baseline_table', ...
    'rolling_summary_table','autonomous_horizon_table', ...
    'spectrum_curves','field_curves','previous_spectrum_errors', ...
    'previous_B','window_condition','difference','max_difference', ...
    'max_test_window_condition','max_validation_reproduction_difference', ...
    'max_first_step_difference','max_model_weight_difference', ...
    'overlap_coefficient_difference','weights_before','-v7.3');

disp('Test results saved. Creating MATLAB plots...');

figure

subplot(2,1,1)
hold on
for policy = 1:2
    plot(test_targets,reshape(mean(spectrum_curves(policy,:,:),2),1,[]))
end
plot(test_targets,reshape(sqrt(mean(previous_spectrum_errors.^2,1)),1,[]),'k--')
hold off
xlabel('Target snapshot')
ylabel('Spectrum RMSE')
title('Rolling one-step: mean per-snapshot errors over seeds')
legend([training_names;"Previous operator"],'Location','best')

subplot(2,1,2)
hold on
for policy = 1:2
    plot(test_targets,reshape(mean(field_curves(policy,:,:),2),1,[]))
end
previous_energy = sum((previous_B-rolling.B).^2,1) ...
    +rolling.unresolved_energy;
plot(test_targets,reshape(sqrt(previous_energy./rolling.field_energy),1,[]),'k--')
plot(test_targets,reshape(sqrt(rolling.persistence_energy ...
    ./rolling.field_energy),1,[]),'k:')
hold off
xlabel('Target snapshot')
ylabel('Relative field error')
legend([training_names;"Previous operator";"Field persistence"], ...
    'Location','best')

figure

theta = linspace(0,2*pi,200);
example = rolling_forecasts{primary_index,1};

for q = 1:length(shown_targets)

    index = find(test_targets == shown_targets(q));
    truth = rolling_spectra(:,1,index);
    previous = eig(reshape(previous_A(:,1,index),r,r));

    predicted_operator = example.operators(:,1,index);
    prediction = complex(NaN(r,1));

    if all(isfinite(predicted_operator))
        prediction = eig(reshape(predicted_operator,r,r));
    end

    subplot(1,3,q)
    plot(cos(theta),sin(theta),'k:')
    hold on
    plot(real(truth),imag(truth),'ko')
    plot(real(previous),imag(previous),'b+')
    plot(real(prediction),imag(prediction),'rx')
    hold off
    axis equal
    xlabel('Real part')
    ylabel('Imaginary part')
    title(sprintf('Snapshot %d',shown_targets(q)))

    if q == 1
        legend('Unit circle','Actual','Previous operator', ...
            sprintf('NN seed %d',seeds(1)),'Location','best')
    end

end

figure

for metric = 1:2

    subplot(2,1,metric)
    hold on

    for policy = 1:2

        rows = autonomous_horizon_table.training == training_names(policy);

        if metric == 1
            values = autonomous_horizon_table.spectrum_RMSE(rows);
        else
            values = autonomous_horizon_table.field_error_Q(rows);
        end

        plot(horizons,values,'o-')

    end

    if metric == 1
        plot(horizons,autonomous_baseline_table.frozen_spectrum_RMSE,'k--')
        ylabel('Spectrum RMSE')
        title('Autonomous test blocks')
        legend([training_names;"Frozen DMD"],'Location','best')
    else
        plot(horizons,autonomous_baseline_table.frozen_field_error_Q,'k--')
        plot(horizons,autonomous_baseline_table.persistence_error_Q,'k:')
        ylabel('Relative field error')
        legend([training_names;"Frozen DMD";"Field persistence"], ...
            'Location','best')
    end

    hold off
    xlabel('Forecast steps')

end

disp('Code 16 finished. Fixed-model test evaluation.');
disp('Rolling one-step uses newly observed history before each target.');
disp('Autonomous forecasts receive no observations after their origins.');
disp('No model, rank, window, or normalization was selected using test errors.');


function V = makeProtocol(origins,H,Z,A,B_test,Q,P,n_train,w,p)

    r = size(P,2);
    d = r*r;
    n = length(origins);

    V.history = zeros(d*p,n);
    V.initial = zeros(r,n);
    V.A = zeros(d,H,n);
    V.B = zeros(r,H,n);
    V.field_energy = zeros(1,H,n);
    V.persistence_energy = zeros(1,H,n);
    V.unresolved_energy = zeros(1,H,n);
    V.origins = origins;
    V.target_snapshots = origins(:)'+(1:H)';

    for q = 1:n

        origin = origins(q);
        latest = origin-w;
        lags = latest-p+1:latest;
        column = origin-n_train+1;

        assert(lags(1) >= 1 && w+lags(end) == origin);
        assert(column >= 1 && column+H <= size(Q,2));

        history = Z(:,lags);
        V.history(:,q) = history(:);
        V.initial(:,q) = B_test(:,column);

        V.A(:,:,q) = A(:,latest+(1:H));
        V.B(:,:,q) = B_test(:,column+(1:H));

        future_Q = Q(:,column+(1:H));
        change = future_Q-Q(:,column);

        unresolved = change-P*(V.B(:,:,q)-V.initial(:,q));

        V.field_energy(1,:,q) = sum(future_Q.^2,1);
        V.persistence_energy(1,:,q) = sum(change.^2,1);
        V.unresolved_energy(1,:,q) = sum(unresolved.^2,1);

    end
end


function states = advanceStates(operators,state)

    r = size(state,1);
    n = size(state,2);
    H = size(operators,2);
    states = NaN(r,H,n);

    for h = 1:H
        state = applyOperators(reshape(operators(:,h,:),r*r,n),state);
        states(:,h,:) = reshape(state,r,1,n);
    end
end


function metrics = scoreAtH(operators,states,spectrum_errors,V,steps)

    metrics = [rmsValue(operators(:,1:steps,:)-V.A(:,1:steps,:)), ...
        rmsValue(spectrum_errors(:,1:steps,:)), ...
        fieldError(states,V,V.unresolved_energy,steps)];

end


function values = summarize(metrics,baseline,persistence)

    spread_spectrum = Inf;
    spread_field = Inf;

    if all(isfinite(metrics(:,2)))
        spread_spectrum = std(metrics(:,2));
    end

    if all(isfinite(metrics(:,3)))
        spread_field = std(metrics(:,3));
    end

    both = metrics(:,2) < baseline(2)-1e-10 ...
        & metrics(:,3) < baseline(3)-1e-10;

    values = [size(metrics,1),mean(metrics(:,1:2),1),spread_spectrum, ...
        mean(metrics(:,3)),spread_field,sum(both), ...
        sum(metrics(:,3) < persistence-1e-10)];

end


function values = weightValues(net)

    values = zeros(0,1);

    for k = 1:height(net.Learnables)
        current = double(extractdata(net.Learnables.Value{k}));
        values = [values;current(:)];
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


function value = fieldError(states,V,unresolved,steps)

    difference = states(:,1:steps,:)-V.B(:,1:steps,:);

    if any(~isfinite(difference(:)))
        value = Inf;
        return
    end

    value = sqrt((sum(difference.^2,'all') ...
        +sum(unresolved(:,1:steps,:),'all')) ...
        /sum(V.field_energy(:,1:steps,:),'all'));

    if ~isfinite(value)
        value = Inf;
    end
end


function value = rmsValue(values)

    if any(~isfinite(values(:)))
        value = Inf;
    else
        value = norm(values(:))/sqrt(numel(values));
    end
end


function value = scalarValue(value)

    if isa(value,'dlarray')
        value = extractdata(value);
    end

    value = double(value);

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