clear; clc; close all;

source_file = 'kolmogorov_flow_15_shared_rollout_results.mat';
assert(isfile(source_file),'Run Kolmogorov Code 15 first.');

S = load(source_file,'D','V','scales','noise','r','w','p','width', ...
    'seeds','l2','n_fit','n_train','n_test','dt','origins', ...
    'unresolved_energy','baseline_table','models','forecasts', ...
    'actual_iterations','solver_status','sample_iterations', ...
    'training_names','sequence_length','previously_explored_record');

assert(isequal(S.training_names,["One-step";"Recursive-5"]));

D = S.D;
V = S.V;
scales = S.scales;

r = S.r;
w = S.w;
p = S.p;
width = S.width;
seeds = S.seeds;
l2 = S.l2;

n_fit = S.n_fit;
n_train = S.n_train;
n_test = S.n_test;
dt = S.dt;

origins = S.origins;
unresolved_energy = S.unresolved_energy;
baseline_table = S.baseline_table;
previously_explored_record = S.previously_explored_record;

sample_iterations = S.sample_iterations;
sequence_length = S.sequence_length;
horizons = [1 5 10 20];
training_names = ["Operator only";"Operator + moments"];

zero_index = find(sample_iterations == 0);
assert(isscalar(zero_index));

initial_models = S.models(1,:,zero_index);

% Reuse the matched Recursive-5 control from Code 15.
control_models = S.models(2,:,:);
control_forecasts = S.forecasts(2,:,:);
control_iterations = S.actual_iterations(2,:,:);
control_status = S.solver_status(2,:,:);

d = r*r;
H = size(V.A,2);
n_seeds = length(seeds);
n_checkpoints = length(sample_iterations);
n_horizons = length(horizons);
n_sequences = size(D.fit_A,2)-sequence_length+1;

assert(sequence_length == 5 && p == 5 && width == 8);
assert(H == max(horizons) && sample_iterations(end) == 80);
assert(all(origins(:)+H <= n_train));
assert(size(D.fit_A,2) == n_fit-w-p);

% Same fitting windows and perturbations as Code 15.
clean_history = D.fit_X(:,1:n_sequences);
noise = S.noise(:,1:n_sequences);

X_aug = [clean_history, ...
         clean_history+noise, ...
         clean_history-noise];

Z_targets = (D.fit_A-scales.mu)./scales.sigma;
target_windows = zeros(d,3*n_sequences,sequence_length);

for step = 1:sequence_length

    columns = step:step+n_sequences-1;

    target_windows(:,:,step) = repmat( ...
        Z_targets(:,columns),1,3);

end

fitting_origin_snapshots = w+p+(0:n_sequences-1);

last_fitting_target_snapshot = ...
    fitting_origin_snapshots(end)+sequence_length;

assert(last_fitting_target_snapshot == n_fit);

% Recover the fitting operator prefix to set spectral scales.
first_history = reshape(D.fit_X(:,1),d,p);

fit_A = [scales.mu+scales.sigma.*first_history,D.fit_A];

assert(size(fit_A,2) == n_fit-w);

moment_settings.order = 4;
moment_settings.r = r;

centered_fit = fit_A-reshape(eye(r),d,1);

moment_settings.matrix_scale = max( ...
    sqrt(mean(sum(centered_fit.^2,1))/r),1e-6);

fit_moments = momentFeatures(fit_A,moment_settings);
moment_changes = diff(fit_moments,1,2);

moment_settings.error_scale = max( ...
    sqrt(mean(moment_changes.^2,2)), ...
    1e-6*max(1,max(abs(fit_moments),[],2)));

target_moments = momentFeatures(D.fit_A,moment_settings);

moment_windows = zeros( ...
    moment_settings.order,3*n_sequences,sequence_length);

for step = 1:sequence_length

    columns = step:step+n_sequences-1;

    moment_windows(:,:,step) = repmat( ...
        target_moments(:,columns),1,3);

end

% Check the trace/eigenvalue identity on fitting operators.
moment_identity_difference = 0;

for k = [1,size(fit_A,2)]

    lambda = eig(reshape(fit_A(:,k),r,r));
    z = (lambda-1)/moment_settings.matrix_scale;

    reference = zeros(moment_settings.order,1);

    for power = 1:moment_settings.order
        reference(power) = real(mean(z.^power));
    end

    moment_identity_difference = max( ...
        moment_identity_difference, ...
        norm(reference-fit_moments(:,k))/max(1,norm(reference)));

end

assert(moment_identity_difference < 1e-8);

% Check derivatives through the new moment calculation.
probe = fit_A(:,ceil(size(fit_A,2)/2));

direction = sin((1:d)');
direction = direction/norm(direction);

probe_step = 1e-6*max(1,norm(probe));

[~,probe_gradient] = dlfeval( ...
    @momentProbe,dlarray(probe),moment_settings);

plus = momentFeatures( ...
    probe+probe_step*direction,moment_settings) ...
    ./moment_settings.error_scale;

minus = momentFeatures( ...
    probe-probe_step*direction,moment_settings) ...
    ./moment_settings.error_scale;

finite_difference = ...
    (mean(plus.^2,'all')-mean(minus.^2,'all'))/(2*probe_step);

automatic_derivative = sum( ...
    double(extractdata(probe_gradient)).*direction);

moment_gradient_relative_error = ...
    abs(finite_difference-automatic_derivative) ...
    /max([1,abs(finite_difference),abs(automatic_derivative)]);

assert(moment_gradient_relative_error < 1e-3);

dlHistory = dlarray(X_aug);
dlTargets = dlarray(target_windows);
dlMoments = dlarray(moment_windows);

% Balance initial loss magnitudes using fitting data only.
[op0,moment0] = dlfeval(@rolloutParts,initial_models{1}, ...
    dlHistory,dlTargets,dlMoments,scales,moment_settings);

initial_operator_loss = scalarValue(op0);
initial_moment_loss = scalarValue(moment0);

moment_weight = initial_operator_loss/max(initial_moment_loss,1e-12);

assert(isfinite(moment_weight) && moment_weight > 0);

n_fitting_sequences = n_sequences
n_augmented_sequences = size(X_aug,2)
parameter_count = (p+1)*width+(width+1)
last_fitting_target_snapshot
moment_weight
moment_gradient_relative_error

disp('Both methods use the same five-step autonomous fitting rollouts.');
disp('Operator-only checkpoints are reused from Code 15.');
disp('The new loss adds four spectral moments, not full-spectrum matching.');
disp('Full matched eigenvalue sets are used for validation evaluation.');

models = cell(2,n_seeds,n_checkpoints);
forecasts = cell(2,n_seeds,n_checkpoints);
actual_iterations = zeros(2,n_seeds,n_checkpoints);
solver_status = strings(2,n_seeds,n_checkpoints);

models(1,:,:) = control_models;
forecasts(1,:,:) = control_forecasts;
actual_iterations(1,:,:) = control_iterations;
solver_status(1,:,:) = control_status;

reference_spectra = operatorSpectra(V.A);

validation_moments = momentFeatures( ...
    reshape(V.A,d,[]),moment_settings);

values = zeros(0,9);
completed = false(1,n_seeds);
max_initialization_difference = 0;
max_baseline_difference = 0;

clear S control_models control_forecasts control_iterations control_status

results_file = 'kolmogorov_flow_18_spectral_moments_results.mat';

for j = 1:n_seeds

    net = initial_models{j};

    max_initialization_difference = max( ...
        max_initialization_difference, ...
        norm(weightValues(net)-weightValues(models{1,j,zero_index})));

    assert(max_initialization_difference < 1e-12);

    state = lbfgsState(HistorySize=20);
    iteration = 0;
    stopped = false;
    reason = "active";

    loss_function = @(model) dlfeval(@momentRolloutLoss,model, ...
        dlHistory,dlTargets,dlMoments,scales,moment_settings, ...
        moment_weight,l2);

    fprintf('Training Operator + moments, seed %d...\n',seeds(j));

    for c = 1:n_checkpoints

        budget = sample_iterations(c);

        while iteration < budget && ~stopped

            [candidate,state] = lbfgsupdate(net,loss_function,state, ...
                LineSearchMethod="strong-wolfe", ...
                MaxNumLineSearchIterations=40, ...
                NumLossFunctionOutputs=2);

            diagnostics = [scalarValue(state.Loss), ...
                scalarValue(state.GradientsNorm), ...
                scalarValue(state.StepNorm)];

            if any(~isfinite(diagnostics))

                stopped = true;
                reason = "nonfinite solver result";
                break

            end

            if string(state.LineSearchStatus) == "failed"

                stopped = true;
                reason = "line search failed";
                break

            end

            net = candidate;
            iteration = iteration+1;

            if diagnostics(2) < 1e-9 || diagnostics(3) < 1e-12

                stopped = true;
                reason = "converged";

            end

            if mod(iteration,10) == 0
                fprintf('  Completed %d updates.\n',iteration);
            end

        end

        models{2,j,c} = net;
        actual_iterations(2,j,c) = iteration;
        solver_status(2,j,c) = reason;

        [A,B] = forecastShared(net,V,scales);

        errors = matchedSpectrumErrors(A,reference_spectra);

        forecasts{2,j,c} = struct( ...
            'operators',A, ...
            'states',B, ...
            'spectrum_errors',errors);

        for policy = 1:2

            F = forecasts{policy,j,c};

            predicted_moments = momentFeatures( ...
                reshape(F.operators,d,[]),moment_settings);

            moment_errors = reshape( ...
                (predicted_moments-validation_moments) ...
                ./moment_settings.error_scale, ...
                moment_settings.order,H,[]);

            for h = 1:n_horizons

                lead = horizons(h);

                metrics = [ ...
                    rmsValue(F.operators(:,1:lead,:)-V.A(:,1:lead,:)), ...
                    rmsValue(F.spectrum_errors(:,1:lead,:)), ...
                    fieldError(F.states,V,unresolved_energy,lead), ...
                    rmsValue(moment_errors(:,1:lead,:))];

                values(end+1,:) = [policy,seeds(j),budget, ...
                    actual_iterations(policy,j,c),lead,metrics];

                if budget == 0

                    row = baseline_table.steps == lead;

                    reference = [ ...
                        baseline_table.frozen_operator_RMSE(row), ...
                        baseline_table.frozen_spectrum_RMSE(row), ...
                        baseline_table.frozen_preserved_error_Q(row)];

                    max_baseline_difference = max( ...
                        max_baseline_difference, ...
                        max(abs(metrics(1:3)-reference)));

                end
            end
        end

        fprintf(['  Budget %d, updates %d: ' ...
            '20-step spectrum %.4g, field %.4g\n'], ...
            budget,iteration,metrics(2),metrics(3));

    end

    completed(j) = true;

    save(results_file,'source_file','models','forecasts', ...
        'actual_iterations','solver_status','completed','values', ...
        'training_names','sample_iterations','horizons','sequence_length', ...
        'seeds','r','w','p','width','l2','n_fit','n_train','n_test','dt', ...
        'previously_explored_record','origins','D','V','scales','noise', ...
        'unresolved_energy','baseline_table','moment_settings', ...
        'moment_weight','initial_operator_loss','initial_moment_loss', ...
        'fitting_origin_snapshots','last_fitting_target_snapshot', ...
        'n_fitting_sequences','n_augmented_sequences','parameter_count', ...
        'reference_spectra','max_initialization_difference', ...
        'max_baseline_difference','moment_identity_difference', ...
        'moment_gradient_relative_error','-v7.3');

end

assert(max_baseline_difference < 1e-8);

training = training_names(values(:,1));

seed_table = array2table(values(:,2:end), ...
    'VariableNames',{'seed','iteration_budget','actual_iteration','steps', ...
    'operator_RMSE','spectrum_RMSE','field_error_Q','moment_RMSE'});

seed_table = addvars(seed_table,training,'Before',1);

summary = zeros(0,13);

for c = 1:n_checkpoints
    for policy = 1:2
        for h = 1:n_horizons

            rows = values(:,1) == policy ...
                & values(:,3) == sample_iterations(c) ...
                & values(:,5) == horizons(h);

            current = values(rows,6:9);

            assert(size(current,1) == n_seeds);

            row = baseline_table.steps == horizons(h);

            spectral_baseline = baseline_table.frozen_spectrum_RMSE(row);
            field_baseline = baseline_table.frozen_preserved_error_Q(row);
            persistence = baseline_table.persistence_error_Q(row);

            spread_spectrum = Inf;
            spread_field = Inf;

            if all(isfinite(current(:,2)))
                spread_spectrum = std(current(:,2));
            end

            if all(isfinite(current(:,3)))
                spread_field = std(current(:,3));
            end

            better_spectrum = current(:,2) < spectral_baseline-1e-10;
            better_field = current(:,3) < field_baseline-1e-10;

            summary(end+1,:) = [ ...
                policy,sample_iterations(c),horizons(h),n_seeds, ...
                mean(current(:,1:2),1),mean(current(:,4)), ...
                mean(current(:,3)),spread_spectrum,spread_field, ...
                sum(better_spectrum), ...
                sum(better_spectrum & better_field), ...
                sum(current(:,3) < persistence-1e-10)];

        end
    end
end

training = training_names(summary(:,1));

summary_table = array2table(summary(:,2:end), ...
    'VariableNames',{'iteration_budget','steps','n_seeds', ...
    'operator_RMSE','spectrum_RMSE','moment_RMSE','field_error_Q', ...
    'std_spectrum_RMSE','std_field_error_Q','n_better_spectrum', ...
    'n_better_both','n_better_persistence'});

summary_table = addvars(summary_table,training,'Before',1);

final_horizon_table = summary_table( ...
    summary_table.iteration_budget == sample_iterations(end),:)

final_summary_table = final_horizon_table( ...
    final_horizon_table.steps == H, ...
    {'training','operator_RMSE','spectrum_RMSE','moment_RMSE', ...
    'field_error_Q','std_field_error_Q', ...
    'n_better_spectrum','n_better_both'})

max_initialization_difference
max_baseline_difference
moment_identity_difference

save(results_file,'seed_table','summary_table', ...
    'final_horizon_table','final_summary_table','-append');

disp('Results saved. Creating MATLAB plots...');

figure

for metric = 1:2

    subplot(2,1,metric)
    hold on

    for policy = 1:2

        rows = summary_table.training == training_names(policy) ...
            & summary_table.steps == H;

        if metric == 1
            y = summary_table.spectrum_RMSE(rows);
        else
            y = summary_table.moment_RMSE(rows);
        end

        plot(sample_iterations,y,'o-')

    end

    hold off
    xlabel('Iteration budget')

    if metric == 1

        ylabel('Full-spectrum RMSE')
        title('20-step autonomous validation')

    else

        ylabel('Scaled spectral-moment RMSE')

    end

    legend(training_names,'Location','best')

end

figure

for metric = 1:2

    subplot(2,1,metric)
    hold on

    for policy = 1:2

        rows = final_horizon_table.training == training_names(policy);

        if metric == 1
            y = final_horizon_table.spectrum_RMSE(rows);
        else
            y = final_horizon_table.field_error_Q(rows);
        end

        plot(horizons,y,'o-')

    end

    if metric == 1

        plot(horizons,baseline_table.frozen_spectrum_RMSE,'k--')
        ylabel('Full-spectrum RMSE')
        title('Final iteration budget')
        legend([training_names;"Frozen DMD"],'Location','best')

    else

        plot(horizons,baseline_table.frozen_preserved_error_Q,'k--')
        plot(horizons,baseline_table.persistence_error_Q,'k:')
        ylabel('Relative field error')

        legend([training_names;"Frozen DMD";"Field persistence"], ...
            'Location','best')

    end

    hold off
    xlabel('Forecast steps')

end

disp('Code 18 finished. Validation only; no test evaluation.');
disp('All checkpoints and seeds are retained; no best model was selected.');
disp('Four moments do not determine the full 18-eigenvalue spectrum.');


function [loss,gradients] = momentRolloutLoss( ...
    net,history,Y,T,scales,settings,beta,l2)

    [operator_loss,moment_loss] = rolloutParts( ...
        net,history,Y,T,scales,settings);

    loss = operator_loss+beta*moment_loss;

    for k = 1:height(net.Learnables)

        if strcmp(net.Learnables.Parameter{k},'Weights')

            loss = loss+0.5*l2*sum(net.Learnables.Value{k}.^2,'all');

        end
    end

    gradients = dlgradient(loss,net.Learnables);

end


function [operator_loss,moment_loss] = rolloutParts( ...
    net,history,Y,T,scales,settings)

    K = size(Y,3);
    d = length(scales.delta);

    operator_loss = 0;
    moment_loss = 0;

    for step = 1:K

        next_Z = nextNormalized(net,history,scales.delta);
        target = Y(:,:,step);

        operator_loss = operator_loss ...
            +mean(((next_Z-target)./scales.delta).^2,'all')/K;

        A = scales.mu+scales.sigma.*next_Z;
        moments = momentFeatures(A,settings);

        moment_loss = moment_loss+mean( ...
            ((moments-T(:,:,step))./settings.error_scale).^2,'all')/K;

        history = [history(d+1:end,:);next_Z];

    end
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


function [value,gradient] = momentProbe(A,settings)

    moments = momentFeatures(A,settings)./settings.error_scale;
    value = mean(moments.^2,'all');

    gradient = dlgradient(value,A);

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