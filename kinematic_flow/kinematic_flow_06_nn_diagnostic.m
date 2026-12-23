clear; clc; close all;

source_file = 'kinematic_flow_05_flow_loss_results.mat';
assert(isfile(source_file),'Put the saved results from script 05 in the Current Folder.');
S = load(source_file,'models','data','seeds','validation_seed_table','stage_steps');
data = S.data;
seeds = S.seeds(:);
models = S.models(:,2); % Models trained with operator + field loss.
focus_seed = 3;
focus_j = find(seeds == focus_seed,1);
assert(~isempty(focus_j),'The requested seed was not saved.');
assert(all(~cellfun(@isempty,models)),'A saved model is missing.');
assert(size(data.B,1) == 2,'This script expects rank 2.');

% Saved data contain fitting and validation snapshots only.
% No training is run, and no test data are loaded.
n_seeds = length(seeds);
n_origins = length(data.origins);
training_horizon = max(S.stage_steps);
diagnostics = cell(n_seeds,n_origins);
baselines = cell(n_origins,1);
rows = zeros(n_seeds*n_origins,9);
one_step_RMSE = zeros(n_seeds,n_origins);
recursive_RMSE = zeros(n_seeds,n_origins);
field_errors = zeros(n_seeds,n_origins);
product_gains = zeros(n_seeds,n_origins);

for q = 1:n_origins
    origin = data.origins(q);
    index = origin-data.first_end+1;
    horizon = data.last_snapshot-origin;
    A_reference = data.A(:,index+1:end);
    Q_reference = data.Q(:,origin+1:data.last_snapshot);
    reference_norms = max(sqrt(sum(Q_reference.^2,1)),eps);
    initial_B = data.B(:,origin);

    [Q_actual,B_actual,actual_gain] = advanceFlow(A_reference,initial_B,data.P);
    Q_persistence = data.Q(:,origin)*ones(1,horizon);
    baseline.actual_field_error = sqrt(sum((Q_actual-Q_reference).^2,1))./reference_norms;
    baseline.persistence_error = sqrt(sum((Q_persistence-Q_reference).^2,1))./reference_norms;
    baseline.Q_actual = Q_actual;
    baseline.B_actual = B_actual;
    baseline.product_gain = actual_gain;
    baselines{q} = baseline;

    for j = 1:n_seeds
        [A_recursive,A_observed] = forecastOperators(models{j},data,origin);
        [Q_recursive,B_recursive,gain] = advanceFlow(A_recursive,initial_B,data.P);
        error_recursive = A_recursive-A_reference;
        error_observed = A_observed-A_reference;
        error_Q = Q_recursive-Q_reference;
        field_curve = sqrt(sum(error_Q.^2,1))./reference_norms;

        one_step_RMSE(j,q) = sqrt(mean(error_observed(:).^2));
        recursive_RMSE(j,q) = sqrt(mean(error_recursive(:).^2));
        field_errors(j,q) = norm(error_Q,'fro')/norm(Q_reference,'fro');
        product_gains(j,q) = max(gain);
        first_bad = find(field_curve > 0.10 | ~isfinite(field_curve),1);
        if isempty(first_bad)
            first_bad = NaN;
        end

        row = (q-1)*n_seeds+j;
        rows(row,:) = [seeds(j),origin,horizon,one_step_RMSE(j,q), ...
            recursive_RMSE(j,q),field_errors(j,q),max(gain), ...
            max(actual_gain),first_bad];

        D.A_recursive = A_recursive;
        D.A_observed = A_observed;
        D.A_reference = A_reference;
        D.Q_recursive = Q_recursive;
        D.B_recursive = B_recursive;
        D.Q_reference = Q_reference;
        D.field_error = field_curve;
        D.product_gain = gain;
        diagnostics{j,q} = D;
    end
end

origin_table = array2table(rows,'VariableNames', ...
    {'seed','origin_snapshot','horizon','RMSE_operator_one_step', ...
    'RMSE_operator_recursive','relative_field_error','max_product_gain', ...
    'max_actual_product_gain','first_step_above_10pct'})

seed_summary_table = table(seeds,mean(one_step_RMSE,2), ...
    mean(recursive_RMSE,2),mean(field_errors,2),max(product_gains,[],2), ...
    'VariableNames',{'seed','mean_one_step_operator_RMSE', ...
    'mean_recursive_operator_RMSE','mean_relative_field_error','max_product_gain'})

% Confirm that the recursive forecasts reproduce script 05.
saved_errors = zeros(n_seeds,1);
for j = 1:n_seeds
    row = find(S.validation_seed_table.training == "Operator + field NN" ...
        & S.validation_seed_table.seed == seeds(j),1);
    assert(~isempty(row),'A saved validation result is missing.');
    saved_errors(j) = S.validation_seed_table.relative_field_error(row);
end
reproduction_relative_difference = max(abs(mean(field_errors,2)-saved_errors) ...
    ./max(1,abs(saved_errors)))

% Inspect seed 3 at its worst validation origin, using validation errors only.
[~,focus_q] = max(field_errors(focus_j,:));
focus_origin_snapshot = data.origins(focus_q)
D = diagnostics{focus_j,focus_q};
baseline = baselines{focus_q};
horizon = size(D.A_reference,2);
steps = 1:horizon;
initial_B = data.B(:,focus_origin_snapshot);

% Diagnostic 1: predict each operator from observed past operators.
% Advance the flow recursively with those operators.
Q_observed = advanceFlow(D.A_observed,initial_B,data.P);

% Diagnostic 2: keep the recursively predicted operators, but reset the
% previous flow state to its observed value before each application.
Q_reset = zeros(size(D.Q_reference));
for h = 1:horizon
    A = reshape(D.A_recursive(:,h),2,2);
    previous_B = data.B(:,focus_origin_snapshot+h-1);
    Q_reset(:,h) = data.P*(A*previous_B);
end

Q_persistence = data.Q(:,focus_origin_snapshot)*ones(1,horizon);
predictions = {D.Q_recursive,Q_observed,Q_reset,baseline.Q_actual,Q_persistence};
method = ["Recursive NN forecast";"Observed operator histories (diagnostic)"; ...
    "Observed previous flow state (diagnostic)"; ...
    "Actual operators (diagnostic)";"Field persistence"];
relative_field_error = zeros(5,1);
detail_curves = zeros(horizon,5);
reference_norms = max(sqrt(sum(D.Q_reference.^2,1)),eps);
for k = 1:5
    difference = predictions{k}-D.Q_reference;
    relative_field_error(k) = norm(difference,'fro')/norm(D.Q_reference,'fro');
    detail_curves(:,k) = (sqrt(sum(difference.^2,1))./reference_norms)';
end
selected_detail_table = table(method,relative_field_error)

output_folder = fullfile(pwd,'kinematic_flow_06_nn_diagnostic');
if ~isfolder(output_folder)
    mkdir(output_folder);
end

% Plot 1: all five seeds, at each validation origin.
f1 = figure;
seed_labels = "Seed " + string(seeds);
for q = 1:n_origins
    subplot(n_origins,1,q)
    horizon_q = data.last_snapshot-data.origins(q);
    for j = 1:n_seeds
        semilogy(1:horizon_q,max(diagnostics{j,q}.field_error,eps))
        hold on
    end
    semilogy(1:horizon_q,max(baselines{q}.actual_field_error,eps),'k:')
    semilogy(1:horizon_q,max(baselines{q}.persistence_error,eps),'k--')
    xline(training_horizon,':','Training horizon','HandleVisibility','off');
    hold off
    xlabel('Forecast step')
    ylabel('Relative field error')
    title(sprintf('Validation origin: snapshot %d',data.origins(q)))
    if q == 1
        legend([seed_labels;"Actual operators (diagnostic)";"Field persistence"], ...
            'Location','best')
    end
end
exportgraphics(f1,fullfile(output_folder,'01_all_seeds_validation_field_errors.png'));

% Plot 2: the four matrix entries for the selected seed and origin.
f2 = figure;
entry_names = {'A_{11}','A_{21}','A_{12}','A_{22}'};
for k = 1:4
    subplot(2,2,k)
    plot(steps,[D.A_reference(k,:);D.A_recursive(k,:);D.A_observed(k,:)]')
    xlabel('Forecast step')
    ylabel(entry_names{k})
    title(sprintf('Seed %d, origin snapshot %d',focus_seed,focus_origin_snapshot))
    if k == 1
        legend('Actual DMD','Recursive NN','Observed histories (diagnostic)', ...
            'Location','best')
    end
end
exportgraphics(f2,fullfile(output_folder,'02_seed3_operator_entries.png'));

% Plot 3: matrix-product amplification and growth of the forecast state.
f3 = figure;
subplot(2,1,1)
semilogy(steps,max([D.product_gain;baseline.product_gain]',eps))
xlabel('Forecast step')
ylabel('Matrix product 2-norm')
legend('Predicted operators','Actual operators (diagnostic)','Location','best')
subplot(2,1,2)
actual_B = data.B(:,focus_origin_snapshot+1:data.last_snapshot);
state_norms = [sqrt(sum(D.B_recursive.^2,1)); ...
    sqrt(sum(baseline.B_actual.^2,1));sqrt(sum(actual_B.^2,1))]/norm(initial_B);
semilogy(steps,max(state_norms',eps))
xlabel('Forecast step')
ylabel('Coefficient norm / initial norm')
legend('Recursive NN','Actual operators (diagnostic)','Observed flow','Location','best')
exportgraphics(f3,fullfile(output_folder,'03_seed3_product_and_state_growth.png'));

% Plot 4: separate operator-history feedback from state-error accumulation.
f4 = figure;
subplot(2,1,1)
operator_errors = [sqrt(mean((D.A_recursive-D.A_reference).^2,1)); ...
    sqrt(mean((D.A_observed-D.A_reference).^2,1))];
semilogy(steps,max(operator_errors',eps))
xline(training_horizon,':','Training horizon','HandleVisibility','off');
xlabel('Forecast step')
ylabel('Operator RMSE across entries')
legend('Recursive NN','Observed histories (diagnostic)','Location','best')
subplot(2,1,2)
semilogy(steps,max(detail_curves,eps))
xline(training_horizon,':','Training horizon','HandleVisibility','off');
xlabel('Forecast step')
ylabel('Relative field error')
legend(method,'Location','best')
exportgraphics(f4,fullfile(output_folder,'04_seed3_error_sources.png'));

save(fullfile(output_folder,'diagnostic_results.mat'),'source_file','seeds', ...
    'diagnostics','baselines','origin_table','seed_summary_table', ...
    'selected_detail_table','focus_seed','focus_origin_snapshot', ...
    'reproduction_relative_difference');
fprintf('Saved validation diagnostics and four PNG plots in:\n%s\n',output_folder);

function [A_recursive,A_observed] = forecastOperators(net,data,origin)
    index = origin-data.first_end+1;
    horizon = data.last_snapshot-origin;
    z = (data.A-data.mu)./data.sigma;
    history = z(:,index-data.p+1:index);
    history = history(:);
    A_recursive = zeros(4,horizon);
    A_observed = zeros(4,horizon);
    for h = 1:horizon
        next = matrixStep(net,dlarray(history,"CB"),data.delta);
        next = double(extractdata(next));
        A_recursive(:,h) = data.mu+data.sigma.*next;
        history = [history(5:end);next];

        % Observed validation histories are used only for this diagnostic.
        observed = z(:,index+h-data.p:index+h-1);
        output = matrixStep(net,dlarray(observed(:),"CB"),data.delta);
        A_observed(:,h) = data.mu+data.sigma.*double(extractdata(output));
    end
end

function prediction = matrixStep(net,history,delta)
    m = length(delta);
    p = size(history,1)/m;
    scale = dlarray(delta,"CB");
    change_scale = dlarray(repmat(delta,p-1,1),"CB");
    changes = (history(m+1:end,:)-history(1:end-m,:))./change_scale;
    prediction = history(end-m+1:end,:) ...
        + scale.*forward(net,[history(end-m+1:end,:);changes]);
end

function [Q_prediction,coefficients,gain] = advanceFlow(matrices,initial_B,P)
    horizon = size(matrices,2);
    coefficients = zeros(2,horizon);
    gain = zeros(1,horizon);
    state = initial_B;
    product = eye(2);
    for h = 1:horizon
        A = reshape(matrices(:,h),2,2);
        state = A*state;
        coefficients(:,h) = state;
        product = A*product;
        if all(isfinite(product(:)))
            gain(h) = norm(product,2);
        else
            gain(h) = Inf;
        end
    end
    Q_prediction = P*coefficients;
end