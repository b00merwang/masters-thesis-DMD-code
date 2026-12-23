clear; clc; close all;

file16 = 'kolmogorov_flow_16_test_results.mat';
file26 = 'kolmogorov_flow_26_joint_matrix_results.mat';
file27 = 'kolmogorov_flow_27_joint_validation_results.mat';
file28 = 'kolmogorov_flow_28_joint_l2_results.mat';
assert(isfile(file16) && isfile(file26) && isfile(file27) && isfile(file28), ...
    'Saved results from Kolmogorov Codes 16, 26, 27, and 28 are required.');

% Load saved summaries and metadata only.
T = load(file16,'protocol_table','rolling_summary_table', ...
    'rolling_baseline_table','autonomous_horizon_table', ...
    'autonomous_baseline_table','training_names','seeds','checkpoint_budget', ...
    'r','w','p','width','n_fit','n_train','n_test','H','horizons','scales', ...
    'previously_explored_record');

F = load(file26,'final_summary_table','origin_snapshot','H', ...
    'r','w','p','n_fit','scales');

J = load(file27,'learning_summary_table','selected_seed_table', ...
    'baseline_table','origins','r','w','p','n_fit','n_train','seeds', ...
    'parameter_count','scales');

R = load(file28,'strength_table','selected_lambda','selected_seed_table', ...
    'validation_summary_table','final_budget_table','origins','H', ...
    'r','w','p','n_fit','n_train','seeds','parameter_count','scales');

assert(T.r == F.r && T.r == J.r && T.r == R.r);
assert(T.w == F.w && T.w == J.w && T.w == R.w);
assert(T.p == F.p && T.p == J.p && T.p == R.p);
assert(T.n_fit == F.n_fit && T.n_fit == J.n_fit && T.n_fit == R.n_fit);
assert(T.n_train == J.n_train && T.n_train == R.n_train);
assert(T.H == F.H && T.H == R.H);
assert(isequal(J.origins(:),R.origins(:)));
assert(isequal(T.seeds(:),J.seeds(:)) && isequal(T.seeds(:),R.seeds(:)));

names = {'mu','sigma','delta'};
max_scale_difference = 0;
for k = 1:length(names)
    name = names{k};
    reference = T.scales.(name);
    candidates = {F.scales.(name),J.scales.(name),R.scales.(name)};
    for q = 1:length(candidates)
        values = candidates{q};
        difference = norm(values(:)-reference(:))/max(1,norm(reference(:)));
        max_scale_difference = max(max_scale_difference,difference);
    end
end
assert(max_scale_difference < 1e-12);

disp('Consolidating saved results. No training or model selection.');
disp('Fitting, validation, and designated-test results remain separate.');
disp('B errors measure reduced POD coefficients.');
disp('Q errors below use Code 16 residual-preserving reconstruction.');
disp('This script produces no fresh test evidence.');

r = T.r;
w = T.w;
history_length = T.p;
shared_parameter_count = (T.p+1)*T.width+T.width+1;
joint_parameter_count = R.parameter_count;
fixed_shared_checkpoint_budget = T.checkpoint_budget;
previously_explored_record = T.previously_explored_record;

r
w
history_length
shared_parameter_count
joint_parameter_count
fixed_shared_checkpoint_budget
previously_explored_record

% Document the exact evaluation coverage.
validation_targets = reshape((1:R.H)'+R.origins(:)',1,[]);
assert(isequal(validation_targets,R.n_fit+1:R.n_train));
assert(height(T.protocol_table) == 2);

block = ["Fitting window";"Fitting window"; ...
    "Validation";"Validation";"Designated test";"Designated test"];
protocol = ["Observed one-step";"Autonomous"; ...
    "Observed one-step";"Autonomous";string(T.protocol_table.protocol)];
n_validation = length(validation_targets);
n_origins = [F.H;1;n_validation;length(R.origins); ...
    T.protocol_table.n_origins];
steps = [1;F.H;1;R.H;T.protocol_table.steps];
first_target = [repmat(F.origin_snapshot+1,2,1); ...
    repmat(validation_targets(1),2,1);T.protocol_table.first_target];
last_target = [repmat(F.origin_snapshot+F.H,2,1); ...
    repmat(validation_targets(end),2,1);T.protocol_table.last_target];
n_scored_frames = [F.H;F.H;n_validation;n_validation; ...
    T.protocol_table.n_scored_frames];
source_code = ["26";"26";"27-28";"27-28";"16";"16"];

coverage_table = table(block,protocol,n_origins,steps, ...
    first_target,last_target,n_scored_frames,source_code)
assert(all(coverage_table.n_origins.*coverage_table.steps ...
    == coverage_table.n_scored_frames));

% These are fitting diagnostics, not validation forecasts.
fitting_joint_table = F.final_summary_table( ...
    F.final_summary_table.model == "Joint matrix output", ...
    {'protocol','n_seeds','relative_operator_error', ...
    'std_relative_operator_error','spectrum_RMSE','error_B'})
assert(height(fitting_joint_table) == 2);

% Fixed first/final budgets show the all-history training trajectory.
generalization_table = J.learning_summary_table([1,end],:)

l2_strength_table = R.strength_table
l2_final_budget_table = R.final_budget_table
validation_joint_table = R.validation_summary_table

% Report existing checkpoint decisions without selecting anything again.
rows27 = J.selected_seed_table.protocol == "Autonomous 20";
rows28 = R.selected_seed_table.protocol == "Autonomous 20";
assert(sum(rows27) == length(J.seeds));
assert(sum(rows28) == length(R.seeds));
assert(sum(J.baseline_table.protocol == "Autonomous 20") == 1);

experiment = ["Joint NN: Code 27";"Joint NN with L2: Code 28"];
lambda = [0;R.selected_lambda];
n_seeds = [sum(rows27);sum(rows28)];
n_trained_checkpoints = [ ...
    sum(J.selected_seed_table.actual_iteration(rows27) > 0); ...
    sum(R.selected_seed_table.actual_iteration(rows28) > 0)];
selected_validation_spectrum_RMSE = [ ...
    mean(J.selected_seed_table.spectrum_RMSE(rows27)); ...
    mean(R.selected_seed_table.spectrum_RMSE(rows28))];
frozen_validation_spectrum_RMSE = repmat( ...
    J.baseline_table.spectrum_RMSE( ...
    J.baseline_table.protocol == "Autonomous 20"),2,1);

selection_table = table(experiment,lambda,n_seeds,n_trained_checkpoints, ...
    selected_validation_spectrum_RMSE,frozen_validation_spectrum_RMSE)

% Earlier fixed-model designated-test comparisons, using full-field Q errors.
base_names = string(T.rolling_baseline_table.method);
base_values = T.rolling_baseline_table{:, ...
    {'operator_RMSE','spectrum_RMSE','field_error_Q'}};
test_rolling_table = comparisonTable( ...
    T.rolling_summary_table,base_names,base_values)

horizons = T.horizons(:);
blocks = cell(length(horizons),1);
for h = 1:length(horizons)
    lead = horizons(h);
    nn = T.autonomous_horizon_table( ...
        T.autonomous_horizon_table.steps == lead,:);
    b = T.autonomous_baseline_table( ...
        T.autonomous_baseline_table.steps == lead,:);
    assert(height(nn) == length(T.training_names) && height(b) == 1);

    base_names = ["Frozen DMD";"Field persistence"; ...
        "Actual operators (diagnostic)"];
    base_values = [ ...
        b.frozen_operator_RMSE,b.frozen_spectrum_RMSE,b.frozen_field_error_Q; ...
        NaN,NaN,b.persistence_error_Q; ...
        0,0,b.actual_operator_error_Q];

    current = comparisonTable(nn,base_names,base_values);
    current = addvars(current,repmat(lead,height(current),1), ...
        'Before',1,'NewVariableNames','steps');
    blocks{h} = current;
end
test_autonomous_table = vertcat(blocks{:});
test_autonomous_20_table = test_autonomous_table( ...
    test_autonomous_table.steps == T.H,:)

% Descriptive improvements on the same rolling targets, without ranking models.
previous = T.rolling_baseline_table( ...
    T.rolling_baseline_table.method == "Previous operator",:);
persistence = T.rolling_baseline_table( ...
    T.rolling_baseline_table.method == "Field persistence",:);
assert(height(previous) == 1 && height(persistence) == 1);
assert(previous.spectrum_RMSE > 0 && previous.field_error_Q > 0 ...
    && persistence.field_error_Q > 0);

rolling_skill_table = T.rolling_summary_table(:, ...
    {'training','n_seeds','n_better_both','n_better_persistence'});
rolling_skill_table.spectrum_gain_vs_previous_pct = ...
    100*(1-T.rolling_summary_table.spectrum_RMSE/previous.spectrum_RMSE);
rolling_skill_table.field_gain_vs_previous_pct = ...
    100*(1-T.rolling_summary_table.field_error_Q/previous.field_error_Q);
rolling_skill_table.field_gain_vs_persistence_pct = ...
    100*(1-T.rolling_summary_table.field_error_Q/persistence.field_error_Q);
rolling_skill_table

notes = [
    "Code 26 evaluates 20 fitting targets; it does not establish generalization."
    "Codes 27-28 use validation observations for checkpoint or penalty selection."
    "Budget zero is an untrained previous/frozen-operator policy."
    "Code 16 reports prior designated-test results from an already inspected record."
    "Rolling and autonomous protocols use different target sets."
    "B and Q errors have different meanings and denominators."
    "Code 16 Q errors preserve the unresolved residual observed at each origin."
    "Baseline n_seeds = 0 denotes a deterministic policy, not missing forecasts."
    "Measured future operators are diagnostics, not available forecasts."
    "No models or hyperparameters are chosen using test errors in Code 29."
    "A fresh generalization claim needs observations outside model development."
];

output_dir = 'kolmogorov_flow_29_consolidated';
if ~isfolder(output_dir)
    mkdir(output_dir);
end

save(fullfile(output_dir,'consolidated_results.mat'), ...
    'file16','file26','file27','file28','r','w','history_length', ...
    'shared_parameter_count','joint_parameter_count', ...
    'fixed_shared_checkpoint_budget','previously_explored_record', ...
    'coverage_table','fitting_joint_table','generalization_table', ...
    'l2_strength_table','l2_final_budget_table','validation_joint_table', ...
    'selection_table','test_rolling_table','test_autonomous_table', ...
    'test_autonomous_20_table','rolling_skill_table','notes', ...
    'max_scale_difference');

tables = {coverage_table,fitting_joint_table,generalization_table, ...
    l2_strength_table,l2_final_budget_table,validation_joint_table, ...
    selection_table,test_rolling_table,test_autonomous_table, ...
    test_autonomous_20_table,rolling_skill_table};
filenames = {'coverage','fitting_joint','generalization', ...
    'l2_strength','l2_final_budget','validation_joint', ...
    'selection','test_rolling','test_autonomous', ...
    'test_autonomous_20','rolling_skill'};
for k = 1:length(tables)
    writetable(tables{k},fullfile(output_dir,[filenames{k},'.csv']));
end

max_scale_difference
disp(notes)
disp('Tables saved. Creating MATLAB plots...');

% Rolling test plots: fixed order, no ordering by observed performance.
labels = [string(T.rolling_summary_table.training);"Previous operator"];
spectrum = [T.rolling_summary_table.spectrum_RMSE;previous.spectrum_RMSE];
field = [T.rolling_summary_table.field_error_Q; ...
    previous.field_error_Q;persistence.field_error_Q];

figure
subplot(2,1,1)
bar(spectrum)
xticks(1:length(labels))
xticklabels(labels)
ylabel('Full-spectrum RMSE')
title('Earlier designated test: rolling one-step')

subplot(2,1,2)
bar(field)
xticks(1:length(field))
xticklabels([labels;"Field persistence"])
ylabel('Relative full-field error Q')
title('Residual-preserving reconstruction')

figure
subplot(2,1,1)
hold on
for k = 1:length(T.training_names)
    rows = T.autonomous_horizon_table.training == T.training_names(k);
    current = sortrows(T.autonomous_horizon_table(rows,:),'steps');
    plot(current.steps,current.spectrum_RMSE,'o-')
end
b = sortrows(T.autonomous_baseline_table,'steps');
plot(b.steps,b.frozen_spectrum_RMSE,'k--')
hold off
xlabel('Forecast steps')
ylabel('Full-spectrum RMSE')
title('Earlier designated test: autonomous blocks')
legend([string(T.training_names);"Frozen DMD"],'Location','best')

subplot(2,1,2)
hold on
for k = 1:length(T.training_names)
    rows = T.autonomous_horizon_table.training == T.training_names(k);
    current = sortrows(T.autonomous_horizon_table(rows,:),'steps');
    plot(current.steps,current.field_error_Q,'o-')
end
plot(b.steps,[b.frozen_field_error_Q,b.persistence_error_Q, ...
    b.actual_operator_error_Q],'--')
hold off
xlabel('Forecast steps')
ylabel('Relative full-field error Q')
legend([string(T.training_names);"Frozen DMD";"Field persistence"; ...
    "Actual operators (diagnostic)"],'Location','best')

fprintf('Saved consolidated tables in: %s\n',fullfile(pwd,output_dir));
disp('Code 29 finished. Saved-result consolidation only.');


function output = comparisonTable(nn,base_names,base_values)
    columns = {'n_seeds','operator_RMSE','spectrum_RMSE', ...
        'std_spectrum_RMSE','field_error_Q','std_field_error_Q'};
    assert(size(base_values,2) == 3 ...
        && size(base_values,1) == length(base_names));
    n = length(base_names);
    baseline = [zeros(n,1),base_values(:,1:2), ...
        NaN(n,1),base_values(:,3),NaN(n,1)];
    output = array2table([nn{:,columns};baseline],'VariableNames',columns);
    method = ["Shared NN: "+string(nn.training);string(base_names(:))];
    output = addvars(output,method,'Before',1);
end