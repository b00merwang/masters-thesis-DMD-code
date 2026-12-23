% Code 42: prepare a controlled coefficient-coupling comparison.
% Reuses Code 37 case 4: direction-2 piDMD, r=50, w=200, p=5.
% No new POD/DMD fitting, NN training, or test scoring.
clear; clc;
make_plots = true;

base = pwd;
if isfolder(thesis_drive_root()), base = thesis_drive_root(); end
source = fullfile(base,'kolmogorov_high_rank_results','pidmd_shift', ...
    'rank_sweep_36','selected_windows_37','selected_window_comparison.mat');
source = locateFile(source,'Select selected_window_comparison.mat from Code 37');
M = load(source,'cfg','case_files');
cfg.version = 1;
cfg.case_id = 4;
cfg.p = 5;
cfg.K = 5;
cfg.width = 8;
cfg.seeds = 1:5;
cfg.budgets = [0 1 10 20 40 80];
cfg.horizons = [1 5 10 20];
cfg.origins = [320 340 360 380];
cfg.n_fit = 320;
cfg.n_development = 400;
cfg.w = 200;
cfg.noise_seed = 100;
cfg.history_noise = 0.01;
cfg.ridge_candidates = [1e-4 1e-2 1 100];
cfg.primary_metric = '20-step autonomous full matched-spectrum RMSE';
cfg.selection = 'Validation only; include the frozen-operator baseline';
cfg.inputs = 'Past operator coefficients and their past differences only';
cfg.coupled_model = 'Shared scalar prediction plus a within-block correction';
cfg.coupling_initialization = 'Zero output weights and biases in added branches';
cfg.previously_explored_record = true;
cfg.test_evaluated = false;
assert(M.cfg.p == cfg.p && M.cfg.w == cfg.w ...
    && M.cfg.n_fit == cfg.n_fit && M.cfg.n_development == cfg.n_development ...
    && isequal(M.cfg.origins,cfg.origins) && isequal(M.cfg.horizons,cfg.horizons));

case_file = M.case_files{cfg.case_id};
if ~isfile(case_file)
    case_file = fullfile(fileparts(source),'selected_window_case_4.mat');
end
case_file = locateFile(case_file,'Select selected_window_case_4.mat from Code 37');
S = load(case_file,'C','saved_cfg');
assert(isequaln(S.saved_cfg,M.cfg),'Code 37 settings do not match.');
C = S.C;
clear S
assert(string(C.kind) == "piDMD" && C.r == 50 && C.dimension == 2 ...
    && C.q == 246 && C.ready_for_nn,'Expected Code 37 case 4.');
nf = cfg.n_fit-cfg.w;
assert(isequal(size(C.coefficients),[C.q,cfg.n_development-cfg.w]));
assert(size(C.B,2) == cfg.n_development && all(isfinite(C.coefficients(:))));
assert(isequal(C.operator_end_snapshots,cfg.w+(1:size(C.coefficients,2))));

% Reproduce fitting-only scales, then retain the original saved values.
Afit = C.coefficients(:,1:nf);
mu = mean(Afit,2);
sigma = max(std(Afit,0,2),1e-6);
Zfit = (Afit-mu)./sigma;
delta = max(std(diff(Zfit,1,2),0,2),1e-3);
scale_reproduction_difference = max([ ...
    relative(mu,C.scales.mu),relative(sigma,C.scales.sigma), ...
    relative(delta,C.scales.delta)]);
assert(scale_reproduction_difference < 1e-12,'Saved fitting scales changed.');
Z = (C.coefficients-C.scales.mu)./C.scales.sigma;

% Partition coefficient indices by their existing piDMD matrix blocks.
nb = numel(C.blocks);
groups = cell(nb,1);
block_id = zeros(nb,1);
matrix_order = zeros(nb,1);
real_block = false(nb,1);
state_dimensions = zeros(nb,1);
coefficient_count = zeros(nb,1);
block_nn_parameters = zeros(nb,1);
owner = zeros(C.q,1);
for j = 1:nb
    b = C.blocks{j};
    idx = b.indices(:);
    d = numel(idx);
    assert(all(idx >= 1 & idx <= C.q) && numel(unique(idx)) == d);
    assert(all(owner(idx) == 0),'Overlapping coefficient blocks.');
    assert(d == (2-double(b.real_mode))*b.m^2);
    assert(numel(b.rows) == (2-double(b.real_mode))*b.m);
    groups{j} = idx;
    owner(idx) = j;
    block_id(j) = j;
    matrix_order(j) = b.m;
    real_block(j) = b.real_mode;
    state_dimensions(j) = numel(b.rows);
    coefficient_count(j) = d;
    block_nn_parameters(j) = (cfg.p*d+1)*cfg.width+(cfg.width+1)*d;
end
assert(all(owner > 0) && sum(coefficient_count) == C.q ...
    && sum(state_dimensions) == C.r,'Incomplete block layout.');
block_table = table(block_id,matrix_order,real_block,state_dimensions, ...
    coefficient_count,block_nn_parameters);

% Inputs are q x p x N. Feature 1 is the latest normalized coefficient.
% Features 2:p are successive past differences divided by delta.
fit_columns = cfg.p+1:nf;
assert(isequal(fit_columns,C.fit_targets));
fit = examples(Z,fit_columns,cfg.p,C.scales.delta);
fit.origin_snapshot = cfg.w+fit_columns-1;
fit.target_snapshot = cfg.w+fit_columns;
fit.raw_target = C.coefficients(:,fit_columns);
assert(isequal(fit.target_snapshot,206:320));
assert(all(fit.origin_snapshot < fit.target_snapshot));
assert(max(fit.target_snapshot) <= cfg.n_fit);
old_rng = rng;
rng(cfg.noise_seed,'twister');
fit.history_noise = cfg.history_noise*randn(size(fit.history));
rng(old_rng);
fit.augmentation_signs = [0 1 -1];
% Later codes add this same noise to histories, then recompute features.

% Common five-step sequences for a later reset/recursive training comparison.
starts = cfg.p+1:nf-cfg.K+1;
sequence.history = fit.history(:,:,1:numel(starts));
sequence.history_noise = fit.history_noise(:,:,1:numel(starts));
sequence.target_z = zeros(C.q,cfg.K,numel(starts));
for h = 1:cfg.K
    sequence.target_z(:,h,:) = reshape(Z(:,starts+h-1),C.q,1,[]);
end
sequence.origin_snapshot = cfg.w+starts-1;
sequence.target_snapshot = cfg.w+(0:cfg.K-1)'+starts;
assert(numel(starts) == 111 && max(sequence.target_snapshot(:)) == cfg.n_fit);

% Rolling validation receives observed history before every target.
val_columns = nf+1:size(Z,2);
rolling = examples(Z,val_columns,cfg.p,C.scales.delta);
rolling.origin_snapshot = cfg.w+val_columns-1;
rolling.target_snapshot = cfg.w+val_columns;
assert(isequal(rolling.target_snapshot,321:400));

% Autonomous validation receives only each origin's observed starting history.
H = max(cfg.horizons);
autonomous.origin_snapshot = cfg.origins;
autonomous.target_snapshot = (1:H)'+cfg.origins;
first_columns = cfg.origins-cfg.w+1;
initial = examples(Z,first_columns,cfg.p,C.scales.delta);
autonomous.history = initial.history;
autonomous.features = initial.features;
autonomous.initial_state = C.B(:,cfg.origins);
autonomous.target_coefficients = reshape( ...
    C.coefficients(:,autonomous.target_snapshot(:)-cfg.w),C.q,H,[]);
autonomous.target_state = reshape(C.B(:,autonomous.target_snapshot(:)),C.r,H,[]);
assert(isequal(autonomous.target_snapshot(:)',321:400));

% Check normalization, feature order, decoding, and the origin information limit.
reconstructed = fit.history(:,end,:)+ ...
    reshape(C.scales.delta,C.q,1,1).*reshape(fit.target_increment,C.q,1,[]);
target_reconstruction_difference = relative( ...
    reshape(reconstructed,C.q,[]),fit.target_z);
assert(target_reconstruction_difference < 1e-12);
changed = Z;
changed(:,nf+1:end) = changed(:,nf+1:end)+123;
fit_changed = examples(changed,fit_columns,cfg.p,C.scales.delta);
first_changed = examples(changed,first_columns(1),cfg.p,C.scales.delta);
future_data_input_difference = max([relative(fit_changed.features,fit.features), ...
    relative(first_changed.features,autonomous.features(:,:,1))]);
assert(future_data_input_difference == 0);
packing_error = 0; shift_commutator = 0;
for j = unique([1,nf,size(Z,2)])
    values = C.coefficients(:,j);
    A = decode(C,values);
    packing_error = max(packing_error, ...
        abs(norm(A,'fro')-sqrt(sum(C.weights.*values.^2)))/max(1,norm(A,'fro')));
    shift_commutator = max(shift_commutator, ...
        norm(A*C.shift-C.shift*A,'fro')/max(1,norm(A,'fro')));
end
assert(packing_error < 1e-10 && shift_commutator < 1e-10);

shared_parameters = (cfg.p+1)*cfg.width+cfg.width+1;
model = ["Shared scalar NN";"Independent scalar NNs";"Scalar NN plus block correction"];
parameters = [shared_parameters;C.q*shared_parameters; ...
    shared_parameters+sum(block_nn_parameters)];
parameter_table = table(model,parameters);
protocol = ["Fitting one-step";"Fitting five-step"; ...
    "Validation rolling one-step";"Validation autonomous"];
n_origins = [numel(fit_columns);numel(starts);numel(val_columns);numel(cfg.origins)];
steps = [1;cfg.K;1;H];
first_target = [206;206;321;321];
last_target = [320;320;400;400];
target_pairs = n_origins.*steps;
coverage_table = table(protocol,n_origins,steps,first_target,last_target,target_pairs);

D.fit = fit;
D.sequence = sequence;
D.rolling = rolling;
D.autonomous = autonomous;
D.groups = groups;
D.coefficient_owner = owner;
D.feature_allowlist = {'past_operator_coefficients','past_operator_differences'};
D.bookkeeping_is_not_nn_input = true;
D.scoring_targets_are_not_nn_inputs = true;
D.five_step_pairs_repeat_target_times = true;
verification_table = table(scale_reproduction_difference, ...
    target_reconstruction_difference,future_data_input_difference, ...
    packing_error,shift_commutator);
info = dir(case_file); source_stamp = [info.bytes info.datenum];
out = fullfile(fileparts(source),'coupling_42');
if ~isfolder(out), mkdir(out); end
save(fullfile(out,'coupling_prepared.mat'),'cfg','C','D','source', ...
    'case_file','source_stamp','block_table','parameter_table', ...
    'coverage_table','verification_table','-v7.3');
writetable(block_table,fullfile(out,'blocks.csv'));
writetable(parameter_table,fullfile(out,'parameters.csv'));
writetable(coverage_table,fullfile(out,'coverage.csv'));
writetable(verification_table,fullfile(out,'verification.csv'));
disp(coverage_table)
disp(parameter_table)
disp(block_table)
disp(verification_table)
fprintf('Saved preparation in %s\n',out);
fprintf('115 clean fitting times, 111 five-step sequences, 80 validation targets.\n');
fprintf('Coefficients and overlapping windows are correlated observations.\n');
fprintf('The coupled model retains the scalar predictor and adds block corrections.\n');
fprintf('The existing piDMD matrix structure is retained.\n');
fprintf('Parameter counts differ: independent NNs are an essential control.\n');
fprintf('Code 42 finished. Data preparation only; no training or test scoring.\n');

if make_plots
    figure('Color','w','Name','Code 42 coupling preparation');
    subplot(1,2,1)
    bar(block_id,coefficient_count)
    xlabel('piDMD block'); ylabel('Real operator coefficients'); grid on
    subplot(1,2,2)
    bar(parameters); set(gca,'YScale','log')
    xticks(1:numel(model)); xticklabels(model); xtickangle(25)
    ylabel('Trainable NN parameters'); grid on
    drawnow
end

function E = examples(Z,targets,p,delta)
q = size(Z,1); N = numel(targets);
E.history = zeros(q,p,N);
for j = 1:N
    E.history(:,:,j) = Z(:,targets(j)-p:targets(j)-1);
end
E.features = cat(2,E.history(:,end,:), ...
    diff(E.history,1,2)./reshape(delta,q,1,1));
E.target_z = Z(:,targets);
last = reshape(E.history(:,end,:),q,N);
E.target_increment = (E.target_z-last)./delta;
end

function A = decode(C,p)
A = zeros(C.r);
for j = 1:numel(C.blocks)
    b = C.blocks{j}; m = b.m; values = p(b.indices);
    re = reshape(values(1:m*m),m,m);
    if b.real_mode
        A(b.rows,b.rows) = re;
    else
        im = reshape(values(m*m+1:end),m,m);
        A(b.rows,b.rows) = [re,-im;im,re];
    end
end
end

function d = relative(a,b)
d = norm(a(:)-b(:))/max(1,norm(b(:)));
end

function path = locateFile(path,message)
if isfile(path), return; end
[name,folder] = uigetfile('*.mat',message);
assert(~isequal(name,0),'No file selected.');
path = fullfile(folder,name);
end
