% Code 38: shared-coefficient NNs for the four audited Code 37 sequences.
% One-step fitting. Autonomous validation. All bases and windows stay fixed.
clear; clc;
make_plots = true;

assert(exist('lbfgsupdate','file') ~= 0, ...
    'Deep Learning Toolbox with lbfgsupdate is required, as in Code 31.');

source = chooseFile(fullfile(pwd,'kolmogorov_high_rank_results', ...
    'pidmd_shift','rank_sweep_36','selected_windows_37', ...
    'selected_window_comparison.mat'), ...
    'Select selected_window_comparison.mat from Code 37');

M = load(source,'cfg','case_files','validation_table', ...
    'protocol_table','verification_table');

cfg.version = 1;
cfg.preparation_cfg = M.cfg;
cfg.ranks = [100 100 50 50];
cfg.dimensions = [1 1 2 2];
cfg.w = 200;
cfg.p = 5;
cfg.width = 8;
cfg.parameters = (cfg.p+1)*cfg.width+cfg.width+1;
cfg.n_fit = 320;
cfg.n_development = 400;
cfg.origins = [320 340 360 380];
cfg.horizons = [1 5 10 20];
cfg.seeds = 1:5;
cfg.budgets = [0 1 10 20 40 80];
cfg.l2 = 1e-4;
cfg.history_noise = 0.01;
cfg.noise_seed = 100;
cfg.chunk = 65536;
cfg.noise_reference_coefficients = 150^2;
cfg.rank_selection = ...
    'Code 36 standard field validation, not NN spectral optimization';
cfg.symmetry_confirmed = false;
cfg.test_evaluated = false;
cfg.previously_explored_record = true;
cfg.loss = 'Multiplicity-weighted scaled increment MSE plus L2';
cfg.selection = ...
    '20-step matched-spectrum validation RMSE; earlier wins ties';
cfg.inputs = ...
    'Latest scaled coefficient and four scaled past differences';

assert(cfg.parameters == 57 && isequal(M.cfg.ranks,cfg.ranks) ...
    && isequal(M.cfg.dimensions,cfg.dimensions) && M.cfg.w == cfg.w ...
    && M.cfg.p == cfg.p && M.cfg.n_fit == cfg.n_fit ...
    && M.cfg.n_development == cfg.n_development ...
    && isequal(M.cfg.origins,cfg.origins) ...
    && isequal(M.cfg.horizons,cfg.horizons));

assert(numel(M.case_files) == 4 && all(M.protocol_table.ready_for_nn) ...
    && all(M.verification_table.audited_windows == ...
    cfg.n_development-cfg.w), ...
    'Run the complete Code 37 audit first.');

out = fullfile(fileparts(source),'nn_38');
if ~isfolder(out), mkdir(out); end

checkGradient(cfg);

nf = cfg.n_fit-cfg.w;
targets = cfg.p+1:nf;
assert(isequal(cfg.w+targets,206:320));

% Keep Code 35's random-array dimensions for the augmentation.
rng(cfg.noise_seed);
noise_all = cfg.history_noise*randn( ...
    cfg.noise_reference_coefficients,cfg.p,numel(targets));

case_files = M.case_files;
nc = numel(case_files);
rank_values = cfg.ranks(:);
run_files = cell(nc,numel(cfg.seeds));
method_names = strings(nc,1);
baselines = cell(nc,1);
case_stamps = zeros(nc,2);
max_baseline_difference = 0;
max_zero_correction_difference = 0;

fprintf('20 runs: four operator sequences, five seeds, 57 NN parameters each.\n');
fprintf('115 fitting times. Coefficients and overlapping windows are correlated.\n');
fprintf('Budget zero is frozen DMD. All checkpoints are retained.\n');
fprintf('Completed runs are reused. An interrupted seed restarts.\n');

for k = 1:nc
    if ~isfile(case_files{k})
        case_files{k} = chooseFile(fullfile(fileparts(source), ...
            sprintf('selected_window_case_%d.mat',k)), ...
            'Select the matching Code 37 case');
    end

    info = dir(case_files{k});
    stamp = [info.bytes info.datenum];
    case_stamps(k,:) = stamp;

    D = load(case_files{k},'C','saved_cfg');
    assert(isequaln(D.saved_cfg,M.cfg));
    C = D.C;
    clear D

    assert(C.ready_for_nn && isequal(C.fit_targets,targets) ...
        && C.r == cfg.ranks(k) && C.dimension == cfg.dimensions(k) ...
        && C.q <= cfg.noise_reference_coefficients ...
        && size(C.coefficients,2) == cfg.n_development-cfg.w ...
        && size(C.B,2) == cfg.n_development);

    assert(all(C.weights > 0) ...
        && all(isfinite(C.coefficients),'all') ...
        && all(isfinite(C.scales.mu)) ...
        && all(C.scales.sigma > 0) ...
        && all(isfinite(C.scales.sigma)) ...
        && all(C.scales.delta > 0) ...
        && all(isfinite(C.scales.delta)));

    assert(isequal(C.operator_end_snapshots, ...
        cfg.w+1:cfg.n_development));

    method_names(k) = C.name;
    baselines{k} = C.frozen;
    assert(string(C.name) == M.validation_table.method(k));

    reference = [C.r,C.frozen(end,1:2),C.frozen(end,4:5), ...
        C.diagnostic(end,4:5),C.frozen(end,6:7)];

    difference = max(abs(reference-M.validation_table{k,2:end}));
    max_baseline_difference = max(max_baseline_difference,difference);

    assert(difference < 1e-12, ...
        'Code 37 case and summary files do not match.');

    fprintf('\nPreparing %s, r=%d (%d independent coefficients)...\n', ...
        C.name,C.r,C.q);

    Z = (C.coefficients-C.scales.mu)./C.scales.sigma;
    fit_history = histories(Z,targets,cfg.p);
    V = validationData(C,Z,cfg);

    rng(cfg.seeds(1));
    initial = initialTheta(cfg);
    [P,B] = rollout(initial,V.history,V.initial,C,cfg);
    zero_metrics = scoreForecast(P,B,V,C,cfg);

    difference = max(abs(zero_metrics-C.frozen),[],'all');
    max_zero_correction_difference = max( ...
        max_zero_correction_difference,difference);

    assert(difference < 1e-7, ...
        'Zero correction did not reproduce Code 37.');

    clear P B initial zero_metrics

    noise = reshape(noise_all(1:C.q,:,:), ...
        C.q*cfg.p,numel(targets));

    [F,T] = trainingData(fit_history,Z(:,targets), ...
        noise,C.scales.delta,cfg.p);
    clear noise

    loss_function = @(theta) networkLoss(theta,F,T,C.weights,cfg);

    for seed = cfg.seeds
        run_files{k,seed} = fullfile(out, ...
            sprintf('case_%d_seed_%d.mat',k,seed));

        reuse = false;
        if isfile(run_files{k,seed})
            old = load(run_files{k,seed},'run');
            reuse = old.run.finished && isequaln(old.run.cfg,cfg) ...
                && isequal(old.run.case_stamp,stamp);
        end

        if reuse
            fprintf('Already finished %s, seed %d.\n',C.name,seed);
            clear old
            continue
        end

        rng(seed);
        theta = initialTheta(cfg);

        run.cfg = cfg;
        run.case_id = k;
        run.method = C.name;
        run.seed = seed;
        run.case_file = case_files{k};
        run.case_stamp = stamp;
        run.rank = C.r;
        run.dimension = C.dimension;
        run.initial_theta = theta;
        run.scales = C.scales;
        run.baseline = C.frozen;
        run.finished = false;
        run.checkpoints = cell(numel(cfg.budgets),1);

        solver = lbfgsState(HistorySize=20);
        iteration = 0;
        stopped = false;
        status = "active";

        fprintf('\nTraining %s, r=%d, seed %d of 5...\n', ...
            C.name,C.r,seed);

        for c = 1:numel(cfg.budgets)
            budget = cfg.budgets(c);

            while iteration < budget && ~stopped
                [candidate,next_solver] = lbfgsupdate( ...
                    theta,loss_function,solver, ...
                    LineSearchMethod="strong-wolfe", ...
                    MaxNumLineSearchIterations=40);

                diagnostics = [double(next_solver.Loss), ...
                    double(next_solver.GradientsNorm), ...
                    double(next_solver.StepNorm)];

                if any(~isfinite(diagnostics)) ...
                        || any(~isfinite(candidate(:)))
                    stopped = true;
                    status = "nonfinite solver result";
                    break
                end

                if string(next_solver.LineSearchStatus) == "failed"
                    stopped = true;
                    status = "line search failed";
                    break
                end

                theta = candidate;
                solver = next_solver;
                iteration = iteration+1;

                if iteration == 1 || mod(iteration,5) == 0
                    fprintf('  Completed %d updates.\n',iteration);
                end

                if diagnostics(2) < 1e-9 || diagnostics(3) < 1e-12
                    stopped = true;
                    status = "converged";
                end
            end

            if iteration == 0
                metrics = C.frozen;
            else
                fprintf('  Scoring autonomous budget %d...\n',budget);
                [P,B] = rollout(theta,V.history,V.initial,C,cfg);
                metrics = scoreForecast(P,B,V,C,cfg);
            end

            fit_P = predictNext(theta,fit_history,C.scales,cfg);
            e = fit_P-C.coefficients(:,targets);

            cp.theta = theta;
            cp.budget = budget;
            cp.actual_updates = iteration;
            cp.status = status;
            cp.objective = loss_function(theta);
            cp.fit_operator_RMSE = sqrt( ...
                sum(C.weights.*e.^2,'all')/(C.r^2*numel(targets)));
            cp.metrics = metrics;
            cp.score = metrics(end,2);

            run.checkpoints{c} = cp;
            save(run_files{k,seed},'run','-v7.3');

            fprintf(['  Budget %d, updates %d: spectrum %.5g, ' ...
                'preserved field %.5g.\n'], ...
                budget,iteration,cp.score,metrics(end,5));
        end

        run.selected_index = selectCheckpoint(run.checkpoints);
        run.finished = true;
        save(run_files{k,seed},'run','-v7.3');

        clear run cp old P B fit_P e
    end

    clear C Z V F T fit_history loss_function
end
clear noise_all

%% Collect results. These are mean errors, not ensemble forecasts.

all_rows = zeros(0,10);
selected_rows = zeros(0,8);
final_rows = zeros(0,8);
selected_metrics = zeros(numel(cfg.horizons),7,nc,numel(cfg.seeds));
max_initialization_difference = 0;

for k = 1:nc
    for seed = cfg.seeds
        D = load(run_files{k,seed},'run');
        R = D.run;
        clear D

        assert(R.finished && isequaln(R.cfg,cfg) ...
            && isequal(R.case_stamp,case_stamps(k,:)));

        if k == 1
            initial_reference{seed} = R.initial_theta;
        else
            max_initialization_difference = max( ...
                max_initialization_difference, ...
                max(abs(R.initial_theta-initial_reference{seed})));
        end

        for c = 1:numel(R.checkpoints)
            cp = R.checkpoints{c};
            m = cp.metrics(end,:);
            all_rows(end+1,:) = [k,seed,cp.budget,cp.actual_updates, ...
                cp.objective,cp.fit_operator_RMSE,m(1:2),m(4:5)];
        end

        cp = R.checkpoints{R.selected_index};
        m = cp.metrics(end,:);
        selected_rows(end+1,:) = [k,seed,cp.budget, ...
            cp.actual_updates,m(1:2),m(4:5)];
        selected_metrics(:,:,k,seed) = cp.metrics;

        cp = R.checkpoints{end};
        m = cp.metrics(end,:);
        final_rows(end+1,:) = [k,seed,cp.budget, ...
            cp.actual_updates,m(1:2),m(4:5)];
    end
end
assert(max_initialization_difference == 0);

names = {'case_id','seed','budget','actual_updates', ...
    'operator_RMSE','spectrum_RMSE','standard_error_Q','preserved_error_Q'};

selected_seed_table = addvars( ...
    array2table(selected_rows,'VariableNames',names), ...
    method_names(selected_rows(:,1)),rank_values(selected_rows(:,1)), ...
    'Before',1,'NewVariableNames',{'method','r'});

final_seed_table = addvars( ...
    array2table(final_rows,'VariableNames',names), ...
    method_names(final_rows(:,1)),rank_values(final_rows(:,1)), ...
    'Before',1,'NewVariableNames',{'method','r'});

checkpoint_table = array2table(all_rows,'VariableNames', ...
    {'case_id','seed','budget','actual_updates','fitting_objective', ...
    'fit_operator_RMSE','operator_RMSE','spectrum_RMSE', ...
    'standard_error_Q','preserved_error_Q'});

checkpoint_table = addvars(checkpoint_table, ...
    method_names(all_rows(:,1)),rank_values(all_rows(:,1)), ...
    'Before',1,'NewVariableNames',{'method','r'});

summary = zeros(nc,9);
statistics = zeros(nc,5);
final = zeros(nc,4);
horizon_rows = zeros(0,9);

for k = 1:nc
    T = selected_seed_table(selected_seed_table.case_id == k,:);
    b = baselines{k}(end,:);

    summary(k,:) = [sum(T.actual_updates > 0), ...
        mean(T.spectrum_RMSE), ...
        1-mean(T.spectrum_RMSE)/b(2), ...
        mean(T.standard_error_Q),mean(T.preserved_error_Q), ...
        b(2),b(4:6)];

    statistics(k,:) = [safeStd(T.spectrum_RMSE), ...
        safeStd(T.preserved_error_Q), ...
        sum(T.spectrum_RMSE < b(2)-1e-12), ...
        sum(T.preserved_error_Q < b(5)-1e-12), ...
        sum(T.preserved_error_Q < b(6)-1e-12)];

    T = final_seed_table(final_seed_table.case_id == k,:);
    final(k,:) = [mean(T.operator_RMSE),mean(T.spectrum_RMSE), ...
        mean(T.standard_error_Q),mean(T.preserved_error_Q)];

    for j = 1:numel(cfg.horizons)
        m = mean(selected_metrics(j,:,k,:),4);
        b = baselines{k}(j,:);
        horizon_rows(end+1,:) = [k,cfg.horizons(j), ...
            m(1:2),m(4:5),b(2),b(5:6)];
    end
end

validation_summary_table = array2table(summary,'VariableNames', ...
    {'n_trained_selected','mean_spectrum_RMSE', ...
    'spectral_skill_vs_own_frozen','mean_standard_error_Q', ...
    'mean_preserved_error_Q','frozen_spectrum_RMSE', ...
    'frozen_standard_error_Q','frozen_preserved_error_Q', ...
    'persistence_error_Q'});

validation_summary_table = addvars(validation_summary_table, ...
    method_names,rank_values,'Before',1, ...
    'NewVariableNames',{'method','r'});

seed_statistics_table = array2table(statistics,'VariableNames', ...
    {'std_spectrum_RMSE','std_preserved_error_Q','n_better_spectrum', ...
    'n_better_frozen_preserved','n_better_persistence'});

seed_statistics_table = addvars(seed_statistics_table, ...
    method_names,rank_values,'Before',1, ...
    'NewVariableNames',{'method','r'});

final_summary_table = array2table(final,'VariableNames', ...
    {'operator_RMSE','spectrum_RMSE','standard_error_Q','preserved_error_Q'});

final_summary_table = addvars(final_summary_table, ...
    method_names,rank_values,'Before',1, ...
    'NewVariableNames',{'method','r'});

selected_horizon_table = array2table(horizon_rows,'VariableNames', ...
    {'case_id','steps','operator_RMSE','spectrum_RMSE', ...
    'standard_error_Q','preserved_error_Q','frozen_spectrum_RMSE', ...
    'frozen_preserved_error_Q','persistence_error_Q'});

selected_horizon_table = addvars(selected_horizon_table, ...
    method_names(horizon_rows(:,1)),rank_values(horizon_rows(:,1)), ...
    'Before',1,'NewVariableNames',{'method','r'});

%% Optional comparison with completed rank-150 Code 35 runs.

pidmd_root = fileparts(fileparts(fileparts(source)));
control_file = fullfile(pidmd_root,'window_200','nn_35','nn_validation.mat');
rank_comparison_table = table;
final_rank_comparison_table = table;

if isfile(control_file)
    O = load(control_file,'cfg', ...
        'validation_summary_table','final_summary_table');

    keys = {'p','width','parameters','w','n_fit','n_development', ...
        'origins','horizons','seeds','budgets','l2','history_noise', ...
        'noise_seed','chunk','loss','selection'};

    compatible = isfield(O,'cfg') && isfield(O.cfg,'r') ...
        && O.cfg.r == 150 ...
        && isfield(O,'validation_summary_table') ...
        && isfield(O,'final_summary_table');

    for j = 1:numel(keys)
        compatible = compatible && isfield(O.cfg,keys{j}) ...
            && isequaln(O.cfg.(keys{j}),cfg.(keys{j}));
    end

    if compatible
        [found,old_rows] = ismember(method_names, ...
            string(O.validation_summary_table.method));
        [found_final,old_final] = ismember(method_names, ...
            string(O.final_summary_table.method));
        compatible = all(found) && all(found_final);
    end

    if compatible
        old = O.validation_summary_table(old_rows,:);
        old_final = O.final_summary_table(old_final,:);

        rank_comparison_table = table( ...
            [method_names;method_names], ...
            [150*ones(nc,1);rank_values], ...
            [old.n_trained_selected; ...
             validation_summary_table.n_trained_selected], ...
            [old.spectral_skill_vs_own_frozen; ...
             validation_summary_table.spectral_skill_vs_own_frozen], ...
            [old.mean_standard_error_Q; ...
             validation_summary_table.mean_standard_error_Q], ...
            [old.mean_preserved_error_Q; ...
             validation_summary_table.mean_preserved_error_Q], ...
            [old.persistence_error_Q; ...
             validation_summary_table.persistence_error_Q], ...
            'VariableNames',{'method','r','n_trained_selected', ...
            'spectral_skill_vs_own_frozen','standard_error_Q', ...
            'preserved_error_Q','persistence_error_Q'});

        final_rank_comparison_table = table( ...
            [method_names;method_names], ...
            [150*ones(nc,1);rank_values], ...
            [1-old_final.spectrum_RMSE./old.frozen_spectrum_RMSE; ...
             1-final_summary_table.spectrum_RMSE./ ...
             validation_summary_table.frozen_spectrum_RMSE], ...
            [old_final.standard_error_Q; ...
             final_summary_table.standard_error_Q], ...
            [old_final.preserved_error_Q; ...
             final_summary_table.preserved_error_Q], ...
            'VariableNames',{'method','r','spectral_skill_vs_own_frozen', ...
            'standard_error_Q','preserved_error_Q'});

        rank_comparison_table = sortrows( ...
            rank_comparison_table,{'method','r'});
        final_rank_comparison_table = sortrows( ...
            final_rank_comparison_table,{'method','r'});
    else
        warning('Code 35 settings do not match. Rank-150 comparison skipped.');
    end
    clear O old old_final
else
    fprintf('Rank-150 summaries not found. This comparison is skipped.\n');
end

disp(selected_seed_table)
disp(validation_summary_table)
disp(final_summary_table)
disp(seed_statistics_table)
if ~isempty(rank_comparison_table), disp(rank_comparison_table); end

max_baseline_difference
max_zero_correction_difference
max_initialization_difference

save(fullfile(out,'nn_validation.mat'), ...
    'cfg','source','case_files','case_stamps','run_files','baselines', ...
    'checkpoint_table','selected_seed_table','final_seed_table', ...
    'validation_summary_table','final_summary_table', ...
    'seed_statistics_table','selected_horizon_table', ...
    'control_file','rank_comparison_table','final_rank_comparison_table', ...
    'max_baseline_difference','max_zero_correction_difference', ...
    'max_initialization_difference','-v7.3');

writetable(checkpoint_table,fullfile(out,'all_checkpoints.csv'));
writetable(selected_seed_table,fullfile(out,'selected_seeds.csv'));
writetable(final_seed_table,fullfile(out,'final_seeds.csv'));
writetable(validation_summary_table,fullfile(out,'validation_summary.csv'));
writetable(final_summary_table,fullfile(out,'final_summary.csv'));
writetable(seed_statistics_table,fullfile(out,'seed_statistics.csv'));
writetable(selected_horizon_table,fullfile(out,'selected_horizons.csv'));

if ~isempty(rank_comparison_table)
    writetable(rank_comparison_table,fullfile(out,'rank_comparison.csv'));
    writetable(final_rank_comparison_table, ...
        fullfile(out,'final_rank_comparison.csv'));
end

fprintf('Saved NN results in %s\n',out);

%% Native MATLAB figures.

if make_plots
    labels = method_names+", r="+string(rank_values);

    figure('Color','w','Name','Code 38 selected checkpoints');
    subplot(1,2,1)
    bar(1:nc,validation_summary_table.spectral_skill_vs_own_frozen);
    yline(0,'k--');
    xticks(1:nc);
    xticklabels(labels);
    xtickangle(30);
    ylabel('Spectral skill versus own frozen baseline');
    grid on

    subplot(1,2,2)
    errorbar(1:nc,validation_summary_table.mean_preserved_error_Q, ...
        seed_statistics_table.std_preserved_error_Q,'o-');
    hold on
    plot(1:nc,validation_summary_table.frozen_preserved_error_Q,'s--');
    plot(1:nc,validation_summary_table.persistence_error_Q,'k:');
    hold off
    xticks(1:nc);
    xticklabels(labels);
    xtickangle(30);
    ylabel('20-step relative field error, residual preserved');
    grid on
    legend('NN mean and seed SD','Frozen DMD','Field persistence', ...
        'Location','best');

    figure('Color','w','Name','Code 38 all checkpoints');
    hold on
    for k = 1:nc
        curve = zeros(size(cfg.budgets));
        for j = 1:numel(cfg.budgets)
            rows = checkpoint_table.case_id == k ...
                & checkpoint_table.budget == cfg.budgets(j);
            curve(j) = mean(checkpoint_table.spectrum_RMSE(rows)) ...
                /baselines{k}(end,2);
        end
        plot(cfg.budgets,curve,'o-','DisplayName',labels(k));
    end
    yline(1,'k--','Frozen baseline','HandleVisibility','off');
    xlabel('Training update budget');
    ylabel('Spectrum RMSE / own frozen RMSE');
    grid on
    legend('Location','best');
    hold off
end

disp('Code 38 finished. One-step fitting, autonomous validation. No test evaluation.');
disp('All checkpoint and seed errors are saved. Means are not ensemble forecasts.');
disp('Budget zero is an untrained frozen-operator baseline.');
disp('Compare spectra against each method''s own baseline; field errors share measured Q.');
disp('Candidate ranks came from DMD field validation. These are validation results, not a fresh test.');
disp('The piDMD decoding preserves candidate shift structure. Neither axis is confirmed.');

%% Local functions.

function V = validationData(C,Z,cfg)
    H = max(cfg.horizons);
    no = numel(cfg.origins);
    target = (1:H)'+cfg.origins;
    assert(isequal(target(:)',cfg.n_fit+1:cfg.n_development));

    V.initial = C.B(:,cfg.origins);
    V.history = histories(Z,cfg.origins-cfg.w+1,cfg.p);
    V.P = reshape(C.coefficients(:,target(:)-cfg.w),C.q,H,no);
    V.B = reshape(C.B(:,target(:)),C.r,H,no);
    V.spectra = reshape(C.spectra(:,target(:)-cfg.w),C.r,H,no);
    V.geometry = C.geometry;
end

function X = histories(Z,targets,p)
    X = zeros(size(Z,1)*p,numel(targets));
    for j = 1:numel(targets)
        block = Z(:,targets(j)-p:targets(j)-1);
        X(:,j) = block(:);
    end
end

function F = entryFeatures(history,delta)
    q = numel(delta);
    p = size(history,1)/q;

    changes = (history(q+1:end,:)-history(1:end-q,:)) ...
        ./repmat(delta,p-1,1);

    grouped = [history(end-q+1:end,:);changes];
    F = reshape(permute(reshape(grouped,q,p,[]),[2 1 3]),p,[]);
end

function [F,T] = trainingData(history,target,noise,delta,p)
    q = numel(delta);
    n = numel(target);
    signs = [0 1 -1];
    F = zeros(p,3*n);
    T = zeros(1,3*n);

    for j = 1:3
        X = history+signs(j)*noise;
        slots = (j-1)*n+(1:n);
        F(:,slots) = entryFeatures(X,delta);
        change = (target-X(end-q+1:end,:))./delta;
        T(slots) = change(:)';
    end
end

function theta = initialTheta(cfg)
    W = sqrt(6/(cfg.p+cfg.width)) ...
        *(2*rand(cfg.width,cfg.p)-1);
    theta = [W(:);zeros(2*cfg.width+1,1)];
end

function [W,b,V,c] = unpack(t,cfg)
    n = cfg.p*cfg.width;
    m = cfg.width;
    W = reshape(t(1:n),m,cfg.p);
    b = t(n+(1:m));
    V = reshape(t(n+m+(1:m)),1,m);
    c = t(end);
end

function Y = nnForward(t,F,cfg)
    [W,b,V,c] = unpack(t,cfg);
    Y = zeros(1,size(F,2));

    for first = 1:cfg.chunk:size(F,2)
        index = first:min(first+cfg.chunk-1,size(F,2));
        Y(index) = V*tanh(W*F(:,index)+b)+c;
    end
end

function [loss,g] = networkLoss(t,F,T,weights,cfg)
    [W,b,V,c] = unpack(t,cfg);
    q = numel(weights);
    n = size(F,2);

    % Count repeated real-matrix entries.
    % Fixed structural zeros are excluded.
    denominator = (n/q)*sum(weights);
    loss = 0;

    gW = zeros(size(W));
    gb = zeros(size(b));
    gV = zeros(size(V));
    gc = 0;

    for first = 1:cfg.chunk:n
        index = first:min(first+cfg.chunk-1,n);
        X = F(:,index);
        weight = reshape(weights(mod(index-1,q)+1),1,[]);

        hidden = tanh(W*X+b);
        e = V*hidden+c-T(index);

        loss = loss+sum(weight.*e.^2)/denominator;
        de = (2/denominator)*(weight.*e);
        dh = (V'*de).*(1-hidden.^2);

        gW = gW+dh*X';
        gb = gb+sum(dh,2);
        gV = gV+de*hidden';
        gc = gc+sum(de);
    end

    loss = loss+0.5*cfg.l2*(sum(W.^2,'all')+sum(V.^2,'all'));
    g = [reshape(gW+cfg.l2*W,[],1);gb; ...
        reshape(gV+cfg.l2*V,[],1);gc];
end

function [P,next] = predictNext(t,history,s,cfg)
    q = numel(s.mu);
    correction = reshape( ...
        nnForward(t,entryFeatures(history,s.delta),cfg),q,[]);

    next = history(end-q+1:end,:)+s.delta.*correction;
    P = s.mu+s.sigma.*next;
end

function [P,B] = rollout(t,history,initial,C,cfg)
    H = max(cfg.horizons);
    no = size(initial,2);

    P = NaN(C.q,H,no);
    B = NaN(C.r,H,no);
    state = initial;

    for h = 1:H
        [a,z] = predictNext(t,history,C.scales,cfg);
        if any(~isfinite(a(:))) || any(~isfinite(z(:)))
            break
        end

        P(:,h,:) = reshape(a,C.q,1,no);

        for j = 1:no
            if all(isfinite(state(:,j)))
                state(:,j) = decode(C,a(:,j))*state(:,j);
            else
                state(:,j) = NaN;
            end
        end

        B(:,h,:) = reshape(state,C.r,1,no);
        history = [history(C.q+1:end,:);z];
    end
end

function metrics = scoreForecast(P,B,V,C,cfg)
    H = size(V.P,2);
    no = size(V.P,3);
    prediction = reshape(P,C.q,[]);
    target = reshape(V.spectra,C.r,[]);

    errors = Inf(1,size(prediction,2));
    last = [];
    roots = [];

    for j = 1:size(prediction,2)
        p = prediction(:,j);
        if any(~isfinite(p)), continue; end

        if ~isequal(p,last)
            roots = coefficientSpectrum(C,p);
            last = p;
        end

        if all(isfinite(roots))
            errors(j) = matchCost(target(:,j),roots);
        end
    end

    errors = reshape(errors,1,H,no);
    G = V.geometry;
    metrics = Inf(numel(cfg.horizons),7);

    for j = 1:numel(cfg.horizons)
        h = cfg.horizons(j);
        difference = P(:,1:h,:)-V.P(:,1:h,:);

        if all(isfinite(difference(:)))
            metrics(j,1) = sqrt( ...
                sum(C.weights.*difference.^2,'all')/(C.r^2*h*no));
        end

        metrics(j,2) = sqrt( ...
            sum(errors(:,1:h,:),'all')/(C.r*h*no));

        field = B(:,1:h,:)-V.B(:,1:h,:);

        if all(isfinite(field(:)))
            metrics(j,3:7) = fieldMetrics( ...
                B(:,1:h,:),V.B(:,1:h,:), ...
                G.field_energy(:,1:h,:), ...
                G.projection_energy(:,1:h,:), ...
                G.unresolved_energy(:,1:h,:), ...
                G.persistence_energy(:,1:h,:));
        else
            energy = sum(G.field_energy(:,1:h,:),'all');
            metrics(j,6) = sqrt( ...
                sum(G.persistence_energy(:,1:h,:),'all')/energy);
            metrics(j,7) = sqrt( ...
                sum(G.projection_energy(:,1:h,:),'all')/energy);
        end
    end
end

function best = selectCheckpoint(checkpoints)
    best = 1;
    for j = 2:numel(checkpoints)
        score = checkpoints{j}.score;
        previous = checkpoints{best}.score;

        if isfinite(score) ...
                && score < previous-1e-12*max(1,abs(previous))
            best = j;
        end
    end
end

function y = safeStd(x)
    y = Inf;
    if all(isfinite(x(:))), y = std(x); end
end

function checkGradient(cfg)
    rng(2035);
    t = 0.1*randn(cfg.parameters,1);
    F = randn(cfg.p,123);
    T = randn(1,123);
    weights = [1;2;2];

    small = cfg;
    small.chunk = 7;

    [a,g] = networkLoss(t,F,T,weights,small);
    [b,full] = networkLoss(t,F,T,weights,cfg);

    assert(abs(a-b) < 1e-12 && norm(g-full) < 1e-11);

    numerical = zeros(size(t));
    step = 1e-6;

    for j = 1:numel(t)
        plus = t;
        minus = t;
        plus(j) = plus(j)+step;
        minus(j) = minus(j)-step;

        numerical(j) = (networkLoss(plus,F,T,weights,small) ...
            -networkLoss(minus,F,T,weights,small))/(2*step);
    end

    relative = norm(g-numerical)/max(1,norm(g)+norm(numerical));
    assert(relative < 1e-6,'NN gradient check failed.');

    fprintf('Weighted gradient check relative error: %.3g.\n',relative);
end

function A = decode(C,p)
    if C.kind == "ordinary"
        A = reshape(p,C.r,C.r);
        return
    end

    A = zeros(C.r);
    for j = 1:numel(C.blocks)
        b = C.blocks{j};
        m = b.m;
        values = p(b.indices);
        re = reshape(values(1:m*m),m,m);

        if b.real_mode
            A(b.rows,b.rows) = re;
        else
            im = reshape(values(m*m+1:end),m,m);
            A(b.rows,b.rows) = [re,-im;im,re];
        end
    end
end

function e = coefficientSpectrum(C,p)
    if C.kind == "ordinary"
        e = eig(reshape(p,C.r,C.r));
        return
    end

    e = complex(zeros(C.r,1));
    next = 1;

    for j = 1:numel(C.blocks)
        b = C.blocks{j};
        m = b.m;
        values = p(b.indices);
        A = reshape(values(1:m*m),m,m);

        if ~b.real_mode
            A = A+1i*reshape(values(m*m+1:end),m,m);
        end

        roots = eig(A);
        if ~b.real_mode, roots = [roots;conj(roots)]; end

        e(next:next+numel(roots)-1) = roots;
        next = next+numel(roots);
    end
end

function values = fieldMetrics( ...
        prediction,truth,energy,projection,unresolved,persistence)

    difference = prediction-truth;
    e = norm(difference(:));
    denominator = sqrt(sum(energy(:)));

    values = [ ...
        e/max(norm(truth(:)),eps), ...
        hypot(e,sqrt(sum(projection(:))))/denominator, ...
        hypot(e,sqrt(sum(unresolved(:))))/denominator, ...
        sqrt(sum(persistence(:)))/denominator, ...
        sqrt(sum(projection(:)))/denominator];
end

function value = matchCost(a,b)
    scale = max([1;abs(a);abs(b)]);
    cost = abs(a/scale-b.'/scale).^2;
    order = minimumAssignment(cost);
    difference = scale*abs(a/scale-b(order)/scale);
    value = sum(difference.^2);
end

function assignment = minimumAssignment(cost)
    n = size(cost,1);
    u = zeros(n+1,1);
    v = u;
    matching = u;
    way = u;

    for row = 1:n
        matching(1) = row;
        column = 1;
        minimum = Inf(n+1,1);
        used = false(n+1,1);

        while true
            used(column) = true;
            current = matching(column);
            candidates = find(~used(2:end))+1;

            reduced = cost(current,candidates-1)' ...
                -u(current+1)-v(candidates);

            better = reduced < minimum(candidates);
            improved = candidates(better);
            minimum(improved) = reduced(better);
            way(improved) = column;

            [delta,index] = min(minimum(candidates));
            next = candidates(index);
            active = find(used);

            u(matching(active)+1) = u(matching(active)+1)+delta;
            v(active) = v(active)-delta;
            minimum(~used) = minimum(~used)-delta;

            column = next;
            if matching(column) == 0, break; end
        end

        while column ~= 1
            previous = way(column);
            matching(column) = matching(previous);
            column = previous;
        end
    end

    assignment = zeros(n,1);
    for j = 2:n+1
        assignment(matching(j)) = j-1;
    end
end

function path = chooseFile(path,message)
    if isfile(path), return; end
    [file,folder] = uigetfile('*.mat',message);
    assert(~isequal(file,0),'No file selected.');
    path = fullfile(folder,file);
end