% Code 40: matched one-step-reset versus five-step-recursive training.
% Four Code 37 cases, five seeds, the same 57-parameter shared NN.
clear; clc;
make_plots = true;

assert(exist('lbfgsupdate','file') ~= 0, ...
    'Deep Learning Toolbox with lbfgsupdate is required.');

source = chooseFile(fullfile(pwd,'kolmogorov_high_rank_results', ...
    'pidmd_shift','rank_sweep_36','selected_windows_37', ...
    'selected_window_comparison.mat'), ...
    'Select the Code 37 comparison file');

M = load(source,'cfg','case_files','validation_table', ...
    'protocol_table','verification_table');

cfg.version = 1;
cfg.preparation_cfg = M.cfg;
cfg.ranks = [100 100 50 50];
cfg.dimensions = [1 1 2 2];
cfg.w = 200;
cfg.p = 5;
cfg.width = 8;
cfg.K = 5;
cfg.parameters = (cfg.p+1)*cfg.width+cfg.width+1;
cfg.n_fit = 320;
cfg.n_development = 400;
cfg.origins = [320 340 360 380];
cfg.horizons = [1 5 10 20];
cfg.seeds = 1:5;
cfg.budgets = [0 1 10 20 40 80];
cfg.training_names = ["One-step reset";"Recursive-5"];
cfg.l2 = 1e-4;
cfg.history_noise = 0.01;
cfg.noise_seed = 100;
cfg.chunk = 65536;
cfg.noise_reference_coefficients = 150^2;
cfg.loss = ['Weighted mean squared normalized operator-level error ' ...
    'divided by increment scale, plus L2'];
cfg.selection = ...
    '20-step matched-spectrum validation RMSE; earlier wins ties';
cfg.augmentation = ['Identical clean/plus/minus initial histories; ' ...
    'no new noise within a sequence'];
cfg.inputs = ...
    'Latest scaled coefficient and four scaled past differences only';
cfg.symmetry_confirmed = false;
cfg.test_evaluated = false;
cfg.previously_explored_record = true;

assert(cfg.parameters == 57 && isequal(M.cfg.ranks,cfg.ranks) ...
    && isequal(M.cfg.dimensions,cfg.dimensions) && M.cfg.w == cfg.w ...
    && M.cfg.p == cfg.p && M.cfg.n_fit == cfg.n_fit ...
    && M.cfg.n_development == cfg.n_development ...
    && isequal(M.cfg.origins,cfg.origins) ...
    && isequal(M.cfg.horizons,cfg.horizons));

assert(numel(M.case_files) == 4 && all(M.protocol_table.ready_for_nn) ...
    && all(M.verification_table.audited_windows == ...
    cfg.n_development-cfg.w));

fit_targets = cfg.p+1:cfg.n_fit-cfg.w;
starts = cfg.p+1:cfg.n_fit-cfg.w-cfg.K+1;

assert(numel(starts) == 111 && cfg.w+starts(1) == 206 ...
    && cfg.w+starts(end)+cfg.K-1 == cfg.n_fit);

out = fullfile(fileparts(source),'nn_40');
if ~isfolder(out), mkdir(out); end

gradient_check_table = checkSequenceGradient(cfg);
disp(gradient_check_table)

rng(cfg.noise_seed);
noise_all = cfg.history_noise*randn( ...
    cfg.noise_reference_coefficients,cfg.p,numel(starts));

case_files = M.case_files;
nc = numel(case_files);
nt = numel(cfg.training_names);
ns = numel(cfg.seeds);
rank_values = cfg.ranks(:);
methods = strings(nc,1);
run_files = cell(nc,nt,ns);
baselines = cell(nc,1);
case_stamps = zeros(nc,2);
baseline_checks = zeros(nc,2);
protocol_rows = zeros(0,8);

fprintf('40 runs: four cases, two training methods, five seeds.\n');
fprintf('111 fitting sequences; 555 target pairs; 115 unique target times.\n');
fprintf('Both methods use identical initial histories, noise, targets and initial weights.\n');
fprintf('One-step reset supplies measured operators between fitting steps.\n');
fprintf('Recursive-5 supplies predicted operators between fitting steps.\n');
fprintf('Scales stay fixed. Only operator error and the same L2 penalty enter training.\n');
fprintf('Budget zero is frozen DMD. Completed runs are reused.\n');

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
    C = D.C;
    assert(isequaln(D.saved_cfg,M.cfg));
    clear D

    assert(C.ready_for_nn && C.r == cfg.ranks(k) ...
        && C.dimension == cfg.dimensions(k) ...
        && isequal(C.fit_targets,fit_targets) ...
        && C.q <= cfg.noise_reference_coefficients);

    methods(k) = C.name;
    baselines{k} = C.frozen;

    reference = [C.r,C.frozen(end,1:2),C.frozen(end,4:5), ...
        C.diagnostic(end,4:5),C.frozen(end,6:7)];

    assert(string(C.name) == M.validation_table.method(k) ...
        && max(abs(reference-M.validation_table{k,2:end})) < 1e-12);

    Z = (C.coefficients-C.scales.mu)./C.scales.sigma;
    data = sequenceData(Z,starts,noise_all(1:C.q,:,:),C,cfg);
    fit_history = histories(Z,fit_targets,cfg.p);
    V = validationData(C,Z,cfg);

    rng(cfg.seeds(1));
    initial = initialTheta(cfg);
    [P,B] = rollout(initial,V.history,V.initial,C,cfg);
    zero = scoreForecast(P,B,V,C,cfg);
    baseline_checks(k,1) = relativeDifference(zero,C.frozen);

    O = V;
    G = C.geometry;
    H = max(cfg.horizons);

    O.geometry.field_energy = ...
        reshape(G.rolling_field_energy,1,H,[]);
    O.geometry.projection_energy = ...
        reshape(G.rolling_projection_energy,1,H,[]);
    O.geometry.unresolved_energy = ...
        reshape(G.rolling_unresolved_energy,1,H,[]);
    O.geometry.persistence_energy = ...
        reshape(G.rolling_persistence_energy,1,H,[]);

    val_targets = cfg.n_fit-cfg.w+1:cfg.n_development-cfg.w;
    val_history = histories(Z,val_targets,cfg.p);
    P = C.coefficients(:,val_targets-1);
    B = observedStates(P,C,cfg.w+val_targets);

    rolling_base = scoreForecast(reshape(P,C.q,H,[]), ...
        reshape(B,C.r,H,[]),O,C,cfg);

    baseline_checks(k,2) = relativeDifference( ...
        rolling_base(end,:),C.rolling_previous);

    assert(all(baseline_checks(k,:) < 1e-8), ...
        'Baseline reproduction failed.');

    clear P B zero initial G

    for mode = 1:nt
        recursive = mode == 2;
        loss_function = @(theta) sequenceLoss(theta,data,recursive,cfg);

        protocol_rows(end+1,:) = [k,mode,C.q,numel(starts), ...
            3*numel(starts),cfg.K*numel(starts), ...
            numel(fit_targets),cfg.n_fit];

        for seed = cfg.seeds
            run_files{k,mode,seed} = fullfile(out, ...
                sprintf('case_%d_training_%d_seed_%d.mat',k,mode,seed));

            reuse = false;
            if isfile(run_files{k,mode,seed})
                old = load(run_files{k,mode,seed},'run');
                reuse = old.run.finished && isequaln(old.run.cfg,cfg) ...
                    && isequal(old.run.case_stamp,stamp);
            end

            if reuse
                fprintf('Reusing %s, %s, seed %d.\n', ...
                    C.name,cfg.training_names(mode),seed);
                clear old
                continue
            end

            rng(seed);
            theta = initialTheta(cfg);

            run.cfg = cfg;
            run.case_id = k;
            run.training_id = mode;
            run.method = C.name;
            run.training = cfg.training_names(mode);
            run.rank = C.r;
            run.seed = seed;
            run.case_stamp = stamp;
            run.case_file = case_files{k};
            run.scales = C.scales;
            run.initial_theta = theta;
            run.baseline = C.frozen;
            run.finished = false;
            run.checkpoints = cell(numel(cfg.budgets),1);

            solver = lbfgsState(HistorySize=20);
            iteration = 0;
            stopped = false;
            status = "active";

            fprintf('\nTraining %s, r=%d, %s, seed %d...\n', ...
                C.name,C.r,cfg.training_names(mode),seed);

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
                e = fit_P-C.coefficients(:,fit_targets);

                cp.theta = theta;
                cp.budget = budget;
                cp.actual_updates = iteration;
                cp.status = status;
                cp.objective = loss_function(theta);
                cp.fit_operator_RMSE = sqrt( ...
                    sum(C.weights.*e.^2,'all') ...
                    /(C.r^2*numel(fit_targets)));
                cp.metrics = metrics;
                cp.score = metrics(end,2);

                run.checkpoints{c} = cp;
                save(run_files{k,mode,seed},'run','-v7.3');

                fprintf(['  Budget %d, updates %d: spectrum %.5g, ' ...
                    'preserved field %.5g.\n'], ...
                    budget,iteration,cp.score,metrics(end,5));
            end

            run.selected_index = selectCheckpoint(run.checkpoints);

            if iteration == 0
                run.final_rolling_metrics = rolling_base;
            else
                P = predictNext(theta,val_history,C.scales,cfg);
                B = observedStates(P,C,cfg.w+val_targets);
                run.final_rolling_metrics = scoreForecast( ...
                    reshape(P,C.q,H,[]),reshape(B,C.r,H,[]),O,C,cfg);
            end

            run.finished = true;
            save(run_files{k,mode,seed},'run','-v7.3');
            clear run cp old P B fit_P e
        end
        clear loss_function
    end
    clear C Z V O data fit_history val_history
end
clear noise_all

%% Summaries. Seed means are means of errors.

all_rows = zeros(0,11);
selected_rows = zeros(0,9);
final_rows = zeros(0,12);

selected_metrics = zeros(numel(cfg.horizons),7,nc,nt,ns);
final_metrics = selected_metrics;
max_initialization_difference = 0;

for k = 1:nc
    for mode = 1:nt
        for seed = cfg.seeds
            D = load(run_files{k,mode,seed},'run');
            R = D.run;
            clear D

            assert(R.finished && isequaln(R.cfg,cfg) ...
                && isequal(R.case_stamp,case_stamps(k,:)));

            if k == 1 && mode == 1
                initial_reference{seed} = R.initial_theta;
            else
                max_initialization_difference = max( ...
                    max_initialization_difference, ...
                    max(abs(R.initial_theta-initial_reference{seed})));
            end

            for c = 1:numel(R.checkpoints)
                cp = R.checkpoints{c};
                m = cp.metrics(end,:);
                all_rows(end+1,:) = [k,mode,seed,cp.budget, ...
                    cp.actual_updates,cp.objective, ...
                    cp.fit_operator_RMSE,m(1:2),m(4:5)];
            end

            cp = R.checkpoints{R.selected_index};
            m = cp.metrics(end,:);

            selected_rows(end+1,:) = [k,mode,seed,cp.budget, ...
                cp.actual_updates,m(1:2),m(4:5)];
            selected_metrics(:,:,k,mode,seed) = cp.metrics;

            cp = R.checkpoints{end};
            m = cp.metrics(end,:);
            o = R.final_rolling_metrics(end,:);

            final_rows(end+1,:) = [k,mode,seed,cp.budget, ...
                cp.actual_updates,m(1:2),m(4:5),o(1:2),o(5)];
            final_metrics(:,:,k,mode,seed) = cp.metrics;
        end
    end
end
assert(max_initialization_difference == 0);

protocol_table = array2table(protocol_rows,'VariableNames', ...
    {'case_id','training_id','operator_coefficients','n_clean_sequences', ...
    'n_augmented_sequences','target_pairs_per_clean_sequence_set', ...
    'unique_target_times','last_fitting_target_snapshot'});
protocol_table = labelRows( ...
    protocol_table,methods,rank_values,cfg.training_names);

checkpoint_table = array2table(all_rows,'VariableNames', ...
    {'case_id','training_id','seed','budget','actual_updates', ...
    'fitting_objective','fit_one_step_operator_RMSE', ...
    'operator_RMSE','spectrum_RMSE','standard_error_Q','preserved_error_Q'});
checkpoint_table = labelRows( ...
    checkpoint_table,methods,rank_values,cfg.training_names);

names = {'case_id','training_id','seed','budget','actual_updates', ...
    'operator_RMSE','spectrum_RMSE','standard_error_Q','preserved_error_Q'};

selected_seed_table = array2table(selected_rows,'VariableNames',names);
selected_seed_table = labelRows( ...
    selected_seed_table,methods,rank_values,cfg.training_names);

final_seed_table = array2table(final_rows,'VariableNames', ...
    [names,{'rolling_operator_RMSE','rolling_spectrum_RMSE', ...
    'rolling_preserved_error_Q'}]);
final_seed_table = labelRows( ...
    final_seed_table,methods,rank_values,cfg.training_names);

summary_rows = zeros(0,14);
final_summary_rows = zeros(0,12);
horizon_rows = zeros(0,11);

for k = 1:nc
    b = baselines{k}(end,:);

    for mode = 1:nt
        T = selected_seed_table(selected_seed_table.case_id == k ...
            & selected_seed_table.training_id == mode,:);

        summary_rows(end+1,:) = [k,mode,sum(T.actual_updates > 0), ...
            mean(T.spectrum_RMSE),1-mean(T.spectrum_RMSE)/b(2), ...
            mean(T.preserved_error_Q),safeStd(T.spectrum_RMSE), ...
            safeStd(T.preserved_error_Q),b(2),b(5:6), ...
            sum(T.spectrum_RMSE < b(2)-1e-12), ...
            sum(T.preserved_error_Q < b(5)-1e-12), ...
            sum(T.preserved_error_Q < b(6)-1e-12)];

        T = final_seed_table(final_seed_table.case_id == k ...
            & final_seed_table.training_id == mode,:);

        final_summary_rows(end+1,:) = [k,mode, ...
            mean(T.operator_RMSE),mean(T.spectrum_RMSE), ...
            1-mean(T.spectrum_RMSE)/b(2),mean(T.standard_error_Q), ...
            mean(T.preserved_error_Q),safeStd(T.preserved_error_Q), ...
            mean(T.rolling_operator_RMSE),mean(T.rolling_spectrum_RMSE), ...
            mean(T.rolling_preserved_error_Q),b(6)];

        for stage = 1:2
            X = selected_metrics;
            if stage == 2, X = final_metrics; end

            for j = 1:numel(cfg.horizons)
                m = reshape(X(j,:,k,mode,:),7,ns);
                b0 = baselines{k}(j,:);

                horizon_rows(end+1,:) = [k,mode,stage,cfg.horizons(j), ...
                    mean(m(1,:)),mean(m(2,:)),mean(m(4,:)), ...
                    mean(m(5,:)),b0(2),b0(5:6)];
            end
        end
    end
end

validation_summary_table = array2table(summary_rows,'VariableNames', ...
    {'case_id','training_id','n_trained_selected','mean_spectrum_RMSE', ...
    'spectral_skill_vs_own_frozen','mean_preserved_error_Q', ...
    'std_spectrum_RMSE','std_preserved_error_Q','frozen_spectrum_RMSE', ...
    'frozen_preserved_error_Q','persistence_error_Q', ...
    'n_better_spectrum','n_better_frozen_field','n_better_persistence'});
validation_summary_table = labelRows( ...
    validation_summary_table,methods,rank_values,cfg.training_names);

final_summary_table = array2table(final_summary_rows,'VariableNames', ...
    {'case_id','training_id','operator_RMSE','spectrum_RMSE', ...
    'spectral_skill_vs_own_frozen','standard_error_Q','preserved_error_Q', ...
    'std_preserved_error_Q','rolling_operator_RMSE', ...
    'rolling_spectrum_RMSE','rolling_preserved_error_Q', ...
    'autonomous_persistence_error_Q'});
final_summary_table = labelRows( ...
    final_summary_table,methods,rank_values,cfg.training_names);

horizon_table = array2table(horizon_rows,'VariableNames', ...
    {'case_id','training_id','stage_id','steps','operator_RMSE', ...
    'spectrum_RMSE','standard_error_Q','preserved_error_Q', ...
    'frozen_spectrum_RMSE','frozen_preserved_error_Q','persistence_error_Q'});
horizon_table = labelRows( ...
    horizon_table,methods,rank_values,cfg.training_names);

stages = ["Selected";"Final"];
horizon_table.stage = stages(horizon_table.stage_id);

paired = zeros(nc,7);
for k = 1:nc
    A = selected_seed_table(selected_seed_table.case_id == k ...
        & selected_seed_table.training_id == 1,:);
    B = selected_seed_table(selected_seed_table.case_id == k ...
        & selected_seed_table.training_id == 2,:);

    A = sortrows(A,'seed');
    B = sortrows(B,'seed');
    assert(isequal(A.seed,B.seed));

    paired(k,:) = [k,mean(A.spectrum_RMSE),mean(B.spectrum_RMSE), ...
        mean(A.preserved_error_Q),mean(B.preserved_error_Q), ...
        sum(B.spectrum_RMSE < A.spectrum_RMSE-1e-12), ...
        sum(B.preserved_error_Q < A.preserved_error_Q-1e-12)];
end

paired_comparison_table = array2table(paired,'VariableNames', ...
    {'case_id','reset_spectrum_RMSE','recursive_spectrum_RMSE', ...
    'reset_preserved_error_Q','recursive_preserved_error_Q', ...
    'n_recursive_better_spectrum','n_recursive_better_field'});

paired_comparison_table = addvars(paired_comparison_table, ...
    methods,rank_values,'Before',1,'NewVariableNames',{'method','r'});

verification_table = table(methods,rank_values, ...
    baseline_checks(:,1),baseline_checks(:,2), ...
    'VariableNames',{'method','r','autonomous_baseline_difference', ...
    'rolling_baseline_difference'});

disp(protocol_table)
disp(validation_summary_table)
disp(final_summary_table)
disp(paired_comparison_table)
disp(verification_table)
max_initialization_difference

save(fullfile(out,'recursive_comparison.mat'), ...
    'cfg','source','case_files','case_stamps','run_files','baselines', ...
    'protocol_table','gradient_check_table','checkpoint_table', ...
    'selected_seed_table','final_seed_table','validation_summary_table', ...
    'final_summary_table','paired_comparison_table','horizon_table', ...
    'verification_table','max_initialization_difference','-v7.3');

names = {'protocol','gradient_checks','all_checkpoints','selected_seeds', ...
    'final_seeds','validation_summary','final_summary', ...
    'paired_comparison','horizons','verification'};
tables = {protocol_table,gradient_check_table,checkpoint_table, ...
    selected_seed_table,final_seed_table,validation_summary_table, ...
    final_summary_table,paired_comparison_table,horizon_table,verification_table};

for j = 1:numel(names)
    writetable(tables{j},fullfile(out,[names{j} '.csv']));
end
fprintf('Results saved in %s\n',out);

%% Native MATLAB plots.

if make_plots
    labels = methods+", r="+string(rank_values);

    figure('Color','w','Name','Code 40 autonomous spectral learning');
    for k = 1:nc
        subplot(2,2,k);
        hold on

        for mode = 1:nt
            curve = zeros(size(cfg.budgets));

            for j = 1:numel(cfg.budgets)
                T = checkpoint_table(checkpoint_table.case_id == k ...
                    & checkpoint_table.training_id == mode ...
                    & checkpoint_table.budget == cfg.budgets(j),:);
                curve(j) = mean(T.spectrum_RMSE)/baselines{k}(end,2);
            end

            plot(cfg.budgets,curve,'o-', ...
                'DisplayName',cfg.training_names(mode));
        end

        yline(1,'k:','HandleVisibility','off');
        title(labels(k));
        xlabel('Training update budget');
        ylabel('Spectrum RMSE / own frozen RMSE');
        grid on
        legend('Location','best');
        hold off
    end

    figure('Color','w','Name','Code 40 final autonomous field forecasts');
    for k = 1:nc
        subplot(2,2,k);
        hold on

        for mode = 1:nt
            T = horizon_table(horizon_table.case_id == k ...
                & horizon_table.training_id == mode ...
                & horizon_table.stage_id == 2,:);
            plot(T.steps,T.preserved_error_Q,'o-', ...
                'DisplayName',cfg.training_names(mode));
        end

        plot(cfg.horizons,baselines{k}(:,5),'k--', ...
            'DisplayName','Frozen DMD');
        plot(cfg.horizons,baselines{k}(:,6),'k:', ...
            'DisplayName','Field persistence');

        title(labels(k));
        xlabel('Forecast steps');
        ylabel('Relative field error, residual preserved');
        grid on
        legend('Location','best');
        hold off
    end
end

disp('Code 40 finished. Both policies use matched fitting sequences. Validation only.');
disp('The new reset control differs from Code 38 in target repetition and initial-sequence noise.');
disp('Budget zero is frozen DMD. Every seed and checkpoint is retained.');
disp('Training uses operator error, not field loss or a spectral loss.');
disp('No new observations enter autonomous forecasts after their origins.');
disp('The piDMD structure is retained. Neither candidate shift symmetry is confirmed.');

%% Local functions.

function D = sequenceData(Z,starts,noise,C,cfg)
    n = numel(starts);
    q = C.q;
    X = histories(Z,starts,cfg.p);

    D.history = reshape(permute( ...
        reshape(X,q,cfg.p,n),[2 1 3]),cfg.p,[]);
    D.noise = reshape(permute(noise,[2 1 3]),cfg.p,[]);

    targets = (0:cfg.K-1)'+starts;
    assert(max(targets(:)) <= cfg.n_fit-cfg.w);

    Y = reshape(Z(:,targets(:)),q,cfg.K,n);
    D.target = reshape(permute(Y,[2 1 3]),cfg.K,[]);
    D.delta = C.scales.delta;
    D.weights = C.weights;
end

function [loss,g] = sequenceLoss(t,D,recursive,cfg)
    [W,b,V,c] = unpack(t,cfg);
    q = numel(D.weights);
    N = size(D.history,2);
    K = size(D.target,1);
    denominator = 3*(N/q)*sum(D.weights)*K;

    signs = [0 1 -1];
    loss = 0;
    gW = zeros(size(W));
    gb = zeros(size(b));
    gV = zeros(size(V));
    gc = 0;

    for first = 1:cfg.chunk:3*N
        index = first:min(first+cfg.chunk-1,3*N);
        base = mod(index-1,N)+1;
        coefficient = mod(base-1,q)+1;
        sign = signs(floor((index-1)/N)+1);

        state = D.history(:,base)+D.noise(:,base).*sign;
        delta = reshape(D.delta(coefficient),1,[]);
        weight = reshape(D.weights(coefficient),1,[]);
        truth = D.target(:,base);
        n = numel(index);

        features = zeros(cfg.p,n,K);
        hidden = zeros(cfg.width,n,K);
        errors = zeros(K,n);

        for h = 1:K
            F = [state(end,:);diff(state,1,1)./delta];
            A = tanh(W*F+b);
            prediction = state(end,:)+delta.*(V*A+c);
            e = (prediction-truth(h,:))./delta;

            loss = loss+sum(weight.*e.^2)/denominator;
            features(:,:,h) = F;
            hidden(:,:,h) = A;
            errors(h,:) = e;

            next = prediction;
            if ~recursive, next = truth(h,:); end
            state = [state(2:end,:);next];
        end

        carry = zeros(cfg.p,n);

        for h = K:-1:1
            gz = (2/denominator)*weight.*errors(h,:)./delta;
            if recursive, gz = gz+carry(end,:); end

            gout = delta.*gz;
            A = hidden(:,:,h);
            F = features(:,:,h);
            dh = (V'*gout).*(1-A.^2);

            gW = gW+dh*F';
            gb = gb+sum(dh,2);
            gV = gV+gout*A';
            gc = gc+sum(gout);

            if recursive
                df = W'*dh;
                next_carry = [zeros(1,n);carry(1:end-1,:)];
                next_carry(end,:) = next_carry(end,:)+gz+df(1,:);
                differences = df(2:end,:)./delta;

                next_carry(1:end-1,:) = ...
                    next_carry(1:end-1,:)-differences;
                next_carry(2:end,:) = ...
                    next_carry(2:end,:)+differences;

                carry = next_carry;
            end
        end
    end

    loss = loss+0.5*cfg.l2*(sum(W.^2,'all')+sum(V.^2,'all'));
    g = [reshape(gW+cfg.l2*W,[],1);gb; ...
        reshape(gV+cfg.l2*V,[],1);gc];
end

function T = checkSequenceGradient(cfg)
    rng(2040);
    t = 0.1*randn(cfg.parameters,1);

    D.history = randn(cfg.p,21);
    D.noise = 0.01*randn(cfg.p,21);
    D.target = randn(cfg.K,21);
    D.weights = [1;2;2];
    D.delta = [0.3;0.7;1.2];

    small = cfg;
    small.chunk = 7;
    result = zeros(2,3);

    for mode = 1:2
        [a,g] = sequenceLoss(t,D,mode==2,small);
        [b,full] = sequenceLoss(t,D,mode==2,cfg);
        numerical = zeros(size(t));
        step = 1e-6;

        for j = 1:numel(t)
            plus = t;
            minus = t;
            plus(j) = plus(j)+step;
            minus(j) = minus(j)-step;

            numerical(j) = (sequenceLoss(plus,D,mode==2,small) ...
                -sequenceLoss(minus,D,mode==2,small))/(2*step);
        end

        relative = norm(g-numerical)/max(1,norm(g)+norm(numerical));
        result(mode,:) = [relative,abs(a-b),norm(g-full)];
    end

    assert(all(result(:,1)<1e-6) && all(result(:,2:3)<1e-10,'all'), ...
        'Sequence gradient or chunk check failed.');

    D.target = D.target(1,:);
    [a,g] = sequenceLoss(t,D,false,small);
    [b,f] = sequenceLoss(t,D,true,small);

    assert(abs(a-b)<1e-12 && norm(g-f)<1e-11, ...
        'Single-step policy check failed.');

    T = array2table(result,'VariableNames', ...
        {'gradient_relative_error','chunk_loss_difference', ...
        'chunk_gradient_difference'});
    T = addvars(T,cfg.training_names, ...
        'Before',1,'NewVariableNames','training');
end

function T = labelRows(T,methods,ranks,training)
    T = addvars(T,methods(T.case_id),ranks(T.case_id), ...
        training(T.training_id),'Before',1, ...
        'NewVariableNames',{'method','r','training'});
end

function B = observedStates(P,C,snapshots)
    B = NaN(C.r,numel(snapshots));
    for j = 1:numel(snapshots)
        if all(isfinite(P(:,j)))
            B(:,j) = decode(C,P(:,j))*C.B(:,snapshots(j)-1);
        end
    end
end

function d = relativeDifference(a,b)
    if ~isequal(size(a),size(b)) ...
            || any(isnan(a(:))) || any(isnan(b(:)))
        d = Inf;
        return
    end

    finite = isfinite(a) & isfinite(b);
    if any(isfinite(a(:)) ~= isfinite(b(:))) ...
            || any(a(~finite) ~= b(~finite))
        d = Inf;
        return
    end

    if ~any(finite(:))
        d = 0;
        return
    end

    d = max(abs(a(finite)-b(finite))./max(1,abs(b(finite))));
end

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

    values = [e/max(norm(truth(:)),eps), ...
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