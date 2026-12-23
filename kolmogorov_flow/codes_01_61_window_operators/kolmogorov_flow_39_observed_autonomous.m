% Code 39: observed-history versus autonomous Code 38 diagnostics.
% Saved weights only. Clean fitting errors. No training or new selection.
clear; clc;
make_plots = true;

source = chooseFile(fullfile(pwd,'kolmogorov_high_rank_results', ...
    'pidmd_shift','rank_sweep_36','selected_windows_37','nn_38', ...
    'nn_validation.mat'),'Select nn_validation.mat from Code 38');

S = load(source,'cfg','case_files','case_stamps','run_files', ...
    'validation_summary_table','final_summary_table');
cfg = S.cfg;

assert(isequal(cfg.ranks,[100 100 50 50]) && cfg.parameters == 57 ...
    && cfg.w == 200 && cfg.p == 5 && cfg.n_fit == 320 ...
    && cfg.n_development == 400 && isequal(cfg.seeds,1:5) ...
    && isequal(cfg.origins,[320 340 360 380]) ...
    && isequal(cfg.horizons,[1 5 10 20]));

settings.version = 1;
settings.training_cfg = cfg;
settings.retrain = false;
settings.select_new_model = false;
settings.test_evaluated = false;

out = fullfile(fileparts(source),'diagnostics_39');
if ~isfolder(out), mkdir(out); end

nc = numel(S.case_files);
ns = numel(cfg.seeds);
nb = numel(cfg.budgets);
nh = numel(cfg.horizons);
H = max(cfg.horizons);

fit_targets = cfg.p+1:cfg.n_fit-cfg.w;
val_targets = cfg.n_fit-cfg.w+1:cfg.n_development-cfg.w;

assert(isequal(cfg.w+fit_targets,206:320));
assert(isequal(cfg.w+val_targets,321:400));

coverage_table = table(["Fitting";"Validation";"Validation"], ...
    ["Observed one-step";"Observed one-step";"Autonomous blocks"], ...
    [115;80;4],[1;1;20],[206;321;321],[320;400;400],[115;80;80], ...
    'VariableNames',{'block','protocol','n_origins','steps', ...
    'first_target','last_target','target_pairs'});

disp(coverage_table)
fprintf('All Code 38 checkpoints are evaluated without changing their weights.\n');
fprintf('Rolling predictions receive observed history and state before every target.\n');
fprintf('Autonomous errors are reused from Code 38 on the same target frames.\n');
fprintf('Completed diagnostic seeds are reused. No new model is selected.\n');

method_names = strings(nc,1);
rank_values = cfg.ranks(:);
rows = zeros(0,18);
hrows = zeros(0,13);
baseline_rows = zeros(0,10);
checks = zeros(nc,7);
audit_files = cell(nc,ns);

for k = 1:nc
    case_file = S.case_files{k};

    if ~isfile(case_file)
        case_file = chooseFile(fullfile(fileparts(fileparts(source)), ...
            sprintf('selected_window_case_%d.mat',k)), ...
            'Select the matching Code 37 case');
    end

    info = dir(case_file);
    case_stamp = [info.bytes info.datenum];

    assert(isequal(case_stamp,S.case_stamps(k,:)), ...
        'An operator case changed after Code 38.');

    D = load(case_file,'C','saved_cfg');
    assert(isequaln(D.saved_cfg,cfg.preparation_cfg));
    C = D.C;
    clear D

    assert(C.ready_for_nn && C.r == cfg.ranks(k) ...
        && C.dimension == cfg.dimensions(k) ...
        && isequal(C.fit_targets,fit_targets));

    method_names(k) = C.name;
    Z = (C.coefficients-C.scales.mu)./C.scales.sigma;
    Xfit = histories(Z,fit_targets,cfg.p);
    Xval = histories(Z,val_targets,cfg.p);
    V = validationData(C,Z,cfg);

    % Rolling reconstruction retains the previous observed residual each time.
    G = C.geometry;
    V.geometry.field_energy = reshape(G.rolling_field_energy,1,H,[]);
    V.geometry.projection_energy = reshape(G.rolling_projection_energy,1,H,[]);
    V.geometry.unresolved_energy = reshape(G.rolling_unresolved_energy,1,H,[]);
    V.geometry.persistence_energy = reshape(G.rolling_persistence_energy,1,H,[]);
    clear G

    % Previous-operator baselines on exactly the same frames.
    Pf = C.coefficients(:,fit_targets-1);
    Bf = observedStates(Pf,C,cfg.w+fit_targets);
    fit_base = cleanMetrics(Pf,Bf,C,fit_targets);

    Pv = C.coefficients(:,val_targets-1);
    Bv = observedStates(Pv,C,cfg.w+val_targets);
    val_base = cleanMetrics(Pv,Bv,C,val_targets);

    observed_base = scoreForecast(reshape(Pv,C.q,H,[]), ...
        reshape(Bv,C.r,H,[]),V,C,cfg);

    checks(k,1) = relativeDifference( ...
        observed_base(end,:),C.rolling_previous);

    assert(checks(k,1) < 1e-9, ...
        'Code 37 rolling baseline was not reproduced.');

    for j = 1:nh
        baseline_rows(end+1,:) = ...
            [k,cfg.horizons(j),1,observed_base(j,:)];
        baseline_rows(end+1,:) = ...
            [k,cfg.horizons(j),2,C.frozen(j,:)];
    end

    clear Pf Bf Pv Bv
    fprintf('\nChecking %s, r=%d...\n',C.name,C.r);

    for seed = cfg.seeds
        run_file = S.run_files{k,seed};

        if ~isfile(run_file)
            run_file = chooseFile(fullfile(fileparts(source), ...
                sprintf('case_%d_seed_%d.mat',k,seed)), ...
                'Select the matching Code 38 saved run');
        end

        info = dir(run_file);
        model_stamp = [info.bytes info.datenum];

        D = load(run_file,'run');
        R = D.run;
        clear D

        assert(R.finished && isequaln(R.cfg,cfg) ...
            && isequal(R.case_stamp,case_stamp) ...
            && R.case_id == k && R.seed == seed ...
            && R.rank == C.r && numel(R.checkpoints) == nb);

        audit_files{k,seed} = fullfile(out, ...
            sprintf('case_%d_seed_%d.mat',k,seed));

        reuse = false;
        if isfile(audit_files{k,seed})
            D = load(audit_files{k,seed},'audit');
            reuse = D.audit.finished ...
                && isequaln(D.audit.settings,settings) ...
                && isequal(D.audit.model_stamp,model_stamp) ...
                && isequal(D.audit.case_stamp,case_stamp);
        end

        if reuse
            audit = D.audit;
            fprintf('Reusing completed diagnostic seed %d.\n',seed);
        else
            audit.settings = settings;
            audit.case_stamp = case_stamp;
            audit.model_stamp = model_stamp;
            audit.run_file = run_file;
            audit.finished = false;
            audit.fit = zeros(nb,3);
            audit.val_change_RMSE = zeros(nb,1);
            audit.observed = zeros(nh,7,nb);
            audit.max_fit_reproduction = 0;
            audit.max_first_step_difference = 0;
            audit.max_weight_difference = 0;

            for c = 1:nb
                cp = R.checkpoints{c};
                theta = cp.theta;
                assert(cp.budget == cfg.budgets(c));

                if cp.actual_updates == 0
                    % Zero output gives the previous operator.
                    first_output = cfg.p*cfg.width+cfg.width+1;
                    assert(all(theta(first_output:end) == 0));
                    f = fit_base;
                    val_change = val_base(2);
                    observed = observed_base;
                else
                    Pf = predictNext(theta,Xfit,C.scales,cfg);
                    Bf = observedStates(Pf,C,cfg.w+fit_targets);
                    f = cleanMetrics(Pf,Bf,C,fit_targets);

                    Pv = predictNext(theta,Xval,C.scales,cfg);
                    Bv = observedStates(Pv,C,cfg.w+val_targets);
                    v = cleanMetrics(Pv,Bv,C,val_targets);
                    val_change = v(2);

                    observed = scoreForecast(reshape(Pv,C.q,H,[]), ...
                        reshape(Bv,C.r,H,[]),V,C,cfg);
                    clear Pf Bf Pv Bv v
                end

                audit.fit(c,:) = f;
                audit.val_change_RMSE(c) = val_change;
                audit.observed(:,:,c) = observed;

                audit.max_fit_reproduction = max( ...
                    audit.max_fit_reproduction, ...
                    relativeDifference(f(1),cp.fit_operator_RMSE));

                audit.max_first_step_difference = max( ...
                    audit.max_first_step_difference, ...
                    relativeDifference(observed(1,:),cp.metrics(1,:)));

                audit.max_weight_difference = max( ...
                    audit.max_weight_difference, ...
                    max(abs(theta-R.checkpoints{c}.theta)));

                fprintf(['  Seed %d, budget %d: rolling spectrum %.5g, ' ...
                    'autonomous %.5g.\n'], ...
                    seed,cp.budget,observed(end,2),cp.metrics(end,2));
            end

            assert(audit.max_fit_reproduction < 1e-9, ...
                'Saved fitting operator errors were not reproduced.');
            assert(audit.max_first_step_difference < 1e-8, ...
                'Rolling and autonomous first steps differ.');
            assert(audit.max_weight_difference == 0);

            audit.finished = true;
            save(audit_files{k,seed},'audit','-v7.3');
        end

        checks(k,2:4) = max(checks(k,2:4), ...
            [audit.max_fit_reproduction,audit.max_first_step_difference, ...
             audit.max_weight_difference]);
        checks(k,5) = checks(k,5)+1;

        for c = 1:nb
            cp = R.checkpoints{c};
            one = audit.observed(:,:,c);
            auto = cp.metrics;

            rows(end+1,:) = [k,seed,cp.budget,cp.actual_updates, ...
                audit.fit(c,:),audit.val_change_RMSE(c), ...
                one(end,1:5),auto(end,1:5)];

            for j = 1:nh
                flags = [c == R.selected_index,c == nb];
                hrows(end+1,:) = [k,seed,cp.budget,cp.actual_updates, ...
                    cfg.horizons(j),1,one(j,1:5),flags];
                hrows(end+1,:) = [k,seed,cp.budget,cp.actual_updates, ...
                    cfg.horizons(j),2,auto(j,1:5),flags];
            end
        end
        clear audit D R cp theta
    end
    clear C Z Xfit Xval V
end
assert(all(checks(:,5) == ns));

%% Tables. Means across seeds are not ensemble forecasts.

seed_table = array2table(rows,'VariableNames', ...
    {'case_id','seed','budget','actual_updates','fit_operator_RMSE', ...
    'fit_scaled_change_RMSE','fit_error_B','val_scaled_change_RMSE', ...
    'rolling_operator_RMSE','rolling_spectrum_RMSE','rolling_error_B', ...
    'rolling_standard_error_Q','rolling_preserved_error_Q', ...
    'auto_operator_RMSE','auto_spectrum_RMSE','auto_error_B', ...
    'auto_standard_error_Q','auto_preserved_error_Q'});
seed_table = labelCases(seed_table,method_names,rank_values);

horizon_seed_table = array2table(hrows,'VariableNames', ...
    {'case_id','seed','budget','actual_updates','steps','protocol_id', ...
    'operator_RMSE','spectrum_RMSE','error_B','standard_error_Q', ...
    'preserved_error_Q','is_selected','is_final'});
horizon_seed_table = labelCases( ...
    horizon_seed_table,method_names,rank_values);

baseline_table = array2table(baseline_rows,'VariableNames', ...
    {'case_id','steps','protocol_id','operator_RMSE','spectrum_RMSE', ...
    'error_B','standard_error_Q','preserved_error_Q', ...
    'persistence_error_Q','projection_error_Q'});
baseline_table = labelCases(baseline_table,method_names,rank_values);

protocol_names = ["Rolling one-step";"Autonomous"];
baseline_table.protocol = protocol_names(baseline_table.protocol_id);
horizon_seed_table.protocol = ...
    protocol_names(horizon_seed_table.protocol_id);

one_rows = zeros(nc,12);
checkpoint_rows = zeros(0,10);

for k = 1:nc
    for b = cfg.budgets
        T = seed_table(seed_table.case_id == k & seed_table.budget == b,:);

        checkpoint_rows(end+1,:) = [k,b,mean(T.fit_operator_RMSE), ...
            mean(T.fit_scaled_change_RMSE),mean(T.rolling_operator_RMSE), ...
            mean(T.val_scaled_change_RMSE),mean(T.rolling_spectrum_RMSE), ...
            mean(T.auto_spectrum_RMSE),mean(T.rolling_preserved_error_Q), ...
            mean(T.auto_preserved_error_Q)];
    end

    T = seed_table(seed_table.case_id == k ...
        & seed_table.budget == cfg.budgets(end),:);
    b = baseline_table(baseline_table.case_id == k ...
        & baseline_table.steps == H & baseline_table.protocol_id == 1,:);

    one_rows(k,:) = [k,mean(T.fit_operator_RMSE), ...
        mean(T.fit_scaled_change_RMSE),mean(T.fit_error_B), ...
        mean(T.rolling_operator_RMSE),mean(T.val_scaled_change_RMSE), ...
        mean(T.rolling_spectrum_RMSE),mean(T.rolling_error_B), ...
        mean(T.rolling_standard_error_Q),mean(T.rolling_preserved_error_Q), ...
        1-mean(T.rolling_operator_RMSE)/b.operator_RMSE, ...
        1-mean(T.rolling_spectrum_RMSE)/b.spectrum_RMSE];
end

one_step_table = array2table(one_rows,'VariableNames', ...
    {'case_id','fit_operator_RMSE','fit_scaled_change_RMSE','fit_error_B', ...
    'val_operator_RMSE','val_scaled_change_RMSE','val_spectrum_RMSE', ...
    'val_error_B','val_standard_error_Q','val_preserved_error_Q', ...
    'operator_skill_vs_previous','spectral_skill_vs_previous'});
one_step_table = labelCases(one_step_table,method_names,rank_values);

checkpoint_table = array2table(checkpoint_rows,'VariableNames', ...
    {'case_id','budget','fit_operator_RMSE','fit_scaled_change_RMSE', ...
    'val_operator_RMSE','val_scaled_change_RMSE','rolling_spectrum_RMSE', ...
    'auto_spectrum_RMSE','rolling_preserved_error_Q','auto_preserved_error_Q'});
checkpoint_table = labelCases(checkpoint_table,method_names,rank_values);

horizon_table = compareProtocols(horizon_seed_table,baseline_table, ...
    cfg,method_names,rank_values,'is_final');
comparison_table = horizon_table(horizon_table.steps == H,:);

selected_horizon_table = compareProtocols(horizon_seed_table,baseline_table, ...
    cfg,method_names,rank_values,'is_selected');
selected_comparison_table = ...
    selected_horizon_table(selected_horizon_table.steps == H,:);

for k = 1:nc
    f = comparison_table(comparison_table.case_id == k ...
        & comparison_table.protocol_id == 2,:);
    s = selected_comparison_table(selected_comparison_table.case_id == k ...
        & selected_comparison_table.protocol_id == 2,:);

    oldf = S.final_summary_table(k,:);
    olds = S.validation_summary_table(k,:);

    assert(string(oldf.method) == method_names(k) ...
        && oldf.r == rank_values(k));
    assert(string(olds.method) == method_names(k) ...
        && olds.r == rank_values(k));

    checks(k,6) = relativeDifference( ...
        [f.operator_RMSE,f.spectrum_RMSE, ...
         f.standard_error_Q,f.preserved_error_Q], ...
        [oldf.operator_RMSE,oldf.spectrum_RMSE, ...
         oldf.standard_error_Q,oldf.preserved_error_Q]);

    checks(k,7) = relativeDifference( ...
        [s.spectrum_RMSE,s.standard_error_Q,s.preserved_error_Q], ...
        [olds.mean_spectrum_RMSE,olds.mean_standard_error_Q, ...
         olds.mean_preserved_error_Q]);
end

assert(all(checks(:,6:7) < 1e-12,'all'), ...
    'Code 38 summary reproduction failed.');

verification_table = array2table([(1:nc)',checks],'VariableNames', ...
    {'case_id','rolling_baseline_difference','fit_reproduction_difference', ...
    'first_step_difference','weight_difference','completed_seeds', ...
    'final_summary_difference','selected_summary_difference'});
verification_table = labelCases( ...
    verification_table,method_names,rank_values);

disp(one_step_table)
disp(comparison_table)
disp(selected_comparison_table)
disp(verification_table)

save(fullfile(out,'observed_autonomous.mat'), ...
    'settings','source','audit_files','coverage_table','baseline_table', ...
    'seed_table','horizon_seed_table','checkpoint_table','one_step_table', ...
    'horizon_table','comparison_table','selected_horizon_table', ...
    'selected_comparison_table','verification_table','-v7.3');

names = {'coverage_table','baseline_table','seed_table','horizon_seed_table', ...
    'checkpoint_table','one_step_table','horizon_table','comparison_table', ...
    'selected_horizon_table','selected_comparison_table','verification_table'};
tables = {coverage_table,baseline_table,seed_table,horizon_seed_table, ...
    checkpoint_table,one_step_table,horizon_table,comparison_table, ...
    selected_horizon_table,selected_comparison_table,verification_table};

for j = 1:numel(names)
    writetable(tables{j},fullfile(out,[names{j} '.csv']));
end
fprintf('Diagnostics saved in %s\n',out);

%% Native MATLAB plots.

if make_plots
    labels = method_names+", r="+string(rank_values);

    figure('Color','w','Name','Code 39 checkpoint diagnostics');
    for k = 1:nc
        subplot(2,2,k)
        T = checkpoint_table(checkpoint_table.case_id == k,:);
        br = baseline_table(baseline_table.case_id == k ...
            & baseline_table.steps == H,:);
        bo = br.spectrum_RMSE(br.protocol_id == 1);
        ba = br.spectrum_RMSE(br.protocol_id == 2);

        plot(T.budget,T.rolling_spectrum_RMSE/bo,'o-');
        hold on
        plot(T.budget,T.auto_spectrum_RMSE/ba,'s-');
        yline(1,'k:','HandleVisibility','off');
        hold off

        title(labels(k));
        xlabel('Training update budget');
        ylabel('Spectrum RMSE / own protocol baseline');
        grid on
        legend('Rolling one-step','Autonomous 20','Location','best');
    end

    figure('Color','w','Name','Code 39 final checkpoint horizons');
    for k = 1:nc
        subplot(2,2,k);
        hold on

        for mode = 1:2
            T = horizon_table(horizon_table.case_id == k ...
                & horizon_table.protocol_id == mode,:);
            errorbar(T.steps,T.preserved_error_Q, ...
                T.std_preserved_error_Q,'o-', ...
                'DisplayName',protocol_names(mode));
        end

        T = baseline_table(baseline_table.case_id == k ...
            & baseline_table.protocol_id == 2,:);
        plot(T.steps,T.preserved_error_Q,'k--', ...
            'DisplayName','Frozen DMD');
        plot(T.steps,T.persistence_error_Q,'k:', ...
            'DisplayName','Field persistence');

        title(labels(k));
        xlabel('Steps scored per origin');
        ylabel('Relative field error, residual preserved');
        grid on
        legend('Location','best');
        hold off
    end
end

disp('Code 39 finished. Saved checkpoints only. No retraining, new selection, or test evaluation.');
disp('one_step_table reports the final budget on clean fitting and validation histories.');
disp('comparison_table uses final checkpoints. selected_comparison_table keeps Code 38 selections.');
disp('Both validation protocols score targets 321:400. Short horizons score the same prefixes.');
disp('Each rolling prediction uses observations through its preceding snapshot.');
disp('Rolling reconstruction preserves the latest observed residual at every step.');
disp('Autonomous errors include feedback and state-propagation effects.');
disp('Spectral targets are each case''s own fitted operators, not a shared physical spectrum.');

%% Local functions.

function B = observedStates(P,C,snapshots)
    B = NaN(C.r,numel(snapshots));
    for j = 1:numel(snapshots)
        if all(isfinite(P(:,j)))
            B(:,j) = decode(C,P(:,j))*C.B(:,snapshots(j)-1);
        end
    end
end

function m = cleanMetrics(P,B,C,targets)
    e = P-C.coefficients(:,targets);
    scale = C.scales.sigma.*C.scales.delta;
    f = B-C.B(:,C.operator_end_snapshots(targets));
    m = [Inf Inf Inf];

    if all(isfinite(e(:)))
        m(1) = sqrt(sum(C.weights.*e.^2,'all') ...
            /(C.r^2*numel(targets)));
        m(2) = sqrt(sum(C.weights.*(e./scale).^2,'all') ...
            /(sum(C.weights)*numel(targets)));
    end

    if all(isfinite(f(:)))
        truth = C.B(:,C.operator_end_snapshots(targets));
        m(3) = norm(f(:))/max(norm(truth(:)),eps);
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

function T = labelCases(T,methods,ranks)
    T = addvars(T,methods(T.case_id),ranks(T.case_id), ...
        'Before',1,'NewVariableNames',{'method','r'});
end

function T = compareProtocols(X,B,cfg,methods,ranks,flag)
    values = zeros(0,14);

    for k = 1:numel(methods)
        for h = cfg.horizons
            for mode = 1:2
                rows = X.case_id == k & X.steps == h ...
                    & X.protocol_id == mode & logical(X.(flag));
                A = X(rows,:);
                assert(height(A) == numel(cfg.seeds));

                b = B(B.case_id == k & B.steps == h ...
                    & B.protocol_id == mode,:);

                values(end+1,:) = [k,h,mode,mean(A.operator_RMSE), ...
                    mean(A.spectrum_RMSE),safeStd(A.spectrum_RMSE), ...
                    1-mean(A.spectrum_RMSE)/b.spectrum_RMSE, ...
                    mean(A.error_B),mean(A.standard_error_Q), ...
                    mean(A.preserved_error_Q),safeStd(A.preserved_error_Q), ...
                    b.spectrum_RMSE,b.preserved_error_Q,b.persistence_error_Q];
            end
        end
    end

    T = array2table(values,'VariableNames', ...
        {'case_id','steps','protocol_id','operator_RMSE','spectrum_RMSE', ...
        'std_spectrum_RMSE','spectral_skill_vs_own_baseline','error_B', ...
        'standard_error_Q','preserved_error_Q','std_preserved_error_Q', ...
        'baseline_spectrum_RMSE','baseline_preserved_error_Q', ...
        'persistence_error_Q'});
    T = labelCases(T,methods,ranks);

    labels = ["Rolling one-step";"Autonomous"];
    T = addvars(T,labels(T.protocol_id), ...
        'After','r','NewVariableNames','protocol');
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