% Code 31: the same shared-entry NN at ranks 18, 50, 100 and 150.
% One-step training. Autonomous 20-step validation.
% No test data or physics constraint.

clear; clc;

make_plots = true;

assert(exist('lbfgsupdate','file') ~= 0, ...
    'This block needs Deep Learning Toolbox with lbfgsupdate.');

%% Load Code 30 results

prepared = fullfile(pwd,'kolmogorov_high_rank_results', ...
    'high_rank_dmd_prepared.mat');

if ~isfile(prepared)
    [file,folder] = uigetfile('*.mat', ...
        'Select high_rank_dmd_prepared.mat');
    assert(~isequal(file,0),'No file selected.');
    prepared = fullfile(folder,file);
end

out = fileparts(prepared);

S = load(prepared,'settings','A_sequences','B_all','geometry', ...
    'window_table','baseline_table');

assert(isequal(S.settings.ranks,[18 50 100 150]) ...
    && S.settings.w == 200 ...
    && all(S.window_table.valid_case == 1));

%% Fixed training settings

cfg.version = 1;
cfg.ranks = S.settings.ranks;
cfg.w = S.settings.w;
cfg.p = S.settings.history_length;

cfg.width = 8;
cfg.parameters = (cfg.p+1)*cfg.width+cfg.width+1;

cfg.seeds = 1:5;
cfg.budgets = [0 1 10 20 40 80];
cfg.horizons = [1 5 10 20];

cfg.l2 = 1e-4;
cfg.history_noise = 0.01;
cfg.noise_seed = 100;
cfg.chunk = 65536;

cfg.origins = S.settings.origins;
cfg.n_fit = S.settings.n_fit;
cfg.n_development = S.settings.n_development;

cfg.training_loss = ...
    'Scaled one-step operator MSE plus weight penalty';

cfg.selection = ...
    '20-step matched-spectrum validation RMSE, earlier wins ties';

cfg.physics_constraint = 'None';
cfg.test_evaluated = false;

assert(cfg.p == 5 && cfg.parameters == 57);

info = dir(prepared);
stamp = [info.bytes info.datenum];

checkGradient(cfg);

%% Paired fitting perturbations across ranks

nf = cfg.n_fit-cfg.w;
fit_targets = cfg.p+1:nf;
nfit = numel(fit_targets);

assert(nfit == 115);
assert(isequal(cfg.w+fit_targets,206:320));

maxr = max(cfg.ranks);

rng(cfg.noise_seed);

noise_all = cfg.history_noise*randn(maxr^2,cfg.p,nfit);
entry_grid = reshape(1:maxr^2,maxr,maxr);

baselines = cell(numel(cfg.ranks),1);

max_reproduction_difference = 0;
max_zero_correction_difference = 0;

fprintf('20 NN runs: four ranks, five seeds.\n');
fprintf('Each NN has 57 parameters.\n');
fprintf('There are 115 fitting times.\n');
fprintf('Matrix entries are correlated samples.\n');
fprintf('Budget zero is frozen DMD.\n');
fprintf('All checkpoints remain saved.\n');

%% Train each rank

for k = 1:numel(cfg.ranks)

    r = cfg.ranks(k);
    d = r*r;

    fprintf('\nPreparing NN data for rank %d...\n',r);

    A = double(S.A_sequences{k});
    B = double(S.B_all(1:r,:));

    % Normalization uses fitting operators only.
    scales.mu = mean(A(:,1:nf),2);
    scales.sigma = max(std(A(:,1:nf),0,2),1e-6);

    Z = (A-scales.mu)./scales.sigma;

    scales.delta = max( ...
        std(diff(Z(:,1:nf),1,2),0,2),1e-3);

    fit_history = histories(Z,fit_targets,cfg.p);
    target_Z = Z(:,fit_targets);

    entries = entry_grid(1:r,1:r);

    noise = reshape( ...
        noise_all(entries(:),:,:),d*cfg.p,nfit);

    [F,T] = trainingData( ...
        fit_history,target_Z,noise,scales.delta,cfg.p);

    clear noise

    %% Prepare validation scoring data

    H = max(cfg.horizons);
    no = numel(cfg.origins);

    V = S.geometry{k};

    V.initial = B(:,cfg.origins);

    V.history = histories( ...
        Z,cfg.origins-cfg.w+1,cfg.p);

    V.A = reshape(A(:,nf+1:end),d,H,no);

    V.B = reshape( ...
        B(:,cfg.n_fit+1:cfg.n_development),r,H,no);

    V.spectra = complex(zeros(r,H,no));

    for j = 1:no
        for h = 1:H
            V.spectra(:,h,j) = eig( ...
                reshape(V.A(:,h,j),r,r));
        end
    end

    %% Reproduce Code 30 frozen-DMD baselines

    frozen_A = repmat( ...
        reshape(A(:,cfg.origins-cfg.w),d,1,no),1,H,1);

    frozen_B = advance(frozen_A,V.initial);

    baseline = scoreForecast( ...
        frozen_A,frozen_B,V,cfg.horizons);

    baselines{k} = baseline;

    old = S.baseline_table(S.baseline_table.r == r,:);

    assert(isequal(old.steps(:),cfg.horizons(:)));

    reference = [ ...
        old.frozen_error_B, ...
        old.frozen_standard_error_Q, ...
        old.frozen_preserved_error_Q, ...
        old.persistence_error_Q];

    difference = max( ...
        abs(baseline(:,3:6)-reference),[],'all');

    max_reproduction_difference = max( ...
        max_reproduction_difference,difference);

    assert(difference < 1e-8, ...
        'The Code 30 field baselines were not reproduced.');

    clear frozen_A frozen_B

    loss_function = @(weights) networkLoss(weights,F,T,cfg);

    %% Five paired initializations

    for seed = cfg.seeds

        run_file = fullfile(out, ...
            sprintf('high_rank_%03d_seed_%d.mat',r,seed));

        % Completed matching runs can be reused.
        if isfile(run_file)

            previous = load(run_file,'run');

            if previous.run.finished ...
                    && isequaln(previous.run.cfg,cfg) ...
                    && isequal(previous.run.prepared_stamp,stamp)

                fprintf('Already finished rank %d, seed %d.\n', ...
                    r,seed);

                continue

            end
        end

        rng(seed);

        W1 = sqrt(6/(cfg.p+cfg.width)) ...
            *(2*rand(cfg.width,cfg.p)-1);

        % Zero output weights initially give zero correction.
        theta = [W1(:);zeros(2*cfg.width+1,1)];

        assert(numel(theta) == cfg.parameters);

        run.cfg = cfg;
        run.rank = r;
        run.seed = seed;
        run.prepared_stamp = stamp;
        run.scales = scales;
        run.initial_theta = theta;
        run.finished = false;
        run.baseline = baseline;

        run.checkpoints = cell(numel(cfg.budgets),1);

        solver = lbfgsState(HistorySize=20);

        iteration = 0;
        stopped = false;
        status = "active";

        fprintf('\nTraining rank %d, seed %d of 5...\n',r,seed);

        for c = 1:numel(cfg.budgets)

            budget = cfg.budgets(c);

            while iteration < budget && ~stopped

                [candidate,next_solver] = lbfgsupdate( ...
                    theta,loss_function,solver, ...
                    LineSearchMethod="strong-wolfe", ...
                    MaxNumLineSearchIterations=40);

                diagnostics = [ ...
                    double(next_solver.Loss), ...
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

                if mod(iteration,5) == 0
                    fprintf('  Completed %d updates.\n',iteration);
                end

                if diagnostics(2) < 1e-9 || diagnostics(3) < 1e-12

                    stopped = true;
                    status = "converged";

                end

            end

            %% Autonomous validation

            fprintf('  Evaluating budget %d...\n',budget);

            if budget == 0 && seed ~= cfg.seeds(1)

                % All zero-output initializations give the same baseline.
                metrics = baseline;

            else

                % Only the starting observed history and state enter.
                [predicted_A,predicted_B] = rollout( ...
                    theta,V.history,V.initial,scales,cfg,H);

                metrics = scoreForecast( ...
                    predicted_A,predicted_B,V,cfg.horizons);

            end

            if budget == 0

                difference = max( ...
                    abs(metrics-baseline),[],'all');

                max_zero_correction_difference = max( ...
                    max_zero_correction_difference,difference);

                assert(difference < 1e-7, ...
                    'Zero correction did not reproduce frozen DMD.');

            end

            fit_A = predictNext( ...
                theta,fit_history,scales,cfg);

            cp.theta = theta;
            cp.budget = budget;
            cp.actual_updates = iteration;
            cp.status = status;
            cp.objective = loss_function(theta);

            cp.fit_operator_RMSE = ...
                norm(fit_A-A(:,fit_targets),'fro') ...
                /sqrt(numel(fit_A));

            cp.metrics = metrics;
            cp.score = metrics(end,2);

            run.checkpoints{c} = cp;

            save(run_file,'run','-v7.3');

            fprintf([ ...
                '  Budget %d, updates %d: spectrum %.5g, ' ...
                'preserved field %.5g.\n'], ...
                budget,iteration,cp.score,metrics(end,5));

        end

        run.finished = true;

        save(run_file,'run','-v7.3');

        clear run cp previous

    end

    clear F T fit_history target_Z V A B Z

end

%% Collect all seeds and checkpoints

all_rows = zeros(0,10);
selected_rows = zeros(0,8);
final_rows = zeros(0,8);

max_initialization_difference = 0;

for k = 1:numel(cfg.ranks)

    r = cfg.ranks(k);

    for seed = cfg.seeds

        file = fullfile(out, ...
            sprintf('high_rank_%03d_seed_%d.mat',r,seed));

        R = load(file,'run');
        R = R.run;

        assert(R.finished ...
            && isequaln(R.cfg,cfg) ...
            && isequal(R.prepared_stamp,stamp));

        if k == 1

            initial_reference{seed} = R.initial_theta;

        else

            max_initialization_difference = max( ...
                max_initialization_difference, ...
                max(abs(R.initial_theta-initial_reference{seed})));

        end

        % Include budget zero. Ties retain the earlier checkpoint.
        best = 1;

        for c = 1:numel(R.checkpoints)

            cp = R.checkpoints{c};
            m = cp.metrics(end,:);

            all_rows(end+1,:) = [ ...
                r,seed,cp.budget,cp.actual_updates,cp.objective, ...
                cp.fit_operator_RMSE,m(1:2),m(4:5)];

            best_score = R.checkpoints{best}.score;

            if isfinite(cp.score) ...
                    && cp.score < best_score ...
                    -1e-12*max(1,abs(best_score))

                best = c;

            end

        end

        cp = R.checkpoints{best};
        m = cp.metrics(end,:);

        selected_rows(end+1,:) = [ ...
            r,seed,cp.budget,cp.actual_updates,m(1:2),m(4:5)];

        cp = R.checkpoints{end};
        m = cp.metrics(end,:);

        final_rows(end+1,:) = [ ...
            r,seed,cp.budget,cp.actual_updates,m(1:2),m(4:5)];

    end

end

assert(max_initialization_difference == 0);

%% Results tables

checkpoint_table = array2table(all_rows,'VariableNames', ...
    {'r','seed','budget','actual_updates','fitting_objective', ...
    'fit_operator_RMSE','operator_RMSE','spectrum_RMSE', ...
    'standard_error_Q','preserved_error_Q'});

names = { ...
    'r','seed','budget','actual_updates', ...
    'operator_RMSE','spectrum_RMSE', ...
    'standard_error_Q','preserved_error_Q'};

selected_seed_table = array2table( ...
    selected_rows,'VariableNames',names);

final_seed_table = array2table( ...
    final_rows,'VariableNames',names);

rows = zeros(numel(cfg.ranks),11);

for k = 1:numel(cfg.ranks)

    r = cfg.ranks(k);

    T = selected_seed_table(selected_seed_table.r == r,:);
    b = baselines{k}(end,:);

    rows(k,:) = [ ...
        r, ...
        sum(T.actual_updates > 0), ...
        mean(T.spectrum_RMSE), ...
        safeStd(T.spectrum_RMSE), ...
        1-mean(T.spectrum_RMSE)/b(2), ...
        mean(T.standard_error_Q), ...
        mean(T.preserved_error_Q), ...
        safeStd(T.preserved_error_Q), ...
        b(2),b(5),b(6)];

end

rank_summary_table = array2table(rows,'VariableNames', ...
    {'r','n_trained_selected','mean_spectrum_RMSE', ...
    'std_spectrum_RMSE','spectral_skill_vs_frozen', ...
    'mean_standard_error_Q','mean_preserved_error_Q', ...
    'std_preserved_error_Q','frozen_spectrum_RMSE', ...
    'frozen_preserved_error_Q','persistence_error_Q'});

disp(selected_seed_table)
disp(final_seed_table)
disp(rank_summary_table)

max_reproduction_difference
max_zero_correction_difference
max_initialization_difference

%% Save before plotting

save(fullfile(out,'high_rank_nn_validation.mat'), ...
    'cfg','prepared','stamp','baselines','checkpoint_table', ...
    'selected_seed_table','final_seed_table','rank_summary_table', ...
    'max_reproduction_difference','max_zero_correction_difference', ...
    'max_initialization_difference','-v7.3');

writetable(checkpoint_table, ...
    fullfile(out,'nn_all_checkpoints.csv'));

writetable(selected_seed_table, ...
    fullfile(out,'nn_selected_seeds.csv'));

writetable(final_seed_table, ...
    fullfile(out,'nn_final_seeds.csv'));

writetable(rank_summary_table, ...
    fullfile(out,'nn_rank_summary.csv'));

disp('Saved NN validation results. Creating MATLAB plots...');

%% Native MATLAB plots

if make_plots

    figure('Color','w','Name','Higher-rank NN comparison');

    subplot(1,2,1)

    plot(cfg.ranks, ...
        rank_summary_table.spectral_skill_vs_frozen, ...
        'o-','LineWidth',1.2)

    yline(0,'--')

    xlabel('POD modes')
    ylabel('Spectral skill versus frozen DMD')
    grid on

    subplot(1,2,2)

    errorbar(cfg.ranks, ...
        rank_summary_table.mean_preserved_error_Q, ...
        rank_summary_table.std_preserved_error_Q, ...
        'o-','LineWidth',1.2)

    hold on

    plot(cfg.ranks, ...
        rank_summary_table.frozen_preserved_error_Q,'s--')

    plot(cfg.ranks, ...
        rank_summary_table.persistence_error_Q,'k:')

    hold off

    xlabel('POD modes')
    ylabel('20-step relative field error')
    grid on

    legend('NN mean and seed SD','Frozen DMD', ...
        'Field persistence','Location','best')

end

disp('Code 31 finished. Validation only.');
disp('No test observations were used.');
disp('Means are over five seed errors, not ensemble forecasts.');
disp('Raw spectral RMSE uses different eigenvalue sets at each rank.');
disp('Compare within-rank spectral skill and common field errors.');

%% Local functions

function X = histories(Z,targets,p)

    X = zeros(size(Z,1)*p,numel(targets));

    for j = 1:numel(targets)

        block = Z(:,targets(j)-p:targets(j)-1);
        X(:,j) = block(:);

    end

end

function F = entryFeatures(history,delta)

    d = numel(delta);
    p = size(history,1)/d;

    changes = ...
        (history(d+1:end,:)-history(1:end-d,:)) ...
        ./repmat(delta,p-1,1);

    grouped = [history(end-d+1:end,:);changes];

    F = reshape( ...
        permute(reshape(grouped,d,p,[]),[2 1 3]),p,[]);

end

function [F,T] = trainingData(history,target,noise,delta,p)

    d = numel(delta);
    n = numel(target);

    F = zeros(p,3*n);
    T = zeros(1,3*n);

    signs = [0 1 -1];

    for j = 1:3

        X = history+signs(j)*noise;
        slots = (j-1)*n+(1:n);

        F(:,slots) = entryFeatures(X,delta);

        change = (target-X(end-d+1:end,:))./delta;
        T(slots) = change(:)';

    end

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

function [loss,g] = networkLoss(t,F,T,cfg)

    [W,b,V,c] = unpack(t,cfg);

    n = size(F,2);
    loss = 0;

    gW = zeros(size(W));
    gb = zeros(size(b));
    gV = zeros(size(V));
    gc = 0;

    % Deterministic chunks give the full-data objective and gradient.
    for first = 1:cfg.chunk:n

        index = first:min(first+cfg.chunk-1,n);
        X = F(:,index);

        hidden = tanh(W*X+b);
        e = V*hidden+c-T(index);

        loss = loss+sum(e.^2)/n;
        de = (2/n)*e;

        dh = (V'*de).*(1-hidden.^2);

        gW = gW+dh*X';
        gb = gb+sum(dh,2);
        gV = gV+de*hidden';
        gc = gc+sum(de);

    end

    loss = loss+0.5*cfg.l2 ...
        *(sum(W.^2,'all')+sum(V.^2,'all'));

    gW = gW+cfg.l2*W;
    gV = gV+cfg.l2*V;

    g = [gW(:);gb;gV(:);gc];

end

function [A,next] = predictNext(t,history,s,cfg)

    d = numel(s.mu);

    correction = reshape( ...
        nnForward(t,entryFeatures(history,s.delta),cfg),d,[]);

    next = history(end-d+1:end,:)+s.delta.*correction;
    A = s.mu+s.sigma.*next;

end

function [A,B] = rollout(t,history,initial,s,cfg,H)

    r = size(initial,1);
    d = r*r;
    no = size(initial,2);

    A = NaN(d,H,no);
    B = NaN(r,H,no);

    state = initial;

    for h = 1:H

        [a,z] = predictNext(t,history,s,cfg);

        if any(~isfinite(a(:))) || any(~isfinite(state(:)))
            return
        end

        A(:,h,:) = reshape(a,d,1,no);

        state = reshape( ...
            sum(reshape(a,r,r,no) ...
            .*reshape(state,1,r,no),2),r,no);

        B(:,h,:) = reshape(state,r,1,no);

        history = [history(d+1:end,:);z];

    end

end

function B = advance(A,initial)

    r = size(initial,1);

    B = zeros(r,size(A,2),size(A,3));

    for j = 1:size(A,3)

        state = initial(:,j);

        for h = 1:size(A,2)

            state = reshape(A(:,h,j),r,r)*state;
            B(:,h,j) = state;

        end

    end

end

function M = scoreForecast(A,B,V,horizons)

    r = size(V.B,1);
    H = size(V.A,2);
    no = size(V.A,3);

    prediction = reshape(A,r*r,[]);
    truth = reshape(V.spectra,r,[]);

    spectral_errors = Inf(size(truth));

    last = [];
    eigenvalues = [];

    for j = 1:size(prediction,2)

        a = prediction(:,j);

        if any(~isfinite(a))
            continue
        end

        if ~isequal(a,last)

            eigenvalues = eig(reshape(a,r,r));
            last = a;

        end

        if any(~isfinite(eigenvalues))
            continue
        end

        target = truth(:,j);

        scale = max([1;abs(target);abs(eigenvalues)]);

        permutation = minimumAssignment( ...
            abs(target/scale-eigenvalues.'/scale).^2);

        spectral_errors(:,j) = scale*abs( ...
            target/scale-eigenvalues(permutation)/scale);

    end

    spectral_errors = reshape(spectral_errors,r,H,no);

    M = Inf(numel(horizons),6);

    for j = 1:numel(horizons)

        h = horizons(j);

        difference = B(:,1:h,:)-V.B(:,1:h,:);
        energy = sum(V.field_energy(:,1:h,:),'all');

        M(j,1) = finiteRMS(A(:,1:h,:)-V.A(:,1:h,:));
        M(j,2) = finiteRMS(spectral_errors(:,1:h,:));

        if all(isfinite(difference(:)))

            e = norm(difference(:));
            reference = V.B(:,1:h,:);

            M(j,3) = e/max(norm(reference(:)),eps);

            M(j,4) = hypot(e, ...
                sqrt(sum(V.projection_energy(:,1:h,:),'all'))) ...
                /sqrt(energy);

            M(j,5) = hypot(e, ...
                sqrt(sum(V.unresolved_energy(:,1:h,:),'all'))) ...
                /sqrt(energy);

        end

        M(j,6) = sqrt( ...
            sum(V.persistence_energy(:,1:h,:),'all')/energy);

    end

end

function assignment = minimumAssignment(cost)

    % Exact one-to-one matching without a matching toolbox.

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

            u(matching(active)+1) = ...
                u(matching(active)+1)+delta;

            v(active) = v(active)-delta;
            minimum(~used) = minimum(~used)-delta;

            column = next;

            if matching(column) == 0
                break
            end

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

function y = finiteRMS(x)

    y = Inf;

    if all(isfinite(x(:)))
        y = norm(x(:))/sqrt(numel(x));
    end

end

function y = safeStd(x)

    y = Inf;

    if all(isfinite(x))
        y = std(x);
    end

end

function checkGradient(cfg)

    rng(2026);

    t = 0.1*randn(cfg.parameters,1);
    F = randn(cfg.p,41);
    T = randn(1,41);

    small = cfg;
    small.chunk = 7;

    [a,g] = networkLoss(t,F,T,small);
    [b,full] = networkLoss(t,F,T,cfg);

    assert(abs(a-b) < 1e-12 && norm(g-full) < 1e-11);

    numerical = zeros(size(t));
    step = 1e-6;

    for j = 1:numel(t)

        plus = t;
        minus = t;

        plus(j) = plus(j)+step;
        minus(j) = minus(j)-step;

        numerical(j) = ( ...
            networkLoss(plus,F,T,small) ...
            -networkLoss(minus,F,T,small))/(2*step);

    end

    relative = norm(g-numerical) ...
        /max(1,norm(g)+norm(numerical));

    assert(relative < 1e-6,'NN gradient check failed.');

    fprintf('Gradient check relative error: %.3g.\n',relative);

end