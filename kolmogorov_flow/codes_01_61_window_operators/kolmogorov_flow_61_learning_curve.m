% Code 61: learning curve for the Code 58 state models, Kolmogorov flow.
% Fitting data only: no validation origin is used. Models are fitted on the
% N most recent snapshots ending at 280 and scored on the Code 58 holdout
% (10-step state error from origins 280-310, targets <= 320). If the error is
% still falling at the largest N, more snapshots should help.
clear; clc;
base = pwd; if isfolder(thesis_drive_root()), base = thesis_drive_root(); end
root = fullfile(base,'kolmogorov_high_rank_results','pidmd_shift','rank_sweep_36', ...
    'selected_windows_37','coupling_42','window_audit_46');
case_file = fullfile(root,'window_050.mat');
assert(isfile(case_file),'Set THESIS_DRIVE_ROOT so that %s exists.',case_file);
S = load(case_file,'C'); C = S.C; clear S
R56 = load(fullfile(root,'operator_history_56','kolmogorov_flow_56_operator_history_results.mat'),'summary_table');

cfg.version = 1; cfg.purpose = 'learning curve, fitting data only';
cfg.window = 50; cfg.n_fit = 320; cfg.holdout_fit_end = 280; cfg.holdout_origins = 280:5:310;
cfg.holdout_steps = 10; cfg.origins = [320 340 360 380]; cfg.horizons = [1 5 10 20];
cfg.delays = [1 2 3 5]; cfg.ridge = [1e-6 1e-4 1e-2 1e-1 1 10];
cfg.opinf_linear = [1e-4 1e-2 1]; cfg.opinf_quadratic = [1e-2 1 10 100 1e3];
cfg.nn_width = 32; cfg.nn_seeds = 1:5; cfg.nn_max_iterations = 500; cfg.nn_check_every = 10; cfg.nn_l2 = 1e-6;
cfg.test_evaluated = false; cfg.previously_explored_record = true;
assert(C.window_pairs == 50 && C.r == 50 && C.q == 246 && string(C.kind) == "piDMD" ...
    && isequal(C.operator_end_snapshots,201:400));
out = fullfile(root,'learning_curve_61'); if ~isfolder(out), mkdir(out); end
H = max(cfg.horizons); no = numel(cfg.origins); r = C.r; q = C.q; w = cfg.window;
col = @(e) arrayfun(@(x) find(C.operator_end_snapshots == x),e);
B = C.B; m0 = mean(B(:,1:cfg.n_fit),2); bs = std(B(:,1:cfg.n_fit),0,2);
U = (B-m0)./bs;                                   % scaled states (fitting statistics)

sizes = [50 75 100 150 200 275];
lin_grid = cfg.ridge; quad1 = cfg.opinf_linear; quad2 = cfg.opinf_quadratic;
rows = zeros(numel(sizes),6);
for a = 1:numel(sizes)
    first = cfg.holdout_fit_end-sizes(a)+1; first = max(first,5);
    ML = fitLinearRange(U,1,10,first,cfg.holdout_fit_end);
    MQ = fitQuadraticRange(U,1,1e3,first,cfg.holdout_fit_end);
    bl = Inf; for d = cfg.delays, for l = lin_grid
        bl = min(bl,holdoutScore(fitLinearRange(U,d,l,max(first,d+4),cfg.holdout_fit_end),U,B,m0,bs,cfg)); end, end
    bq = Inf; for l1 = quad1, for l2 = quad2
        bq = min(bq,holdoutScore(fitQuadraticRange(U,l1,l2,first,cfg.holdout_fit_end),U,B,m0,bs,cfg)); end, end
    rows(a,:) = [cfg.holdout_fit_end-first+1, holdoutScore(ML,U,B,m0,bs,cfg), bl, ...
        holdoutScore(MQ,U,B,m0,bs,cfg), bq, NaN];
    fprintf('N = %3d: linear %.4g (grid best %.4g), quadratic %.4g (grid best %.4g)\n',rows(a,1),rows(a,2:5));
end
rows(:,6) = holdoutScore(struct('kind',"persistence",'d',1),U,B,m0,bs,cfg);
curve_table = array2table(rows,'VariableNames',{'n_snapshots','linear_fixed','linear_grid_best', ...
    'quadratic_fixed','quadratic_grid_best','state_persistence'});
disp(curve_table)
writetable(curve_table,fullfile(out,'curve_table.csv'));
save(fullfile(out,'kolmogorov_flow_61_learning_curve.mat'),'cfg','curve_table','-v7');
try
    f = figure('Visible','off','Theme','light','Position',[50 50 720 420]);
    semilogx(rows(:,1),rows(:,2:5),'o-','LineWidth',1.2); hold on
    yline(rows(1,6),'k:','State persistence'); grid on
    xlabel('Fitting snapshots'); ylabel('10-step holdout state error');
    legend('Linear (Code 58 setting)','Linear (grid best)','Quadratic (Code 58 setting)','Quadratic (grid best)','Location','best');
    exportgraphics(f,fullfile(out,'learning_curve.pdf'),'ContentType','vector'); close(f);
catch err
    fprintf(2,'Plot skipped: %s\n',err.message);
end
fprintf('Code 61 finished (fitting data only). Results in %s\n',out);

% =============================================================== helpers
function F = delayFeatures(U,n,d)
F = [1; reshape(U(:,n:-1:n-d+1),[],1)];
end

function F = quadFeatures(u)
r = numel(u); [i,j] = find(triu(true(r))); F = [1; u; u(i).*u(j)];
end

function M = fitLinear(U,d,lambda,last)
n = 5:last-1; F = zeros(1+size(U,1)*d,numel(n));
for k = 1:numel(n), F(:,k) = delayFeatures(U,n(k),d); end
Y = U(:,n+1); R = lambda*eye(size(F,1)); R(1,1) = 0;
M = struct('kind',"linear",'d',d,'W',(Y*F')/(F*F'+R));
end

function M = fitQuadratic(U,l1,l2,last)
r = size(U,1); n = 5:last-1; F = zeros(1+r+r*(r+1)/2,numel(n));
for k = 1:numel(n), F(:,k) = quadFeatures(U(:,n(k))); end
Y = U(:,n+1); R = diag([0; l1*ones(r,1); l2*ones(r*(r+1)/2,1)]);
M = struct('kind',"quadratic",'d',1,'W',(Y*F')/(F*F'+R));
end

function u = stepModel(M,U)
n = size(U,2);
switch M.kind
    case "linear", u = M.W*delayFeatures(U,n,M.d);
    case "quadratic", u = M.W*quadFeatures(U(:,n));
    case "persistence", u = U(:,n);
    case "nn"
        x = dlarray([U(:,n);U(:,n-1)],"CB"); v = zeros(size(U,1),numel(M.nets));
        for s = 1:numel(M.nets), v(:,s) = double(extractdata(forward(M.nets{s},x))); end
        u = U(:,n)+mean(v,2);
end
end

function e = holdoutScore(M,U,B,m0,bs,cfg)
e = 0;
for o = cfg.holdout_origins
    Us = U(:,1:o); pred = zeros(size(U,1),cfg.holdout_steps);
    for h = 1:cfg.holdout_steps
        u = stepModel(M,Us); Us(:,end+1) = u; pred(:,h) = m0+bs.*u; %#ok<AGROW>
    end
    if ~all(isfinite(pred(:))), e = Inf; return; end
    truth = B(:,o+1:o+cfg.holdout_steps); e = e+norm(pred-truth,'fro')/norm(truth,'fro')/numel(cfg.holdout_origins);
end
end

function M = fitLinearRange(U,d,lambda,first,last)
n = max(first,d):last-1; F = zeros(1+size(U,1)*d,numel(n));
for k = 1:numel(n), F(:,k) = delayFeatures(U,n(k),d); end
R = lambda*eye(size(F,1)); R(1,1) = 0;
M = struct('kind',"linear",'d',d,'W',(U(:,n+1)*F')/(F*F'+R));
end

function M = fitQuadraticRange(U,l1,l2,first,last)
r = size(U,1); n = first:last-1; F = zeros(1+r+r*(r+1)/2,numel(n));
for k = 1:numel(n), F(:,k) = quadFeatures(U(:,n(k))); end
R = diag([0; l1*ones(r,1); l2*ones(r*(r+1)/2,1)]);
M = struct('kind',"quadratic",'d',1,'W',(U(:,n+1)*F')/(F*F'+R));
end
