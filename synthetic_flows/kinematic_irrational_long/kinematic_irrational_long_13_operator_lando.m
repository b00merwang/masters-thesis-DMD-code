% Code 13: LANDO kernel regression on histories of sliding-window operators.
% Irrational-frequency flow, fitting and validation only. No NN training,
% no test scoring, no analytical frequencies or time values.
%
% Code 12 showed that the operator sequence is not linear in its own
% coordinates, although operators recomputed from a five-dimensional linear
% state forecast reproduce it. Code 13 asks whether a nonlinear kernel map
% from operator histories to the next operator can be learned instead.
%
% Method: Baddoo, Herrmann, McKeon & Brunton (2022), "Kernel learning for
% robust dynamic mode decomposition: linear and nonlinear disambiguation
% optimization (LANDO)", doi:10.1098/rspa.2021.0830. This is an independent
% MATLAB implementation of their batch algorithm, written from the paper and
% the authors' public code (github.com/baddoo/LANDO, commit 58fc6c0); it
% does not copy that code. Steps that follow the authors:
%   - per-feature rescaling xScl = 1./max(abs(X),[],2) of training inputs;
%   - randomly ordered samples for the dictionary pass;
%   - almost-linearly-dependent (ALD) dictionary selection with threshold nu,
%     using an incrementally updated Cholesky factor of the dictionary Gram;
%   - batch least squares W = Y*pinv(k(Xdic,X),1e-10) (the authors' 'psinv'
%     option); model f(x) = W*k(Xdic,xScl.*x);
%   - Gaussian, polynomial and linear kernels as in their defineKernel.
% Adaptations for operator histories:
%   - x is the standardized history of the 25 most recent operators (the
%     Code 8 observation budget); standardization uses Code 8 fitting scales;
%   - y is only the next standardized operator (4 values). The rest of the
%     next history is a known shift, so it is not learned;
%   - forecasts apply f repeatedly, shifting each prediction into the history;
%   - hyperparameters come from a grid declared before validation and are
%     selected by the Code 8 20-step combined operator/state score.
% LANDO's local linear operator (linopLANDO) is not computed: its Jacobian
% is a different object from the 2-by-2 sliding-window operators.
clc;
here = fileparts(mfilename('fullpath'));
source = locate13('kinematic_irrational_long_02_dmd_results.mat',here);
code8_file = locate13('kinematic_irrational_long_08_recursive_training_results.mat',here);
code9_file = locate13('kinematic_irrational_long_09_full_validation_results.mat',here);
code12_file = locate13(fullfile('hankel_12','kinematic_irrational_long_12_operator_hankel_results.mat'),here);
assert(~isempty(source) && ~isempty(code8_file) && ~isempty(code9_file), ...
    'Put this script beside the saved Code 2, 8 and 9 results.');
source_info = dir(source);

S = readMat13(source,'A_train','B','Q','spatial_modes','t','dt','r','w', ...
    'history_length','n_fitting_operators','last_fit_snapshot', ...
    'last_train_snapshot','validation_origins');
E = readMat13(code8_file,'scales','validation_horizon','origins','selected_score');
N = readMat13(code9_file,'origins','steps','frozen_metrics','seed_metrics', ...
    'ensemble_metrics','ensemble_A');

A = S.A_train; B = S.B(:,1:S.last_train_snapshot);
Q = S.Q(:,1:S.last_train_snapshot); P = S.spatial_modes;
t = S.t(1:S.last_train_snapshot); w = S.w; p = S.history_length;
nf = S.n_fitting_operators; scales = E.scales;

cfg.version = 1;
cfg.history = p; cfg.fit_last_operator = nf;
cfg.origins = S.validation_origins(:); cfg.steps = S.last_train_snapshot-cfg.origins;
cfg.selection_horizon = E.validation_horizon;
cfg.selection = 'Code 8 combined standardized operator/state score over 20 autonomous steps; smaller dictionary wins ties';
cfg.tie_tolerance = 1e-12;
cfg.shuffle_seed = 1301;
cfg.pinv_tolerance = 1e-10;
% Declared from fitting data only (dictionary size and conditioning),
% before any validation forecast. Bandwidths are multiples of the median
% pairwise distance of the rescaled fitting histories.
cfg.gaussian_multiples = [0.5 1 2];
cfg.gaussian_nu = [1e-4 1e-2 1e-1];
cfg.quadratic = [1 1 0.1];                % k = 1 + x'y + 0.1 (x'y)^2
cfg.quadratic_nu = [1e-2 1e-1];
cfg.linear_nu = 1e-6;                     % k = x'y: the linear control
cfg.report_horizons = [1 5 10 20];
cfg.test_evaluated = false; cfg.nn_training_performed = false;
cfg.make_plots = true;

assert(S.r == 2 && w == 5 && p == 25 && nf == 434);
assert(isequal(cfg.steps,[42;32;21]) && isequal(cfg.origins,E.origins(:)) ...
    && isequal(cfg.origins,N.origins(:)) && isequal(cfg.steps,N.steps(:)));
assert(abs(t(S.last_fit_snapshot)-8.76) < 1e-10);
assert(isequaln(scales.mu,mean(A(:,1:nf),2)) && isequaln(scales.sigma,std(A(:,1:nf),0,2)));

out = fullfile(fileparts(source),'lando_13');
if ~isfolder(out), mkdir(out); end
no = numel(cfg.origins);
Z = (A-scales.mu)./scales.sigma;          % standardized with fitting scales

% ------------------------------------------- training data (fitting only)
ends = p:nf-1;
X = zeros(4*p,numel(ends)); Y = zeros(4,numel(ends));
for j = 1:numel(ends)
    X(:,j) = history13(Z,ends(j),p);
    Y(:,j) = Z(:,ends(j)+1);
end
assert(max(ends)+1 == nf);
xScl = 1./max(abs(X),[],2);
sX = xScl.*X;
d = sqrt(max(sum(sX.^2,1)'+sum(sX.^2,1)-2*(sX'*sX),0));
d_median = median(d(triu(true(size(d)),1)));
rng(cfg.shuffle_seed,'twister'); order = randperm(size(X,2));

configs = struct('family',{},'parameter',{},'nu',{});
for m = cfg.gaussian_multiples
    for nu = cfg.gaussian_nu
        configs(end+1) = struct('family',"gaussian",'parameter',m*d_median,'nu',nu); %#ok<SAGROW>
    end
end
for nu = cfg.quadratic_nu
    configs(end+1) = struct('family',"quadratic",'parameter',cfg.quadratic(3),'nu',nu); %#ok<SAGROW>
end
configs(end+1) = struct('family',"linear",'parameter',NaN,'nu',cfg.linear_nu);
nc = numel(configs);
fprintf('Training histories: %d-by-%d; median rescaled distance %.3f.\n', ...
    size(X,1),size(X,2),d_median);

models = cell(nc,1);
for c = 1:nc
    models{c} = trainLando13(X(:,order),Y(:,order),xScl,configs(c),cfg.pinv_tolerance);
    fprintf('%-9s param %-8.4g nu %-7.0e dictionary %3d, fit error %.3g, Gram condition %.2e\n', ...
        configs(c).family,configs(c).parameter,configs(c).nu,models{c}.dictionary_size, ...
        models{c}.fit_error,models{c}.gram_condition);
end

% ----------------------------------------------------- references, controls
reference_A = cell(no,1); reference_B = cell(no,1); reference_Q = cell(no,1);
frozen_A = cell(no,1); mean_A = cell(no,1);
Abar = mean(A(:,1:nf),2);
for q = 1:no
    o = cfg.origins(q); H = cfg.steps(q); index = o-w;
    reference_A{q} = A(:,index+1:index+H);
    reference_B{q} = B(:,o+1:o+H);
    reference_Q{q} = Q(:,o+1:o+H);
    frozen_A{q} = repmat(A(:,index),1,H);
    mean_A{q} = repmat(Abar,1,H);
end

% ------------------------------------------------------------- candidates
forecast = cell(nc,no); score = Inf(nc,1); full_metrics = Inf(nc,3);
for c = 1:nc
    s = zeros(no,1); m = zeros(no,3);
    for q = 1:no
        o = cfg.origins(q); H = cfg.steps(q); index = o-w;
        F = rollout13(models{c},history13(Z,index,p),H,scales);
        forecast{c,q} = F;
        b = advance13(F,B(:,o)); h = cfg.selection_horizon;
        s(q) = score13(F(:,1:h),b(:,1:h),reference_A{q}(:,1:h),reference_B{q}(:,1:h),scales);
        m(q,:) = metrics13(F,b,reference_A{q},reference_Q{q},P);
    end
    score(c) = mean(s); full_metrics(c,:) = mean(m,1);
end
frozen_score = zeros(no,1);
for q = 1:no
    h = cfg.selection_horizon;
    b = advance13(frozen_A{q}(:,1:h),B(:,cfg.origins(q)));
    frozen_score(q) = score13(frozen_A{q}(:,1:h),b,reference_A{q}(:,1:h),reference_B{q}(:,1:h),scales);
end
dict = cellfun(@(M) M.dictionary_size,models);
best = find(isfinite(score),1);
for c = 1:nc
    if ~isfinite(score(c)), continue, end
    tol = cfg.tie_tolerance*max(1,abs(score(best)));
    if score(c) < score(best)-tol || (abs(score(c)-score(best)) <= tol && dict(c) < dict(best))
        best = c;
    end
end
selected = models{best};
label = sprintf('LANDO, %s',describe13(configs(best)));
fprintf('Selected %s (20-step score %.4g; frozen %.4g).\n',label,score(best),mean(frozen_score));

candidate_table = table(string({configs.family})',[configs.parameter]',[configs.nu]',dict, ...
    cellfun(@(M) M.fit_error,models),cellfun(@(M) M.gram_condition,models),score, ...
    full_metrics(:,1),full_metrics(:,2),full_metrics(:,3),'VariableNames', ...
    {'kernel','parameter','nu','dictionary_size','fit_relative_error','gram_condition', ...
    'selection_score_20','operator_RMSE','spectrum_RMSE','relative_field_error'});
selected_table = candidate_table(best,:);

% ------------------------------------------------- full-rollout comparison
method = [string(label);"Frozen sliding-window DMD";"Fitting-mean operator";"Field persistence"];
sources = {forecast(best,:),frozen_A',mean_A',[]};
origin_rows = zeros(numel(method)*no,5); method_column = strings(numel(method)*no,1); row = 0;
for k = 1:numel(method)
    for q = 1:no
        row = row+1; o = cfg.origins(q);
        if k == 4
            m = [NaN NaN relative13(repmat(Q(:,o),1,cfg.steps(q)),reference_Q{q})];
        else
            F = sources{k}{q}; m = metrics13(F,advance13(F,B(:,o)),reference_A{q},reference_Q{q},P);
        end
        origin_rows(row,:) = [t(o) cfg.steps(q) m]; method_column(row) = method(k);
    end
end
origin_table = table(method_column,origin_rows(:,1),origin_rows(:,2),origin_rows(:,3), ...
    origin_rows(:,4),origin_rows(:,5),'VariableNames',{'method','start_time','steps', ...
    'operator_RMSE','spectrum_RMSE','relative_field_error'});

summary_values = zeros(numel(method),3);
for k = 1:numel(method)
    summary_values(k,:) = mean(origin_rows(method_column == method(k),3:5),1);
end
names = method; values = summary_values;
if ~isempty(code12_file)
    H12 = readMat13(code12_file,'comparison_table');
    names = [names;string(H12.comparison_table.method(1))];
    values = [values;H12.comparison_table{1,2:4}];
end
nn_names = ["One-step NN: mean of 5 seeds";"One-step NN: ensemble"; ...
    "Recursive-5 NN: mean of 5 seeds";"Recursive-5 NN: ensemble"];
nn_values = zeros(4,3);
for c = 1:2
    nn_values(2*c-1,:) = mean(mean(N.seed_metrics(:,:,c,:),4),1);
    nn_values(2*c,:) = mean(N.ensemble_metrics(:,:,c),1);
end
comparison_table = table([names;nn_names],[values(:,1);nn_values(:,1)], ...
    [values(:,2);nn_values(:,2)],[values(:,3);nn_values(:,3)],'VariableNames', ...
    {'method','operator_RMSE','spectrum_RMSE','relative_field_error'});
score_table = table([string(label);"Frozen sliding-window DMD"; ...
    "One-step NN: mean of 5 seeds";"Recursive-5 NN: mean of 5 seeds"], ...
    [score(best);mean(frozen_score);mean(E.selected_score,1)'], ...
    'VariableNames',{'method','selection_score_20'});

hz = cfg.report_horizons; horizon_rows = zeros(3*numel(hz),4); horizon_names = strings(3*numel(hz),1); row = 0;
for k = 1:3
    for h = hz
        row = row+1; e = 0; sp = 0; fe = 0;
        for q = 1:no
            F = sources{k}{q}(:,1:h); R = reference_A{q}(:,1:h);
            e = e+sqrt(mean((F-R).^2,'all'))/no; sp = sp+spectrumRMSE13(F,R)/no;
            fe = fe+relative13(P*advance13(F,B(:,cfg.origins(q))),reference_Q{q}(:,1:h))/no;
        end
        horizon_rows(row,:) = [h e sp fe]; horizon_names(row) = method(k);
    end
end
horizon_table = table(horizon_names,horizon_rows(:,1),horizon_rows(:,2),horizon_rows(:,3), ...
    horizon_rows(:,4),'VariableNames',{'method','steps','operator_RMSE','spectrum_RMSE','relative_field_error'});

entry_rmse = zeros(4,1);
for q = 1:no
    entry_rmse = entry_rmse+sqrt(mean((forecast{best,q}-reference_A{q}).^2,2))/no;
end
entry_table = table(["A11";"A21";"A12";"A22"],entry_rmse,std(A(:,nf+1:end),0,2), ...
    'VariableNames',{'entry','lando_RMSE','validation_std'});

% ---------------------- rolling one-step forecasts from observed histories
targets = nf+1:size(A,2); roll_A = zeros(4,numel(targets)); roll_b = zeros(2,numel(targets));
for j = 1:numel(targets)
    k = targets(j);
    F = rollout13(selected,history13(Z,k-1,p),1,scales);
    roll_A(:,j) = F; roll_b(:,j) = reshape(F,2,2)*B(:,k+w-1);
end
RA = A(:,targets); RQ = Q(:,targets+w);
prev_b = zeros(2,numel(targets));
for j = 1:numel(targets), k = targets(j); prev_b(:,j) = reshape(A(:,k-1),2,2)*B(:,k+w-1); end
rolling_table = table([string(label);"Previous operator";"Field persistence"], ...
    [sqrt(mean((roll_A-RA).^2,'all'));sqrt(mean((A(:,targets-1)-RA).^2,'all'));NaN], ...
    [spectrumRMSE13(roll_A,RA);spectrumRMSE13(A(:,targets-1),RA);NaN], ...
    [relative13(P*roll_b,RQ);relative13(P*prev_b,RQ);relative13(Q(:,targets+w-1),RQ)], ...
    'VariableNames',{'method','operator_RMSE','spectrum_RMSE','relative_field_error'});

% ----------------------------------------------------------- verification
% Independent solve: refit the weights on the selected dictionary with a
% complete orthogonal decomposition (lsqminnorm) at the same tolerance and
% compare fitted outputs with the pinv solution.
Kd = kernel13(selected.sXdic,selected.xScl.*X,configs(best));
W2 = lsqminnorm(Kd',Y',cfg.pinv_tolerance)';
independent = relative13(W2*Kd,selected.W*Kd);
future_difference = 0; first_step_difference = 0;
for q = 1:no
    o = cfg.origins(q); index = o-w; H = cfg.steps(q);
    altered = Z; altered(:,index+1:end) = altered(:,index+1:end)+123;
    F2 = rollout13(selected,history13(altered,index,p),H,scales);
    future_difference = max(future_difference,relative13(F2,forecast{best,q}));
    direct = scales.mu+scales.sigma.*predict13(selected,history13(Z,index,p));
    first_step_difference = max(first_step_difference,relative13(direct,forecast{best,q}(:,1)));
end
frozen_full = zeros(no,3);
for q = 1:no
    frozen_full(q,:) = metrics13(frozen_A{q},advance13(frozen_A{q},B(:,cfg.origins(q))), ...
        reference_A{q},reference_Q{q},P);
end
verification_table = table(independent,future_difference,first_step_difference, ...
    max(abs(frozen_full-N.frozen_metrics),[],'all'),max(order),numel(unique(order)), ...
    'VariableNames',{'independent_fit_difference','future_input_difference', ...
    'first_step_difference','code9_frozen_difference','max_training_index','n_unique_training'});
assert(future_difference == 0 && first_step_difference < 1e-12 ...
    && verification_table.code9_frozen_difference < 1e-10 ...
    && max(order) == numel(ends),'A verification check failed.');
info = dir(source);
assert(isequal([info.bytes info.datenum],[source_info.bytes source_info.datenum]));

% ------------------------------------------------------------------ save
result_file = fullfile(out,'kinematic_irrational_long_13_operator_lando_results.mat');
save(result_file,'cfg','configs','source','code8_file','code9_file','code12_file', ...
    'source_info','models','selected','d_median','order','candidate_table', ...
    'selected_table','comparison_table','origin_table','score_table','horizon_table', ...
    'entry_table','rolling_table','verification_table','forecast','roll_A','-v7');
R = readMat13(result_file,'candidate_table');
assert(isequaln(R.candidate_table,candidate_table));
for name = {'candidate_table','selected_table','comparison_table','origin_table', ...
        'score_table','horizon_table','entry_table','rolling_table','verification_table'}
    writetable(eval(name{1}),fullfile(out,[name{1} '.csv']));
end
disp(candidate_table); disp(score_table); disp(comparison_table); disp(horizon_table);
disp(entry_table); disp(rolling_table); disp(verification_table);

if cfg.make_plots
    try
        plots13(out,cfg,t,reference_A,forecast(best,:),N.ensemble_A{2},frozen_A,mean_A, ...
            label,reference_Q,P,B,candidate_table);
    catch err
        fprintf(2,'Plots skipped: %s\n',err.message);
    end
end
fprintf('Saved %s\n',result_file);
fprintf('Fitting-only model; validation origins %s; no test data scored.\n',mat2str(cfg.origins'));

% =============================================================== helpers
function h = history13(Z,last,p)
h = reshape(Z(:,last-p+1:last),[],1);     % oldest operator first
end

function K = kernel13(X1,X2,c)
switch c.family
    case "gaussian"
        D2 = max(sum(X1.^2,1)'+sum(X2.^2,1)-2*(X1'*X2),0);
        K = exp(-D2/(2*c.parameter^2));
    case "quadratic"
        G = X1'*X2; K = 1+G+c.parameter*G.^2;
    case "linear"
        K = X1'*X2;
end
end

function M = trainLando13(X,Y,xScl,c,tolerance)
% ALD dictionary with an incrementally updated Cholesky factor L, where
% L*L' is the dictionary Gram matrix, followed by a batch least-squares fit.
sX = xScl.*X; n = size(X,2);
keep = 1; L = sqrt(kernel13(sX(:,1),sX(:,1),c));
warned = false;
for j = 2:n
    x = sX(:,j); k = kernel13(sX(:,keep),x,c); kxx = kernel13(x,x,c);
    a = L\k;                              % L*a = k
    delta = kxx-a'*a;                     % = kxx - k'*inv(Gram)*k
    if abs(delta) > c.nu
        if delta <= 0 && ~warned
            warning('ALD: ill-conditioned dictionary Gram for %s.',c.family); warned = true;
        end
        L = [L zeros(numel(keep),1); a' sqrt(max(delta,0))]; %#ok<AGROW>
        keep(end+1) = j; %#ok<AGROW>
    end
end
M.config = c; M.xScl = xScl; M.sXdic = sX(:,keep); M.dictionary_size = numel(keep);
Kd = kernel13(M.sXdic,sX,c);
M.W = Y*pinv(Kd,tolerance);
M.fit_error = relative13(M.W*Kd,Y);
M.gram_condition = cond(kernel13(M.sXdic,M.sXdic,c));
end

function y = predict13(M,x)
y = M.W*kernel13(M.sXdic,M.xScl.*x,M.config);
end

function F = rollout13(M,h,H,scales)
F = zeros(4,H);
for k = 1:H
    z = predict13(M,h);
    F(:,k) = scales.mu+scales.sigma.*z;
    h = [h(5:end);z];
    if any(~isfinite(z)), F(:,k:end) = NaN; return; end
end
end

function b = advance13(F,b0)
b = zeros(2,size(F,2)); s = b0;
for k = 1:size(F,2)
    s = reshape(F(:,k),2,2)*s; b(:,k) = s;
end
end

function s = score13(F,b,R,BR,scales)
if any(~isfinite(F(:))) || any(~isfinite(b(:))), s = Inf; return; end
s = mean(((F-R)./(scales.sigma.*scales.delta)).^2,'all')+mean((b-BR).^2,'all')/scales.field;
end

function m = metrics13(F,b,R,QR,P)
m = [Inf Inf Inf];
if all(isfinite(F(:))), m(1) = sqrt(mean((F-R).^2,'all')); m(2) = spectrumRMSE13(F,R); end
if all(isfinite(b(:))), m(3) = relative13(P*b,QR); end
end

function value = spectrumRMSE13(F,R)
total = 0;
for h = 1:size(R,2)
    a = eig(reshape(F(:,h),2,2)); c = eig(reshape(R(:,h),2,2));
    total = total+min(sum(abs(a-c).^2),sum(abs(a-flipud(c)).^2));
end
value = sqrt(total/(2*size(R,2)));
end

function s = describe13(c)
switch c.family
    case "gaussian", s = sprintf('Gaussian sigma %.3g, nu %.0e',c.parameter,c.nu);
    case "quadratic", s = sprintf('quadratic, nu %.0e',c.nu);
    case "linear", s = 'linear kernel';
end
end

function e = relative13(a,b)
assert(isequal(size(a),size(b)));
if any(~isfinite(a(:))), e = Inf; else, e = norm(a(:)-b(:))/max(norm(b(:)),realmin); end
end

function S = readMat13(file,varargin)
temporary = [tempname '.mat'];
[ok,message] = copyfile(file,temporary); assert(ok,message);
cleanup = onCleanup(@() delete(temporary));
S = load(temporary,varargin{:});
end

function path = locate13(name,folder)
candidates = {fullfile(folder,name),fullfile(pwd,name), ...
    fullfile(thesis_drive_root(),'kinematic_irrational_long',name)};
path = '';
for k = 1:numel(candidates)
    if isfile(candidates{k}), path = candidates{k}; return; end
end
end

function plots13(out,cfg,t,RA,LA,NNA,FA,MA,label,RQ,P,B,candidate_table)
folder = fullfile(out,'figures'); if ~isfolder(folder), mkdir(folder); end
q = 1; o = cfg.origins(q); H = cfg.steps(q); times = t(o+1:o+H);
names = ["A_{11}","A_{21}","A_{12}","A_{22}"];
f = figure('Visible','off','Theme','light','Position',[50 50 900 600]);
for e = 1:4
    subplot(2,2,e); hold on
    plot(times,RA{q}(e,:),'k-','LineWidth',1.5); plot(times,LA{q}(e,:),'-','LineWidth',1.2);
    plot(times,NNA(e,1:H,q),'--','LineWidth',1.2); plot(times,FA{q}(e,:),':','LineWidth',1.2);
    plot(times,MA{q}(e,:),'-.','LineWidth',1);
    xlabel('Window end time'); ylabel(names(e)); grid on
end
legend('Reference',label,'Recursive-5 NN ensemble','Frozen','Fitting mean','Location','best');
sgtitle(sprintf('Operator entries from origin t = %.2f',t(o)));
exportgraphics(f,fullfile(folder,'operator_entries.pdf'),'ContentType','vector'); close(f);

f = figure('Visible','off','Theme','light','Position',[50 50 800 450]); hold on
series = {LA{q},FA{q},MA{q}}; lbl = [string(label),"Frozen","Fitting mean"];
for k = 1:3
    c = zeros(1,H);
    for h = 1:H, c(h) = norm(P*advance13(series{k}(:,1:h),B(:,o))-RQ{q}(:,1:h),'fro')/norm(RQ{q}(:,1:h),'fro'); end
    plot(1:H,c,'LineWidth',1.2);
end
c = zeros(1,H);
for h = 1:H, c(h) = norm(repmat(P*B(:,o),1,h)-RQ{q}(:,1:h),'fro')/norm(RQ{q}(:,1:h),'fro'); end
plot(1:H,c,'k:','LineWidth',1.2); grid on
xlabel('Forecast steps'); ylabel('Cumulative relative field error');
legend([lbl,"Persistence"],'Location','best');
exportgraphics(f,fullfile(folder,'field_error_horizon.pdf'),'ContentType','vector'); close(f);

f = figure('Visible','off','Theme','light','Position',[50 50 800 450]);
ok = isfinite(candidate_table.selection_score_20);
scatter(candidate_table.dictionary_size(ok),candidate_table.selection_score_20(ok),40,'filled');
set(gca,'YScale','log'); grid on
xlabel('Dictionary size'); ylabel('20-step selection score (Code 8 rule)');
title('LANDO candidates');
exportgraphics(f,fullfile(folder,'candidate_scores.pdf'),'ContentType','vector'); close(f);
fprintf('Saved three PDF figures in %s\n',folder);
end
