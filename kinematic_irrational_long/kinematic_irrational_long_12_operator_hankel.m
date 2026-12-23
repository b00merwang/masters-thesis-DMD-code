% Code 12: Hankel-DMD forecasting of the sliding-window operator sequence.
% Irrational-frequency flow, fitting and validation only. No NN training,
% no test scoring, no analytical frequencies or time values.
%
% The learning target is the sequence of 2-by-2 window operators Atilde_k
% from Code 2, expressed in the fixed fitting-only POD basis. Each history
% stacks vec(Atilde) for the 25 most recent operators, the same observation
% budget as the Code 8 NNs. An SVD-reduced linear map K advances that
% history; the newest four entries of each predicted history are decoded
% into the next 2-by-2 operator. Predicted operators then advance the POD
% state exactly as in Codes 8 and 9.
%
% K and the predicted Atilde_k are different operators. Spectral errors
% always compare eig(predicted Atilde_k) with eig(reference Atilde_k);
% eigenvalues of K are reported separately and never scored.
%
% Reference: Arbabi & Mezic (2017), doi:10.1137/17M1125236. This applies a
% delay-coordinate DMD to operator histories; it is an adaptation, not a
% copy of their algorithm or code.
clc;
here = fileparts(mfilename('fullpath'));
source = locate12('kinematic_irrational_long_02_dmd_results.mat',here);
code8_file = locate12('kinematic_irrational_long_08_recursive_training_results.mat',here);
code9_file = locate12('kinematic_irrational_long_09_full_validation_results.mat',here);
assert(~isempty(source) && ~isempty(code8_file) && ~isempty(code9_file), ...
    'Put this script beside the saved Code 2, 8 and 9 results.');
source_info = dir(source);

S = readMat12(source,'A_train','B','Q','spatial_modes','t','dt','r','w', ...
    'history_length','n_fitting_operators','last_fit_snapshot', ...
    'last_train_snapshot','validation_origins');
E = readMat12(code8_file,'scales','validation_horizon','origins','metrics', ...
    'selected_score','frozen_metrics','persistence_error');
N = readMat12(code9_file,'origins','steps','dt','frozen_metrics', ...
    'persistence_errors','diagnostic_errors','seed_metrics', ...
    'ensemble_metrics','ensemble_A','ensemble_B');

% ---------------------------------------------------------------- setup
A = S.A_train;                 % 4-by-476, column k = vec(Atilde_k)
B = S.B(:,1:S.last_train_snapshot);
Q = S.Q(:,1:S.last_train_snapshot);
P = S.spatial_modes; t = S.t(1:S.last_train_snapshot); dt = S.dt;
w = S.w; p = S.history_length; nf = S.n_fitting_operators;

cfg.version = 1;
cfg.history = p;                          % operators per history (as Code 8)
cfg.window_pairs = w;
cfg.fit_last_operator = nf;               % operator 434 ends at snapshot 439
cfg.ranks = [2 5 10 15 20 30 50 100];     % declared before fitting
cfg.selection_horizon = E.validation_horizon;       % 20 steps
cfg.selection = 'Code 8 combined standardized operator/state score over 20 autonomous steps; lower rank wins ties';
cfg.tie_tolerance = 1e-12;                % relative
cfg.mean_subtraction = false;             % as in Code 11
cfg.origins = S.validation_origins(:);
cfg.steps = S.last_train_snapshot-cfg.origins;
cfg.report_horizons = [1 5 10 20];
cfg.state_delay = 5;                      % Code 11 selected delay (diagnostic)
cfg.test_evaluated = false; cfg.nn_training_performed = false;
cfg.make_plots = true;

assert(S.r == 2 && w == 5 && p == 25 && nf == 434);
assert(isequal(cfg.steps,[42;32;21]) && isequal(cfg.origins,E.origins(:)) ...
    && isequal(cfg.origins,N.origins(:)) && isequal(cfg.steps,N.steps(:)));
assert(abs(t(S.last_fit_snapshot)-8.76) < 1e-10 && abs(dt-0.02) < 1e-12);
assert(relative12(P'*Q,B) < 1e-12);
scales = E.scales;
assert(isequaln(scales.mu,mean(A(:,1:nf),2)) ...
    && isequaln(scales.sigma,std(A(:,1:nf),0,2)), ...
    'Code 8 scales do not match these operators.');

out = fullfile(fileparts(source),'hankel_12');
if ~isfolder(out), mkdir(out); end
no = numel(cfg.origins);

% ------------------------------------------- fit on fitting operators only
ends = p:nf-1;                            % history ends; targets ends+1 <= nf
X = zeros(4*p,numel(ends)); Y = X;
for j = 1:numel(ends)
    X(:,j) = history12(A,ends(j),p);
    Y(:,j) = history12(A,ends(j)+1,p);
end
assert(max(ends)+1 == nf,'Fitting pairs must end at the fitting cutoff.');
[U_all,S_all,V_all] = svd(X,'econ');
sv = diag(S_all);
numerical_rank = sum(sv > 1e-10*sv(1));
energy = cumsum(sv.^2)/sum(sv.^2);
ranks = cfg.ranks(cfg.ranks <= numerical_rank);
fprintf('Operator-history Hankel matrix: %d-by-%d, numerical rank %d.\n', ...
    size(X,1),size(X,2),numerical_rank);
fprintf('sigma_2/sigma_1 = %.3f; 99%% energy needs rank %d.\n', ...
    sv(2)/sv(1),find(energy >= 0.99,1));

nc = numel(ranks);
models = cell(nc,1);
for c = 1:nc
    models{c} = fitRank12(X,Y,U_all,S_all,V_all,ranks(c));
end

% ----------------------------------------- controls shared by all methods
reference_A = cell(no,1); reference_Q = cell(no,1); reference_B = cell(no,1);
frozen_A = cell(no,1); mean_A = cell(no,1); actual_path = cell(no,1);
Abar = mean(A(:,1:nf),2);
for q = 1:no
    o = cfg.origins(q); H = cfg.steps(q); index = o-w;
    reference_A{q} = A(:,index+1:index+H);
    reference_B{q} = B(:,o+1:o+H);
    reference_Q{q} = Q(:,o+1:o+H);
    frozen_A{q} = repmat(A(:,index),1,H);
    mean_A{q} = repmat(Abar,1,H);
    actual_path{q} = advance12(reference_A{q},B(:,o));
end

% ------------------------------------------------------ candidate rollouts
forecast = cell(nc,no); score = zeros(nc,1); full_metrics = zeros(nc,3);
for c = 1:nc
    M = models{c}; s = zeros(no,1); m = zeros(no,3);
    for q = 1:no
        o = cfg.origins(q); H = cfg.steps(q); index = o-w;
        F = rolloutOperators12(M,history12(A,index,p),H);
        forecast{c,q} = F;
        b = advance12(F,B(:,o));
        h = cfg.selection_horizon;
        s(q) = score12(F(:,1:h),b(:,1:h),reference_A{q}(:,1:h), ...
            reference_B{q}(:,1:h),scales);
        m(q,:) = metrics12(F,b,reference_A{q},reference_Q{q},P);
    end
    score(c) = mean(s); full_metrics(c,:) = mean(m,1);
end
frozen_score = zeros(no,1);
for q = 1:no
    h = cfg.selection_horizon; o = cfg.origins(q);
    b = advance12(frozen_A{q}(:,1:h),B(:,o));
    frozen_score(q) = score12(frozen_A{q}(:,1:h),b,reference_A{q}(:,1:h), ...
        reference_B{q}(:,1:h),scales);
end

best = 1;
for c = 2:nc
    if score(c) < score(best)-cfg.tie_tolerance*max(1,abs(score(best)))
        best = c;
    end
end
selected = models{best};
fprintf('Selected rank %d by the 20-step Code 8 score (%.4g; frozen %.4g).\n', ...
    selected.rank,score(best),mean(frozen_score));

candidate_table = table(ranks(:),energy(ranks),cellfun(@(M) M.fit_error,models), ...
    cellfun(@(M) M.spectral_radius,models),score,full_metrics(:,1), ...
    full_metrics(:,2),full_metrics(:,3),'VariableNames',{'rank','energy', ...
    'fit_relative_error','K_spectral_radius','selection_score_20', ...
    'operator_RMSE','spectrum_RMSE','relative_field_error'});
selected_table = candidate_table(best,:);

% -------------------------- state-Hankel-derived operators (diagnostic)
% Forecast POD states with the Code 11 delay-5 rule, then recompute each
% sliding-window operator from observed and predicted states. This route
% forecasts states, not operators; it shows how predictable the operator
% sequence is, and is not an operator-history forecaster.
state_model = fitStateDelay12(B(:,1:S.last_fit_snapshot),cfg.state_delay);
state_A = cell(no,1);
for q = 1:no
    o = cfg.origins(q); H = cfg.steps(q); index = o-w;
    path = forecastStates12(state_model,B(:,o-cfg.state_delay+1:o),H);
    Bfull = [B(:,1:o),path];
    F = zeros(4,H);
    for h = 1:H
        k = index+h;
        F(:,h) = reshape(Bfull(:,k+1:k+w)/Bfull(:,k:k+w-1),[],1);
    end
    state_A{q} = F;
end

% ------------------------------------------------ full-rollout comparison
method = ["Hankel-DMD, rank "+selected.rank; "Frozen sliding-window DMD"; ...
    "Fitting-mean operator"; "Field persistence"; ...
    "Actual future operators (diagnostic)"; ...
    "State-Hankel-derived operators (diagnostic)"];
origin_rows = zeros(numel(method)*no,6);
row = 0; method_column = strings(numel(method)*no,1);
all_A = {forecast(best,:),frozen_A',mean_A',[],reference_A',state_A'};
for k = 1:numel(method)
    for q = 1:no
        row = row+1; o = cfg.origins(q);
        if k == 4
            Qp = repmat(Q(:,o),1,cfg.steps(q));
            m = [NaN NaN relative12(Qp,reference_Q{q})];
        else
            F = all_A{k}{q};
            m = metrics12(F,advance12(F,B(:,o)),reference_A{q},reference_Q{q},P);
        end
        origin_rows(row,:) = [t(o) cfg.steps(q) m q];
        method_column(row) = method(k);
    end
end
origin_table = table(method_column,origin_rows(:,1),origin_rows(:,2), ...
    origin_rows(:,3),origin_rows(:,4),origin_rows(:,5),'VariableNames', ...
    {'method','start_time','steps','operator_RMSE','spectrum_RMSE','relative_field_error'});

% Imported NN results: Code 9 full rollouts, unchanged labels.
nn_names = ["One-step NN: mean of 5 seeds";"One-step NN: ensemble"; ...
    "Recursive-5 NN: mean of 5 seeds";"Recursive-5 NN: ensemble"];
nn_values = zeros(4,3);
for c = 1:2
    nn_values(2*c-1,:) = mean(mean(N.seed_metrics(:,:,c,:),4),1);
    nn_values(2*c,:) = mean(N.ensemble_metrics(:,:,c),1);
end

summary_values = zeros(numel(method),3);
for k = 1:numel(method)
    rows = method_column == method(k);
    summary_values(k,:) = mean(origin_rows(rows,3:5),1);
end
comparison_table = table([method;nn_names],[summary_values(:,1);nn_values(:,1)], ...
    [summary_values(:,2);nn_values(:,2)],[summary_values(:,3);nn_values(:,3)], ...
    'VariableNames',{'method','operator_RMSE','spectrum_RMSE','relative_field_error'});

% 20-step selection scores on the same scale (Code 8 rule).
nn_score = mean(E.selected_score,1)';
score_table = table(["Hankel-DMD, rank "+selected.rank;"Frozen sliding-window DMD"; ...
    "One-step NN: mean of 5 seeds";"Recursive-5 NN: mean of 5 seeds"], ...
    [score(best);mean(frozen_score);nn_score], ...
    'VariableNames',{'method','selection_score_20'});

% Cumulative operator error by horizon, and error per operator entry.
hz = cfg.report_horizons; nh = numel(hz);
horizon_methods = method([1 2 3 6]);
horizon_rows = zeros(numel(horizon_methods)*nh,4); horizon_names = strings(size(horizon_rows,1),1);
row = 0;
for k = 1:numel(horizon_methods)
    source_A = all_A{find(method == horizon_methods(k))};
    for j = 1:nh
        row = row+1; h = hz(j); e = 0; sp = 0; fe = 0;
        for q = 1:no
            F = source_A{q}(:,1:h); R = reference_A{q}(:,1:h); o = cfg.origins(q);
            e = e+sqrt(mean((F-R).^2,'all'))/no;
            sp = sp+spectrumRMSE12(F,R)/no;
            fe = fe+relative12(P*advance12(F,B(:,o)),reference_Q{q}(:,1:h))/no;
        end
        horizon_rows(row,:) = [h e sp fe]; horizon_names(row) = horizon_methods(k);
    end
end
horizon_table = table(horizon_names,horizon_rows(:,1),horizon_rows(:,2), ...
    horizon_rows(:,3),horizon_rows(:,4),'VariableNames',{'method','steps', ...
    'operator_RMSE','spectrum_RMSE','relative_field_error'});

entry_names = ["A11";"A21";"A12";"A22"];
entry_rmse = zeros(4,3);
for q = 1:no
    entry_rmse(:,1) = entry_rmse(:,1)+sqrt(mean((forecast{best,q}-reference_A{q}).^2,2))/no;
    entry_rmse(:,2) = entry_rmse(:,2)+sqrt(mean((frozen_A{q}-reference_A{q}).^2,2))/no;
    entry_rmse(:,3) = entry_rmse(:,3)+sqrt(mean((mean_A{q}-reference_A{q}).^2,2))/no;
end
entry_table = table(entry_names,entry_rmse(:,1),entry_rmse(:,2),entry_rmse(:,3), ...
    std(A(:,nf+1:end),0,2),'VariableNames',{'entry','hankel_RMSE', ...
    'frozen_RMSE','fitting_mean_RMSE','validation_std'});

% ---------------------- rolling one-step forecasts from observed histories
targets = nf+1:size(A,2);                 % validation operators 435:476
roll_A = zeros(4,numel(targets)); roll_b = zeros(2,numel(targets));
prev_b = roll_b;
for j = 1:numel(targets)
    k = targets(j);
    F = rolloutOperators12(selected,history12(A,k-1,p),1);
    roll_A(:,j) = F;
    roll_b(:,j) = reshape(F,2,2)*B(:,k+w-1);
    prev_b(:,j) = reshape(A(:,k-1),2,2)*B(:,k+w-1);
end
RA = A(:,targets); RQ = Q(:,targets+w);
rolling_table = table(["Hankel-DMD, rank "+selected.rank;"Previous operator"; ...
    "Field persistence"],[sqrt(mean((roll_A-RA).^2,'all')); ...
    sqrt(mean((A(:,targets-1)-RA).^2,'all'));NaN], ...
    [spectrumRMSE12(roll_A,RA);spectrumRMSE12(A(:,targets-1),RA);NaN], ...
    [relative12(P*roll_b,RQ);relative12(P*prev_b,RQ);relative12(Q(:,targets+w-1),RQ)], ...
    'VariableNames',{'method','operator_RMSE','spectrum_RMSE','relative_field_error'});

% ----------------------------------------------------------- verification
independent = (selected.U'*Y)/(selected.U'*X);
future_difference = 0; first_step_difference = 0;
for q = 1:no
    o = cfg.origins(q); index = o-w; H = cfg.steps(q);
    altered = A; altered(:,index+1:end) = altered(:,index+1:end)+123;
    F2 = rolloutOperators12(selected,history12(altered,index,p),H);
    future_difference = max(future_difference,relative12(F2,forecast{best,q}));
    z = selected.U'*history12(A,index,p); direct = selected.U(end-3:end,:)*(selected.K*z);
    first_step_difference = max(first_step_difference,relative12(direct,forecast{best,q}(:,1)));
end
frozen_full = zeros(no,3);
for q = 1:no
    o = cfg.origins(q);
    frozen_full(q,:) = metrics12(frozen_A{q},advance12(frozen_A{q},B(:,o)), ...
        reference_A{q},reference_Q{q},P);
end
verification_table = table(relative12(selected.K,independent), ...
    future_difference,first_step_difference, ...
    max(abs(frozen_full-N.frozen_metrics),[],'all'), ...
    state_rollup12(state_A,reference_A),state_model.rank, ...
    'VariableNames',{'independent_solve_difference','future_input_difference', ...
    'first_step_difference','code9_frozen_difference', ...
    'state_derived_max_operator_error','state_model_rank'});
assert(verification_table.independent_solve_difference < 1e-8 ...
    && future_difference == 0 && first_step_difference < 1e-12 ...
    && verification_table.code9_frozen_difference < 1e-10, 'A verification check failed.');
info = dir(source);
assert(isequal([info.bytes info.datenum],[source_info.bytes source_info.datenum]));

% ------------------------------------------------------------------ save
K_eigenvalues = eig(selected.K);
result_file = fullfile(out,'kinematic_irrational_long_12_operator_hankel_results.mat');
save(result_file,'cfg','source','code8_file','code9_file','source_info', ...
    'models','selected','sv','energy','candidate_table','selected_table', ...
    'comparison_table','origin_table','score_table','horizon_table', ...
    'entry_table','rolling_table','verification_table','forecast', ...
    'state_A','roll_A','K_eigenvalues','-v7');
R = readMat12(result_file,'candidate_table','selected');
assert(isequaln(R.candidate_table,candidate_table) && isequaln(R.selected,selected));
for name = {'candidate_table','selected_table','comparison_table','origin_table', ...
        'score_table','horizon_table','entry_table','rolling_table','verification_table'}
    writetable(eval(name{1}),fullfile(out,[name{1} '.csv']));
end
writetable(table((1:numel(sv))',sv,energy,'VariableNames', ...
    {'index','singular_value','cumulative_energy'}),fullfile(out,'singular_values.csv'));

disp(candidate_table); disp(score_table); disp(comparison_table);
disp(horizon_table); disp(entry_table); disp(rolling_table); disp(verification_table);

% ----------------------------------------------------------------- plots
if cfg.make_plots
    try
        plots12(out,cfg,t,w,reference_A,forecast(best,:),frozen_A,mean_A, ...
            N.ensemble_A{2},sv,ranks,selected.rank,state_model.sv, ...
            reference_Q,P,B,horizon_methods,all_A,method);
    catch err
        fprintf(2,'Plots skipped: %s\n',err.message);
    end
end
fprintf('Saved %s\n',result_file);
fprintf('Fitting-only model; validation origins %s; no test data scored.\n', ...
    mat2str(cfg.origins'));
fprintf('Eigenvalues of K describe the history map, not the 2-by-2 operators.\n');

% =============================================================== helpers
function h = history12(A,last,p)
h = reshape(A(:,last-p+1:last),[],1);     % oldest operator first
end

function M = fitRank12(X,Y,U,S,V,r)
M.rank = r; M.U = U(:,1:r);
M.K = (M.U'*Y*V(:,1:r))/S(1:r,1:r);
M.fit_error = relative12(M.U*M.K*(M.U'*X),Y);
M.spectral_radius = max(abs(eig(M.K)));
end

function F = rolloutOperators12(M,h,H)
z = M.U'*h; F = zeros(4,H);
for k = 1:H
    z = M.K*z; full = M.U*z; F(:,k) = full(end-3:end);
end
end

function b = advance12(F,b0)
b = zeros(2,size(F,2)); s = b0;
for k = 1:size(F,2)
    s = reshape(F(:,k),2,2)*s; b(:,k) = s;
end
end

function s = score12(F,b,R,BR,scales)
s = mean(((F-R)./(scales.sigma.*scales.delta)).^2,'all') ...
    + mean((b-BR).^2,'all')/scales.field;
end

function m = metrics12(F,b,R,QR,P)
m = [NaN NaN Inf];
if all(isfinite(F(:)))
    m(1) = sqrt(mean((F-R).^2,'all')); m(2) = spectrumRMSE12(F,R);
end
if all(isfinite(b(:))), m(3) = relative12(P*b,QR); end
end

function value = spectrumRMSE12(F,R)
total = 0;
for h = 1:size(R,2)
    a = eig(reshape(F(:,h),2,2)); c = eig(reshape(R(:,h),2,2));
    total = total+min(sum(abs(a-c).^2),sum(abs(a-flipud(c)).^2));
end
value = sqrt(total/(2*size(R,2)));
end

function M = fitStateDelay12(B,d)
r = size(B,1); ends = 30:size(B,2)-1;  % Code 11 fitting targets 31:439
index = (0:d-1)'+(ends-d+1);
X = reshape(B(:,index(:)),r*d,[]); Y = reshape(B(:,index(:)+1),r*d,[]);
[U,S,V] = svd(X,'econ'); s = diag(S); keep = sum(s > 1e-10*s(1));
M.U = U(:,1:keep); M.K = (M.U'*Y*V(:,1:keep))/S(1:keep,1:keep);
M.rank = keep; M.sv = s; M.r = r;
end

function path = forecastStates12(M,history,H)
z = M.U'*history(:); path = zeros(M.r,H);
for h = 1:H
    z = M.K*z; full = M.U*z; path(:,h) = full(end-M.r+1:end);
end
end

function e = state_rollup12(state_A,reference_A)
e = 0;
for q = 1:numel(state_A)
    e = max(e,max(abs(state_A{q}-reference_A{q}),[],'all'));
end
end

function e = relative12(a,b)
assert(isequal(size(a),size(b)));
if any(~isfinite(a(:))), e = Inf; else, e = norm(a(:)-b(:))/max(norm(b(:)),realmin); end
end

function S = readMat12(file,varargin)
temporary = [tempname '.mat'];
[ok,message] = copyfile(file,temporary); assert(ok,message);
cleanup = onCleanup(@() delete(temporary));
S = load(temporary,varargin{:});
end

function path = locate12(name,folder)
candidates = {fullfile(folder,name),fullfile(pwd,name), ...
    fullfile(thesis_drive_root(),'kinematic_irrational_long',name), ...
    fullfile(thesis_drive_root(),name)};
path = '';
for k = 1:numel(candidates)
    if isfile(candidates{k}), path = candidates{k}; return; end
end
end

function plots12(out,cfg,t,~,RA,HA,FA,MA,NNA,sv,ranks,best_rank,state_sv, ...
        RQ,P,B,horizon_methods,all_A,method)
folder = fullfile(out,'figures'); if ~isfolder(folder), mkdir(folder); end
q = 1; o = cfg.origins(q); H = cfg.steps(q); times = t(o+1:o+H);
names = ["A_{11}","A_{21}","A_{12}","A_{22}"];
f = figure('Visible','off','Theme','light','Position',[50 50 900 600]);
for e = 1:4
    subplot(2,2,e); hold on
    plot(times,RA{q}(e,:),'k-','LineWidth',1.5);
    plot(times,HA{q}(e,:),'-','LineWidth',1.2);
    plot(times,NNA(e,1:H,q),'--','LineWidth',1.2);
    plot(times,FA{q}(e,:),':','LineWidth',1.2);
    plot(times,MA{q}(e,:),'-.','LineWidth',1);
    xlabel('Window end time'); ylabel(names(e)); grid on
end
legend('Reference','Hankel-DMD rank '+string(best_rank),'Recursive-5 NN ensemble', ...
    'Frozen','Fitting mean','Location','best');
sgtitle(sprintf('Operator entries from origin t = %.2f',t(o)));
exportgraphics(f,fullfile(folder,'operator_entries.pdf'),'ContentType','vector'); close(f);

f = figure('Visible','off','Theme','light','Position',[50 50 900 500]);
stats = @(F) [max(abs(eigAll12(F)));max(abs(imag(eigAll12(F))))];
series = {RA{q},HA{q},NNA(:,1:H,q),FA{q}};
labels = ["Reference","Hankel-DMD rank "+best_rank,"Recursive-5 NN ensemble","Frozen"];
for k = 1:2
    subplot(2,1,k); hold on
    for j = 1:numel(series)
        s = stats(series{j}); plot(times,s(k,:),'LineWidth',1.2);
    end
    grid on; xlabel('Window end time');
    if k == 1, ylabel('Spectral radius'); else, ylabel('Max |imaginary part|'); end
end
legend(labels,'Location','best');
exportgraphics(f,fullfile(folder,'eigenvalue_evolution.pdf'),'ContentType','vector'); close(f);

f = figure('Visible','off','Theme','light','Position',[50 50 800 450]); hold on
for k = 1:numel(horizon_methods)
    F = all_A{find(method == horizon_methods(k))}{q};
    c = zeros(1,H);
    for h = 1:H, c(h) = norm(P*advance12(F(:,1:h),B(:,o))-RQ{q}(:,1:h),'fro')/norm(RQ{q}(:,1:h),'fro'); end
    plot(1:H,c,'LineWidth',1.2);
end
c = zeros(1,H);
for h = 1:H, c(h) = norm(repmat(P*B(:,o),1,h)-RQ{q}(:,1:h),'fro')/norm(RQ{q}(:,1:h),'fro'); end
plot(1:H,c,'k:','LineWidth',1.2); grid on
xlabel('Forecast steps'); ylabel('Cumulative relative field error');
legend([horizon_methods;"Persistence (projected)"],'Location','best');
exportgraphics(f,fullfile(folder,'field_error_horizon.pdf'),'ContentType','vector'); close(f);

f = figure('Visible','off','Theme','light','Position',[50 50 800 450]);
semilogy(sv/sv(1),'o-','MarkerSize',3); hold on
semilogy(1:numel(state_sv),state_sv/state_sv(1),'s-','MarkerSize',3);
xline(ranks,':'); grid on
xlabel('Index'); ylabel('Normalized singular value');
legend('Operator histories (25 operators)','POD-state histories (delay 5, Code 11)','Candidate ranks','Location','best');
exportgraphics(f,fullfile(folder,'singular_values.pdf'),'ContentType','vector'); close(f);
fprintf('Saved four PDF figures in %s\n',folder);
end

function lambda = eigAll12(F)
lambda = zeros(2,size(F,2));
for h = 1:size(F,2), lambda(:,h) = eig(reshape(F(:,h),2,2)); end
end
