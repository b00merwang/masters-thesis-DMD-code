% Code 56: Hankel-DMD, LANDO and feedback DMD on the Kolmogorov operator
% sequence: exact piDMD, rank 50, window 50 pairs (the Code 46 case).
% Fitting and validation only on the explored record. No NN training and no
% test scoring.
%
% Why this case: among the saved windows it is the only one where the
% measured future operators reach the 10% field goal (0.354 < 0.359) while
% frozen DMD stays finite (0.541), and its 246 coefficients per operator are
% few enough for history models. Codes 47-49 provide linear and NN controls
% on the same case.
%
% Matched to Codes 47-49: same case file, fitting targets 206:320, histories
% of five operators, validation origins 320, 340, 360 and 380 with 20 steps,
% rolling targets 321:400, scoring code and selection rule (20-step
% autonomous spectral RMSE, frozen DMD eligible). Spectral references are
% the fitted window spectra, not eigenvalues of the governing flow.
%
% Methods (each selected separately, frozen DMD always eligible):
%   - Hankel-DMD on raw coefficient histories (as irrational Code 12);
%   - LANDO on standardized histories, learning the next operator (Code 13)
%     or its scaled change (Code 15), with the Code 13 kernel grid;
%   - feedback DMD: refit the shift-constrained block operator on the latest
%     50 pairs of observed and predicted states (as irrational Code 14).
clear; clc;
make_plots = true;
base = pwd; if isfolder(thesis_drive_root()), base = thesis_drive_root(); end
root = fullfile(base,'kolmogorov_high_rank_results','pidmd_shift','rank_sweep_36', ...
    'selected_windows_37','coupling_42','window_audit_46');
case_file = fullfile(root,'window_050.mat');
assert(isfile(case_file),'Set THESIS_DRIVE_ROOT so that %s exists.',case_file);
S = load(case_file,'C'); C = S.C; clear S
info = dir(case_file); source_stamp = [info.bytes info.datenum];

cfg.version = 1; cfg.window = 50; cfg.p = 5; cfg.n_fit = 320;
cfg.fitting_targets = 206:320; cfg.validation_targets = 321:400;
cfg.origins = [320 340 360 380]; cfg.horizons = [1 5 10 20];
cfg.hankel_ranks = [2 5 10 20 50 100];
cfg.gaussian_multiples = [0.5 1 2]; cfg.gaussian_nu = [1e-4 1e-2 1e-1];
cfg.quadratic = 0.1; cfg.quadratic_nu = [1e-2 1e-1]; cfg.linear_nu = 1e-6;
cfg.pinv_tolerance = 1e-10; cfg.shuffle_seed = 5601;
cfg.selection = '20-step autonomous spectrum RMSE (Codes 47-49); frozen eligible; simpler model wins ties';
cfg.test_evaluated = false; cfg.previously_explored_record = true;
assert(C.window_pairs == 50 && C.r == 50 && C.q == 246 && string(C.kind) == "piDMD" ...
    && isequal(C.operator_end_snapshots,201:400));
out = fullfile(root,'operator_history_56'); if ~isfolder(out), mkdir(out); end
H = max(cfg.horizons); no = numel(cfg.origins); q = C.q; r = C.r; p = cfg.p; w = cfg.window;
col = @(s) arrayfun(@(x) find(C.operator_end_snapshots == x),s);
s = C.scales; Z = (C.coefficients-s.mu)./s.sigma;

% Validation references
V.P = zeros(q,H,no); V.B = zeros(r,H,no);
V.spectra = zeros(r,H,no); V.geometry = C.geometry;
for j = 1:no
    o = cfg.origins(j); idx = col(o+(1:H));
    V.P(:,:,j) = C.coefficients(:,idx); V.B(:,:,j) = C.B(:,o+(1:H)); V.spectra(:,:,j) = C.spectra(:,idx);
end

% ------------------------------------------------- frozen and diagnostics
frozen_P = zeros(q,H,no);
for j = 1:no, frozen_P(:,:,j) = repmat(C.coefficients(:,col(cfg.origins(j))),1,H); end
frozen = scoreForecast(frozen_P,advance(C,frozen_P,cfg.origins),V,C,cfg);
measured = scoreForecast(V.P,advance(C,V.P,cfg.origins),V,C,cfg);
baseline_difference = max(relative(frozen,C.frozen),relative(measured(:,3:7),C.diagnostic(:,3:7)));
fprintf('Frozen and measured-operator baselines reproduce Code 46 to %.2e.\n',baseline_difference);
assert(baseline_difference < 1e-8,'Baselines do not reproduce Code 46.');

% --------------------------------------------- fitting data (fitting only)
targets = col(cfg.fitting_targets); assert(max(C.operator_end_snapshots(targets)) <= cfg.n_fit);
N = numel(targets);
Xr = zeros(q*p,N); Yr = Xr; Xz = Xr; Ylevel = zeros(q,N); Ychange = Ylevel;
for j = 1:N
    k = targets(j);
    Xr(:,j) = reshape(C.coefficients(:,k-p:k-1),[],1); Yr(:,j) = reshape(C.coefficients(:,k-p+1:k),[],1);
    Xz(:,j) = reshape(Z(:,k-p:k-1),[],1);
    Ylevel(:,j) = Z(:,k); Ychange(:,j) = (Z(:,k)-Z(:,k-1))./s.delta;
end

% ------------------------------------------------------------ Hankel-DMD
[U,Sg,Vh] = svd(Xr,'econ'); sv = diag(Sg); numerical_rank = sum(sv > 1e-10*sv(1));
ranks = cfg.hankel_ranks(cfg.hankel_ranks <= numerical_rank);
hankel = cell(numel(ranks),1); hankel_scores = zeros(numel(ranks),1); hankel_metrics = cell(numel(ranks),1);
for c = 1:numel(ranks)
    M.U = U(:,1:ranks(c)); M.K = (M.U'*Yr*Vh(:,1:ranks(c)))/Sg(1:ranks(c),1:ranks(c));
    M.rank = ranks(c); M.fit_error = relative(M.U*M.K*(M.U'*Xr),Yr); hankel{c} = M;
    P = hankelRollout(M,C,cfg); m = scoreForecast(P,advance(C,P,cfg.origins),V,C,cfg);
    hankel_metrics{c} = m; hankel_scores(c) = m(end,2);
end

% ------------------------------------------------------------------ LANDO
xScl = 1./max(abs(Xz),[],2); xScl(~isfinite(xScl)) = 1; sX = xScl.*Xz;
d = sqrt(max(sum(sX.^2,1)'+sum(sX.^2,1)-2*(sX'*sX),0)); d_median = median(d(triu(true(N),1)));
rng(cfg.shuffle_seed,'twister'); order = randperm(N);
configs = struct('family',{},'parameter',{},'nu',{});
for m = cfg.gaussian_multiples
    for nu = cfg.gaussian_nu, configs(end+1) = struct('family',"gaussian",'parameter',m*d_median,'nu',nu); end %#ok<SAGROW>
end
for nu = cfg.quadratic_nu, configs(end+1) = struct('family',"quadratic",'parameter',cfg.quadratic,'nu',nu); end %#ok<SAGROW>
configs(end+1) = struct('family',"linear",'parameter',NaN,'nu',cfg.linear_nu);
targets_kind = ["level","change"]; lando = cell(numel(configs),2);
lando_scores = Inf(numel(configs),2); lando_metrics = cell(numel(configs),2);
for t = 1:2
    Y = Ylevel; if t == 2, Y = Ychange; end
    for c = 1:numel(configs)
        L = trainLando(Xz(:,order),Y(:,order),xScl,configs(c),cfg.pinv_tolerance);
        L.target = targets_kind(t); lando{c,t} = L;
        P = landoRollout(L,Z,C,cfg,s);
        m = scoreForecast(P,advance(C,P,cfg.origins),V,C,cfg);
        lando_metrics{c,t} = m; lando_scores(c,t) = m(end,2);
        fprintf('LANDO %-6s %-9s nu %-7.0e dictionary %3d: 20-step spectrum %.4g, standard Q %.4g\n', ...
            targets_kind(t),configs(c).family,configs(c).nu,L.dictionary_size,m(end,2),m(end,4));
    end
end

% ----------------------------------------------------------- feedback DMD
feedback_P = zeros(q,H,no); feedback_condition = zeros(no,1);
for j = 1:no
    [feedback_P(:,:,j),feedback_condition(j)] = feedbackRollout(C,C.B(:,1:cfg.origins(j)),w,H);
end
feedback = scoreForecast(feedback_P,advance(C,feedback_P,cfg.origins),V,C,cfg);

% -------------------------------------------- selection, frozen eligible
frozen_score = frozen(end,2);
[hankel_choice,hankel_label] = choose(hankel_scores,frozen_score,"Hankel-DMD rank "+string(ranks(:)));
lando_labels = strings(numel(configs),1);
for c = 1:numel(configs), lando_labels(c) = describe(configs(c)); end
[level_choice,level_label] = choose(lando_scores(:,1),frozen_score,"LANDO level, "+lando_labels);
[change_choice,change_label] = choose(lando_scores(:,2),frozen_score,"LANDO change, "+lando_labels);

% ------------------------------------------------------- rolling one-step
rolling_targets = col(cfg.validation_targets); nr = numel(rolling_targets);
roll = struct('hankel',zeros(q,nr),'level',zeros(q,nr),'change',zeros(q,nr));
for j = 1:nr
    k = rolling_targets(j);
    if hankel_choice > 0
        M = hankel{hankel_choice}; z = M.K*(M.U'*reshape(C.coefficients(:,k-p:k-1),[],1)); full = M.U*z;
        roll.hankel(:,j) = full(end-q+1:end);
    else, roll.hankel(:,j) = C.coefficients(:,k-1); end
    hz = reshape(Z(:,k-p:k-1),[],1);
    roll.level(:,j) = rollingLando(lando,level_choice,1,hz,Z(:,k-1),s,C.coefficients(:,k-1));
    roll.change(:,j) = rollingLando(lando,change_choice,2,hz,Z(:,k-1),s,C.coefficients(:,k-1));
end
rolling_rows = [rollingScore(C,C.coefficients(:,rolling_targets-1),rolling_targets); ...
    rollingScore(C,roll.hankel,rolling_targets);rollingScore(C,roll.level,rolling_targets); ...
    rollingScore(C,roll.change,rolling_targets)];
rolling_reproduction = relative(rolling_rows(1,:),C.rolling_previous);
assert(rolling_reproduction < 1e-8,'Previous-operator rolling control does not reproduce Code 46.');

% ----------------------------------------------------------- verification
future = 0;
for j = 1:no
    o = cfg.origins(j); changed = C; after = C.operator_end_snapshots > o;
    changed.coefficients(:,after) = 123; changed.B(:,o+1:end) = 123;
    Zc = (changed.coefficients-s.mu)./s.sigma;
    single = cfg; single.origins = o;
    if hankel_choice > 0
        future = max(future,norm(hankelRollout(hankel{hankel_choice},changed,single)-hankelRollout(hankel{hankel_choice},C,single),'fro'));
    end
    for t = 1:2
        choice = level_choice; if t == 2, choice = change_choice; end
        if choice > 0
            future = max(future,norm(landoRollout(lando{choice,t},Zc,changed,single,s)-landoRollout(lando{choice,t},Z,C,single,s),'fro'));
        end
    end
    [F1,~] = feedbackRollout(changed,changed.B(:,1:o),w,H); [F2,~] = feedbackRollout(C,C.B(:,1:o),w,H);
    future = max(future,norm(F1-F2,'fro'));
end
first_step = max(arrayfun(@(j) relative(feedback_P(:,1,j),frozen_P(:,1,j)),1:no));
independent = 0;
for c = 1:numel(ranks)
    M = hankel{c}; independent = max(independent,relative((M.U'*Yr)/(M.U'*Xr),M.K));
end
verification_table = table(baseline_difference,rolling_reproduction,future,first_step,independent, ...
    'VariableNames',{'code46_baseline_difference','rolling_control_difference', ...
    'future_input_difference','feedback_first_step_vs_frozen','hankel_independent_solve'});
assert(future == 0 && first_step < 1e-10 && independent < 1e-6,'A verification check failed.');

% ------------------------------------------------------------------ tables
names = ["Frozen DMD (exact piDMD, w = 50)";"Measured future operators (diagnostic)"; ...
    "Hankel-DMD: "+hankel_label;"LANDO level: "+level_label;"LANDO change: "+change_label;"Feedback DMD"];
rows = [frozen(end,:);measured(end,:); ...
    selectedMetrics(hankel_choice,hankel_metrics,frozen); ...
    selectedMetrics(level_choice,lando_metrics(:,1),frozen); ...
    selectedMetrics(change_choice,lando_metrics(:,2),frozen);feedback(end,:)];
summary_table = array2table(rows,'VariableNames',{'operator_RMSE','spectrum_RMSE','relative_B_error', ...
    'standard_Q','preserved_Q','persistence_Q','projection_Q'});
summary_table = addvars(summary_table,names,'Before',1,'NewVariableNames','method');
summary_table.spectrum_gain_pct = 100*(1-summary_table.spectrum_RMSE/frozen(end,2));

candidate_names = ["Hankel-DMD rank "+string(ranks(:));"LANDO level, "+lando_labels;"LANDO change, "+lando_labels];
candidate_metrics = [cellfun(@(m) m(end,:),hankel_metrics,'UniformOutput',false); ...
    lando_metrics(:,1);lando_metrics(:,2)];
cm = cell2mat(cellfun(@(m) m(end,:),candidate_metrics,'UniformOutput',false));
dictionary = [NaN(numel(ranks),1);cellfun(@(L) L.dictionary_size,lando(:,1));cellfun(@(L) L.dictionary_size,lando(:,2))];
fit_error = [cellfun(@(M) M.fit_error,hankel);cellfun(@(L) L.fit_error,lando(:,1));cellfun(@(L) L.fit_error,lando(:,2))];
candidate_table = table(candidate_names,dictionary,fit_error,cm(:,1),cm(:,2),cm(:,4),cm(:,5), ...
    'VariableNames',{'candidate','dictionary_size','fit_relative_error','operator_RMSE', ...
    'spectrum_RMSE','standard_Q','preserved_Q'});
rolling_table = table(["Previous operator";"Hankel-DMD: "+hankel_label;"LANDO level: "+level_label; ...
    "LANDO change: "+change_label],rolling_rows(:,1),rolling_rows(:,2),rolling_rows(:,4),rolling_rows(:,5), ...
    'VariableNames',{'method','operator_RMSE','spectrum_RMSE','standard_Q','preserved_Q'});
horizon_rows = [cfg.horizons(:) frozen(:,[2 4]) feedback(:,[2 4]) measured(:,4) frozen(:,6:7)];
horizon_table = array2table(horizon_rows,'VariableNames',{'steps','frozen_spectrum_RMSE','frozen_standard_Q', ...
    'feedback_spectrum_RMSE','feedback_standard_Q','measured_operator_standard_Q','persistence_Q','projection_Q'});
feedback_table = table(cfg.origins(:),feedback_condition,'VariableNames',{'origin_snapshot','max_window_condition'});

save(fullfile(out,'kolmogorov_flow_56_operator_history_results.mat'),'cfg','case_file','source_stamp', ...
    'hankel','sv','lando','configs','order','d_median','feedback_P','summary_table','candidate_table', ...
    'rolling_table','horizon_table','feedback_table','verification_table','-v7');
for n = {'summary_table','candidate_table','rolling_table','horizon_table','feedback_table','verification_table'}
    writetable(eval(n{1}),fullfile(out,[n{1} '.csv']));
end
disp(summary_table); disp(candidate_table); disp(rolling_table); disp(horizon_table);
disp(feedback_table); disp(verification_table);
fprintf('Operator-history singular values: sigma_2/sigma_1 = %.3f; numerical rank %d.\n',sv(2)/sv(1),numerical_rank);
fprintf('Saved Code 56 results in %s\n',out);
fprintf('Explored fitting/validation record only; no NN training or test scoring.\n');

if make_plots
    try
        f = figure('Visible','off','Theme','light','Position',[50 50 820 460]); hold on
        plot(cfg.horizons,frozen(:,4),'o-','LineWidth',1.2,'DisplayName','Frozen DMD');
        plot(cfg.horizons,feedback(:,4),'s-','LineWidth',1.2,'DisplayName','Feedback DMD');
        plot(cfg.horizons,measured(:,4),'^-','LineWidth',1.2,'DisplayName','Measured operators (diagnostic)');
        plot(cfg.horizons,frozen(:,6),'k:','LineWidth',1.2,'DisplayName','Persistence');
        plot(cfg.horizons,frozen(:,7),'k--','LineWidth',1,'DisplayName','Projection floor');
        grid on; xlabel('Forecast steps'); ylabel('Standard full-field error'); legend('Location','best');
        title('Kolmogorov, exact piDMD r = 50, w = 50');
        exportgraphics(f,fullfile(out,'field_error_horizon.pdf'),'ContentType','vector'); close(f);
        f = figure('Visible','off','Theme','light','Position',[50 50 820 460]);
        semilogy(sv/sv(1),'o-','MarkerSize',3); grid on
        xlabel('Index'); ylabel('Normalized singular value'); title('Raw operator-history Hankel matrix');
        exportgraphics(f,fullfile(out,'singular_values.pdf'),'ContentType','vector'); close(f);
    catch err
        fprintf(2,'Plots skipped: %s\n',err.message);
    end
end

% =============================================================== helpers
function B = advance(C,P,origins)
H = size(P,2); no = size(P,3); B = NaN(C.r,H,no);
for j = 1:no
    state = C.B(:,origins(j));
    for h = 1:H
        if any(~isfinite(P(:,h,j))), break; end
        state = decode(C,P(:,h,j))*state; B(:,h,j) = state;
    end
end
end

function P = hankelRollout(M,C,cfg)
H = max(cfg.horizons); no = numel(cfg.origins); P = zeros(C.q,H,no);
for j = 1:no
    k = find(C.operator_end_snapshots == cfg.origins(j));
    z = M.U'*reshape(C.coefficients(:,k-4:k),[],1);
    for h = 1:H, z = M.K*z; full = M.U*z; P(:,h,j) = full(end-C.q+1:end); end
end
end

function L = trainLando(X,Y,xScl,c,tolerance)
sX = xScl.*X; keep = 1; Lc = sqrt(kernel(sX(:,1),sX(:,1),c));
for j = 2:size(X,2)
    x = sX(:,j); k = kernel(sX(:,keep),x,c); a = Lc\k; delta = kernel(x,x,c)-a'*a;
    if abs(delta) > c.nu
        Lc = [Lc zeros(numel(keep),1); a' sqrt(max(delta,0))]; keep(end+1) = j; %#ok<AGROW>
    end
end
L.config = c; L.xScl = xScl; L.sXdic = sX(:,keep); L.dictionary_size = numel(keep);
Kd = kernel(L.sXdic,sX,c); L.W = Y*pinv(Kd,tolerance); L.fit_error = relative(L.W*Kd,Y);
end

function K = kernel(X1,X2,c)
switch c.family
    case "gaussian", K = exp(-max(sum(X1.^2,1)'+sum(X2.^2,1)-2*(X1'*X2),0)/(2*c.parameter^2));
    case "quadratic", G = X1'*X2; K = 1+G+c.parameter*G.^2;
    case "linear", K = X1'*X2;
end
end

function P = landoRollout(L,Z,C,cfg,s)
H = max(cfg.horizons); no = numel(cfg.origins); P = NaN(C.q,H,no);
for j = 1:no
    k = find(C.operator_end_snapshots == cfg.origins(j)); hist = reshape(Z(:,k-4:k),[],1);
    for h = 1:H
        y = L.W*kernel(L.sXdic,L.xScl.*hist,L.config);
        if L.target == "change", z = hist(end-C.q+1:end)+s.delta.*y; else, z = y; end
        if any(~isfinite(z)), break; end
        P(:,h,j) = s.mu+s.sigma.*z; hist = [hist(C.q+1:end);z];
    end
end
end

function a = rollingLando(lando,choice,t,hz,zlast,s,previous)
if choice == 0, a = previous; return; end
L = lando{choice,t}; y = L.W*kernel(L.sXdic,L.xScl.*hz,L.config);
if t == 2, z = zlast+s.delta.*y; else, z = y; end
a = s.mu+s.sigma.*z;
end

function [P,max_condition] = feedbackRollout(C,Bobs,w,H)
states = Bobs; P = zeros(C.q,H); max_condition = 0;
for h = 1:H
    n = size(states,2); [p,condition] = fitWindowStates(C,states(:,n-w:n));
    P(:,h) = p; max_condition = max(max_condition,condition);
    states(:,n+1) = decode(C,p)*states(:,n);
end
end

function [p,condition] = fitWindowStates(C,Bw)
% Code 46 fitWindow applied to a supplied state window (shift-constrained blocks).
X = Bw(:,1:end-1); Y = Bw(:,2:end); p = zeros(C.q,1); condition = 0;
for j = 1:numel(C.blocks)
    b = C.blocks{j}; m = b.m;
    if b.real_mode, x = X(b.rows,:); y = Y(b.rows,:);
    else
        x = (X(b.rows(1:m),:)+1i*X(b.rows(m+1:end),:))/sqrt(2);
        y = (Y(b.rows(1:m),:)+1i*Y(b.rows(m+1:end),:))/sqrt(2);
    end
    [U,D,Vv] = svd(x,'econ'); sd = diag(D); keep = sd > max(size(x))*eps(max(sd));
    A = ((y*Vv(:,keep))./sd(keep)')*U(:,keep)';
    if sum(keep) == size(x,1), condition = max(condition,sd(1)/sd(end)); else, condition = Inf; end
    if b.real_mode, p(b.indices) = real(A(:)); else, p(b.indices) = [real(A(:));imag(A(:))]; end
end
end

function row = rollingScore(C,Pr,cols)
G = C.geometry; targets = C.operator_end_snapshots(cols); n = numel(cols);
op = 0; sp = 0; b = zeros(C.r,n);
for j = 1:n
    d = Pr(:,j)-C.coefficients(:,cols(j)); op = op+sum(C.weights.*d.^2);
    sp = sp+matchCost(C.spectra(:,cols(j)),coefficientSpectrum(C,Pr(:,j)));
    b(:,j) = decode(C,Pr(:,j))*C.B(:,targets(j)-1);
end
row = [sqrt(op/(C.r^2*n)),sqrt(sp/(C.r*n)),fieldMetrics(b,C.B(:,targets),G.rolling_field_energy, ...
    G.rolling_projection_energy,G.rolling_unresolved_energy,G.rolling_persistence_energy)];
end

function [choice,label] = choose(scores,frozen_score,labels)
choice = 0; best = frozen_score; label = "frozen DMD retained";
for c = 1:numel(scores)
    if isfinite(scores(c)) && scores(c) < best-1e-12*max(1,abs(best))
        choice = c; best = scores(c); label = labels(c);
    end
end
end

function m = selectedMetrics(choice,metrics,frozen)
if choice == 0, m = frozen(end,:); else, m = metrics{choice}(end,:); end
end

function s = describe(c)
switch c.family
    case "gaussian", s = sprintf("Gaussian sigma %.3g, nu %.0e",c.parameter,c.nu);
    case "quadratic", s = sprintf("quadratic, nu %.0e",c.nu);
    case "linear", s = "linear kernel";
end
end

function d = relative(a,b)
d = norm(a(:)-b(:))/max(1,norm(b(:)));
end

% ----- unchanged scoring helpers from Code 47 -----
function metrics = scoreForecast(P,B,V,C,cfg)
    H = size(V.P,2); no = size(V.P,3);
    prediction = reshape(P,C.q,[]); target = reshape(V.spectra,C.r,[]);
    errors = Inf(1,size(prediction,2)); last = []; roots = [];
    for j = 1:size(prediction,2)
        p = prediction(:,j);
        if any(~isfinite(p)), continue; end
        if ~isequal(p,last), roots = coefficientSpectrum(C,p); last = p; end
        if all(isfinite(roots)), errors(j) = matchCost(target(:,j),roots); end
    end
    errors = reshape(errors,1,H,no); G = V.geometry;
    metrics = Inf(numel(cfg.horizons),7);
    for j = 1:numel(cfg.horizons)
        h = cfg.horizons(j); difference = P(:,1:h,:)-V.P(:,1:h,:);
        if all(isfinite(difference(:)))
            metrics(j,1) = sqrt(sum(C.weights.*difference.^2,'all')/(C.r^2*h*no));
        end
        metrics(j,2) = sqrt(sum(errors(:,1:h,:),'all')/(C.r*h*no));
        field = B(:,1:h,:)-V.B(:,1:h,:);
        if all(isfinite(field(:)))
            metrics(j,3:7) = fieldMetrics(B(:,1:h,:),V.B(:,1:h,:), ...
                G.field_energy(:,1:h,:),G.projection_energy(:,1:h,:), ...
                G.unresolved_energy(:,1:h,:),G.persistence_energy(:,1:h,:));
        else
            energy = sum(G.field_energy(:,1:h,:),'all');
            metrics(j,6) = sqrt(sum(G.persistence_energy(:,1:h,:),'all')/energy);
            metrics(j,7) = sqrt(sum(G.projection_energy(:,1:h,:),'all')/energy);
        end
    end
end

function A = decode(C,p)
    if C.kind == "ordinary", A = reshape(p,C.r,C.r); return; end
    A = zeros(C.r);
    for j = 1:numel(C.blocks)
        b = C.blocks{j}; m = b.m; values = p(b.indices);
        re = reshape(values(1:m*m),m,m);
        if b.real_mode, A(b.rows,b.rows) = re;
        else
            im = reshape(values(m*m+1:end),m,m);
            A(b.rows,b.rows) = [re,-im;im,re];
        end
    end
end

function e = coefficientSpectrum(C,p)
    if C.kind == "ordinary", e = eig(reshape(p,C.r,C.r)); return; end
    e = complex(zeros(C.r,1)); next = 1;
    for j = 1:numel(C.blocks)
        b = C.blocks{j}; m = b.m; values = p(b.indices);
        A = reshape(values(1:m*m),m,m);
        if ~b.real_mode, A = A+1i*reshape(values(m*m+1:end),m,m); end
        roots = eig(A);
        if ~b.real_mode, roots = [roots;conj(roots)]; end
        e(next:next+numel(roots)-1) = roots; next = next+numel(roots);
    end
end

function values = fieldMetrics(prediction,truth,energy,projection,unresolved,persistence)
    difference = prediction-truth; e = norm(difference(:)); denominator = sqrt(sum(energy(:)));
    values = [e/max(norm(truth(:)),eps),hypot(e,sqrt(sum(projection(:))))/denominator, ...
        hypot(e,sqrt(sum(unresolved(:))))/denominator, ...
        sqrt(sum(persistence(:)))/denominator,sqrt(sum(projection(:)))/denominator];
end

function value = matchCost(a,b)
    scale = max([1;abs(a);abs(b)]); cost = abs(a/scale-b.'/scale).^2;
    order = minimumAssignment(cost); difference = scale*abs(a/scale-b(order)/scale);
    value = sum(difference.^2);
end

function assignment = minimumAssignment(cost)
    n = size(cost,1); u = zeros(n+1,1); v = u; matching = u; way = u;
    for row = 1:n
        matching(1) = row; column = 1; minimum = Inf(n+1,1); used = false(n+1,1);
        while true
            used(column) = true; current = matching(column);
            candidates = find(~used(2:end))+1;
            reduced = cost(current,candidates-1)'-u(current+1)-v(candidates);
            better = reduced < minimum(candidates); improved = candidates(better);
            minimum(improved) = reduced(better); way(improved) = column;
            [delta,index] = min(minimum(candidates)); next = candidates(index);
            active = find(used); u(matching(active)+1) = u(matching(active)+1)+delta;
            v(active) = v(active)-delta; minimum(~used) = minimum(~used)-delta;
            column = next; if matching(column) == 0, break; end
        end
        while column ~= 1
            previous = way(column); matching(column) = matching(previous); column = previous;
        end
    end
    assignment = zeros(n,1);
    for j = 2:n+1, assignment(matching(j)) = j-1; end
end
