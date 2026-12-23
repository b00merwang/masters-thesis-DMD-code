% Code 60: Code 59 with one optimizer correction (deviation from Protocol 59).
% Code 59's first L-BFGS step used the raw gradient (norm ~1e4), the rollouts
% diverged and the line search failed, so no training happened. A diagnostic
% on fitting data only (diag59.m) showed that InitialInverseHessianFactor =
% 1e-7 lets L-BFGS train. Everything else follows PROTOCOL_59 (aae75cc).
% One change from Code 58's quadratic model: after the one-step operator-
% inference fit, the same model (same Tikhonov weights) is trained on 10-step
% rollouts. The iteration count is chosen on the Code 58 fitting holdout;
% validation origins are scored once. Validation record only.
clear; clc;
base = pwd; if isfolder(thesis_drive_root()), base = thesis_drive_root(); end
root = fullfile(base,'kolmogorov_high_rank_results','pidmd_shift','rank_sweep_36', ...
    'selected_windows_37','coupling_42','window_audit_46');
case_file = fullfile(root,'window_050.mat');
assert(isfile(case_file),'Set THESIS_DRIVE_ROOT so that %s exists.',case_file);
S = load(case_file,'C'); C = S.C; clear S
R56 = load(fullfile(root,'operator_history_56','kolmogorov_flow_56_operator_history_results.mat'),'summary_table');

cfg.version = 1; cfg.protocol = 'PROTOCOL_59_rollout_quadratic.md'; cfg.protocol_commit = 'aae75cc'; cfg.deviation = 'InitialInverseHessianFactor 1e-7';
cfg.window = 50; cfg.n_fit = 320; cfg.holdout_fit_end = 280; cfg.holdout_origins = 280:5:310;
cfg.holdout_steps = 10; cfg.origins = [320 340 360 380]; cfg.horizons = [1 5 10 20];
cfg.delays = [1 2 3 5]; cfg.ridge = [1e-6 1e-4 1e-2 1e-1 1 10];
cfg.opinf_linear = [1e-4 1e-2 1]; cfg.opinf_quadratic = [1e-2 1 10 100 1e3];
cfg.nn_width = 32; cfg.nn_seeds = 1:5; cfg.nn_max_iterations = 500; cfg.nn_check_every = 10; cfg.nn_l2 = 1e-6;
cfg.test_evaluated = false; cfg.previously_explored_record = true;
assert(C.window_pairs == 50 && C.r == 50 && C.q == 246 && string(C.kind) == "piDMD" ...
    && isequal(C.operator_end_snapshots,201:400));
out = fullfile(root,'rollout_quadratic_60'); if ~isfolder(out), mkdir(out); end
H = max(cfg.horizons); no = numel(cfg.origins); r = C.r; q = C.q; w = cfg.window;
col = @(e) arrayfun(@(x) find(C.operator_end_snapshots == x),e);
B = C.B; m0 = mean(B(:,1:cfg.n_fit),2); bs = std(B(:,1:cfg.n_fit),0,2);
U = (B-m0)./bs;                                   % scaled states (fitting statistics)

% Validation references and controls (as Code 56).
V.P = zeros(q,H,no); V.B = zeros(r,H,no); V.spectra = zeros(r,H,no); V.geometry = C.geometry;
for j = 1:no
    o = cfg.origins(j); idx = col(o+(1:H));
    V.P(:,:,j) = C.coefficients(:,idx); V.B(:,:,j) = B(:,o+(1:H)); V.spectra(:,:,j) = C.spectra(:,idx);
end
frozen_P = zeros(q,H,no);
for j = 1:no, frozen_P(:,:,j) = repmat(C.coefficients(:,col(cfg.origins(j))),1,H); end
frozen = scoreForecast(frozen_P,advance(C,frozen_P,cfg.origins),V,C,cfg);
measured = scoreForecast(V.P,advance(C,V.P,cfg.origins),V,C,cfg);
assert(abs(frozen(end,4)-R56.summary_table.standard_Q(1)) < 1e-10,'Frozen DMD does not reproduce Code 56.');

% Check 1: the window refit reproduces the saved operators.
refit = 0;
for e = [251 300 320 360 400]
    refit = max(refit,relative(fitWindowStates(C,B(:,e-w:e)),C.coefficients(:,col(e))));
end
assert(refit < 1e-8,'Window refit does not reproduce the saved operators.');
% Check 2: the refitted operator is affine in the new state.
o = cfg.origins(1); y1 = B(:,o)+randn(r,1); y2 = B(:,o)-2*randn(r,1);
p1 = fitWindowStates(C,[B(:,o-w+1:o) y1]); p2 = fitWindowStates(C,[B(:,o-w+1:o) y2]);
pm = fitWindowStates(C,[B(:,o-w+1:o) (y1+y2)/2]);
affine = relative(pm,(p1+p2)/2);
assert(affine < 1e-8,'The window operator is not affine in the new state.');
fprintf('Refit reproduces saved operators to %.2e; affine identity holds to %.2e.\n',refit,affine);

% ------------------------------------------------ settings fixed by Code 58
R58 = load(fullfile(root,'innovation_58','kolmogorov_flow_58_innovation_results.mat'),'quad_choice','summary_table');
cfg.lambda1 = R58.quad_choice(1); cfg.lambda2 = R58.quad_choice(2);
assert(cfg.lambda1 == 1 && cfg.lambda2 == 1e3,'Code 58 selection changed.');
cfg.rollout_steps = 10; cfg.max_iterations = 300; cfg.check_every = 10;

% ---------------------------------------- choose the iteration count (fitting)
M0 = fitQuadratic(U,cfg.lambda1,cfg.lambda2,cfg.holdout_fit_end);
[~,best_it,trace] = rolloutTrain(M0,U,cfg.holdout_fit_end,cfg,cfg.max_iterations,B,m0,bs);
fprintf('Holdout: iteration 0 (Code 58 model) %.4g; best iteration %d, %.4g.\n',trace(1,2),best_it, ...
    min(trace(:,2)));
persistence_holdout = holdoutScore(struct('kind',"persistence",'d',1),U,B,m0,bs,cfg);

% -------------------------------------------- final fit on snapshots <= 320
Q0 = fitQuadratic(U,cfg.lambda1,cfg.lambda2,cfg.n_fit);
Q1 = rolloutTrain(Q0,U,cfg.n_fit,cfg,best_it,B,m0,bs);
models = {Q0;Q1};
names = ["Quadratic OpInf, one-step (Code 58)";"Quadratic, rollout-trained ("+best_it+" iterations)"];

% ------------------------------------------------- validation forecasts (once)
rows = zeros(0,8); horizon_rows = zeros(0,numel(cfg.horizons)); allP = cell(2,1);
for k = 1:2
    P = zeros(q,H,no); Bm = zeros(r,H,no);
    for j = 1:no
        o = cfg.origins(j); states = B(:,1:o); Us = U(:,1:o);
        for h = 1:H
            unext = stepModel(models{k},Us); bnext = m0+bs.*unext;
            states(:,end+1) = bnext; Us(:,end+1) = unext; %#ok<AGROW>
            P(:,h,j) = fitWindowStates(C,states(:,end-w:end)); Bm(:,h,j) = bnext;
        end
    end
    allP{k} = P;
    mo = scoreForecast(P,advance(C,P,cfg.origins),V,C,cfg); ms = scoreForecast(P,Bm,V,C,cfg);
    rows(end+1,:) = [mo(end,[1 2 4 5]) ms(end,4) ms(end,5) gap(mo(end,4),frozen(end,4),measured(end,4)) ...
        gap(mo(end,2),frozen(end,2),measured(end,2))]; %#ok<AGROW>
    horizon_rows(end+1,:) = ms(:,4)'; %#ok<AGROW>
end
reproduction = abs(rows(1,3)-R58.summary_table.standard_Q_operator_driven(2));
assert(reproduction < 1e-10,'Code 58 quadratic result not reproduced.');
rows = [rows; frozen(end,[1 2 4 5]) NaN NaN 0 0; measured(end,[1 2 4 5]) NaN NaN 100 100];
names = [names;"Frozen DMD";"Measured future operators (diagnostic)"];
summary_table = array2table(rows,'VariableNames',{'operator_RMSE','spectrum_RMSE','standard_Q_operator_driven', ...
    'preserved_Q_operator_driven','standard_Q_state_model','preserved_Q_state_model', ...
    'field_gap_closed_pct','spectrum_gap_closed_pct'});
summary_table = addvars(summary_table,names,'Before',1,'NewVariableNames','method');
summary_table.persistence_Q = repmat(frozen(end,6),height(summary_table),1);
horizon_table = array2table([cfg.horizons(:) horizon_rows' frozen(:,4) measured(:,4) frozen(:,6) frozen(:,7)], ...
    'VariableNames',{'steps','one_step_quadratic_state_Q','rollout_quadratic_state_Q','frozen_Q', ...
    'measured_operator_Q','persistence_Q','projection_Q'});
trace_table = array2table(trace,'VariableNames',{'iteration','holdout_10step_state_error','training_loss'});

future = 0;
for j = 1:no
    o = cfg.origins(j); Balt = B; Balt(:,o+1:end) = 123; Ualt = (Balt-m0)./bs;
    future = max(future,norm(stepModel(Q1,U(:,1:o))-stepModel(Q1,Ualt(:,1:o))));
end
assert(future == 0,'A forecast used data after its origin.');
verification_table = table(refit,affine,future,reproduction,persistence_holdout,'VariableNames', ...
    {'window_refit_vs_saved','affine_identity','future_input_difference','code58_reproduction','persistence_holdout_error'});

save(fullfile(out,'kolmogorov_flow_60_rollout_quadratic_results.mat'),'cfg','summary_table','horizon_table', ...
    'trace_table','verification_table','models','allP','best_it','m0','bs','-v7');
for n = {'summary_table','horizon_table','trace_table','verification_table'}
    writetable(eval(n{1}),fullfile(out,[n{1} '.csv']));
end
disp(trace_table(1:min(end,31),:)); disp(summary_table); disp(horizon_table); disp(verification_table);
fprintf('Code 60 finished (validation record only). Results in %s\n',out);

% =============================================================== helpers
function v = gap(x,frozen,measured)
v = 100*(frozen-x)/(frozen-measured);
end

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

function [net,best_it,best_score] = trainNN(U,last,seed,cfg,fixed_iterations,B,m0,bs)
r = size(U,1); n = 5:last-1;
X = dlarray([U(:,n);U(:,n-1)],"CB"); Y = dlarray(U(:,n+1)-U(:,n),"CB");
rng(seed);
layers = [featureInputLayer(2*r,Normalization="none"); fullyConnectedLayer(cfg.nn_width); tanhLayer
    fullyConnectedLayer(r,WeightsInitializer="zeros",BiasInitializer="zeros")];
net = dlupdate(@double,dlnetwork(layers)); state = lbfgsState(HistorySize=20);
lossf = @(model) dlfeval(@nnLoss,model,X,Y,cfg.nn_l2);
best = net; best_it = 0; best_score = holdoutScore(struct('kind',"nn",'nets',{{net}},'d',2),U,B,m0,bs,cfg);
iterations = cfg.nn_max_iterations; if ~isempty(fixed_iterations), iterations = fixed_iterations; end
for it = 1:iterations
    [net,state] = lbfgsupdate(net,lossf,state,LineSearchMethod="strong-wolfe",MaxNumLineSearchIterations=40,NumLossFunctionOutputs=2);
    if string(state.LineSearchStatus) == "failed", break; end
    if isempty(fixed_iterations) && mod(it,cfg.nn_check_every) == 0
        sc = holdoutScore(struct('kind',"nn",'nets',{{net}},'d',2),U,B,m0,bs,cfg);
        if sc < best_score, best = net; best_it = it; best_score = sc; end
    end
end
if isempty(fixed_iterations), net = best; fprintf('  NN seed %d: iteration %d, holdout %.4g\n',seed,best_it,best_score); end
end

function [loss,gradients] = nnLoss(net,X,Y,l2)
loss = mean((forward(net,X)-Y).^2,'all');
for k = 1:height(net.Learnables)
    if strcmp(net.Learnables.Parameter{k},'Weights'), loss = loss+0.5*l2*sum(net.Learnables.Value{k}.^2,'all'); end
end
gradients = dlgradient(loss,net.Learnables);
end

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

function d = relative(a,b)
d = norm(a(:)-b(:))/max(1,norm(b(:)));
end

% ----- unchanged scoring helpers from Code 47 -----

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
function [M,best_it,trace] = rolloutTrain(M0,U,last,cfg,iterations,B,m0,bs)
% Train W on K-step rollouts from every start whose targets are <= last.
r = size(U,1); K = cfg.rollout_steps; starts = 5:last-K;
[ii,jj] = find(triu(true(r)));
R = [0; cfg.lambda1*ones(r,1); cfg.lambda2*ones(r*(r+1)/2,1)]';
U0 = U(:,starts); T = zeros(r,numel(starts),K);
for k = 1:K, T(:,:,k) = U(:,starts+k); end
W = dlarray(M0.W); state = lbfgsState(HistorySize=20,InitialInverseHessianFactor=1e-7);
lossf = @(Wd) dlfeval(@rolloutLoss,Wd,U0,T,R,ii,jj);
M = M0; best_it = 0; trace = [0 holdoutScore(M0,U,B,m0,bs,cfg) double(extractdata(lossf(W)))];
best = trace(1,2);
for it = 1:iterations
    [W,state] = lbfgsupdate(W,lossf,state,LineSearchMethod="strong-wolfe",MaxNumLineSearchIterations=40,NumLossFunctionOutputs=2);
    if string(state.LineSearchStatus) == "failed", break; end
    if mod(it,cfg.check_every) == 0 || it == iterations
        Mc = struct('kind',"quadratic",'d',1,'W',double(extractdata(W)));
        sc = holdoutScore(Mc,U,B,m0,bs,cfg);
        trace(end+1,:) = [it sc double(extractdata(state.Loss))]; %#ok<AGROW>
        if sc < best, best = sc; best_it = it; end
        if mod(it,50) == 0, fprintf('  iteration %d: holdout %.4g, loss %.4g\n',it,sc,trace(end,3)); end
    end
end
M = struct('kind',"quadratic",'d',1,'W',double(extractdata(W)));
end

function [loss,g] = rolloutLoss(W,U0,T,R,ii,jj)
u = U0; K = size(T,3); loss = 0;
for k = 1:K
    u = W*[ones(1,size(u,2)); u; u(ii,:).*u(jj,:)];
    loss = loss+sum((u-T(:,:,k)).^2,'all');
end
loss = loss/K+sum(R.*W.^2,'all');
g = dlgradient(loss,W);
end

