% Code 64: NN operator forecasts on the extended Kolmogorov record.
% Follows PROTOCOL_64_extended_nn.md (committed c0d3aba before this run).
% Validation only: the test block bin03601-bin04500 is not read.
clear; clc;
assert(exist('lbfgsupdate','file') ~= 0,'lbfgsupdate is required.');
root = fullfile(userpath,'drive_mirror');
S = load(fullfile(root,'extended_63','extended_63_prepared.mat'),'C','V','cfg'); C = S.C; V = S.V; c63 = S.cfg; clear S
out = fullfile(root,'extended_64'); if ~isfolder(out), mkdir(out); end

cfg.version = 1; cfg.protocol = 'PROTOCOL_64_extended_nn.md'; cfg.protocol_commit = 'c0d3aba';
cfg.n_fit = c63.n_fit; cfg.train_last = 1801; cfg.holdout_origins = 1801:20:1981;
cfg.origins = c63.origins; cfg.horizons = c63.horizons; cfg.w = C.window_pairs;
cfg.n_states = 6; cfg.width = 32; cfg.seeds = 1:5; cfg.l2 = 1e-6; cfg.noise_seed = 100;
cfg.input_noise = 0.01; cfg.max_iterations = 600; cfg.check_every = 10; cfg.patience = 100;
cfg.delays = [1 2 3 5]; cfg.ridge = [1e-6 1e-4 1e-2 1e-1 1 10];
cfg.opinf_linear = [1e-4 1e-2 1]; cfg.opinf_quadratic = [1e-2 1 10 100 1e3];
cfg.state_nn_max = 500; cfg.test_evaluated = false;
assert(isequal(cfg.origins,2001:20:2581) && cfg.holdout_origins(end)+20 <= cfg.n_fit);
H = max(cfg.horizons); q = C.q; r = C.r; no = numel(cfg.origins);
col = @(e) e-C.operator_end_snapshots(1)+1;
assert(all(C.operator_end_snapshots == (cfg.w+1:size(C.B,2))));

% Fitting-only scales.
fitc = C.operator_end_snapshots <= cfg.n_fit;
s.mu = mean(C.coefficients(:,fitc),2); s.sigma = max(std(C.coefficients(:,fitc),0,2),1e-6);
Z = (C.coefficients-s.mu)./s.sigma; s.delta = max(std(diff(Z(:,fitc),1,2),0,2),1e-3);
b_scale = std(C.B(:,1:cfg.n_fit),0,2); wts = C.weights(:);
m0 = mean(C.B(:,1:cfg.n_fit),2); bs = b_scale; U = (C.B-m0)./bs;

% Unit-coefficient operators: A(p)*b = J(b)*p.
Dstack = zeros(r,r,q);
for i = 1:q, e = zeros(q,1); e(i) = 1; Dstack(:,:,i) = decode(C,e); end
jac_check = relative(jac(Dstack,C.B(:,500))*C.coefficients(:,10),decode(C,C.coefficients(:,10))*C.B(:,500));
assert(jac_check < 1e-12);

% References on validation.
frozen_P = zeros(q,H,no);
for j = 1:no, frozen_P(:,:,j) = repmat(C.coefficients(:,col(cfg.origins(j))),1,H); end
frozen = scoreForecast(frozen_P,advance(C,frozen_P,cfg.origins),V,C,cfg);
measured = scoreForecast(V.P,advance(C,V.P,cfg.origins),V,C,cfg);
frozen_hold = holdQ(C,advance(C,frozenP(C,cfg.holdout_origins,H,col),cfg.holdout_origins),cfg.holdout_origins);
fprintf('Validation: frozen %.4f, measured %.4f, persistence %.4f. Holdout frozen %.4f.\n', ...
    frozen(end,4),measured(end,4),frozen(end,6),frozen_hold);

%% Operator NNs (arm 1: state input, arm 2: history input)
targets = 57:cfg.train_last; N = numel(targets);
Xin = {zeros(q+r*cfg.n_states,N), zeros(5*q,N)}; Yz = zeros(q,N); BY = zeros(r,N); J = zeros(r,q,N);
for n = 1:N
    e = targets(n); c = col(e-1);
    Xin{1}(:,n) = stateInput(Z(:,c),C.B(:,e-cfg.n_states:e-1),b_scale);
    Xin{2}(:,n) = historyInput(Z(:,c-4:c),s.delta);
    Yz(:,n) = Z(:,col(e)); BY(:,n) = C.B(:,e); J(:,:,n) = jac(Dstack,C.B(:,e-1));
end
frozen_op = mean(wts.*((Z(:,col(targets-1))-Yz)./s.delta).^2,'all');
frozen_flow = mean((reshape(pagemtimes(J,reshape(C.coefficients(:,col(targets-1)),q,1,N)),r,N)-BY).^2,'all');
field_scale = frozen_flow/frozen_op;
X0 = @(arm,origins) opInputs(arm,origins,Z,C,col,cfg,b_scale,s);

model_file = fullfile(out,'extended_64_op_models.mat');
if isfile(model_file), M = load(model_file); opm = M.opm; done = M.done; it_sel = M.it_sel; sc_sel = M.sc_sel; logs = M.logs;
else, opm = cell(5,2); done = false(5,2); it_sel = zeros(5,2); sc_sel = Inf(5,2); logs = cell(5,2); end
dlJ = dlarray(J); dlBY = dlarray(BY);
for arm = 1:2
    rng(cfg.noise_seed); X = Xin{arm}; noise = cfg.input_noise*randn(size(X));
    dlX = dlarray([X,X+noise,X-noise],"CB"); dlY = dlarray(repmat(Yz,1,3),"CB");
    Xh = X0(arm,cfg.holdout_origins);
    for k = 1:5
        if done(k,arm), continue; end
        rng(cfg.seeds(k));
        layers = [featureInputLayer(size(X,1),Normalization="none"); fullyConnectedLayer(cfg.width); tanhLayer
            fullyConnectedLayer(q,WeightsInitializer="zeros",BiasInitializer="zeros")];
        net = dlupdate(@double,dlnetwork(layers)); best = net; best_score = frozen_hold; best_it = 0;
        values = [0 NaN frozen_hold]; state = lbfgsState(HistorySize=20);
        lossf = @(model) dlfeval(@lossNN,model,dlX,dlY,dlJ,dlBY,s,wts,field_scale,cfg.l2);
        fprintf('Operator NN arm %d, seed %d...\n',arm,cfg.seeds(k)); tic
        for it = 1:cfg.max_iterations
            [net,state] = lbfgsupdate(net,lossf,state,LineSearchMethod="strong-wolfe", ...
                MaxNumLineSearchIterations=40,NumLossFunctionOutputs=2);
            loss = sc(state.Loss); g = sc(state.GradientsNorm); st = sc(state.StepNorm);
            if any(~isfinite([loss g st])), break; end
            stop = string(state.LineSearchStatus) == "failed" || g < 1e-9 || st < 1e-12;
            if mod(it,cfg.check_every) == 0 || stop
                P = rollNN({net},arm,Xh,C,cfg.holdout_origins,H,s,b_scale);
                hq = holdQ(C,advance(C,P,cfg.holdout_origins),cfg.holdout_origins);
                values(end+1,:) = [it loss hq]; %#ok<SAGROW>
                if hq < best_score, best = net; best_score = hq; best_it = it; end
                if mod(it,50) == 0, fprintf('  it %d: loss %.4g, holdout Q %.4f (best %.4f at %d)\n',it,loss,hq,best_score,best_it); end
            end
            if stop || it-best_it >= cfg.patience, break; end
        end
        fprintf('  selected iteration %d, holdout Q %.4f (%.0f s)\n',best_it,best_score,toc);
        opm{k,arm} = best; it_sel(k,arm) = best_it; sc_sel(k,arm) = best_score; logs{k,arm} = values; done(k,arm) = true;
        save(model_file,'opm','done','it_sel','sc_sel','logs','cfg','field_scale');
    end
end

%% State models (Code 58), selected on the holdout, operators by window refit
fprintf('Selecting state models on the holdout...\n');
lin_scores = Inf(numel(cfg.delays),numel(cfg.ridge));
for a = 1:numel(cfg.delays), for b = 1:numel(cfg.ridge)
    M = fitLinear(U,cfg.delays(a),cfg.ridge(b),cfg.train_last);
    lin_scores(a,b) = holdQ(C,advance(C,stateForecast(M,C,U,m0,bs,cfg.holdout_origins,H,cfg.w),cfg.holdout_origins),cfg.holdout_origins);
end, end
[~,i] = min(lin_scores(:)); [a,b] = ind2sub(size(lin_scores),i); lin_choice = [cfg.delays(a) cfg.ridge(b)];
quad_scores = Inf(numel(cfg.opinf_linear),numel(cfg.opinf_quadratic));
for a = 1:numel(cfg.opinf_linear), for b = 1:numel(cfg.opinf_quadratic)
    M = fitQuadratic(U,cfg.opinf_linear(a),cfg.opinf_quadratic(b),cfg.train_last);
    quad_scores(a,b) = holdQ(C,advance(C,stateForecast(M,C,U,m0,bs,cfg.holdout_origins,H,cfg.w),cfg.holdout_origins),cfg.holdout_origins);
end, end
[~,i] = min(quad_scores(:)); [a,b] = ind2sub(size(quad_scores),i); quad_choice = [cfg.opinf_linear(a) cfg.opinf_quadratic(b)];
lin_model = fitLinear(U,lin_choice(1),lin_choice(2),cfg.n_fit);
quad_model = fitQuadratic(U,quad_choice(1),quad_choice(2),cfg.n_fit);

snn_file = fullfile(out,'extended_64_state_nn.mat');
if isfile(snn_file), M = load(snn_file); snets = M.snets; snn_it = M.snn_it; snn_sc = M.snn_sc;
else
    snets = cell(5,1); snn_it = zeros(5,1); snn_sc = zeros(5,1);
    for k = 1:5
        [snets{k},snn_it(k),snn_sc(k)] = trainStateNN(U,C,m0,bs,cfg,cfg.seeds(k));
        save(snn_file,'snets','snn_it','snn_sc');
    end
end
snn_model = struct('kind',"nn",'nets',{snets},'d',2);

%% Validation (scored once)
methods = ["State-input operator NN (primary), ensemble"; "History-input operator NN, ensemble"; ...
    "State-step NN + refit, ensemble"; "Linear delay ridge + refit"; "Quadratic OpInf + refit"];
Ps = cell(5,1);
Ps{1} = rollNN(opm(:,1),1,X0(1,cfg.origins),C,cfg.origins,H,s,b_scale);
Ps{2} = rollNN(opm(:,2),2,X0(2,cfg.origins),C,cfg.origins,H,s,b_scale);
Ps{3} = stateForecast(snn_model,C,U,m0,bs,cfg.origins,H,cfg.w);
Ps{4} = stateForecast(lin_model,C,U,m0,bs,cfg.origins,H,cfg.w);
Ps{5} = stateForecast(quad_model,C,U,m0,bs,cfg.origins,H,cfg.w);
pers_origin = originPersistence(V); rows = zeros(0,5); hz = zeros(0,numel(cfg.horizons)); orig = zeros(0,no);
for k = 1:5
    Bp = advance(C,Ps{k},cfg.origins); m = scoreForecast(Ps{k},Bp,V,C,cfg);
    rows(end+1,:) = [m(end,[1 2 4]) gap(m(end,4),frozen(end,4),measured(end,4)) 0]; %#ok<SAGROW>
    hz(end+1,:) = m(:,4)'; orig(end+1,:) = originQ(Bp,V); %#ok<SAGROW>
    rows(end,5) = sum(orig(end,:) < pers_origin);
end
frozen_orig = originQ(advance(C,frozen_P,cfg.origins),V); measured_orig = originQ(advance(C,V.P,cfg.origins),V);
rows = [rows; frozen(end,[1 2 4]) 0 sum(frozen_orig < pers_origin); measured(end,[1 2 4]) 100 sum(measured_orig < pers_origin); ...
    NaN NaN frozen(end,6) NaN NaN; NaN NaN frozen(end,7) NaN NaN];
summary_table = array2table(rows,'VariableNames',{'operator_RMSE','spectrum_RMSE','standard_Q_20', ...
    'gap_closed_pct','origins_beating_persistence_of_30'});
summary_table = addvars(summary_table,[methods;"Frozen DMD";"Measured future operators (diagnostic)"; ...
    "Persistence";"Projection floor"],'Before',1,'NewVariableNames','method');
horizon_table = array2table([cfg.horizons(:) hz' frozen(:,4) measured(:,4) frozen(:,6) frozen(:,7)], ...
    'VariableNames',{'steps','state_op_nn','history_op_nn','state_step_nn','linear','quadratic', ...
    'frozen','measured','persistence','projection'});
origin_table = array2table([cfg.origins(:) orig' frozen_orig' measured_orig' pers_origin'], ...
    'VariableNames',{'origin_s','state_op_nn','history_op_nn','state_step_nn','linear','quadratic', ...
    'frozen','measured','persistence'});
selection_table = table([mean(sc_sel(:,1));mean(sc_sel(:,2));mean(snn_sc);min(lin_scores(:));min(quad_scores(:))], ...
    'VariableNames',{'holdout_standard_Q_20'},'RowNames',cellstr(methods));
seed_table = array2table([cfg.seeds(:) it_sel sc_sel snn_it snn_sc],'VariableNames',{'seed','state_op_iteration', ...
    'history_op_iteration','state_op_holdout','history_op_holdout','state_nn_iteration','state_nn_holdout'});

% Future-isolation check for the operator NNs.
future = 0;
for j = [1 no]
    o = cfg.origins(j); Cc = C; Cc.coefficients(:,C.operator_end_snapshots > o) = 123; Cc.B(:,o+1:end) = 123;
    Zc = (Cc.coefficients-s.mu)./s.sigma;
    for arm = 1:2
        x = opInputs(arm,o,Zc,Cc,col,cfg,b_scale,s);
        future = max(future,norm(reshape(rollNN(opm(:,arm),arm,x,Cc,o,H,s,b_scale)-Ps{arm}(:,:,j),[],1)));
    end
end
assert(future == 0,'A forecast used data after its origin.');
verification_table = table(jac_check,future,field_scale,frozen_hold,'VariableNames', ...
    {'jacobian_check','future_input_difference','field_scale','holdout_frozen_Q'});

save(fullfile(out,'extended_64_results.mat'),'cfg','summary_table','horizon_table','origin_table', ...
    'selection_table','seed_table','verification_table','lin_scores','quad_scores','lin_choice','quad_choice', ...
    'lin_model','quad_model','Ps','s','b_scale','m0','bs','-v7');
for nme = {'summary_table','horizon_table','origin_table','seed_table','verification_table'}
    writetable(eval(nme{1}),fullfile(out,[nme{1} '.csv']));
end
writetable(selection_table,fullfile(out,'selection_table.csv'),'WriteRowNames',true);
disp(summary_table); disp(horizon_table); disp(selection_table); disp(seed_table); disp(verification_table);
fprintf('Linear choice d = %d, lambda = %g; quadratic choice %g, %g\n',lin_choice,quad_choice);
fprintf('Code 64 finished (validation only). Results in %s\n',out);

% =============================================================== helpers
function v = gap(x,f,m), v = 100*(f-x)/(f-m); end

function P = frozenP(C,origins,H,col)
P = zeros(C.q,H,numel(origins));
for j = 1:numel(origins), P(:,:,j) = repmat(C.coefficients(:,col(origins(j))),1,H); end
end

function e = holdQ(C,Bp,origins)
H = size(Bp,2); E = 0; Pj = 0; F = 0;
for j = 1:numel(origins)
    t = origins(j)+(1:H); d = Bp(:,:,j)-C.B(:,t);
    if any(~isfinite(d(:))), e = Inf; return; end
    E = E+sum(d(:).^2); Pj = Pj+sum(max(C.energy(t)-sum(C.B(:,t).^2,1),0)); F = F+sum(C.energy(t));
end
e = sqrt(E+Pj)/sqrt(F);
end

function X = opInputs(arm,origins,Z,C,col,cfg,b_scale,s)
X = [];
for o = origins
    c = col(o);
    if arm == 1, x = stateInput(Z(:,c),C.B(:,o-cfg.n_states+1:o),b_scale);
    else, x = historyInput(Z(:,c-4:c),s.delta); end
    X(:,end+1) = x; %#ok<AGROW>
end
end

function x = stateInput(z,Bw,b_scale), x = [z; reshape(Bw./b_scale,[],1)]; end
function x = historyInput(Zh,delta), x = [Zh(:,end); reshape(fliplr(diff(Zh,1,2))./delta,[],1)]; end
function Jb = jac(Dstack,b), Jb = reshape(pagemtimes(Dstack,b),size(Dstack,1),size(Dstack,3)); end

function [loss,gradients] = lossNN(net,X,Y,J,BY,s,wts,field_scale,l2)
q = numel(s.mu); Xu = stripdims(X); N = size(J,3);
z = Xu(1:q,:)+s.delta.*stripdims(forward(net,X));
op = mean(wts.*((z-stripdims(Y))./s.delta).^2,'all');
p = reshape(s.mu+s.sigma.*z,q,1,N,3);
b = reshape(pagemtimes(J,p),size(J,1),[]);
loss = op+mean((b-repmat(BY,1,3)).^2,'all')/field_scale;
for k = 1:height(net.Learnables)
    if strcmp(net.Learnables.Parameter{k},'Weights'), loss = loss+0.5*l2*sum(net.Learnables.Value{k}.^2,'all'); end
end
gradients = dlgradient(loss,net.Learnables);
end

function z = ensembleStep(models,x,s)
q = numel(s.mu); vals = zeros(q,size(x,2),numel(models)); dx = dlarray(x,"CB");
for j = 1:numel(models), vals(:,:,j) = double(extractdata(forward(models{j},dx))); end
z = x(1:q,:)+s.delta.*mean(vals,3);
end

function P = rollNN(models,arm,X0,C,origins,H,s,b_scale)
no = numel(origins); P = NaN(C.q,H,no);
for j = 1:no
    x = X0(:,j); state = C.B(:,origins(j));
    if arm == 2, Zh = zeros(C.q,5); Zh(:,5) = x(1:C.q); dl = reshape(x(C.q+1:end),C.q,4).*s.delta;
        for i = 1:4, Zh(:,5-i) = Zh(:,6-i)-dl(:,i); end
    end
    for h = 1:H
        z = ensembleStep(models,x,s);
        if any(~isfinite(z)), break; end
        p = s.mu+s.sigma.*z; P(:,h,j) = p; state = decode(C,p)*state;
        if arm == 1
            nb = (numel(x)-C.q)/C.r; Bw = reshape(x(C.q+1:end),C.r,nb).*b_scale;
            x = stateInput(z,[Bw(:,2:end) state],b_scale);
        else
            Zh = [Zh(:,2:end) z]; x = historyInput(Zh,s.delta);
        end
    end
end
end

function F = delayFeatures(U,n,d), F = [1; reshape(U(:,n:-1:n-d+1),[],1)]; end
function F = quadFeatures(u), r = numel(u); [i,j] = find(triu(true(r))); F = [1; u; u(i).*u(j)]; end

function M = fitLinear(U,d,lambda,last)
n = 5:last-1; F = zeros(1+size(U,1)*d,numel(n));
for k = 1:numel(n), F(:,k) = delayFeatures(U,n(k),d); end
R = lambda*eye(size(F,1)); R(1,1) = 0;
M = struct('kind',"linear",'d',d,'W',(U(:,n+1)*F')/(F*F'+R));
end

function M = fitQuadratic(U,l1,l2,last)
r = size(U,1); n = 5:last-1; F = zeros(1+r+r*(r+1)/2,numel(n));
for k = 1:numel(n), F(:,k) = quadFeatures(U(:,n(k))); end
R = diag([0; l1*ones(r,1); l2*ones(r*(r+1)/2,1)]);
M = struct('kind',"quadratic",'d',1,'W',(U(:,n+1)*F')/(F*F'+R));
end

function u = stepModel(M,U)
n = size(U,2);
switch M.kind
    case "linear", u = M.W*delayFeatures(U,n,M.d);
    case "quadratic", u = M.W*quadFeatures(U(:,n));
    case "nn"
        x = dlarray([U(:,n);U(:,n-1)],"CB"); v = zeros(size(U,1),numel(M.nets));
        for k = 1:numel(M.nets), v(:,k) = double(extractdata(forward(M.nets{k},x))); end
        u = U(:,n)+mean(v,2);
end
end

function P = stateForecast(M,C,U,m0,bs,origins,H,w)
P = NaN(C.q,H,numel(origins));
for j = 1:numel(origins)
    o = origins(j); states = C.B(:,o-w:o); Us = U(:,1:o);
    for h = 1:H
        u = stepModel(M,Us); b = m0+bs.*u;
        if any(~isfinite(b)), break; end
        Us(:,end+1) = u; states = [states(:,2:end) b]; %#ok<AGROW>
        P(:,h,j) = fitWindowStates(C,states);
    end
end
end

function [best,best_it,best_score] = trainStateNN(U,C,m0,bs,cfg,seed)
r = size(U,1); n = 5:cfg.train_last-1;
X = dlarray([U(:,n);U(:,n-1)],"CB"); Y = dlarray(U(:,n+1)-U(:,n),"CB"); rng(seed);
layers = [featureInputLayer(2*r,Normalization="none"); fullyConnectedLayer(cfg.width); tanhLayer
    fullyConnectedLayer(r,WeightsInitializer="zeros",BiasInitializer="zeros")];
net = dlupdate(@double,dlnetwork(layers)); state = lbfgsState(HistorySize=20);
lossf = @(model) dlfeval(@stateLoss,model,X,Y,cfg.l2);
H = max(cfg.horizons); score = @(nt) holdQ(C,advance(C,stateForecast(struct('kind',"nn",'nets',{{nt}},'d',2), ...
    C,U,m0,bs,cfg.holdout_origins,H,cfg.w),cfg.holdout_origins),cfg.holdout_origins);
best = net; best_it = 0; best_score = score(net); fprintf('State-step NN seed %d...\n',seed);
for it = 1:cfg.state_nn_max
    [net,state] = lbfgsupdate(net,lossf,state,LineSearchMethod="strong-wolfe",MaxNumLineSearchIterations=40,NumLossFunctionOutputs=2);
    if string(state.LineSearchStatus) == "failed", break; end
    if mod(it,cfg.check_every) == 0
        sc0 = score(net); if sc0 < best_score, best = net; best_it = it; best_score = sc0; end
    end
    if it-best_it >= cfg.patience, break; end
end
fprintf('  selected iteration %d, holdout Q %.4f\n',best_it,best_score);
end

function [loss,gradients] = stateLoss(net,X,Y,l2)
loss = mean((forward(net,X)-Y).^2,'all');
for k = 1:height(net.Learnables)
    if strcmp(net.Learnables.Parameter{k},'Weights'), loss = loss+0.5*l2*sum(net.Learnables.Value{k}.^2,'all'); end
end
gradients = dlgradient(loss,net.Learnables);
end

function e = originQ(B,V)
G = V.geometry; no = size(B,3); e = zeros(1,no);
for j = 1:no
    d = B(:,:,j)-V.B(:,:,j);
    if all(isfinite(d(:)))
        e(j) = hypot(norm(d(:)),sqrt(sum(G.projection_energy(:,:,j),'all')))/sqrt(sum(G.field_energy(:,:,j),'all'));
    else, e(j) = Inf; end
end
end

function e = originPersistence(V)
G = V.geometry; no = size(V.B,3); e = zeros(1,no);
for j = 1:no, e(j) = sqrt(sum(G.persistence_energy(:,:,j),'all')/sum(G.field_energy(:,:,j),'all')); end
end

function v = sc(v), if isa(v,'dlarray'), v = extractdata(v); end, v = double(v); end
function d = relative(a,b), d = norm(a(:)-b(:))/max(1,norm(b(:))); end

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

function p = fitWindowStates(C,Bw)
X = Bw(:,1:end-1); Y = Bw(:,2:end); p = zeros(C.q,1);
for j = 1:numel(C.blocks)
    b = C.blocks{j}; m = b.m;
    if b.real_mode, x = X(b.rows,:); y = Y(b.rows,:);
    else
        x = (X(b.rows(1:m),:)+1i*X(b.rows(m+1:end),:))/sqrt(2);
        y = (Y(b.rows(1:m),:)+1i*Y(b.rows(m+1:end),:))/sqrt(2);
    end
    [Uu,D,Vv] = svd(x,'econ'); sd = diag(D); keep = sd > max(size(x))*eps(max(sd));
    A = ((y*Vv(:,keep))./sd(keep)')*Uu(:,keep)';
    if b.real_mode, p(b.indices) = real(A(:)); else, p(b.indices) = [real(A(:));imag(A(:))]; end
end
end

% ----- unchanged scoring helpers from Codes 47/58/63 -----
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
