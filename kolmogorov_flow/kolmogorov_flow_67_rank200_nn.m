% Code 67: NN forecasts of the window operators at rank 200.
% Follows PROTOCOL_67_rank200_nn.md (committed 1a388ed before this run).
% Validation only: the test block bin03601-bin04500 is not read.
clear; clc;
assert(exist('lbfgsupdate','file') ~= 0,'lbfgsupdate is required.');
root = fullfile(userpath,'drive_mirror');
S = load(fullfile(root,'extended_66_r200','extended_66_prepared.mat'),'C','V','cfg'); C = S.C; V = S.V; c66 = S.cfg; clear S
out = fullfile(root,'extended_67'); if ~isfolder(out), mkdir(out); end
cfg.version = 1; cfg.protocol = 'PROTOCOL_67_rank200_nn.md'; cfg.protocol_commit = '1a388ed';
cfg.n_fit = c66.n_fit; cfg.train_last = 1801; cfg.holdout_origins = 1801:20:1981;
cfg.origins = c66.origins; cfg.horizons = c66.horizons; cfg.w = C.window_pairs;
cfg.n_states = 6; cfg.width = 32; cfg.seeds = 1:5; cfg.l2 = 1e-6; cfg.noise_seed = 100;
cfg.input_noise = 0.01; cfg.max_iterations = 600; cfg.check_every = 10; cfg.patience = 100;
cfg.state_nn_max = 500; cfg.roll_max = 400; cfg.K = [5 10 20];
cfg.delays = [1 2 3 5]; cfg.ridge = [1e-6 1e-4 1e-2 1e-1 1 10]; cfg.test_evaluated = false;
assert(C.r == 200 && isequal(cfg.origins,2001:20:2581));
H = max(cfg.horizons); q = C.q; r = C.r; no = numel(cfg.origins);
col = @(e) e-C.operator_end_snapshots(1)+1;
fitc = C.operator_end_snapshots <= cfg.n_fit;
s.mu = mean(C.coefficients(:,fitc),2); s.sigma = max(std(C.coefficients(:,fitc),0,2),1e-6);
Z = (C.coefficients-s.mu)./s.sigma; s.delta = max(std(diff(Z(:,fitc),1,2),0,2),1e-3);
b_scale = std(C.B(:,1:cfg.n_fit),0,2); wts = C.weights(:);
m0 = mean(C.B(:,1:cfg.n_fit),2); bs = b_scale; U = (C.B-m0)./bs;
apply_check = relative(applyOps(C,C.coefficients(:,10:11),C.B(:,[500 501])), ...
    [decode(C,C.coefficients(:,10))*C.B(:,500), decode(C,C.coefficients(:,11))*C.B(:,501)]);
assert(apply_check < 1e-12);
hscoreP = @(P) holdQ(C,advance(C,P,cfg.holdout_origins),cfg.holdout_origins);
hscoreS = @(M) hscoreP(stateForecast(M,C,U,m0,bs,cfg.holdout_origins,H,cfg.w));
frozen_hold = hscoreP(frozenP(C,cfg.holdout_origins,H,col));
frozen_P = frozenP(C,cfg.origins,H,col);
frozen = scoreForecast(frozen_P,advance(C,frozen_P,cfg.origins),V,C,cfg);
measured = scoreForecast(V.P,advance(C,V.P,cfg.origins),V,C,cfg);
repeat_hold = hscoreS(nnModel({zeroNet(2*r,cfg.width,r)}));
fprintf('Validation: frozen %.4f, measured %.4f, persistence %.4f. Holdout: frozen %.4f, repeat-last %.4f.\n', ...
    frozen(end,4),measured(end,4),frozen(end,6),frozen_hold,repeat_hold);

%% 1. State-input operator NN
targets = 57:cfg.train_last; N = numel(targets);
X = zeros(q+r*cfg.n_states,N); Yz = zeros(q,N); BY = zeros(r,N); B0 = zeros(r,N);
for n = 1:N
    e = targets(n); c = col(e-1);
    X(:,n) = stateInput(Z(:,c),C.B(:,e-cfg.n_states:e-1),b_scale);
    Yz(:,n) = Z(:,col(e)); BY(:,n) = C.B(:,e); B0(:,n) = C.B(:,e-1);
end
frozen_op = mean(wts.*((Z(:,col(targets-1))-Yz)./s.delta).^2,'all');
frozen_flow = mean((applyOps(C,C.coefficients(:,col(targets-1)),B0)-BY).^2,'all');
field_scale = frozen_flow/frozen_op;
opX = @(origins) cell2mat(arrayfun(@(o) stateInput(Z(:,col(o)),C.B(:,o-cfg.n_states+1:o),b_scale),origins,'UniformOutput',false));
op_file = fullfile(out,'extended_67_op_models.mat');
if isfile(op_file), L = load(op_file); opm = L.opm; op_done = L.op_done; op_it = L.op_it; op_sc = L.op_sc;
else, opm = cell(5,1); op_done = false(5,1); op_it = zeros(5,1); op_sc = Inf(5,1); end
rng(cfg.noise_seed); noise = cfg.input_noise*randn(size(X));
dlX = dlarray([X,X+noise,X-noise],"CB"); dlY = dlarray(repmat(Yz,1,3),"CB");
B03 = repmat(B0,1,3); BY3 = repmat(BY,1,3); Xh = opX(cfg.holdout_origins);
for k = 1:5
    if op_done(k), continue; end
    rng(cfg.seeds(k)); net = zeroNet(size(X,1),cfg.width,q); best = net; best_sc = frozen_hold; best_it = 0;
    state = lbfgsState(HistorySize=20);
    lossf = @(model) dlfeval(@opLoss,model,dlX,dlY,B03,BY3,C,s,wts,field_scale,cfg.l2);
    fprintf('Operator NN seed %d...\n',cfg.seeds(k)); tic
    for it = 1:cfg.max_iterations
        [net,state] = lbfgsupdate(net,lossf,state,LineSearchMethod="strong-wolfe",MaxNumLineSearchIterations=40,NumLossFunctionOutputs=2);
        loss = sc(state.Loss); stop = string(state.LineSearchStatus) == "failed" || ~isfinite(loss);
        if mod(it,cfg.check_every) == 0 || stop
            hq = hscoreP(rollOp({net},Xh,C,cfg.holdout_origins,H,s,b_scale));
            if hq < best_sc, best = net; best_sc = hq; best_it = it; end
            if mod(it,50) == 0, fprintf('  it %d: loss %.4g, holdout %.4f (best %.4f at %d)\n',it,loss,hq,best_sc,best_it); end
        end
        if stop || it-best_it >= cfg.patience, break; end
    end
    fprintf('  selected %d, holdout %.4f (%.0f s)\n',best_it,best_sc,toc);
    opm{k} = best; op_it(k) = best_it; op_sc(k) = best_sc; op_done(k) = true;
    save(op_file,'opm','op_done','op_it','op_sc','field_scale');
end
op_ens_hold = hscoreP(rollOp(opm,Xh,C,cfg.holdout_origins,H,s,b_scale));

%% 2. State-step NN (one-step loss) and 3. rollout state NN
sn_file = fullfile(out,'extended_67_state_models.mat');
if isfile(sn_file), L = load(sn_file); snets = L.snets; sn_it = L.sn_it; sn_sc = L.sn_sc; rnets = L.rnets; rn_it = L.rn_it; rn_sc = L.rn_sc; rdone = L.rdone;
else
    snets = cell(5,1); sn_it = zeros(5,1); sn_sc = zeros(5,1);
    for k = 1:5, [snets{k},sn_it(k),sn_sc(k)] = trainState(U,cfg,cfg.seeds(k),0,hscoreS,repeat_hold,bs); end
    rnets = cell(5,3); rn_it = zeros(5,3); rn_sc = Inf(5,3); rdone = false(5,3);
end
for kk = 1:3
    for k = 1:5
        if rdone(k,kk), continue; end
        [rnets{k,kk},rn_it(k,kk),rn_sc(k,kk)] = trainState(U,cfg,cfg.seeds(k),cfg.K(kk),hscoreS,repeat_hold,bs);
        rdone(k,kk) = true; save(sn_file,'snets','sn_it','sn_sc','rnets','rn_it','rn_sc','rdone');
    end
end
save(sn_file,'snets','sn_it','sn_sc','rnets','rn_it','rn_sc','rdone');
[~,kb] = min(mean(rn_sc,1)); Kc = cfg.K(kb);
sn_ens_hold = hscoreS(nnModel(snets)); rn_ens_hold = hscoreS(nnModel(rnets(:,kb)));

%% 4. Linear delay ridge
lin_scores = Inf(numel(cfg.delays),numel(cfg.ridge));
for a = 1:numel(cfg.delays), for b = 1:numel(cfg.ridge)
    lin_scores(a,b) = hscoreS(fitLinear(U,cfg.delays(a),cfg.ridge(b),cfg.train_last));
end, end
[~,i] = min(lin_scores(:)); [a,b] = ind2sub(size(lin_scores),i); lin_choice = [cfg.delays(a) cfg.ridge(b)];
lin_model = fitLinear(U,lin_choice(1),lin_choice(2),cfg.n_fit);

%% Primary (fitting holdout only) and validation (once)
nn_names = ["State-input operator NN";"State-step NN + refit";"Rollout state NN (K = "+Kc+") + refit"];
nn_hold = [op_ens_hold; sn_ens_hold; rn_ens_hold]; nn_start = [frozen_hold; repeat_hold; repeat_hold];
nn_trained = [any(op_it > 0); any(sn_it > 0); any(rn_it(:,kb) > 0)];
[~,primary] = min(nn_hold);
Ps = cell(4,1);
Ps{1} = rollOp(opm,opX(cfg.origins),C,cfg.origins,H,s,b_scale);
Ps{2} = stateForecast(nnModel(snets),C,U,m0,bs,cfg.origins,H,cfg.w);
Ps{3} = stateForecast(nnModel(rnets(:,kb)),C,U,m0,bs,cfg.origins,H,cfg.w);
Ps{4} = stateForecast(lin_model,C,U,m0,bs,cfg.origins,H,cfg.w);
po = originPersistence(V); rows = zeros(0,6); hz = zeros(0,4); orig = zeros(0,no);
for k = 1:4
    Bp = advance(C,Ps{k},cfg.origins); m = scoreForecast(Ps{k},Bp,V,C,cfg); oq = originQ(Bp,V);
    rows(end+1,:) = [m(end,[1 2 4]) gap(m(end,4),frozen(end,4),measured(end,4)) sum(oq < po) NaN]; %#ok<SAGROW>
    hz(end+1,:) = m(:,4)'; orig(end+1,:) = oq; %#ok<SAGROW>
end
rows(1:3,6) = nn_hold; rows(4,6) = min(lin_scores(:));
rows = [rows; frozen(end,[1 2 4]) 0 sum(originQ(advance(C,frozen_P,cfg.origins),V) < po) frozen_hold; ...
    measured(end,[1 2 4]) 100 sum(originQ(advance(C,V.P,cfg.origins),V) < po) NaN; NaN NaN frozen(end,6) NaN NaN NaN; ...
    NaN NaN frozen(end,7) NaN NaN NaN];
summary_table = array2table(rows,'VariableNames',{'operator_RMSE','spectrum_RMSE','standard_Q_20','gap_closed_pct', ...
    'origins_beating_persistence_of_30','holdout_Q_20'});
summary_table = addvars(summary_table,[nn_names;"Linear delay ridge (d = "+lin_choice(1)+", lambda = "+lin_choice(2)+") + refit"; ...
    "Frozen DMD";"Measured future operators";"Persistence";"Projection floor"],'Before',1,'NewVariableNames','method');
horizon_table = array2table([cfg.horizons(:) hz' frozen(:,4) measured(:,4) frozen(:,6) frozen(:,7)], ...
    'VariableNames',{'steps','operator_nn','state_step_nn','rollout_state_nn','linear','frozen','measured','persistence','projection'});
origin_table = array2table([cfg.origins(:) orig' po'],'VariableNames',{'origin_s','operator_nn','state_step_nn','rollout_state_nn','linear','persistence'});
seed_table = array2table([cfg.seeds(:) op_it op_sc sn_it sn_sc rn_it rn_sc],'VariableNames',{'seed','op_it','op_hold', ...
    'step_it','step_hold','roll_it_K5','roll_it_K10','roll_it_K20','roll_hold_K5','roll_hold_K10','roll_hold_K20'});
gate_table = table(nn_names,nn_hold,nn_start,nn_trained,nn_hold < nn_start,rows(1:3,3), ...
    'VariableNames',{'method','ensemble_holdout_Q','iteration0_holdout_Q','any_seed_trained','beats_own_start','validation_Q_20'});
gate_table.primary = (1:3)' == primary;
gate_passed = gate_table.validation_Q_20(primary) < frozen(end,6) && gate_table.beats_own_start(primary);
save(fullfile(out,'extended_67_results.mat'),'cfg','summary_table','horizon_table','origin_table','seed_table', ...
    'gate_table','gate_passed','primary','Kc','lin_choice','lin_scores','Ps','s','b_scale','m0','bs','-v7');
for nme = {'summary_table','horizon_table','origin_table','seed_table','gate_table'}
    writetable(eval(nme{1}),fullfile(out,[nme{1} '.csv']));
end
disp(seed_table); disp(summary_table); disp(horizon_table); disp(gate_table);
fprintf('Primary (fitting holdout): %s. Gate passed: %s\n',nn_names(primary),string(gate_passed));
fprintf('Code 67 finished (validation only). Results in %s\n',out);

% =============================================================== Code 67 helpers
function M = nnModel(nets), M = struct('kind',"nn",'nets',{nets},'d',2); end

function net = zeroNet(nin,width,nout)
layers = [featureInputLayer(nin,Normalization="none"); fullyConnectedLayer(width); tanhLayer
    fullyConnectedLayer(nout,WeightsInitializer="zeros",BiasInitializer="zeros")];
net = dlupdate(@double,dlnetwork(layers));
end

function y = applyOps(C,p,b0)
M = size(p,2); parts = cell(numel(C.blocks),1);
for j = 1:numel(C.blocks)
    bk = C.blocks{j}; m = bk.m; v = p(bk.indices,:);
    if bk.real_mode
        parts{j} = reshape(pagemtimes(reshape(v,m,m,M),reshape(b0(bk.rows,:),m,1,M)),m,M);
    else
        re = reshape(v(1:m*m,:),m,m,M); im = reshape(v(m*m+1:end,:),m,m,M);
        xr = reshape(b0(bk.rows(1:m),:),m,1,M); xi = reshape(b0(bk.rows(m+1:end),:),m,1,M);
        parts{j} = [reshape(pagemtimes(re,xr)-pagemtimes(im,xi),m,M); reshape(pagemtimes(im,xr)+pagemtimes(re,xi),m,M)];
    end
end
y = cat(1,parts{:});
end

function [loss,gradients] = opLoss(net,X,Y,B0,BY,C,s,wts,field_scale,l2)
q = numel(s.mu); Xu = stripdims(X);
z = Xu(1:q,:)+s.delta.*stripdims(forward(net,X));
op = mean(wts.*((z-stripdims(Y))./s.delta).^2,'all');
b = applyOps(C,s.mu+s.sigma.*z,B0);
loss = op+mean((b-BY).^2,'all')/field_scale;
for k = 1:height(net.Learnables)
    if strcmp(net.Learnables.Parameter{k},'Weights'), loss = loss+0.5*l2*sum(net.Learnables.Value{k}.^2,'all'); end
end
gradients = dlgradient(loss,net.Learnables);
end

function P = rollOp(models,X0,C,origins,H,s,b_scale)
no = numel(origins); P = NaN(C.q,H,no);
for j = 1:no
    x = X0(:,j); state = C.B(:,origins(j));
    for h = 1:H
        z = ensembleStep(models,x,s);
        if any(~isfinite(z)), break; end
        p = s.mu+s.sigma.*z; P(:,h,j) = p; state = decode(C,p)*state;
        nb = (numel(x)-C.q)/C.r; Bw = reshape(x(C.q+1:end),C.r,nb).*b_scale;
        x = stateInput(z,[Bw(:,2:end) state],b_scale);
    end
end
end

function [best,best_it,best_sc] = trainState(U,cfg,seed,K,hscoreS,start_sc,bs)
% K = 0: one-step loss (Code 64 state-step NN); K > 0: K-step rollout loss (Code 65).
r = size(U,1); rng(seed); net = zeroNet(2*r,cfg.width,r); state = lbfgsState(HistorySize=20);
if K == 0
    n = 5:cfg.train_last-1; X = dlarray([U(:,n);U(:,n-1)],"CB"); Y = dlarray(U(:,n+1)-U(:,n),"CB");
    lossf = @(model) dlfeval(@stateLoss,model,X,Y,cfg.l2); maxit = cfg.state_nn_max;
else
    n = 5:cfg.train_last-K; U0 = dlarray(U(:,n-1),"CB"); U1 = dlarray(U(:,n),"CB"); Y = zeros(r,numel(n),K);
    for k = 1:K, Y(:,:,k) = U(:,n+k); end
    lossf = @(model) dlfeval(@rollLoss,model,U0,U1,Y,bs,cfg.l2); maxit = cfg.roll_max;
end
best = net; best_it = 0; best_sc = start_sc; fprintf('State NN K = %d, seed %d...\n',K,seed); tic
for it = 1:maxit
    [net,state] = lbfgsupdate(net,lossf,state,LineSearchMethod="strong-wolfe",MaxNumLineSearchIterations=40,NumLossFunctionOutputs=2);
    stop = string(state.LineSearchStatus) == "failed" || ~isfinite(sc(state.Loss));
    if mod(it,cfg.check_every) == 0 || stop
        hq = hscoreS(nnModel({net})); if hq < best_sc, best = net; best_it = it; best_sc = hq; end
    end
    if stop || it-best_it >= cfg.patience, break; end
end
fprintf('  selected %d, holdout %.4f (%.0f s)\n',best_it,best_sc,toc);
end

function [loss,gradients] = rollLoss(net,U0,U1,Y,bs,l2)
prev = U0; cur = U1; K = size(Y,3); loss = 0;
for k = 1:K
    nxt = cur+forward(net,cat(1,cur,prev));
    loss = loss+mean(((stripdims(nxt)-Y(:,:,k)).*bs).^2,'all');
    prev = cur; cur = nxt;
end
loss = loss/K;
for k = 1:height(net.Learnables)
    if strcmp(net.Learnables.Parameter{k},'Weights'), loss = loss+0.5*l2*sum(net.Learnables.Value{k}.^2,'all'); end
end
gradients = dlgradient(loss,net.Learnables);
end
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
