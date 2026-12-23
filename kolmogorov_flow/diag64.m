% diag64: why did the Code 64 networks keep their untrained start?
% Fitting data only (training targets <= 1801, holdout targets 1802:2001 and
% holdout origins 1801:20:1981). No validation or test snapshot is used.
% Retrains seed 1 of each Code 64 network with the Code 64 settings, without
% early stopping, and records one-step and rollout quality at checkpoints.
clear; clc;
root = fullfile(userpath,'drive_mirror');
S = load(fullfile(root,'extended_63','extended_63_prepared.mat'),'C','cfg'); C = S.C; c63 = S.cfg; clear S
out = fullfile(root,'extended_64');
cfg.n_fit = c63.n_fit; cfg.train_last = 1801; cfg.holdout_origins = 1801:20:1981;
cfg.horizons = c63.horizons; cfg.w = C.window_pairs; cfg.n_states = 6; cfg.width = 32;
cfg.l2 = 1e-6; cfg.noise_seed = 100; cfg.input_noise = 0.01; cfg.check = [10 25 50 100 200 400];
H = 20; q = C.q; r = C.r; col = @(e) e-C.operator_end_snapshots(1)+1;
fitc = C.operator_end_snapshots <= cfg.n_fit;
s.mu = mean(C.coefficients(:,fitc),2); s.sigma = max(std(C.coefficients(:,fitc),0,2),1e-6);
Z = (C.coefficients-s.mu)./s.sigma; s.delta = max(std(diff(Z(:,fitc),1,2),0,2),1e-3);
b_scale = std(C.B(:,1:cfg.n_fit),0,2); wts = C.weights(:);
m0 = mean(C.B(:,1:cfg.n_fit),2); bs = b_scale; U = (C.B-m0)./bs;
Dstack = zeros(r,r,q); for i = 1:q, e = zeros(q,1); e(i) = 1; Dstack(:,:,i) = decode(C,e); end

targets = 57:cfg.train_last; N = numel(targets); ht = 1802:cfg.n_fit;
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
Xh = {opInputs(1,ht-1,Z,C,col,cfg,b_scale,s), opInputs(2,ht-1,Z,C,col,cfg,b_scale,s)};
Xt = {Xin{1}(:,1:10:end), Xin{2}(:,1:10:end)}; tt = targets(1:10:end);

% One-step references on holdout targets ht (observed inputs).
ref = oneStep(C,C.coefficients(:,col(ht-1)),ht,wts);     % frozen: previous operator
meas = oneStep(C,C.coefficients(:,col(ht)),ht,wts);       % measured next operator
true_rad = max(arrayfun(@(e) max(abs(coefficientSpectrum(C,C.coefficients(:,col(e))))),ht));
frozen_roll = rollQ(C,frozenP(C,cfg.holdout_origins,H,col),cfg.holdout_origins);
rows = zeros(0,12); names = strings(0,1);
rows(end+1,:) = [0 0 NaN ref.op ref.flow NaN NaN true_rad frozen_roll]; names(end+1) = "Frozen (previous operator)";
rows(end+1,:) = [0 0 NaN meas.op meas.flow NaN NaN true_rad NaN NaN NaN NaN]; names(end+1) = "Measured next operator";

dlJ = dlarray(J); dlBY = dlarray(BY); arms = ["State-input operator NN","History-input operator NN"];
for arm = 1:2
    rng(cfg.noise_seed); X = Xin{arm}; noise = cfg.input_noise*randn(size(X));
    dlX = dlarray([X,X+noise,X-noise],"CB"); dlY = dlarray(repmat(Yz,1,3),"CB"); rng(1);
    layers = [featureInputLayer(size(X,1),Normalization="none"); fullyConnectedLayer(cfg.width); tanhLayer
        fullyConnectedLayer(q,WeightsInitializer="zeros",BiasInitializer="zeros")];
    net = dlupdate(@double,dlnetwork(layers)); state = lbfgsState(HistorySize=20);
    lossf = @(model) dlfeval(@lossNN,model,dlX,dlY,dlJ,dlBY,s,wts,field_scale,cfg.l2);
    for it = 1:max(cfg.check)
        [net,state] = lbfgsupdate(net,lossf,state,LineSearchMethod="strong-wolfe",MaxNumLineSearchIterations=40,NumLossFunctionOutputs=2);
        if ismember(it,cfg.check)
            Ph = s.mu+s.sigma.*ensembleStep({net},Xh{arm},s); oh = oneStep(C,Ph,ht,wts);
            Pt = s.mu+s.sigma.*ensembleStep({net},Xt{arm},s); ot = oneStep(C,Pt,tt,wts);
            rad = max(arrayfun(@(j) max(abs(coefficientSpectrum(C,Ph(:,j)))),1:size(Ph,2)));
            P = rollNN({net},arm,opInputs(arm,cfg.holdout_origins,Z,C,col,cfg,b_scale,s),C,cfg.holdout_origins,H,s,b_scale);
            rq = rollQ(C,P,cfg.holdout_origins);
            rows(end+1,:) = [arm it sc(state.Loss) oh.op oh.flow ot.op ot.flow rad rq]; names(end+1) = arms(arm); %#ok<SAGROW>
            fprintf('%s it %d: holdout one-step op %.4f flow %.4f (frozen %.4f, %.4f); radius %.3f; rollout Q20 %.3f\n', ...
                arms(arm),it,oh.op,oh.flow,ref.op,ref.flow,rad,rq(end));
        end
    end
end
diag_table = array2table(rows,'VariableNames',{'arm','iteration','loss','holdout_op_RMSE','holdout_flow_rel', ...
    'train_op_RMSE','train_flow_rel','max_spectral_radius','roll_Q1','roll_Q5','roll_Q10','roll_Q20'});
diag_table = addvars(diag_table,names(:),'Before',1,'NewVariableNames','model');

% State-step NN and the linear model: one-step state error on holdout targets.
n = 5:cfg.train_last-1; X = dlarray([U(:,n);U(:,n-1)],"CB"); Y = dlarray(U(:,n+1)-U(:,n),"CB"); rng(1);
layers = [featureInputLayer(2*r,Normalization="none"); fullyConnectedLayer(cfg.width); tanhLayer
    fullyConnectedLayer(r,WeightsInitializer="zeros",BiasInitializer="zeros")];
net = dlupdate(@double,dlnetwork(layers)); state = lbfgsState(HistorySize=20);
lossf = @(model) dlfeval(@stateLoss,model,X,Y,cfg.l2);
hn = ht-1; truth = C.B(:,ht); rep = C.B(:,hn);
srows = [0 norm(rep-truth,'fro')/norm(truth,'fro') NaN];
lin = fitLinear(U,2,10,cfg.train_last); pl = zeros(r,numel(hn));
for j = 1:numel(hn), pl(:,j) = m0+bs.*stepModel(lin,U(:,1:hn(j))); end
lin_err = norm(pl-truth,'fro')/norm(truth,'fro');
Xs = dlarray([U(:,hn);U(:,hn-1)],"CB");
for it = 1:max(cfg.check)
    [net,state] = lbfgsupdate(net,lossf,state,LineSearchMethod="strong-wolfe",MaxNumLineSearchIterations=40,NumLossFunctionOutputs=2);
    if ismember(it,cfg.check)
        pn = m0+bs.*(U(:,hn)+double(extractdata(forward(net,Xs))));
        P = stateForecast(struct('kind',"nn",'nets',{{net}},'d',2),C,U,m0,bs,cfg.holdout_origins,H,cfg.w);
        rq = rollQ(C,P,cfg.holdout_origins);
        srows(end+1,:) = [it norm(pn-truth,'fro')/norm(truth,'fro') rq(end)]; %#ok<SAGROW>
    end
end
state_table = array2table(srows,'VariableNames',{'iteration','holdout_one_step_state_error','roll_Q20'});
state_table.note = ["Repeat last state (iteration 0)"; repmat("State-step NN, seed 1",numel(cfg.check),1)];
fprintf('Linear ridge (d = 2, lambda = 10) holdout one-step state error: %.4f\n',lin_err);
disp(diag_table); disp(state_table);
writetable(diag_table,fullfile(out,'diag64_operator_nn.csv')); writetable(state_table,fullfile(out,'diag64_state_nn.csv'));
save(fullfile(out,'diag64.mat'),'diag_table','state_table','lin_err','cfg');

% =============================================================== diag helpers
function o = oneStep(C,P,targets,wts)
d = P-C.coefficients(:,targets-C.operator_end_snapshots(1)+1); o.op = sqrt(mean(wts.*d.^2,'all'));
b = zeros(C.r,numel(targets));
for j = 1:numel(targets), b(:,j) = decode(C,P(:,j))*C.B(:,targets(j)-1); end
o.flow = norm(b-C.B(:,targets),'fro')/norm(C.B(:,targets),'fro');
end

function v = rollQ(C,P,origins)
v = zeros(1,4); hs = [1 5 10 20]; B = advance(C,P,origins);
for k = 1:4, v(k) = holdQ(C,B(:,1:hs(k),:),origins); end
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
