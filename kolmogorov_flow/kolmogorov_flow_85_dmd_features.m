% Code 85: DMD features as extra inputs to the d = 5 snapshot NN (Base, A1 = DMD prediction, A2 = mode dynamics).
% Follows PROTOCOL_85_dmd_features.md (committed before the run). Run 4 is not read.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_85'); if ~isfolder(out), mkdir(out); end
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
G = load(fullfile(root,'long_80','long_80_basis.mat'),'W');
cfg.w = 50; cfg.hz = [1 5 10 20]; cfg.origin_every = 20; cfg.holdout = 1000; cfg.d = 5;
cfg.width = 256; cfg.iterations = 50; cfg.seeds = 1:5; cfg.l2 = 1e-6; H = max(cfg.hz); d = cfg.d;
ri = find(L.cfg.ranks == 200); C = makeC(L.bases{ri}); r = C.r; W = G.W;
B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2}; B3 = L.Bs{ri,3}; n2 = size(B2,2)-cfg.holdout;
kinds = ["Base";"A1: + DMD one-step prediction";"A2: + global-mode dynamics diag(W^{-1} A W)"];

%% 1. Selection (runs 1-2 without the holdout)
segs = {B1, B2(:,1:n2)}; sc = scaling(segs,C,W,cfg);
Bh = B2(:,n2-cfg.w:end);  % holdout with the preceding window
ho = cfg.w+1:25:size(Bh,2)-H; sel = zeros(3,numel(cfg.hz));
for k = 1:3
    [X,D] = buildSet(segs,k,C,W,sc,cfg); nets = trainNets(X,D,size(X,1),r,cfg);
    sel(k,:) = holdRatio(nets,k,Bh,ho,C,W,sc,cfg); clear X D
    fprintf('%s: holdout ratio %s\n',kinds(k),mat2str(sel(k,:),4));
end
helps = sel(2:3,end) < 0.99*sel(1,end);
selection_table = addvars(array2table(sel,'VariableNames',"holdout_ratio_"+cfg.hz),kinds,'Before',1,'NewVariableNames','model');
selection_table.passes_rule = [NaN; helps];
disp(selection_table); writetable(selection_table,fullfile(out,'selection_table.csv'));

%% 2. Final models on all of runs 1-2
segs = {B1, B2}; sc = scaling(segs,C,W,cfg); final = cell(3,1);
for k = 1:3, [X,D] = buildSet(segs,k,C,W,sc,cfg); final{k} = trainNets(X,D,size(X,1),r,cfg); clear X D; end
save(fullfile(out,'long_85_models.mat'),'final','sc','cfg','-v7');

%% 3. Run 3
s3 = L.steps{3}; origins = cfg.w+1:cfg.origin_every:size(B3,2)-H; no = numel(origins);
err = zeros(3,H,no); FE = zeros(H,no); PE = FE; PERS = FE;
for j = 1:no
    o = origins(j); Q = readQ(root,3,s3(o:o+H),dop); e = sum(Q.^2,1);
    t = o+(1:H); FE(:,j) = e(2:end); PE(:,j) = max(e(2:end)-sum(B3(:,t).^2,1),0);
    PERS(:,j) = sum((Q(:,2:end)-Q(:,1)).^2,1);
    for k = 1:3
        Xh = rollout(final{k},k,B3(:,o-cfg.w:o),H,C,W,sc,cfg);
        err(k,:,j) = sum((Xh-B3(:,t)).^2,1);
    end
    if mod(j,25) == 0, fprintf('  origin %d of %d\n',j,no); end
end
err(~isfinite(err)) = Inf;
rows = zeros(4,numel(cfg.hz));
for i = 1:numel(cfg.hz)
    h = 1:cfg.hz(i); den = sum(FE(h,:),'all');
    for k = 1:3, rows(k,i) = sqrt((sum(err(k,h,:),'all')+sum(PE(h,:),'all'))/den); end
    rows(4,i) = sqrt(sum(PERS(h,:),'all')/den);
end
po = sqrt(sum(PERS,1)./sum(FE,1)); qk = @(k) sqrt((squeeze(sum(err(k,:,:),2))'+sum(PE,1))./sum(FE,1));
summary_table = addvars(array2table(rows,'VariableNames',"standard_Q_"+cfg.hz),[kinds;"Persistence"],'Before',1,'NewVariableNames','model');
summary_table.origins_beating_persistence = [sum(qk(1) < po); sum(qk(2) < po); sum(qk(3) < po); NaN];
summary_table.origins_below_base = [NaN; sum(qk(2) < qk(1)); sum(qk(3) < qk(1)); NaN];
disp(summary_table);
save(fullfile(out,'long_85_results.mat'),'cfg','selection_table','summary_table','origins','-v7');
writetable(summary_table,fullfile(out,'summary_table.csv'));
fprintf('Code 85 finished (run-3 validation only). Results in %s\n',out);

% =============================================================== helpers
function sc = scaling(segs,C,W,cfg)
Ball = [segs{:}]; sc.m0 = mean(Ball,2); sc.bs = std(Ball,0,2);
F = [];
for s = 1:numel(segs)
    Bm = segs{s};
    for t = cfg.w+1:5:size(Bm,2)-1, F = [F diag(W\(decode(C,fitWindow(C,Bm(:,t-cfg.w:t)))*W))]; end %#ok<AGROW>
end
sc.mf = mean(F,2); sc.sf = std(F,0,2); sc.sf(sc.sf == 0) = 1;
end

function x = extraFeat(k,A,xt,W,sc)
switch k
    case 1, x = zeros(0,1);
    case 2, x = (A*xt-sc.m0)./sc.bs;
    case 3, x = (diag(W\(A*W))-sc.mf)./sc.sf;
end
end

function [X,D] = buildSet(segs,k,C,W,sc,cfg)
d = cfg.d; X = []; D = [];
for s = 1:numel(segs)
    Bm = segs{s}; U = (Bm-sc.m0)./sc.bs; t = cfg.w+1:size(Bm,2)-1; r = size(Bm,1);
    nx = d*r+(k > 1)*r; Xs = zeros(nx,numel(t));
    for i = 1:numel(t)
        Uw = U(:,t(i)-d+1:t(i)); x = lagVec(Uw);
        if k > 1, A = decode(C,fitWindow(C,Bm(:,t(i)-cfg.w:t(i)))); x = [x; extraFeat(k,A,Bm(:,t(i)),W,sc)]; end %#ok<AGROW>
        Xs(:,i) = x;
    end
    X = [X Xs]; D = [D U(:,t+1)-U(:,t)]; %#ok<AGROW>
end
end

function Xh = rollout(nets,k,wk,H,C,W,sc,cfg)
% wk: the last w+1 observed states (raw). Predictions are appended to the window; A is refit each step.
d = cfg.d; Xh = zeros(size(wk,1),H);
for h = 1:H
    Uw = (wk(:,end-d+1:end)-sc.m0)./sc.bs; x = lagVec(Uw);
    if k > 1, A = decode(C,fitWindow(C,wk)); x = [x; extraFeat(k,A,wk(:,end),W,sc)]; end %#ok<AGROW>
    u = Uw(:,end)+ensembleOut(nets,x); xh = sc.m0+sc.bs.*u; Xh(:,h) = xh; wk = [wk(:,2:end) xh];
    if ~isfinite(sum(xh)), Xh(:,h:end) = Inf; break; end
end
end

function v = holdRatio(nets,k,Bh,origins,C,W,sc,cfg)
num = zeros(1,numel(cfg.hz)); den = num; H = max(cfg.hz);
for o = origins
    Xh = rollout(nets,k,Bh(:,o-cfg.w:o),H,C,W,sc,cfg);
    for i = 1:numel(cfg.hz)
        h = cfg.hz(i); num(i) = num(i)+sum((Xh(:,h)-Bh(:,o+h)).^2); den(i) = den(i)+sum((Bh(:,o)-Bh(:,o+h)).^2);
    end
end
v = sqrt(num./den); v(~isfinite(v)) = Inf;
end

function v = lagVec(Uw), v = reshape(fliplr(Uw),[],1); end

function nets = trainNets(X,D,nin,r,cfg)
nets = cell(numel(cfg.seeds),1); dX = dlarray(X,"CB"); dY = dlarray(D,"CB");
for s = 1:numel(cfg.seeds)
    rng(cfg.seeds(s));
    layers = [featureInputLayer(nin,Normalization="none"); fullyConnectedLayer(cfg.width); tanhLayer
        fullyConnectedLayer(r,WeightsInitializer="zeros",BiasInitializer="zeros")];
    net = dlupdate(@double,dlnetwork(layers)); st = lbfgsState(HistorySize=20);
    lossf = @(model) dlfeval(@stepLoss,model,dX,dY,cfg.l2);
    for it = 1:cfg.iterations
        [net,st] = lbfgsupdate(net,lossf,st,LineSearchMethod="strong-wolfe",MaxNumLineSearchIterations=40,NumLossFunctionOutputs=2);
        if string(st.LineSearchStatus) == "failed", break; end
    end
    nets{s} = net; fprintf('  seed %d trained (%d iterations, %d inputs)\n',cfg.seeds(s),it,nin);
end
end

function [loss,gradients] = stepLoss(net,X,Y,l2)
loss = mean((forward(net,X)-Y).^2,'all');
for k = 1:height(net.Learnables)
    if strcmp(net.Learnables.Parameter{k},'Weights'), loss = loss+0.5*l2*sum(net.Learnables.Value{k}.^2,'all'); end
end
gradients = dlgradient(loss,net.Learnables);
end

function v = ensembleOut(nets,x)
v = 0; dx = dlarray(x,"CB");
for s = 1:numel(nets), v = v+double(extractdata(forward(nets{s},dx))); end
v = v/numel(nets);
end

function C = makeC(bas)
C.r = bas.r; C.blocks = bas.blocks; next = 1;
for j = 1:numel(C.blocks)
    b = C.blocks{j}; n = (2-b.real_mode)*b.m^2;
    C.blocks{j}.indices = next:next+n-1; next = next+n;
end
C.q = next-1;
end

function p = fitWindow(C,Bw)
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

function A = decode(C,p)
A = zeros(C.r);
for j = 1:numel(C.blocks)
    b = C.blocks{j}; m = b.m; v = p(b.indices); re = reshape(v(1:m*m),m,m);
    if b.real_mode, A(b.rows,b.rows) = re;
    else, im = reshape(v(m*m+1:end),m,m); A(b.rows,b.rows) = [re,-im;im,re]; end
end
end

function Q = readQ(root,i,ts,op)
Q = zeros(2*256*256,numel(ts));
for j = 1:numel(ts)
    s = diablo_restart('read',fullfile(root,sprintf('long_run_%d',i),sprintf('diablo.saved.%07d',ts(j))));
    Q(:,j) = [reshape(diablo_transform('inverse',s.u_hat,op),[],1); reshape(diablo_transform('inverse',s.w_hat,op),[],1)];
end
end
