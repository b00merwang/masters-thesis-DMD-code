% Code 88: DMD-selected subspace size k in {50,100,150}, plain vs global-DMD backbone; chosen on the holdout.
% Follows PROTOCOL_88_dmd_subspace_search.md (committed before the run). Run 4 is not read.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_88'); if ~isfolder(out), mkdir(out); end
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
cfg.ks = [50 100 150]; cfg.hz = [1 5 10 20]; cfg.origin_every = 20; cfg.holdout = 1000; cfg.d = 5; cfg.w = 50;
cfg.width = 256; cfg.iterations = 50; cfg.seeds = 1:5; cfg.l2 = 1e-6; H = max(cfg.hz); d = cfg.d;
ri = find(L.cfg.ranks == 200); B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2}; B3 = L.Bs{ri,3};
n2 = size(B2,2)-cfg.holdout; C = makeC(L.bases{ri}); Btr = [B1 B2(:,1:n2)];

%% Training-only global operator, real DMD basis and its block-diagonal form (as Code 86)
A = decode(C,fitPairs(C,[B1(:,1:end-1) B2(:,1:n2-1)],[B1(:,2:end) B2(:,2:n2)])); [V,Lm] = eig(A); ev = diag(Lm);
W = []; lam = [];
for i = 1:numel(ev)
    if abs(imag(ev(i))) < 1e-12, W = [W real(V(:,i))]; lam = [lam; ev(i)]; %#ok<AGROW>
    elseif imag(ev(i)) > 0, W = [W real(V(:,i)) imag(V(:,i))]; lam = [lam; ev(i); conj(ev(i))]; %#ok<AGROW>
    end
end
Winv = inv(W); Lam = Winv*A*W; fprintf('cond(W) = %.3g; off-block-diagonal size of W^{-1}AW: %.2g\n',cond(W),norm(Lam-blockMask(Lam,lam).*Lam,'fro'));
Z = Winv*Btr; score = mean(Z.^2,2).*abs(lam).^40; units = {}; i = 1;
while i <= numel(lam)
    if abs(imag(lam(i))) > 1e-12, units{end+1} = [i i+1]; i = i+2; else, units{end+1} = i; i = i+1; end %#ok<AGROW>
end
us = cellfun(@(u) sum(score(u)),units); [~,io] = sort(us,'descend');
S = cell(numel(cfg.ks),1);
for a = 1:numel(cfg.ks)
    s = []; for u = io, if numel(s)+numel(units{u}) <= cfg.ks(a), s = [s units{u}]; end, end %#ok<AGROW>
    S{a} = sort(s); fprintf('k = %d: %d modes\n',cfg.ks(a),numel(S{a}));
end

%% 1. Holdout search over 6 configurations
Bh = B2(:,n2+1:end); ho = d:25:size(Bh,2)-H; conf = [];
for a = 1:numel(cfg.ks), for bb = 0:1, conf = [conf; a bb]; end, end %#ok<AGROW>
sel = zeros(size(conf,1),numel(cfg.hz)); labels = strings(size(conf,1),1);
for c = 1:size(conf,1)
    M = subspaceModel(S{conf(c,1)},W,Winv,Lam,conf(c,2),{B1,B2(:,1:n2)},cfg);
    labels(c) = sprintf('DMD-%d %s',numel(S{conf(c,1)}),string(repmat('backbone',1,conf(c,2)))+string(repmat('plain',1,1-conf(c,2))));
    num = zeros(1,numel(cfg.hz)); den = num;
    for o = ho
        Xh = forecast(M,Bh(:,o-d+1:o),H);
        for i = 1:numel(cfg.hz)
            h = cfg.hz(i); num(i) = num(i)+sum((Xh(:,h)-Bh(:,o+h)).^2); den(i) = den(i)+sum((Bh(:,o)-Bh(:,o+h)).^2);
        end
    end
    sel(c,:) = sqrt(num./den); fprintf('%s: holdout ratio %s\n',labels(c),mat2str(sel(c,:),4));
end
best = min(sel(:,end)); cand = find(sel(:,end) <= 1.01*best);
[~,ord] = sortrows([cfg.ks(conf(cand,1))' conf(cand,2)]); chosen = cand(ord(1));
search_table = addvars(array2table(sel,'VariableNames',"holdout_ratio_"+cfg.hz),labels,'Before',1,'NewVariableNames','configuration');
fprintf('Chosen: %s\n',labels(chosen)); disp(search_table); writetable(search_table,fullfile(out,'search_table.csv'));

%% 2. Final models on all of runs 1-2: chosen, and DMD-100 plain as the Code 86 reference
ref = find(conf(:,1) == find(cfg.ks == 100) & conf(:,2) == 0); runs = unique([chosen ref],'stable');
Mf = cell(numel(runs),1);
for q = 1:numel(runs), Mf{q} = subspaceModel(S{conf(runs(q),1)},W,Winv,Lam,conf(runs(q),2),{B1,B2},cfg); end

%% 3. Run 3
s3 = L.steps{3}; origins = cfg.w+1:cfg.origin_every:size(B3,2)-H; no = numel(origins);
err = zeros(numel(runs),H,no); FE = zeros(H,no); PE = FE; PERS = FE;
for j = 1:no
    o = origins(j); Q = readQ(root,3,s3(o:o+H),dop); e = sum(Q.^2,1);
    t = o+(1:H); FE(:,j) = e(2:end); PE(:,j) = max(e(2:end)-sum(B3(:,t).^2,1),0);
    PERS(:,j) = sum((Q(:,2:end)-Q(:,1)).^2,1);
    for q = 1:numel(runs), err(q,:,j) = sum((forecast(Mf{q},B3(:,o-d+1:o),H)-B3(:,t)).^2,1); end
    if mod(j,25) == 0, fprintf('  origin %d of %d\n',j,no); end
end
err(~isfinite(err)) = Inf; rows = zeros(numel(runs)+1,numel(cfg.hz));
for i = 1:numel(cfg.hz)
    h = 1:cfg.hz(i); den = sum(FE(h,:),'all');
    for q = 1:numel(runs), rows(q,i) = sqrt((sum(err(q,h,:),'all')+sum(PE(h,:),'all'))/den); end
    rows(end,i) = sqrt(sum(PERS(h,:),'all')/den);
end
po = sqrt(sum(PERS,1)./sum(FE,1)); qk = @(q) sqrt((squeeze(sum(err(q,:,:),2))'+sum(PE,1))./sum(FE,1));
names = [labels(runs); "Persistence"]; names(1) = names(1)+" (chosen)";
summary_table = addvars(array2table(rows,'VariableNames',"standard_Q_"+cfg.hz),names,'Before',1,'NewVariableNames','model');
summary_table.origins_beating_persistence = [arrayfun(@(q) sum(qk(q) < po),(1:numel(runs))'); NaN];
if numel(runs) > 1, fprintf('Chosen below DMD-100 plain at %d of %d origins.\n',sum(qk(1) < qk(2)),no); end
fprintf('Reference: rank-200 NN alone 0.4405; Code 86 DMD-100 plain 0.4328 (20 steps).\n'); disp(summary_table);
save(fullfile(out,'long_88_results.mat'),'cfg','S','labels','chosen','search_table','summary_table','origins','-v7');
writetable(summary_table,fullfile(out,'summary_table.csv'));
fprintf('Code 88 finished (run-3 validation only). Results in %s\n',out);

function M = subspaceModel(Ssel,W,Winv,Lam,backbone,segs,cfg)
% NN in the DMD-selected coordinates z_S = (W^{-1} x)_S, optional backbone Lam_S.
M.enc = @(X) Winv(Ssel,:)*X; M.dec = @(Y) W(:,Ssel)*Y; M.LS = Lam(Ssel,Ssel); M.backbone = backbone; M.d = cfg.d;
Ys = cellfun(M.enc,segs,'UniformOutput',false); Yall = [Ys{:}]; M.my = mean(Yall,2); M.sy = std(Yall,0,2);
Us = cellfun(@(Y) (Y-M.my)./M.sy,Ys,'UniformOutput',false); [X,Yt,Xl] = lagPairs(Us,cfg.d);
if backbone, base = (M.LS*(M.my+M.sy.*Xl)-M.my)./M.sy; else, base = Xl; end
M.nets = trainNets(X,Yt-base,numel(Ssel),cfg.d,cfg);
end

function Xh = forecast(M,Bw,H)
Uw = (M.enc(Bw)-M.my)./M.sy; Xh = zeros(size(Bw,1),H);
for h = 1:H
    if M.backbone, base = (M.LS*(M.my+M.sy.*Uw(:,end))-M.my)./M.sy; else, base = Uw(:,end); end
    u = base+ensembleOut(M.nets,lagVec(Uw)); Uw = [Uw(:,2:end) u]; Xh(:,h) = M.dec(M.my+M.sy.*u);
    if ~isfinite(sum(u)), Xh(:,h:end) = Inf; break; end
end
end

function K = blockMask(Lam,lam)
% 1 on the real 1x1 / 2x2 diagonal blocks of the real Jordan form, 0 elsewhere.
K = zeros(size(Lam)); i = 1;
while i <= numel(lam)
    if abs(imag(lam(i))) > 1e-12, K(i:i+1,i:i+1) = 1; i = i+2; else, K(i,i) = 1; i = i+1; end
end
end

% =============================================================== helpers
function C = makeC(bas)
C.r = bas.r; C.blocks = bas.blocks; next = 1;
for j = 1:numel(C.blocks)
    b = C.blocks{j}; n = (2-b.real_mode)*b.m^2;
    C.blocks{j}.indices = next:next+n-1; next = next+n;
end
C.q = next-1;
end

function p = fitPairs(C,X,Y)
p = zeros(C.q,1);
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

function X = scatterRows(Y,S,n), X = zeros(n,size(Y,2)); X(S,:) = Y; end

function [X,Y,Xlast] = lagPairs(segs,d)
X = []; Y = []; Xlast = [];
for s = 1:numel(segs)
    U = segs{s}; n = size(U,2); t = d:n-1; r = size(U,1); Xs = zeros(d*r,numel(t));
    for k = 0:d-1, Xs(k*r+(1:r),:) = U(:,t-k); end
    X = [X Xs]; Y = [Y U(:,t+1)]; Xlast = [Xlast U(:,t)]; %#ok<AGROW>
end
end

function v = lagVec(Uw), v = reshape(fliplr(Uw),[],1); end

function nets = trainNets(X,D,r,d,cfg)
nets = cell(numel(cfg.seeds),1); dX = dlarray(X,"CB"); dY = dlarray(D,"CB");
for s = 1:numel(cfg.seeds)
    rng(cfg.seeds(s));
    layers = [featureInputLayer(d*r,Normalization="none"); fullyConnectedLayer(cfg.width); tanhLayer
        fullyConnectedLayer(r,WeightsInitializer="zeros",BiasInitializer="zeros")];
    net = dlupdate(@double,dlnetwork(layers)); st = lbfgsState(HistorySize=20);
    lossf = @(model) dlfeval(@stepLoss,model,dX,dY,cfg.l2);
    for it = 1:cfg.iterations
        [net,st] = lbfgsupdate(net,lossf,st,LineSearchMethod="strong-wolfe",MaxNumLineSearchIterations=40,NumLossFunctionOutputs=2);
        if string(st.LineSearchStatus) == "failed", break; end
    end
    nets{s} = net; fprintf('  seed %d trained (%d iterations)\n',cfg.seeds(s),it);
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

function Q = readQ(root,i,ts,op)
Q = zeros(2*256*256,numel(ts));
for j = 1:numel(ts)
    s = diablo_restart('read',fullfile(root,sprintf('long_run_%d',i),sprintf('diablo.saved.%07d',ts(j))));
    Q(:,j) = [reshape(diablo_transform('inverse',s.u_hat,op),[],1); reshape(diablo_transform('inverse',s.w_hat,op),[],1)];
end
end
