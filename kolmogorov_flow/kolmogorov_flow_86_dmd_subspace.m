% Code 86: snapshot NN in a DMD-selected subspace vs the POD subspace of the same size (about 100).
% Follows PROTOCOL_86_dmd_subspace.md (committed before the run). Run 4 is not read.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_86'); if ~isfolder(out), mkdir(out); end
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
cfg.k = 100; cfg.hz = [1 5 10 20]; cfg.origin_every = 20; cfg.holdout = 1000; cfg.d = 5; cfg.w = 50;
cfg.width = 256; cfg.iterations = 50; cfg.seeds = 1:5; cfg.l2 = 1e-6; H = max(cfg.hz); d = cfg.d;
ri = find(L.cfg.ranks == 200); B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2}; B3 = L.Bs{ri,3};
n2 = size(B2,2)-cfg.holdout; C = makeC(L.bases{ri});

%% Subspaces (chosen from training data of runs 1-2 without the holdout)
Btr = [B1 B2(:,1:n2)];
% Global piDMD operator and real DMD basis (as Code 80), fitted on the training part only
A = decode(C,fitPairs(C,[B1(:,1:end-1) B2(:,1:n2-1)],[B1(:,2:end) B2(:,2:n2)])); [V,Lm] = eig(A); ev = diag(Lm);
W = []; lam = [];
for i = 1:numel(ev)
    if abs(imag(ev(i))) < 1e-12, W = [W real(V(:,i))]; lam = [lam; ev(i)]; %#ok<AGROW>
    elseif imag(ev(i)) > 0, W = [W real(V(:,i)) imag(V(:,i))]; lam = [lam; ev(i); conj(ev(i))]; %#ok<AGROW>
    end
end
assert(size(W,2) == size(B1,1)); fprintf('Training-only DMD basis: cond(W) = %.3g\n',cond(W));
[~,ip] = sort(var(Btr,0,2),'descend'); Spod = sort(ip(1:cfg.k));
Z = W\Btr; amp = mean(Z.^2,2); score = amp.*abs(lam).^40;
units = {}; i = 1;                                   % real mode, or complex pair (consecutive columns)
while i <= numel(lam)
    if abs(imag(lam(i))) > 1e-12, units{end+1} = [i i+1]; i = i+2; else, units{end+1} = i; i = i+1; end %#ok<AGROW>
end
us = cellfun(@(u) sum(score(u)),units); [~,io] = sort(us,'descend'); Sdmd = [];
for u = io, if numel(Sdmd)+numel(units{u}) <= cfg.k, Sdmd = [Sdmd units{u}]; end, end %#ok<AGROW>
Sdmd = sort(Sdmd); fprintf('POD-%d and DMD-%d subspaces\n',numel(Spod),numel(Sdmd));
sp.pod = struct('enc',@(X) X(Spod,:),'dec',@(Y) scatterRows(Y,Spod,size(B1,1)));
WS = W(:,Sdmd); Winv = inv(W); WinvS = Winv(Sdmd,:);
sp.dmd = struct('enc',@(X) WinvS*X,'dec',@(Y) WS*Y);
names = ["POD-"+numel(Spod);"DMD-"+numel(Sdmd)]; spaces = {sp.pod, sp.dmd};

%% 1. Holdout
Bh = B2(:,n2+1:end); ho = d:25:size(Bh,2)-H; sel = zeros(2,numel(cfg.hz)); floorH = zeros(2,1);
for k = 1:2
    S = spaces{k}; Y1 = S.enc(B1); Y2 = S.enc(B2(:,1:n2)); my = mean([Y1 Y2],2); sy = std([Y1 Y2],0,2);
    [X,Yt,Xl] = lagPairs({(Y1-my)./sy,(Y2-my)./sy},d); nets = trainNets(X,Yt-Xl,size(Y1,1),d,cfg);
    Yh = (S.enc(Bh)-my)./sy; num = zeros(1,numel(cfg.hz)); den = num;
    for o = ho
        Uw = Yh(:,o-d+1:o);
        for h = 1:H
            u = Uw(:,end)+ensembleOut(nets,lagVec(Uw)); Uw = [Uw(:,2:end) u];
            i = find(cfg.hz == h);
            if ~isempty(i)
                num(i) = num(i)+sum((S.dec(my+sy.*u)-Bh(:,o+h)).^2); den(i) = den(i)+sum((Bh(:,o)-Bh(:,o+h)).^2);
            end
        end
    end
    sel(k,:) = sqrt(num./den); floorH(k) = norm(S.dec(S.enc(Bh))-Bh,'fro')/norm(Bh-mean(Bh,2),'fro');
    fprintf('%s: holdout ratio %s\n',names(k),mat2str(sel(k,:),4));
end
dmd_passes = sel(2,end) < 0.99*sel(1,end);
selection_table = addvars(array2table(sel,'VariableNames',"holdout_ratio_"+cfg.hz),names,'Before',1,'NewVariableNames','subspace');
disp(selection_table); writetable(selection_table,fullfile(out,'selection_table.csv'));

%% 2. Final models on all of runs 1-2, run 3
s3 = L.steps{3}; origins = cfg.w+1:cfg.origin_every:size(B3,2)-H; no = numel(origins);
final = cell(2,1); mys = cell(2,1); sys = mys;
for k = 1:2
    S = spaces{k}; Y1 = S.enc(B1); Y2 = S.enc(B2); mys{k} = mean([Y1 Y2],2); sys{k} = std([Y1 Y2],0,2);
    [X,Yt,Xl] = lagPairs({(Y1-mys{k})./sys{k},(Y2-mys{k})./sys{k}},d); final{k} = trainNets(X,Yt-Xl,size(Y1,1),d,cfg);
end
err = zeros(2,H,no); errF = err; FE = zeros(H,no); PE = FE; PERS = FE;
for j = 1:no
    o = origins(j); Q = readQ(root,3,s3(o:o+H),dop); e = sum(Q.^2,1);
    t = o+(1:H); FE(:,j) = e(2:end); PE(:,j) = max(e(2:end)-sum(B3(:,t).^2,1),0);
    PERS(:,j) = sum((Q(:,2:end)-Q(:,1)).^2,1);
    for k = 1:2
        S = spaces{k}; Uw = (S.enc(B3(:,o-d+1:o))-mys{k})./sys{k};
        for h = 1:H
            u = Uw(:,end)+ensembleOut(final{k},lagVec(Uw)); Uw = [Uw(:,2:end) u];
            err(k,h,j) = sum((S.dec(mys{k}+sys{k}.*u)-B3(:,o+h)).^2);
        end
        errF(k,:,j) = sum((S.dec(S.enc(B3(:,t)))-B3(:,t)).^2,1);
    end
    if mod(j,25) == 0, fprintf('  origin %d of %d\n',j,no); end
end
err(~isfinite(err)) = Inf;
rows = zeros(5,numel(cfg.hz));
for i = 1:numel(cfg.hz)
    h = 1:cfg.hz(i); den = sum(FE(h,:),'all');
    for k = 1:2
        rows(k,i) = sqrt((sum(err(k,h,:),'all')+sum(PE(h,:),'all'))/den);
        rows(k+2,i) = sqrt((sum(errF(k,h,:),'all')+sum(PE(h,:),'all'))/den);
    end
    rows(5,i) = sqrt(sum(PERS(h,:),'all')/den);
end
po = sqrt(sum(PERS,1)./sum(FE,1)); qk = @(k) sqrt((squeeze(sum(err(k,:,:),2))'+sum(PE,1))./sum(FE,1));
labels = ["NN alone, "+names; "Projection floor, "+names; "Persistence"];
summary_table = addvars(array2table(rows,'VariableNames',"standard_Q_"+cfg.hz),labels,'Before',1,'NewVariableNames','model');
summary_table.origins_beating_persistence = [sum(qk(1) < po); sum(qk(2) < po); NaN; NaN; NaN];
fprintf('DMD subspace passes the holdout rule: %d. DMD below POD on run 3 at %d of %d origins.\n',dmd_passes,sum(qk(2) < qk(1)),no);
fprintf('Reference: rank-200 NN alone (Code 84) 0.4405 at 20 steps.\n'); disp(summary_table);
save(fullfile(out,'long_86_results.mat'),'cfg','Spod','Sdmd','selection_table','summary_table','dmd_passes','origins','-v7');
writetable(summary_table,fullfile(out,'summary_table.csv'));
fprintf('Code 86 finished (run-3 validation only). Results in %s\n',out);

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
