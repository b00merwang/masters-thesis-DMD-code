% Code 108: does a bigger snapshot NN, trained with the same 20-step loss, beat the Koopman model? (PROTOCOL_108_nn_capacity.md)
% Trains on runs 1-2 only; selection on the run-2 holdout; runs 3 and 4 scored only if a bigger architecture is selected.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_108'); if ~isfolder(out), mkdir(out); end
assert(~isfile(fullfile(out,'long_108_results.mat')),'Code 108 has already been run.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
M77 = load(fullfile(root,'long_77','long_77_models.mat'),'final','cfg','m0','bs');
M98 = load(fullfile(root,'long_98','long_98_models.mat'),'models','R','cf');
M103 = load(fullfile(root,'long_103','long_103_models.mat'),'nets');
cfg.d = 5; cfg.Htr = 20; cfg.lr_max = 1e-3; cfg.lr_fallback = 3e-4; cfg.batch = 5000; cfg.epochs = 100; cfg.l2 = 1e-6;
cfg.selSeeds = 1:2; cfg.seeds = 1:5; cfg.hz = [1 5 10 20]; cfg.w = 50; cfg.holdout = 1000; cfg.tie = 0.01; H = 20;
archs = {'base','wide','deep2','deep3gelu'};
ri = find(L.cfg.ranks == 200); r = L.bases{ri}.r; B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2}; m0 = M77.m0; bs = M77.bs; mbar = mean([B1 B2],2);
nets1 = M77.final{M77.cfg.ds == 5};

%% 1. Selection on the run-2 holdout (last 1000 saves), two seeds per architecture
n2 = size(B2,2); [S0,T] = msSeqs({(B1-m0)./bs,(B2(:,1:n2-cfg.holdout)-m0)./bs},cfg.d,cfg.Htr);
hoOrig = (n2-cfg.holdout+5):20:(n2-H); hq = zeros(numel(archs),1); tic;
for a = 1:numel(archs)
    ns = cell(numel(cfg.selSeeds),1);
    for q = 1:numel(cfg.selSeeds)
        [net,~,ok] = trainMS(S0,T,r,cfg,cfg.selSeeds(q),cfg.lr_max,archs{a});
        if ~ok, [net,~,ok] = trainMS(S0,T,r,cfg,cfg.selSeeds(q),cfg.lr_fallback,archs{a}); end
        ns{q} = net;
    end
    hq(a) = holdoutRatio(ns,m0,bs,B2,hoOrig,H);
    fprintf('%-10s holdout 20-step error / persistence = %.4f (%.0f s)\n',archs{a},hq(a),toc);
end
[best,ib] = min(hq(2:end)); ib = ib+1; chosen = 'base';
if best < (1-cfg.tie)*hq(1), chosen = archs{ib}; end
fprintf('Selected: %s\n',chosen); clear S0 T;
if strcmp(chosen,'base')
    verdict = "no bigger architecture beats the base NN on the holdout; Koopman-matches-NN stands";
    fprintf('%s\n',verdict); save(fullfile(out,'long_108_results.mat'),'hq','archs','chosen','verdict','cfg','-v7'); return
end

%% 2. Final training of the selected architecture on all of runs 1-2 (five seeds)
[S0,T] = msSeqs({(B1-m0)./bs,(B2-m0)./bs},cfg.d,cfg.Htr); netsB = cell(numel(cfg.seeds),1);
for q = 1:numel(cfg.seeds)
    [net,~,ok] = trainMS(S0,T,r,cfg,cfg.seeds(q),cfg.lr_max,chosen);
    if ~ok, net = trainMS(S0,T,r,cfg,cfg.seeds(q),cfg.lr_fallback,chosen); end
    netsB{q} = net; fprintf('  final seed %d done (%.0f s)\n',cfg.seeds(q),toc);
end
save(fullfile(out,'long_108_models.mat'),'netsB','chosen','cfg','-v7'); clear S0 T;

%% 3. Runs 3 and 4
bas = L.bases{ri}; runs = {3,L.Bs{ri,3},L.steps{3}; 4,projectRun(root,4,L.steps{4},bas,dop),L.steps{4}};
names = ["Koopman, multi-step loss (Code 98)";"NN base, multi-step loss (Code 103)";"NN "+chosen+", multi-step loss (new)";"Persistence"];
res = struct();
for k = 1:2
    [rows,oq,no] = scoreRun(root,runs{k,1},runs{k,2},runs{k,3},M98,M103.nets,netsB,m0,bs,mbar,cfg,dop,H);
    d = oq(3,:)-oq(1,:); rng(1); nb = ceil(no/5); bt = zeros(10000,1);
    for b = 1:10000, s = randi(no-4,nb,1); ix = reshape((s+(0:4))',[],1); ix = ix(1:no); bt(b) = mean(d(ix))/mean(oq(3,ix)); end
    g = (rows(3,end)-rows(1,end))/rows(3,end); ci = prctile(bt,[2.5 97.5]);
    tbl = addvars(array2table(rows,'VariableNames',"standard_Q_"+cfg.hz),names,'Before',1,'NewVariableNames','forecast');
    fprintf('\nRun %d (%d origins)\n',runs{k,1},no); disp(tbl);
    fprintf('Koopman vs bigger NN at 20 steps: gain %.1f%%, 95%% interval [%.1f%%, %.1f%%]\n',100*g,100*ci);
    res(k).table = tbl; res(k).g = g; res(k).ci = ci;
end
gs = [res.g]; cl = arrayfun(@(x) x.ci(1),res); cu = arrayfun(@(x) x.ci(2),res);
if all(gs < -0.01) && all(cu < 0), verdict = "bigger NN beats Koopman on runs 3 and 4: headline must change";
elseif all(gs > 0.01) && all(cl > 0), verdict = "Koopman beats the bigger NN on runs 3 and 4";
else, verdict = "tie: Koopman matches the bigger NN"; end
fprintf('\nDecision: %s\n',verdict);
save(fullfile(out,'long_108_results.mat'),'hq','archs','chosen','res','verdict','cfg','-v7');
fprintf('Code 108 finished.\n');

% =============================================================== helpers
function [S0,T] = msSeqs(segs,d,Htr)
S0 = []; T = [];
for q = 1:numel(segs)
    U = segs{q}; [r,n] = size(U); t = d:n-Htr; Sx = zeros(d*r,numel(t));
    for k = 0:d-1, Sx(k*r+(1:r),:) = U(:,t-k); end
    Tq = zeros(r,numel(t),Htr); for h = 1:Htr, Tq(:,:,h) = U(:,t+h); end
    S0 = [S0 Sx]; T = cat(2,T,Tq); %#ok<AGROW>
end
end

function [net,hist,ok] = trainMS(S0,T,r,cfg,seed,lrmax,arch)
rng(seed);
layers = archLayers(arch,cfg.d*r,r);
net = dlupdate(@double,dlnetwork(layers)); N = size(S0,2); nb = floor(N/cfg.batch); total = cfg.epochs*nb;
it = 0; avg = []; avgsq = []; hist = zeros(cfg.epochs,1); ok = true;
for ep = 1:cfg.epochs
    perm = randperm(N); el = 0;
    for b = 1:nb
        it = it+1; j = perm((b-1)*cfg.batch+(1:cfg.batch)); lr = oneCycle(it,total,lrmax);
        [loss,g] = dlfeval(@msLoss,net,dlarray(S0(:,j),"CB"),T(:,j,:),r,cfg.d,cfg.l2);
        lv = double(extractdata(loss)); if ~isfinite(lv), ok = false; return; end
        [net,avg,avgsq] = adamupdate(net,g,avg,avgsq,it,lr); el = el+lv/nb;
    end
    hist(ep) = el; if mod(ep,50) == 0, fprintf('    seed %d epoch %d loss %.4f\n',seed,ep,el); end
end
end

function [loss,g] = msLoss(net,S,T,r,d,l2)
e = 0; H = size(T,3);
for h = 1:H
    u = stripdims(S(1:r,:))+stripdims(forward(net,S)); th = T(:,:,h);
    e = e+mean(sqrt(sum((u-th).^2,1))./(sqrt(sum(th.^2,1))+1e-6));
    S = dlarray([u; stripdims(S(1:(d-1)*r,:))],"CB");
end
loss = e/H;
for q = 1:height(net.Learnables)
    if strcmp(net.Learnables.Parameter{q},'Weights'), loss = loss+0.5*l2*sum(net.Learnables.Value{q}.^2,'all'); end
end
g = dlgradient(loss,net.Learnables);
end

function lr = oneCycle(it,total,lmax)
w = round(0.3*total);
if it <= w, lr = lmax*(0.04+0.96*it/w); else, lr = max(lmax*0.5*(1+cos(pi*(it-w)/(total-w))),1e-6); end
end

function [rows,oq,no] = scoreRun(root,ir,B,s,M98,nets,nets1,m0,bs,mbar,cfg,dop,H) %#ok<INUSD>
origins = cfg.w+1:20:size(B,2)-H; no = numel(origins); K = 4; err = zeros(K,H,no); FE = zeros(H,no); PE = FE; PERS = FE;
for j = 1:no
    o = origins(j); Q = readQ(root,ir,s(o:o+H),dop); e = sum(Q.^2,1); X = B(:,o+(1:H));
    FE(:,j) = e(2:end); PE(:,j) = max(e(2:end)-sum(X.^2,1),0); PERS(:,j) = sum((Q(:,2:end)-Q(:,1)).^2,1);
    Fc = {forecastConf(M98.models,M98.R,M98.cf,B(:,o-M98.cf.d+1:o),H), nnForecast(nets,m0,bs,B(:,o-4:o),H), nnForecast(nets1,m0,bs,B(:,o-4:o),H)};
    for k = 1:K-1, err(k,:,j) = sum((Fc{k}-X).^2,1); end
    if mod(j,50) == 0, fprintf('  run %d origin %d of %d\n',ir,j,no); end
end
err(~isfinite(err)) = Inf; rows = zeros(K,numel(cfg.hz));
for i = 1:numel(cfg.hz)
    h = 1:cfg.hz(i); den = sum(FE(h,:),'all');
    for k = 1:K-1, rows(k,i) = sqrt((sum(err(k,h,:),'all')+sum(PE(h,:),'all'))/den); end
    rows(K,i) = sqrt(sum(PERS(h,:),'all')/den);
end
oq = zeros(K,no); for k = 1:K-1, oq(k,:) = sqrt((squeeze(sum(err(k,:,:),2))'+sum(PE,1))./sum(FE,1)); end
oq(K,:) = sqrt(sum(PERS,1)./sum(FE,1));
end

function Bx = projectRun(root,i,s,bas,dop)
Bx = zeros(bas.r,numel(s));
for first = 1:50:numel(s)
    cols = first:min(first+49,numel(s)); Q = readQ(root,i,s(cols),dop);
    F = fft(reshape(Q,256,256,2,[]),[],2)/sqrt(256);
    for t = 1:numel(bas.blocks)
        b = bas.blocks{t}; fb = reshape(F(:,b.f,:,:),512,[]);
        if b.real_mode, Bx(b.rows,cols) = b.U'*real(fb);
        else, c = b.U'*fb; Bx(b.rows,cols) = sqrt(2)*[real(c);imag(c)]; end
    end
end
assert(all(isfinite(Bx),'all'),'Projection not finite.');
end

function X = nnForecast(nets,m0,bs,Bw,H)
Uw = (Bw-m0)./bs; X = zeros(size(Bw,1),H);
for h = 1:H, u = Uw(:,end)+ensembleOut(nets,lagVec(Uw)); Uw = [Uw(:,2:end) u]; X(:,h) = m0+bs.*u; end
end
function P = liftC(net,X,c)
F = double(extractdata(forward(net,dlarray(X,"CB"))));
if c, P = [X; ones(1,size(X,2)); F]; else, P = [X; F]; end
end
function Xh = forecastConf(models,R,cf,Bw,H)
s0 = lagVec(R.enc(Bw)); U = 0;
for q = 1:numel(models)
    c = isfield(models{q},'const') && models{q}.const; p = liftC(models{q}.net,s0,c); Uq = zeros(R.nu,H);
    for h = 1:H, p = models{q}.K*p; Uq(:,h) = p(1:R.nu); end
    U = U+Uq/numel(models);
end
Xh = R.dec(U);
end
function v = ensembleOut(nets,x)
v = 0; dx = dlarray(x,"CB");
for s = 1:numel(nets), v = v+double(extractdata(forward(nets{s},dx))); end
v = v/numel(nets);
end
function v = lagVec(Uw), v = reshape(fliplr(Uw),[],1); end
function Q = readQ(root,i,ts,op)
Q = zeros(2*256*256,numel(ts));
for j = 1:numel(ts)
    s = diablo_restart('read',fullfile(root,sprintf('long_run_%d',i),sprintf('diablo.saved.%07d',ts(j))));
    Q(:,j) = [reshape(diablo_transform('inverse',s.u_hat,op),[],1); reshape(diablo_transform('inverse',s.w_hat,op),[],1)];
end
end

function layers = archLayers(arch,din,r)
out = fullyConnectedLayer(r,WeightsInitializer="zeros",BiasInitializer="zeros");
switch arch
    case 'base',      layers = [featureInputLayer(din,Normalization="none"); fullyConnectedLayer(256); tanhLayer; out];
    case 'wide',      layers = [featureInputLayer(din,Normalization="none"); fullyConnectedLayer(512); tanhLayer; out];
    case 'deep2',     layers = [featureInputLayer(din,Normalization="none"); fullyConnectedLayer(256); tanhLayer; fullyConnectedLayer(256); tanhLayer; out];
    case 'deep3gelu', layers = [featureInputLayer(din,Normalization="none"); fullyConnectedLayer(256); geluLayer; fullyConnectedLayer(256); geluLayer; fullyConnectedLayer(256); geluLayer; out];
end
end

function q = holdoutRatio(nets,m0,bs,B,origins,H)
e = 0; p = 0;
for o = origins
    X = B(:,o+1:o+H); Xh = nnForecast(nets,m0,bs,B(:,o-4:o),H); e = e+sum((Xh-X).^2,'all'); p = p+sum((B(:,o)-X).^2,'all');
end
q = sqrt(e/p);
end
