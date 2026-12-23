% Code 115: larger learned Koopman dictionaries (PROTOCOL_115_larger_learned_dictionary.md, committed before the run).
% Code 98's chosen configuration (20-step loss, 4x200 GELU network, 300 epochs, Adam one-cycle) with more learned features.
% Nothing else changes and nothing is tuned. Set SMOKE = true to time two epochs per size only.
if ~exist('SMOKE','var'), SMOKE = false; end
clearvars -except SMOKE; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_115'); if ~isfolder(out), mkdir(out); end
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
M98 = load(fullfile(root,'long_98','long_98_models.mat'),'models','R','cf'); C98 = load(fullfile(root,'long_98','long_98_search.mat'),'cfg');
ri = find(L.cfg.ranks == 200); r = L.bases{ri}.r; B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2}; B3 = L.Bs{ri,3};
cfg = C98.cfg; cfg.sizes = 1000; cfg.seeds_final = 1:5; cfg.w = 50; cfg.hz = [1 5 10 20]; H = 20;
cf = M98.cf; assert(cf.multistep == 1 && cf.dmd == 0 && cf.const == 0 && cf.d == 1,'Unexpected Code 98 configuration.');
fprintf('Code 98 configuration: %s, hidden %s, epochs %d, batch %d, lr %.0e\n',cf.name,mat2str(cfg.hidden),cfg.epochs,cfg.batch,cfg.lr_max);

if SMOKE
    for nfeat = cfg.sizes
        c = cfg; c.nfeat = nfeat; c.epochs = 2; tic; [m,~] = trainConf(cf,{B1,B2},[],c,1); t = toc;
        fprintf('smoke: %d features, 2 epochs in %.0f s -> about %.1f h per seed at %d epochs; K size %d; finite %d\n', ...
            nfeat,t,t/2*cfg.epochs/3600,cfg.epochs,size(m{1}.K,1),all(isfinite(m{1}.K),'all'));
    end
    return
end

%% 1. Train (checkpoint after every seed, so an interrupted run resumes)
for nfeat = cfg.sizes
    for s = cfg.seeds_final
        fn = fullfile(out,sprintf('model_%d_seed%d.mat',nfeat,s));
        if isfile(fn), fprintf('found %s, skipping\n',fn); continue, end
        c = cfg; c.nfeat = nfeat; tic; [m,R] = trainConf(cf,{B1,B2},[],c,s); model = m{1}; %#ok<NASGU>
        save(fn,'model','R','nfeat','s','-v7'); fprintf('trained %d features, seed %d in %.1f h\n',nfeat,s,toc/3600);
    end
end
FM = cell(1,numel(cfg.sizes)); R = []; assert(~isfile(fullfile(out,'long_115_results.mat')),'Code 115 has already been scored.');
for i = 1:numel(cfg.sizes)
    FM{i} = cell(numel(cfg.seeds_final),1);
    for s = cfg.seeds_final, T = load(fullfile(out,sprintf('model_%d_seed%d.mat',cfg.sizes(i),s)),'model','R'); FM{i}{s} = T.model; R = T.R; end
    fprintf('%d features: max |eig(K)| over seeds %.6f\n',cfg.sizes(i),max(cellfun(@(m) max(abs(eig(m.K))),FM{i})));
end

%% 2. Comparators: random features (Code 110 settings, double precision), learned 200 (Code 98), snapshot NN (Code 103)
M77 = load(fullfile(root,'long_77','long_77_models.mat'),'m0','bs'); m0 = M77.m0; bs = M77.bs; M103 = load(fullfile(root,'long_103','long_103_models.mat'),'nets');
U1 = (B1-m0)./bs; U2 = (B2-m0)./bs; RF5 = cell(1,5); RF1 = cell(1,5);
for q = 1:5
    rf = rfMake('fourier',0.25,5000,r,q); [G,A] = rfGram({U1,U2},rf); RF5{q} = struct('rf',rf,'r',r,'K',A/(G+1e-6*mean(diag(G))*eye(size(G))));
    rf = rfMake('fourier',0.5,1000,r,q); [G,A] = rfGram({U1,U2},rf); RF1{q} = struct('rf',rf,'r',r,'K',A*pinv(G));   % Code 109 setting (pinv)
end
clear G A;
fc = {@(B,o) forecastConf(FM{1},R,cf,B(:,o),H), @(B,o) forecastConf(M98.models,M98.R,M98.cf,B(:,o),H), ...
      @(B,o) m0+bs.*rfForecast(RF5,(B(:,o)-m0)./bs,H), @(B,o) m0+bs.*rfForecast(RF1,(B(:,o)-m0)./bs,H), @(B,o) nnForecast(M103.nets,m0,bs,B(:,o-4:o),H)};
names = ["Learned, 1000 features (20-step loss)";"Learned, 200 features (Code 98)";"Random features, N = 5000 (Code 110)"; ...
         "Random features, N = 1000 (Code 109 setting)";"Snapshot NN, 20-step loss (Code 103)";"Persistence"];

%% 3. Runs 3 and 4
runList = {3,B3,L.steps{3}; 4,projectRun(root,4,L.steps{4},L.bases{ri},dop),L.steps{4}}; res = struct(); OQ = cell(2,1);
for k = 1:2
    [rows,oq,no] = scoreAll(root,runList{k,1},runList{k,2},runList{k,3},fc,cfg,dop,H); OQ{k} = oq;
    tbl = addvars(array2table(rows,'VariableNames',"standard_Q_"+cfg.hz),names,'Before',1,'NewVariableNames','forecast');
    fprintf('\nRun %d (%d origins)\n',runList{k,1},no); disp(tbl); writetable(tbl,fullfile(out,sprintf('run%d_table.csv',runList{k,1})));
    res(k).run = runList{k,1}; res(k).table = tbl;
    res(k).gRF5 = bootGain(oq(1,:),oq(3,:)); res(k).gRF1 = bootGain(oq(1,:),oq(4,:)); res(k).g200 = bootGain(oq(1,:),oq(2,:)); res(k).gNN = bootGain(oq(1,:),oq(5,:));
    fprintf(['learned 1000 vs random 5000 %+.1f%% [%+.1f, %+.1f]; vs random 1000 %+.1f%% [%+.1f, %+.1f];\n' ...
             'vs learned 200 %+.1f%% [%+.1f, %+.1f]; vs NN %+.1f%% [%+.1f, %+.1f] (negative = learned 1000 better)\n'], ...
        100*res(k).gRF5,100*res(k).gRF1,100*res(k).g200,100*res(k).gNN);
end
gk = [res(1).gRF5; res(2).gRF5];
if all(gk(:,1) < -0.01) && all(gk(:,3) < 0), verdict = "learned (1000 features) beats random (N = 5000)";
elseif all(gk(:,1) > 0.01) && all(gk(:,2) > 0), verdict = "random (N = 5000) beats learned (1000 features)";
else, verdict = "tie: learned (1000 features) matches random (N = 5000)"; end
fprintf('\nDecision (primary, runs 3 and 4): %s\n',verdict);
save(fullfile(out,'long_115_results.mat'),'res','OQ','verdict','cfg','names','-v7'); fprintf('Code 115 finished.\n');

% =============================================================== training (as Code 98)
function R = makeRep(segs,~,~)
Y = [segs{:}]; m = mean(Y,2); s = std(Y,0,2); R.enc = @(X) (X-m)./s; R.nu = numel(m); R.dec = @(U) m+s.*U;
end

function [Sall,nextOK,msOK] = stateSeq(segs,R,d,Htr)
Sall = []; nextOK = []; msOK = [];
for q = 1:numel(segs)
    U = R.enc(segs{q}); n = size(U,2); m = n-d+1; S = zeros(d*R.nu,m);
    for k = 0:d-1, S(k*R.nu+(1:R.nu),:) = U(:,(d-k):(n-k)); end
    Sall = [Sall S]; nextOK = [nextOK true(1,m-1) false]; msOK = [msOK true(1,max(m-Htr,0)) false(1,min(Htr,m))]; %#ok<AGROW>
end
end

function [models,R] = trainConf(cf,segs,basis,cfg,seeds)
R = makeRep(segs,cf,basis); [Sall,nextOK,msOK] = stateSeq(segs,R,cf.d,cfg.Htr); ns = size(Sall,1);
if cf.multistep, idx = find(msOK); else, idx = find(nextOK); end
models = cell(numel(seeds),1);
for q = 1:numel(seeds)
    rng(seeds(q)); layers = featureInputLayer(ns,Normalization="none");
    for w = cfg.hidden, layers = [layers; fullyConnectedLayer(w); geluLayer]; end %#ok<AGROW>
    net = dlupdate(@double,dlnetwork([layers; fullyConnectedLayer(cfg.nfeat)]));
    nb = floor(numel(idx)/cfg.batch); total = cfg.epochs*nb; it = 0; avg = []; avgsq = [];
    for ep = 1:cfg.epochs
        perm = idx(randperm(numel(idx)));
        for b = 1:nb
            it = it+1; j = perm((b-1)*cfg.batch+(1:cfg.batch)); lr = oneCycle(it,total,cfg.lr_max);
            T = []; if cf.multistep, T = zeros(R.nu,numel(j),cfg.Htr); for h = 1:cfg.Htr, T(:,:,h) = Sall(1:R.nu,j+h); end, end
            [loss,g] = dlfeval(@kLoss,net,dlarray(Sall(:,j),"CB"),dlarray(Sall(:,j+1),"CB"),T,cf,R.nu,ns,cfg);
            [net,avg,avgsq] = adamupdate(net,g,avg,avgsq,it,lr);
        end
        if mod(ep,50) == 0, fprintf('  %d features seed %d epoch %d loss %.4f\n',cfg.nfeat,seeds(q),ep,double(extractdata(loss))); end
    end
    j = find(nextOK); PX = liftC(net,Sall(:,j),cf.const); PY = liftC(net,Sall(:,j+1),cf.const);
    models{q} = struct('net',net,'K',PY*pinv(PX),'const',cf.const);
end
end

function [loss,g] = kLoss(net,X,Y,T,cf,nu,ns,cfg)
FX = stripdims(forward(net,X)); FY = stripdims(forward(net,Y)); X = stripdims(X); Y = stripdims(Y); nb = size(X,2);
if cf.const, PX = [X; ones(1,nb); FX]; PY = [Y; ones(1,nb); FY]; else, PX = [X; FX]; PY = [Y; FY]; end
K = PY*pinv(PX); P1 = K*PX; nfx = size(FX,1);
if cf.multistep
    Zs = PX; e1 = 0;
    for h = 1:size(T,3), Zs = K*Zs; Th = T(:,:,h); e1 = e1+mean(sqrt(sum((Th-Zs(1:nu,:)).^2,1))./(sqrt(sum(Th.^2,1))+1e-6)); end
    e1 = e1/size(T,3);
else
    e1 = mean(sqrt(sum((Y-P1(1:ns,:)).^2,1))./(sqrt(sum(Y.^2,1))+1e-6));
end
e2 = mean(sqrt(sum((FY-P1(end-nfx+1:end,:)).^2,1))./(sqrt(sum(FY.^2,1))+1e-6));
loss = e1+cfg.lambda*e2;
for q = 1:height(net.Learnables)
    if strcmp(net.Learnables.Parameter{q},'Weights'), loss = loss+0.5*cfg.wd*sum(net.Learnables.Value{q}.^2,'all'); end
end
g = dlgradient(loss,net.Learnables);
end

function lr = oneCycle(it,total,lmax)
w = round(0.3*total);
if it <= w, lr = lmax*(0.04+0.96*it/w); else, lr = max(lmax*0.5*(1+cos(pi*(it-w)/(total-w))),1e-6); end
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

% =============================================================== scoring (as Codes 110 and 114)
function g = bootGain(a,b)
no = numel(a); d = a-b; rng(1); nb = ceil(no/5); bt = zeros(10000,1);
for t = 1:10000, s0 = randi(no-4,nb,1); ix = reshape((s0+(0:4))',[],1); ix = ix(1:no); bt(t) = mean(d(ix))/mean(b(ix)); end
g = [mean(d)/mean(b), prctile(bt,[2.5 97.5])];
end

function x = projectQ(Q,bas)
F = fft(reshape(Q,256,256,2,[]),[],2)/sqrt(256); x = zeros(bas.r,size(Q,2));
for t = 1:numel(bas.blocks)
    b = bas.blocks{t}; fb = reshape(F(:,b.f,:,:),512,[]);
    if b.real_mode, x(b.rows,:) = b.U'*real(fb); else, c = b.U'*fb; x(b.rows,:) = sqrt(2)*[real(c);imag(c)]; end
end
end

function Bx = projectRun(root,i,s,bas,dop)
Bx = zeros(bas.r,numel(s));
for first = 1:50:numel(s), cols = first:min(first+49,numel(s)); Bx(:,cols) = projectQ(readQ(root,i,s(cols),dop),bas); end
assert(all(isfinite(Bx),'all'),'Projection not finite.');
end

function X = nnForecast(nets,m0,bs,Bw,H)
Uw = (Bw-m0)./bs; X = zeros(size(Bw,1),H);
for h = 1:H, u = Uw(:,end)+ensembleOut(nets,lagVec(Uw)); Uw = [Uw(:,2:end) u]; X(:,h) = m0+bs.*u; end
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

function F = rfFeat(U,rf)
Z = rf.W*U+rf.b;
if strcmp(rf.type,'tanh'), F = tanh(Z); else, F = sqrt(2/size(rf.W,1))*cos(Z); end
end

function rf = rfMake(type,scale,N,r,seed)
rng(seed); rf.type = type; rf.W = scale*randn(N,r)/sqrt(r);
if strcmp(type,'tanh'), rf.b = scale*randn(N,1); else, rf.b = 2*pi*rand(N,1); end
end

function [G,A] = rfGram(segs,rf)
n = size(rf.W,1)+size(rf.W,2); G = zeros(n); A = zeros(n);
for q = 1:numel(segs), U = segs{q}; P = [U; rfFeat(U,rf)]; X = P(:,1:end-1); Y = P(:,2:end); G = G+X*X'; A = A+Y*X'; end
end

function U = rfForecast(Ms,u,H)
U = zeros(numel(u),H); ps = cellfun(@(m) [u; rfFeat(u,m.rf)],Ms,'UniformOutput',false);
for h = 1:H
    v = 0; for s = 1:numel(Ms), ps{s} = Ms{s}.K*ps{s}; v = v+ps{s}(1:Ms{s}.r); end
    U(:,h) = v/numel(Ms);
end
end

function [rows,oq,no] = scoreAll(root,ir,B,s,fc,cfg,dop,H)
origins = cfg.w+1:20:size(B,2)-H; no = numel(origins); K = numel(fc)+1; err = zeros(K,H,no); FE = zeros(H,no); PE = FE; PERS = FE;
for j = 1:no
    o = origins(j); Q = readQ(root,ir,s(o:o+H),dop); e = sum(Q.^2,1); X = B(:,o+(1:H));
    FE(:,j) = e(2:end); PE(:,j) = max(e(2:end)-sum(X.^2,1),0); PERS(:,j) = sum((Q(:,2:end)-Q(:,1)).^2,1);
    for k = 1:K-1, err(k,:,j) = sum((fc{k}(B,o)-X).^2,1); end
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
