% Code 114: shift-equivariant random-feature DMD (PROTOCOL_114_equivariant_random_features.md).
% Random features made equivariant under z-translations; K block-diagonal per z-wavenumber (piDMD in lifted
% coordinates). No network training. Set SMOKE = true for the equivariance and timing checks only.
if ~exist('SMOKE','var'), SMOKE = false; end
clearvars -except SMOKE; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_114'); if ~isfolder(out), mkdir(out); end
if ~SMOKE, assert(~isfile(fullfile(out,'long_114_results.mat')),'Code 114 has already been run.'); end
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
ri = find(L.cfg.ranks == 200); bas = L.bases{ri}; r = bas.r; B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2}; n2 = size(B2,2);
cfg.sizes = [1000 2000 5000 10000 20000]; cfg.primaryN = 5000;
cfg.types = {'tanh','fourier'}; cfg.scales = [0.1 0.25 0.5]; cfg.eps = [0.1 0.3]; cfg.lams = [1e-6 1e-4 1e-3 1e-2];
cfg.selSeeds = 1:2; cfg.seeds = 1:5; cfg.holdout = 1000; cfg.hz = [1 5 10 20]; cfg.w = 50; H = 20;
S = eqStats({B1,B2},bas);       % normalisation from runs 1-2 (all statistics are shift-invariant)

if SMOKE
    %% Smoke test 1: equivariance. Shift a run-3 field in z, project, compare features and forecasts.
    s3 = L.steps{3}; Q = readQ(root,3,s3(400),dop); d = 37; phi = 2*pi*d/256;
    Qs = reshape(circshift(reshape(Q,256,256,2),d,2),[],1);
    x = projectQ(Q,bas); xs = projectQ(Qs,bas);
    E = eqMake('tanh',0.25,0.3,cfg.primaryN,S,1);
    [z,~] = eqLift(x,E,S,bas); [zs,~] = eqLift(xs,E,S,bas); err = 0;
    for k = 0:8, err = max(err,norm(zs{k+1}-exp(-1i*k*phi)*z{k+1})/norm(z{k+1})); end
    fprintf('smoke 1: max relative equivariance error of lifted coordinates %.2e (should be ~1e-14)\n',err);
    [G,A] = eqGram({B1(:,1:2000)},E,S,bas); M = eqSolve(G,A,1e-4,E);
    f1 = eqForecast({M},x,S,bas,H); f2 = eqForecast({M},xs,S,bas,H);
    fs = zeros(size(f1)); for h = 1:H, fs(:,h) = shiftCoef(f1(:,h),bas,phi); end
    fprintf('smoke 1: forecast of shifted state vs shifted forecast: relative difference %.2e\n',norm(f2-fs)/norm(f2));
    %% Smoke test 2: timing of one full Gram at the largest size
    tic; E = eqMake('fourier',0.25,0.1,max(cfg.sizes),S,1); [G,A] = eqGram({B1,B2},E,S,bas); fprintf('smoke 2: Gram at N = %d: %.0f s\n',max(cfg.sizes),toc);
    tic; M = eqSolve(G,A,1e-6,E); f = eqForecast({M},B2(:,end-100),S,bas,H); fprintf('smoke 2: solve + forecast %.1f s; finite %d; max |eig| %.6f\n',toc,all(isfinite(f),'all'),maxEig(M));
    fprintf('smoke 3: reference |r|/rms < eps fraction (runs 1-2): eps 0.1 -> %.3f, eps 0.3 -> %.3f\n',mean(S.refAbs < 0.1),mean(S.refAbs < 0.3));
    return
end

%% 1. Selection (type, scale, eps, ridge) for each size on the run-2 holdout (as Code 110, plus eps)
hoOrig = (n2-cfg.holdout+1):20:(n2-H); sel = cell(numel(cfg.sizes),1);
HQ = nan(numel(cfg.sizes),numel(cfg.types),numel(cfg.scales),numel(cfg.eps),numel(cfg.lams)); tic;
for iN = 1:numel(cfg.sizes)
    for it = 1:numel(cfg.types), for is = 1:numel(cfg.scales), for ie = 1:numel(cfg.eps)
        GA = cell(numel(cfg.selSeeds),2); Es = cell(numel(cfg.selSeeds),1);
        for q = 1:numel(cfg.selSeeds)
            Es{q} = eqMake(cfg.types{it},cfg.scales(is),cfg.eps(ie),cfg.sizes(iN),S,cfg.selSeeds(q));
            [GA{q,1},GA{q,2}] = eqGram({B1,B2(:,1:n2-cfg.holdout)},Es{q},S,bas);
        end
        for il = 1:numel(cfg.lams)
            Ms = arrayfun(@(q) eqSolve(GA{q,1},GA{q,2},cfg.lams(il),Es{q}),1:numel(cfg.selSeeds),'UniformOutput',false);
            HQ(iN,it,is,ie,il) = holdoutRatio(@(x) eqForecast(Ms,x,S,bas,H),B2,hoOrig,H);
        end
    end, end, end
    [~,ix] = min(reshape(HQ(iN,:,:,:,:),[],1)); [it,is,ie,il] = ind2sub([numel(cfg.types) numel(cfg.scales) numel(cfg.eps) numel(cfg.lams)],ix);
    sel{iN} = {cfg.types{it},cfg.scales(is),cfg.eps(ie),cfg.lams(il)};
    fprintf('N = %5d: best holdout ratio %.4f with %s, scale %.2f, eps %.1f, ridge %.0e (%.0f s)\n',cfg.sizes(iN),HQ(iN,it,is,ie,il),sel{iN}{:},toc);
end
save(fullfile(out,'selection_114.mat'),'HQ','sel','cfg','-v7');

%% 2. Final fits on all of runs 1-2 (five seeds)
FM = cell(numel(cfg.sizes),1);
for iN = 1:numel(cfg.sizes)
    FM{iN} = cell(1,numel(cfg.seeds));
    for q = 1:numel(cfg.seeds)
        E = eqMake(sel{iN}{1},sel{iN}{2},sel{iN}{3},cfg.sizes(iN),S,cfg.seeds(q)); [G,A] = eqGram({B1,B2},E,S,bas); FM{iN}{q} = eqSolve(G,A,sel{iN}{4},E);
    end
    fprintf('final fits N = %d done; max |eig| over seeds %.6f (%.0f s)\n',cfg.sizes(iN),max(cellfun(@maxEig,FM{iN})),toc);
end
iP = find(cfg.sizes == cfg.primaryN);
% Ablation: the same equivariant features (primary N, selected settings) with one unconstrained real K
FA = cell(1,numel(cfg.seeds));
for q = 1:numel(cfg.seeds)
    E = eqMake(sel{iP}{1},sel{iP}{2},sel{iP}{3},cfg.primaryN,S,cfg.seeds(q)); FA{q} = fullFit({B1,B2},E,S,bas,sel{iP}{4});
end
% Reference: Code 110's random features, N = 5000, its selected setting (fourier, 0.25, ridge 1e-6), refitted in double
M77 = load(fullfile(root,'long_77','long_77_models.mat'),'m0','bs'); m0 = M77.m0; bs = M77.bs;
RF = cell(1,5); for q = 1:5, rf = rfMake('fourier',0.25,5000,r,q); [G,A] = rfGram({(B1-m0)./bs,(B2-m0)./bs},rf); RF{q}.rf = rf; RF{q}.r = r; RF{q}.K = A/(G+1e-6*mean(diag(G))*eye(size(G))); end
clear G A; fprintf('ablation and reference fits done (%.0f s)\n',toc);

%% 3. Scoring: runs 3 and 4 (primary), runs 6 and 7 (fresh, never read before)
M98 = load(fullfile(root,'long_98','long_98_models.mat'),'models','R','cf'); M103 = load(fullfile(root,'long_103','long_103_models.mat'),'nets');
fc = {@(B,o) forecastConf(M98.models,M98.R,M98.cf,B(:,o),H), @(B,o) nnForecast(M103.nets,m0,bs,B(:,o-4:o),H), ...
      @(B,o) m0+bs.*rfForecast(RF,(B(:,o)-m0)./bs,H), @(B,o) fullForecast(FA,B(:,o),S,bas,H)};
for iN = 1:numel(cfg.sizes), fc{end+1} = @(B,o) eqForecast(FM{iN},B(:,o),S,bas,H); end %#ok<SAGROW>
names = ["Learned dictionary, 20-step loss (Code 98)";"Snapshot NN, 20-step loss (Code 103)";"Random features, N = 5000 (Code 110 setting, double)"; ...
         "Equivariant features, N = 5000, unconstrained K (ablation)";"Equivariant features, block-diagonal K, N = "+string(cfg.sizes');"Persistence"];
iE = 4+iP; ref = 3;
runList = {3,L.Bs{ri,3},L.steps{3}; 4,projectRun(root,4,L.steps{4},bas,dop),L.steps{4}};
for ir = [6 7]
    dd = dir(fullfile(root,sprintf('long_run_%d',ir),'diablo.saved.*')); st = sort(cellfun(@(s) str2double(s(end-6:end)),{dd.name})); st = st(251:end);
    runList(end+1,:) = {ir,projectRun(root,ir,st,bas,dop),st}; %#ok<SAGROW>
end
res = struct(); OQ = cell(size(runList,1),1);
for k = 1:size(runList,1)
    [rows,oq,no] = scoreAll(root,runList{k,1},runList{k,2},runList{k,3},fc,cfg,dop,H); OQ{k} = oq;
    tbl = addvars(array2table(rows,'VariableNames',"standard_Q_"+cfg.hz),names,'Before',1,'NewVariableNames','forecast');
    fprintf('\nRun %d (%d origins)\n',runList{k,1},no); disp(tbl);
    res(k).run = runList{k,1}; res(k).table = tbl; res(k).no = no; writetable(tbl,fullfile(out,sprintf('run%d_table.csv',runList{k,1})));
    res(k).gRef = bootGain(oq(iE,:),oq(ref,:)); res(k).gKoop = bootGain(oq(iE,:),oq(1,:)); res(k).gNN = bootGain(oq(iE,:),oq(2,:)); res(k).gAbl = bootGain(oq(iE,:),oq(4,:));
    fprintf('Equivariant N = 5000 vs random N = 5000: %+.1f%% [%+.1f, %+.1f]; vs learned Koopman %+.1f%% [%+.1f, %+.1f]; vs NN %+.1f%% [%+.1f, %+.1f]; vs unconstrained K %+.1f%% [%+.1f, %+.1f] (negative = equivariant better)\n', ...
        100*res(k).gRef,100*res(k).gKoop,100*res(k).gNN,100*res(k).gAbl);
end
% Fresh runs 6 and 7 pooled
oq67 = [OQ{3} OQ{4}]; g67 = [bootGain(oq67(iE,:),oq67(ref,:)); bootGain(oq67(iE,:),oq67(1,:)); bootGain(oq67(iE,:),oq67(2,:))];
fprintf('\nRuns 6+7 pooled (%d origins): vs random %+.1f%% [%+.1f, %+.1f]; vs learned Koopman %+.1f%% [%+.1f, %+.1f]; vs NN %+.1f%% [%+.1f, %+.1f]\n',size(oq67,2),100*g67');
gk = [res(1).gRef; res(2).gRef];
if all(gk(:,1) < -0.01) && all(gk(:,3) < 0), verdict = "equivariant features (N = 5000) beat random features (N = 5000)";
elseif all(gk(:,1) > 0.01) && all(gk(:,2) > 0), verdict = "random features (N = 5000) beat equivariant features (N = 5000)";
else, verdict = "tie: equivariant features (N = 5000) match random features (N = 5000)"; end
fprintf('\nDecision (primary, runs 3 and 4): %s\n',verdict);
nPar = cellfun(@(M) sum(cellfun(@numel,M.K))*2,FM{iP}(1)); fprintf('Operator size at N = 5000: block-diagonal %d real parameters vs %d unconstrained\n',nPar,(r+cfg.primaryN)^2);
save(fullfile(out,'long_114_results.mat'),'HQ','sel','res','OQ','g67','verdict','cfg','names','-v7');
fprintf('Code 114 finished.\n');

% =============================================================== equivariant features
function S = eqStats(segs,bas)
% Shift-invariant normalisation: mean/std of the k = 0 block; rms per complex coefficient for k >= 1;
% the reference is the leading k = 1 coefficient; aligned-state mean/std are computed in eqMake per eps.
B = [segs{:}]; S.blocks = bas.blocks; c = toComplex(B,bas);
S.mu0 = mean(c{1},2); S.sd0 = std(c{1},0,2);
for k = 1:8, S.rms{k} = sqrt(mean(abs(c{k+1}).^2,2)); end
S.refAbs = abs(c{2}(1,:))/S.rms{1}(1); S.B = B;
end

function c = toComplex(B,bas)
% c{k+1}: z-wavenumber k (k = 0 real, k >= 1 complex, a = (re + i im)/sqrt(2) as in fitPairs)
c = cell(1,9);
for j = 1:numel(bas.blocks)
    b = bas.blocks{j}; k = b.f-1; m = b.m;
    if b.real_mode, c{k+1} = B(b.rows,:); else, c{k+1} = (B(b.rows(1:m),:)+1i*B(b.rows(m+1:end),:))/sqrt(2); end
end
end

function B = fromComplex(c,bas,T)
B = zeros(bas.r,T);
for j = 1:numel(bas.blocks)
    b = bas.blocks{j}; k = b.f-1;
    if b.real_mode, B(b.rows,:) = real(c{k+1}); else, B(b.rows,:) = sqrt(2)*[real(c{k+1}); imag(c{k+1})]; end
end
end

function [hat,p,u] = invariants(B,S,bas,ep)
% scaled coordinates hat{k+1}, phase factor p = r/sqrt(|r|^2+eps^2) (charge 1), aligned state u (invariant)
c = toComplex(B,bas); hat = cell(1,9); hat{1} = (c{1}-S.mu0)./S.sd0;
for k = 1:8, hat{k+1} = c{k+1}./S.rms{k}; end
rr = hat{2}(1,:); p = rr./sqrt(abs(rr).^2+ep^2); u = hat{1};
for k = 1:8, al = hat{k+1}.*conj(p).^k; u = [u; real(al); imag(al)]; end %#ok<AGROW>
end

function E = eqMake(type,scale,ep,N,S,seed)
% Feature budget N real dimensions: charge 0 gets N*14/200 real features; charge k >= 1 gets N*rows_k/400 complex features
rng(seed); E.type = type; E.ep = ep; E.N = N; [~,~,u] = invariants(S.B,S,struct('blocks',{S.blocks},'r',200),ep);
E.umu = mean(u,2); E.usd = std(u,0,2); E.usd(E.usd < 1e-12) = 1;   % Im of the aligned reference is ~0: unit scale
rows = zeros(1,9); for j = 1:numel(S.blocks), rows(S.blocks{j}.f) = numel(S.blocks{j}.rows); end
nf = [round(N*rows(1)/200), round(N*rows(2:9)/400)]; E.nf = nf; nu = numel(E.umu);
for k = 0:8
    E.W{k+1} = scale*randn(nf(k+1),nu)/sqrt(nu);
    if strcmp(type,'tanh'), E.b{k+1} = scale*randn(nf(k+1),1); else, E.b{k+1} = 2*pi*rand(nf(k+1),1); end
end
end

function [z,hat] = eqLift(B,E,S,bas)
% lifted coordinates per charge: z{1} = [hat0; g] (real), z{k+1} = [hat_k; p^k .* sigma_k] (complex)
[hat,p,u] = invariants(B,S,bas,E.ep); u = (u-E.umu)./E.usd; z = cell(1,9);
for k = 0:8
    Zs = E.W{k+1}*u+E.b{k+1};
    if strcmp(E.type,'tanh'), sg = tanh(Zs); else, sg = sqrt(2/E.N)*cos(Zs); end
    if k == 0, z{1} = [hat{1}; sg]; else, z{k+1} = [hat{k+1}; (p.^k).*sg]; end
end
end

function [G,A] = eqGram(segs,E,S,bas)
G = cell(1,9); A = cell(1,9);
for q = 1:numel(segs)
    B = segs{q}; T = size(B,2);
    for c0 = 1:2000:T-1
        idx = c0:min(c0+2000,T); z = eqLift(B(:,idx),E,S,bas);
        for k = 1:9
            X = z{k}(:,1:end-1); Y = z{k}(:,2:end);
            if isempty(G{k}), G{k} = X*X'; A{k} = Y*X'; else, G{k} = G{k}+X*X'; A{k} = A{k}+Y*X'; end
        end
    end
end
end

function M = eqSolve(G,A,lam,E)
M.E = E; M.K = cell(1,9);
for k = 1:9, n = size(G{k},1); M.K{k} = A{k}/(G{k}+lam*mean(real(diag(G{k})))*eye(n)); end
end

function F = eqForecast(Ms,x,S,bas,H)
% matrix-power forecast per block; average over seeds; returns real POD coefficients (r x H)
F = 0;
for s = 1:numel(Ms)
    [z,~] = eqLift(x,Ms{s}.E,S,bas); C = cell(H,9); m = cellfun(@(b) b.m,bas.blocks);
    for k = 1:9
        zk = z{k};
        for h = 1:H, zk = Ms{s}.K{k}*zk; C{h,k} = zk(1:m(k)); end
    end
    Fs = zeros(bas.r,H);
    for h = 1:H
        c = cell(1,9); c{1} = C{h,1}.*S.sd0+S.mu0; for k = 1:8, c{k+1} = C{h,k+1}.*S.rms{k}; end
        Fs(:,h) = fromComplex(c,bas,1);
    end
    F = F+Fs/numel(Ms);
end
end

function e = maxEig(M), e = max(cellfun(@(K) max(abs(eig(K))),M.K)); end

function x2 = shiftCoef(x,bas,phi)
c = toComplex(x,bas); for k = 1:8, c{k+1} = c{k+1}*exp(-1i*k*phi); end; x2 = fromComplex(c,bas,1);
end

% ---- ablation: same equivariant features, one unconstrained real K
function P = realStack(z)
P = real(z{1}); for k = 2:9, P = [P; real(z{k}); imag(z{k})]; end %#ok<AGROW>
end
function M = fullFit(segs,E,S,bas,lam)
n = []; G = 0; A = 0;
for q = 1:numel(segs)
    B = segs{q}; T = size(B,2);
    for c0 = 1:2000:T-1
        idx = c0:min(c0+2000,T); P = realStack(eqLift(B(:,idx),E,S,bas)); X = P(:,1:end-1); Y = P(:,2:end); G = G+X*X'; A = A+Y*X'; n = size(P,1);
    end
end
M.E = E; M.K = A/(G+lam*mean(diag(G))*eye(n));
end
function F = fullForecast(Ms,x,S,bas,H)
F = 0; m = cellfun(@(b) b.m,bas.blocks);
for s = 1:numel(Ms)
    z = eqLift(x,Ms{s}.E,S,bas); sz = [size(z{1},1), cellfun(@(v) size(v,1),z(2:9))]; P = realStack(z); Fs = zeros(bas.r,H);
    for h = 1:H
        P = Ms{s}.K*P; c = cell(1,9); c{1} = P(1:m(1)).*S.sd0+S.mu0; off = sz(1);
        for k = 1:8, re = P(off+(1:m(k+1))); im = P(off+sz(k+1)+(1:m(k+1))); c{k+1} = (re+1i*im).*S.rms{k}; off = off+2*sz(k+1); end
        Fs(:,h) = fromComplex(c,bas,1);
    end
    F = F+Fs/numel(Ms);
end
end

% =============================================================== shared with Code 110
function g = bootGain(a,b)
% relative change of mean per-origin 20-step error, a vs b, block bootstrap (blocks of 5 origins), as Code 110
no = numel(a); d = a-b; rng(1); nb = ceil(no/5); bt = zeros(10000,1);
for t = 1:10000, s0 = randi(no-4,nb,1); ix = reshape((s0+(0:4))',[],1); ix = ix(1:no); bt(t) = mean(d(ix))/mean(b(ix)); end
g = [mean(d)/mean(b), prctile(bt,[2.5 97.5])];
end

function q = holdoutRatio(f,B,origins,H)
e = 0; p = 0;
for o = origins, X = B(:,o+1:o+H); Xh = f(B(:,o)); e = e+sum((Xh-X).^2,'all'); p = p+sum((B(:,o)-X).^2,'all'); end
q = sqrt(e/p);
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
for first = 1:50:numel(s)
    cols = first:min(first+49,numel(s)); Bx(:,cols) = projectQ(readQ(root,i,s(cols),dop),bas);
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
for q = 1:numel(segs)
    U = segs{q}; P = [U; rfFeat(U,rf)]; X = P(:,1:end-1); Y = P(:,2:end); G = G+X*X'; A = A+Y*X';
end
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
