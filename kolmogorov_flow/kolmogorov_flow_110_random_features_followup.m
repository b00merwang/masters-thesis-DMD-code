% Code 110: random-feature EDMD follow-up — larger dictionaries, smaller scales, ridge-regularised K
% (PROTOCOL_110_random_features_followup.md). No training of any network.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_110'); if ~isfolder(out), mkdir(out); end
assert(~isfile(fullfile(out,'long_110_results.mat')),'Code 110 has already been run.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
M77 = load(fullfile(root,'long_77','long_77_models.mat'),'m0','bs'); M103 = load(fullfile(root,'long_103','long_103_models.mat'),'nets');
M98 = load(fullfile(root,'long_98','long_98_models.mat'),'models','R','cf');
cfg.sizes = [2000 5000 8000]; cfg.types = {'tanh','fourier'}; cfg.scales = [0.1 0.25 0.5]; cfg.lams = [1e-6 1e-4 1e-3 1e-2];
cfg.selSeeds = 1:2; cfg.seeds = 1:5; cfg.holdout = 1000; cfg.hz = [1 5 10 20]; cfg.w = 50; H = 20;
ri = find(L.cfg.ranks == 200); bas = L.bases{ri}; r = bas.r; B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2}; m0 = M77.m0; bs = M77.bs;
U1 = (B1-m0)./bs; U2 = (B2-m0)./bs; n2 = size(B2,2);

%% 1. Selection (type, scale, ridge) for each size on the run-2 holdout
hoOrig = (n2-cfg.holdout+1):20:(n2-H); sel = cell(numel(cfg.sizes),1); HQ = nan(numel(cfg.sizes),numel(cfg.types),numel(cfg.scales),numel(cfg.lams)); tic;
for iN = 1:numel(cfg.sizes)
    for it = 1:numel(cfg.types)
        for is = 1:numel(cfg.scales)
            GA = cell(numel(cfg.selSeeds),2); rfs = cell(numel(cfg.selSeeds),1);
            for q = 1:numel(cfg.selSeeds)
                rfs{q} = rfMake(cfg.types{it},cfg.scales(is),cfg.sizes(iN),r,cfg.selSeeds(q)); [GA{q,1},GA{q,2}] = rfGram({U1,U2(:,1:n2-cfg.holdout)},rfs{q});
            end
            for il = 1:numel(cfg.lams)
                Ms = arrayfun(@(q) rfSolve(GA{q,1},GA{q,2},cfg.lams(il),rfs{q},r),1:numel(cfg.selSeeds),'UniformOutput',false);
                HQ(iN,it,is,il) = holdoutRatio(Ms,m0,bs,B2,hoOrig,H);
            end
            clear GA;
        end
    end
    [~,ix] = min(reshape(HQ(iN,:,:,:),[],1)); [it,is,il] = ind2sub([numel(cfg.types) numel(cfg.scales) numel(cfg.lams)],ix);
    sel{iN} = {cfg.types{it},cfg.scales(is),cfg.lams(il)};
    fprintf('N = %5d: best holdout ratio %.4f with %s, scale %.2f, ridge %.0e (%.0f s)\n',cfg.sizes(iN),HQ(iN,it,is,il),sel{iN}{1},sel{iN}{2},sel{iN}{3},toc);
end
save(fullfile(out,'selection_110.mat'),'HQ','sel','cfg','-v7');

%% 2. Final fits on all of runs 1-2 (five seeds), scored on runs 3 and 4
FM = cell(numel(cfg.sizes),1);
for iN = 1:numel(cfg.sizes)
    FM{iN} = cell(1,numel(cfg.seeds));
    for q = 1:numel(cfg.seeds)
        rf = rfMake(sel{iN}{1},sel{iN}{2},cfg.sizes(iN),r,cfg.seeds(q)); [G,A] = rfGram({U1,U2},rf); FM{iN}{q} = rfSolve(G,A,sel{iN}{3},rf,r);
    end
    clear G A; fprintf('final fits N = %d done (%.0f s)\n',cfg.sizes(iN),toc);
end
fc = {@(B,o) forecastConf(M98.models,M98.R,M98.cf,B(:,o),H), @(B,o) nnForecast(M103.nets,m0,bs,B(:,o-4:o),H)};
for iN = 1:numel(cfg.sizes), fc{end+1} = @(B,o) m0+bs.*rfForecast(FM{iN},(B(:,o)-m0)./bs,H); end %#ok<SAGROW>
names = ["Learned dictionary, 20-step loss (Code 98)";"Snapshot NN, 20-step loss (Code 103)";"Random features, N = "+string(cfg.sizes');"Persistence"];
runs = {3,L.Bs{ri,3},L.steps{3}; 4,projectRun(root,4,L.steps{4},bas,dop),L.steps{4}}; res = struct();
for k = 1:2
    [rows,oq,no] = scoreAll(root,runs{k,1},runs{k,2},runs{k,3},fc,cfg,dop,H);
    tbl = addvars(array2table(rows,'VariableNames',"standard_Q_"+cfg.hz),names,'Before',1,'NewVariableNames','forecast');
    fprintf('\nRun %d (%d origins)\n',runs{k,1},no); disp(tbl);
    g = zeros(numel(cfg.sizes),2,3);
    for iN = 1:numel(cfg.sizes)
        for c2 = 1:2
            d = oq(2+iN,:)-oq(c2,:); rng(1); nb = ceil(no/5); bt = zeros(10000,1);
            for b = 1:10000, s0 = randi(no-4,nb,1); ix = reshape((s0+(0:4))',[],1); ix = ix(1:no); bt(b) = mean(d(ix))/mean(oq(c2,ix)); end
            g(iN,c2,:) = [(rows(2+iN,end)-rows(c2,end))/rows(c2,end), prctile(bt,[2.5 97.5])];
        end
        fprintf('Random N = %5d vs learned Koopman: %+.1f%% [%+.1f%%, %+.1f%%]; vs NN: %+.1f%% [%+.1f%%, %+.1f%%] (negative = random better)\n',cfg.sizes(iN),100*squeeze(g(iN,1,:)),100*squeeze(g(iN,2,:)));
    end
    res(k).table = tbl; res(k).g = g; writetable(tbl,fullfile(out,sprintf('run%d_table.csv',runs{k,1})));
end
gk = [squeeze(res(1).g(end,1,:))'; squeeze(res(2).g(end,1,:))'];
if all(gk(:,1) < -0.01) && all(gk(:,3) < 0), verdict = "random features (N = 8000) beat the learned 20-step Koopman model";
elseif all(gk(:,1) > 0.01) && all(gk(:,2) > 0), verdict = "learned 20-step Koopman model beats random features (N = 8000)";
else, verdict = "tie: random features (N = 8000) match the learned 20-step Koopman model"; end
fprintf('\nDecision (N = 8000 vs learned 20-step Koopman, runs 3 and 4): %s\n',verdict);
save(fullfile(out,'long_110_results.mat'),'HQ','sel','res','verdict','cfg','-v7');
fprintf('Code 110 finished.\n');

% =============================================================== helpers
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

function F = rfFeat(U,rf)
Z = rf.W*U+rf.b;
if strcmp(rf.type,'tanh'), F = tanh(Z); else, F = sqrt(2/size(rf.W,1))*cos(Z); end
end

function rf = rfMake(type,scale,N,r,seed)
rng(seed); rf.type = type; rf.W = scale*randn(N,r)/sqrt(r);
if strcmp(type,'tanh'), rf.b = scale*randn(N,1); else, rf.b = 2*pi*rand(N,1); end
end

function [G,A] = rfGram(segs,rf)
% G = Psi_X Psi_X', A = Psi_Y Psi_X' (one-step pairs, segments kept separate)
n = size(rf.W,1)+size(rf.W,2); G = zeros(n); A = zeros(n);
for q = 1:numel(segs)
    U = segs{q}; P = [U; rfFeat(U,rf)]; X = P(:,1:end-1); Y = P(:,2:end); G = G+X*X'; A = A+Y*X';
end
end

function M = rfSolve(G,A,lam,rf,r)
% ridge-regularised DMD least squares: K = A (G + lam*mean(diag(G)) I)^-1
M.rf = rf; M.r = r; M.K = single(A/(G+lam*mean(diag(G))*eye(size(G))));   % stored in single precision (8 GB RAM)
end

function U = rfForecast(Ms,u,H)
U = zeros(numel(u),H); ps = cellfun(@(m) [u; rfFeat(u,m.rf)],Ms,'UniformOutput',false);
for h = 1:H
    v = 0; for s = 1:numel(Ms), ps{s} = Ms{s}.K*ps{s}; v = v+ps{s}(1:Ms{s}.r); end
    U(:,h) = v/numel(Ms);
end
end

function U = learnedForecast(models,u,H)
U = zeros(numel(u),H); ps = cellfun(@(m) [u; double(extractdata(forward(m.net,dlarray(u,"CB"))))],models,'UniformOutput',false);
for h = 1:H
    v = 0; for s = 1:numel(models), ps{s} = models{s}.K*ps{s}; v = v+ps{s}(1:models{s}.r); end
    U(:,h) = v/numel(models);
end
end

function q = holdoutRatio(Ms,m0,bs,B,origins,H)
e = 0; p = 0;
for o = origins
    X = B(:,o+1:o+H); Xh = m0+bs.*rfForecast(Ms,(B(:,o)-m0)./bs,H); e = e+sum((Xh-X).^2,'all'); p = p+sum((B(:,o)-X).^2,'all');
end
q = sqrt(e/p);
end

function [rows,oq,no] = scoreAll(root,ir,B,s,fc,cfg,dop,H)
% fc: cell of forecast handles @(o) -> r x H; last row is persistence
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
