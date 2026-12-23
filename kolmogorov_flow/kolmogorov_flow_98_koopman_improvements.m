% Code 98: improving the linear Koopman model (PROTOCOL_98_koopman_improvements.md, committed before the run).
% Selection on the held-out end of run 2; check on run 3; run 4 is not read.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_98'); if ~isfolder(out), mkdir(out); end
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
M77 = load(fullfile(root,'long_77','long_77_models.mat'),'final','cfg','m0','bs'); M90 = load(fullfile(root,'long_90','long_90_models.mat'),'models');
cfg.hz = [1 5 10 20]; H = 20; cfg.holdout = 1000; cfg.nfeat = 200; cfg.hidden = [200 200 200 200]; cfg.lambda = 1; cfg.wd = 1e-6;
cfg.lr_max = 1e-3; cfg.batch = 5000; cfg.epochs = 300; cfg.Htr = 20; cfg.seeds_sel = 1:3; cfg.seeds_final = 1:5;
ri = find(L.cfg.ranks == 200); C = makeC(L.bases{ri}); B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2}; B3 = L.Bs{ri,3}; n2 = size(B2,2)-cfg.holdout;

%% Training-only DMD basis and 100-mode selection (as Codes 86/88)
A = decode(C,fitPairs(C,[B1(:,1:end-1) B2(:,1:n2-1)],[B1(:,2:end) B2(:,2:n2)])); [V,Lm] = eig(A); ev = diag(Lm); W = []; lam = [];
for i = 1:numel(ev)
    if abs(imag(ev(i))) < 1e-12, W = [W real(V(:,i))]; lam = [lam; ev(i)]; %#ok<AGROW>
    elseif imag(ev(i)) > 0, W = [W real(V(:,i)) imag(V(:,i))]; lam = [lam; ev(i); conj(ev(i))]; %#ok<AGROW>
    end
end
Winv = inv(W); Z = Winv*[B1 B2(:,1:n2)]; score = mean(Z.^2,2).*abs(lam).^40; units = {}; i = 1;
while i <= numel(lam)
    if abs(imag(lam(i))) > 1e-12, units{end+1} = [i i+1]; i = i+2; else, units{end+1} = i; i = i+1; end %#ok<AGROW>
end
[~,io] = sort(cellfun(@(u) sum(score(u)),units),'descend'); S100 = [];
for u = io, if numel(S100)+numel(units{u}) <= 100, S100 = [S100 units{u}]; end, end %#ok<AGROW>
basis.W = W; basis.Winv = Winv; basis.S = sort(S100); fprintf('DMD-100 basis: %d modes, cond(W) = %.3g\n',numel(basis.S),cond(W));

%% Configurations
mk = @(name,c,d,ms,dmd) struct('name',name,'const',c,'d',d,'multistep',ms,'dmd',dmd);
confs = [mk("base",0,1,0,0); mk("const",1,1,0,0); mk("lags",0,5,0,0); mk("multistep",0,1,1,0); mk("dmd100",0,1,0,1)];
nch = @(c) c.const+(c.d > 1)+c.multistep+c.dmd;
segsSel = {B1,B2(:,1:n2)}; Bh = B2(:,n2+1:end); ho = 5:25:size(Bh,2)-H;

%% Stage 1 and 2: holdout selection
ratios = []; names = strings(0); used = confs([]);
for c = 1:numel(confs)
    r = holdoutRatio(confs(c),segsSel,Bh,ho,H,basis,cfg); ratios(end+1,:) = r; names(end+1) = confs(c).name; used(end+1) = confs(c); %#ok<SAGROW>
    fprintf('%s: holdout ratio %s\n',confs(c).name,mat2str(r,4));
end
helps = find(ratios(2:end,end) < 0.99*ratios(1,end))+1;
fprintf('Changes that help (>1%% below base): %s\n',strjoin(names(helps),', '));
if numel(helps) >= 2
    comb = confs(1); comb.name = strjoin(names(helps),"+");
    for h = helps', f = {'const','multistep','dmd'}; for q = 1:3, comb.(f{q}) = max(comb.(f{q}),confs(h).(f{q})); end, comb.d = max(comb.d,confs(h).d); end
    r = holdoutRatio(comb,segsSel,Bh,ho,H,basis,cfg); ratios(end+1,:) = r; names(end+1) = comb.name; used(end+1) = comb;
    fprintf('%s: holdout ratio %s\n',comb.name,mat2str(r,4));
end
best = min(ratios(:,end)); cand = find(ratios(:,end) <= 1.01*best); [~,k] = min(arrayfun(@(q) nch(used(q))+1e-3*ratios(q,end),cand)); chosen = cand(k);
search_table = addvars(array2table(ratios,'VariableNames',"holdout_ratio_"+cfg.hz),names','Before',1,'NewVariableNames','configuration');
disp(search_table); writetable(search_table,fullfile(out,'search_table.csv')); fprintf('Chosen: %s\n',names(chosen));
save(fullfile(out,'long_98_search.mat'),'search_table','chosen','names','cfg','-v7');
if chosen == 1, fprintf('Base chosen: nothing retrained; Code 90 stands.\n'); return; end

%% Final model on all of runs 1-2 (five seeds) and run 3
cf = used(chosen); [models,R] = trainConf(cf,{B1,B2},basis,cfg,cfg.seeds_final);
save(fullfile(out,'long_98_models.mat'),'models','R','cf','-v7');
m0 = M77.m0; bs = M77.bs; nets5 = M77.final{M77.cfg.ds == 5}; mbar = mean([B1 B2],2); s3 = L.steps{3};
origins = 51:20:size(B3,2)-H; no = numel(origins); r = size(B3,1);
fnames = ["Chosen: "+cf.name;"Code 90 B (base)";"Snapshot NN alone, d = 5";"Persistence"];
K = numel(fnames); err = zeros(K,H,no); dt_ = err; nf = err; nt = zeros(H,no); FE = zeros(H,no); PE = FE; PERS = FE;
R0.enc = @(X) (X-m0)./bs; R0.dec = @(U) m0+bs.*U; R0.nu = r;
for j = 1:no
    o = origins(j); Q = readQ(root,3,s3(o:o+H),dop); e = sum(Q.^2,1); t = o+(1:H); X = B3(:,t);
    FE(:,j) = e(2:end); PE(:,j) = max(e(2:end)-sum(X.^2,1),0); PERS(:,j) = sum((Q(:,2:end)-Q(:,1)).^2,1);
    Xc = forecastConf(models,R,cf,B3(:,o-cf.d+1:o),H);
    Xb = forecastConf(M90.models,R0,struct('const',0,'d',1),B3(:,o),H);
    Uw = (B3(:,o-4:o)-m0)./bs; Xn = zeros(r,H); for h = 1:H, u = Uw(:,end)+ensembleOut(nets5,lagVec(Uw)); Uw = [Uw(:,2:end) u]; Xn(:,h) = m0+bs.*u; end
    Fc = {Xc,Xb,Xn,repmat(B3(:,o),1,H)};
    for k = 1:K, err(k,:,j) = sum((Fc{k}-X).^2,1); dt_(k,:,j) = sum((Fc{k}-mbar).*(X-mbar),1); nf(k,:,j) = sum((Fc{k}-mbar).^2,1); end
    nt(:,j) = sum((X-mbar).^2,1);
    if mod(j,25) == 0, fprintf('  origin %d of %d\n',j,no); end
end
err(~isfinite(err)) = Inf; rows = zeros(K,numel(cfg.hz));
for i = 1:numel(cfg.hz)
    h = 1:cfg.hz(i); den = sum(FE(h,:),'all');
    for k = 1:K-1, rows(k,i) = sqrt((sum(err(k,h,:),'all')+sum(PE(h,:),'all'))/den); end
    rows(K,i) = sqrt(sum(PERS(h,:),'all')/den);
end
po = sqrt(sum(PERS,1)./sum(FE,1)); wins = NaN(K,1);
for k = 1:K-1, wins(k) = sum(sqrt((squeeze(sum(err(k,:,:),2))'+sum(PE,1))./sum(FE,1)) < po); end
A20 = arrayfun(@(k) sum(dt_(k,20,:))/sqrt(sum(nf(k,20,:))*sum(nt(20,:))),(1:K)'); M20 = arrayfun(@(k) sqrt(sum(nf(k,20,:))/sum(nt(20,:))),(1:K)');
summary_table = addvars(array2table([rows wins A20 M20],'VariableNames',["standard_Q_"+cfg.hz,"origins_beating_persistence","ACC_20","amplitude_20"]),fnames,'Before',1,'NewVariableNames','forecast');
disp(summary_table); save(fullfile(out,'long_98_results.mat'),'cfg','search_table','summary_table','-v7'); writetable(summary_table,fullfile(out,'summary_table.csv'));
fprintf('Code 98 finished (run-3 validation only). Results in %s\n',out);

% =============================================================== configurations
function R = makeRep(segs,cf,basis)
if cf.dmd, P = @(X) basis.Winv(basis.S,:)*X; Wd = basis.W(:,basis.S); else, P = @(X) X; Wd = []; end
Y = cellfun(P,segs,'UniformOutput',false); Y = [Y{:}]; m = mean(Y,2); s = std(Y,0,2);
R.enc = @(X) (P(X)-m)./s; R.nu = numel(m);
if cf.dmd, R.dec = @(U) Wd*(m+s.*U); else, R.dec = @(U) m+s.*U; end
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
        if mod(ep,100) == 0, fprintf('  %s seed %d epoch %d loss %.4f\n',cf.name,seeds(q),ep,double(extractdata(loss))); end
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

function P = liftC(net,X,c)
F = double(extractdata(forward(net,dlarray(X,"CB"))));
if c, P = [X; ones(1,size(X,2)); F]; else, P = [X; F]; end
end

function Xh = forecastConf(models,R,cf,Bw,H)
% Bw: the last d POD states (oldest first); linear Koopman forecast read back to POD coordinates.
s0 = lagVec(R.enc(Bw)); U = 0;
for q = 1:numel(models)
    c = isfield(models{q},'const') && models{q}.const; p = liftC(models{q}.net,s0,c); Uq = zeros(R.nu,H);
    for h = 1:H, p = models{q}.K*p; Uq(:,h) = p(1:R.nu); end
    U = U+Uq/numel(models);
end
Xh = R.dec(U);
end

function r = holdoutRatio(cf,segs,Bh,ho,H,basis,cfg)
[models,R] = trainConf(cf,segs,basis,cfg,cfg.seeds_sel); hz = cfg.hz; num = zeros(1,numel(hz)); den = num;
for o = ho
    Xh = forecastConf(models,R,cf,Bh(:,o-cf.d+1:o),H);
    for i = 1:numel(hz), h = hz(i); num(i) = num(i)+sum((Xh(:,h)-Bh(:,o+h)).^2); den(i) = den(i)+sum((Bh(:,o)-Bh(:,o+h)).^2); end
end
r = sqrt(num./den);
end

function lr = oneCycle(it,total,lmax)
w = round(0.3*total);
if it <= w, lr = lmax*(0.04+0.96*it/w); else, lr = max(lmax*0.5*(1+cos(pi*(it-w)/(total-w))),1e-6); end
end

% =============================================================== helpers (Codes 86/88)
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

function v = lagVec(Uw), v = reshape(fliplr(Uw),[],1); end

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
