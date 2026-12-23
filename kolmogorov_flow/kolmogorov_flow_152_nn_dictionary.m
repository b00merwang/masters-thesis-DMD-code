% Code 152 (B): EDMD with a learned neural-network dictionary (Code 98/129 design) at rank 200, 8 training runs, tuned
% on runs 8+9 by Code 150's rule, tested once on sealed run 29 against Code 150's tuned rank-200 random-feature model
% (PROTOCOL_152_nn_dictionary.md). Dry run (C152_DRY=1): tiny networks, 1 epoch, short training, runs 6-7 stand in.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
DRY = strcmp(getenv('C152_DRY'),'1'); dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_152'); if DRY, out = fullfile(root,'long_152_dry'); end; if ~isfolder(out), mkdir(out); end
assert(DRY || ~isfile(fullfile(out,'long_152_results.mat')),'Code 152 has already been run.');
flagF = fullfile(out,'test_read_152.txt'); assert(DRY || ~isfile(flagF),'Run 29 has already been read by Code 152.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg'); steps = L.steps; holdout = 1000;
TRN = [1 2 10 11 12 13 14 15]; HO = [8 9]; TE = 29; NS = 5; maxTr = Inf; nfr = 2000; lamR = lits(-12:-3); lamRc = [1e-15 10];
nf0 = [200 500 1000]; nfLo = 50; nfHi = 2000; lw0 = 10.^[-0.5 0 0.5]; maxExt = 2; rules = ["K^h","clipped reprojection"];
cfg = struct('hidden',[200 200 200 200],'wd',1e-6,'lr_max',1e-3,'batch',5000,'epochs',300,'Htr',20);
if DRY
    TE = [6 7]; NS = 2; maxTr = 600; nfr = 200; nf0 = [10 20 40]; nfLo = 5; nfHi = 80; cfg.hidden = [20 20]; cfg.batch = 200; cfg.epochs = 1;
    c150 = struct('type',"cos",'scale',0.25,'N',300,'lam',1e-7,'q',NaN); fprintf('DRY RUN: tiny networks, 1 epoch, short training, runs 6-7 stand in for run 29\n');
else
    S150 = load(fullfile(root,'long_150','choices_150.mat'),'ch'); c150 = S150.ch(1);
end
fprintf('baseline (Code 150 rank 200): %s features, scale %g, N = %d, ridge %g\n',c150.type,c150.scale,c150.N,c150.lam);
H = 40; k = 256; nq = k/2+1; fw = 2*ones(nq,1); fw([1 end]) = 1; batch = 50; T0 = tic; rks = [200 1000];
sf = fullfile(out,'state_152.mat'); if isfile(sf), S0 = load(sf,'Cs'); Cm = S0.Cs; fprintf('resuming: %d cached hold-out evaluations\n',Cm.Count); else, Cm = containers.Map(); end
%% 1. Basis (as Codes 135-150, with Code 71's stored rank-200 vectors first in each block)
pool = {steps{1}, steps{2}(1:end-holdout)}; Cov = cell(nq,1); for j = 1:nq, Cov{j} = complex(zeros(2*k)); end
for i = 1:2
    for first = 1:batch:numel(pool{i})
        Q = readQ(root,i,pool{i}(first:min(first+batch-1,end)),dop); F = fft(reshape(Q,k,k,2,[]),[],2)/sqrt(k);
        for j = 1:nq, f = reshape(F(:,j,:,:),2*k,[]); if fw(j) == 1, f = real(f); end, Cov{j} = Cov{j}+f*f'; end
    end
end
sv = cell(nq,1); vec = cell(nq,1);
for j = 1:nq, [Ev,Dg] = eig((Cov{j}+Cov{j}')/2,'vector'); [Dg,o] = sort(real(Dg),'descend'); keep = 1:min(1000,numel(Dg)); sv{j} = sqrt(max(Dg(keep),0)); vec{j} = Ev(:,o(keep)); end
clear Cov
B71 = L.bases{L.cfg.ranks == 200};
for t = 1:numel(B71.blocks), b = B71.blocks{t}; Rr = vec{b.f}(:,b.m+1:end); Rr = Rr-b.U*(b.U'*Rr); [Rr,~] = qr(Rr,0); vec{b.f} = [b.U Rr]; end
bases = cell(2,1);
for iR = 1:2
    counts = allocateRanks(sv,fw,rks(iR)); bl = {}; next = 1;
    for j = find(counts)', m = counts(j); wgt = 2-(fw(j) == 1); rows = next:next+wgt*m-1; next = rows(end)+1; bl{end+1} = struct('f',j,'rows',rows,'m',m,'real_mode',fw(j) == 1,'U',vec{j}(:,1:m)); end %#ok<SAGROW>
    bases{iR} = struct('r',rks(iR),'counts',counts,'blocks',{bl});
end
assert(isequal(bases{1}.counts,B71.counts),'rank-200 allocation differs from Code 71');
c2 = bases{1}.counts; small = [];
for t = 1:numel(bases{2}.blocks), b = bases{2}.blocks{t}; extra = (c2(b.f)+1):b.m; if b.real_mode, small = [small b.rows(extra)]; else, small = [small b.rows(extra) b.rows(b.m+extra)]; end, end %#ok<AGROW>
big = bigRows(bases); assert(numel(small) == 800 && numel(big) == 200);
blkOf = zeros(1000,1); kxOf = zeros(1000,1); for t = 1:numel(bases{2}.blocks), b = bases{2}.blocks{t}; blkOf(b.rows) = t; kxOf(b.rows) = b.f-1; end
fprintf('bases built (%.0f s)\n',toc(T0));
%% 2. Project training and hold-out runs (run 29 is not read here)
X = cell(1,30); FE = cell(1,30);
for i = [TRN HO], [X{i},FE{i}] = projRun(root,i,steps,bases{2},dop,batch,maxTr); X{i} = X{i}(big,:); fprintf('run %d projected (%d saves) (%.0f s)\n',i,size(X{i},2),toc(T0)); end
assert(max(abs(X{1}-L.Bs{L.cfg.ranks == 200,1}(:,1:size(X{1},2))),[],'all') < 1e-8,'rank-200 coordinates differ from Code 71');
[mL,sL,pL] = stats(X(TRN)); stL = bounds(X(TRN),mL,sL); U = cell(1,30); for i = [TRN HO], U{i} = (X{i}-mL)./sL; end
org = cell(1,30); for i = HO, org{i} = 51:20:size(X{i},2)-H; end
i0 = min(1001,size(U{1},2)); EtrL = mean(cell2mat(cellfun(@(x) sum(x.^2,1),X(TRN),'UniformOutput',false)));
D = struct('r',200,'U',{U},'X',{X},'FE',{FE},'m',mL,'s',sL,'pre',pL,'st',stL,'TRN',TRN,'HO',HO,'org',{org});
[Sall,nextOK,msOK] = stackRuns(U(TRN),cfg.Htr); fprintf('%d training states, %d one-step pairs, %d 20-step windows\n',size(Sall,2),nnz(nextOK),nnz(msOK));
%% 3. Baseline on the hold-out (5 seeds, Code 150's setting): must reproduce Code 150
vb = cached(Cm,'base',@() lamExtend(@(l) rfEval(c150,1:NS,l,D),lamR,lamRc),sf); [qb,ib] = min(vb.q); lb = vb.lam(ib);
fprintf('baseline hold-out Q20 %.4f at ridge %g (Code 150: %.4f at %g) (%.0f s)\n',qb,lb,c150.q,c150.lam,toc(T0));
if ~DRY, assert(abs(qb-c150.q) <= 1e-9*c150.q && abs(log10(lb/c150.lam)) < 1e-9,'baseline does not reproduce Code 150'); end
%% 4. Step 1 (seed 1): number of learned features x dictionary-loss weight; both forecast rules scored for each network
ext = {@(v,dr) extPow2Lim(v,dr,nfLo,nfHi), @(v,dr) extHalf(v,dr,lw0,maxExt)};
ev = @(v) cached(Cm,sprintf('A|%s',keyOf(v)),@() nnEval(v,1,Sall,nextOK,msOK,cfg,D),sf);
[g1,R1] = gridSearch({nf0,lw0},ext,ev); [q1b,v1,r1] = bestCombo(g1,R1);
logs = {sprintf('step 1 (seed 1): nfeat %s x lambda %s -> nfeat %d, lambda %.3g, rule %s, seed-1 hold-out Q20 %.4f%s%s', ...
    mat2str(g1{1}),mat2str(g1{2},3),v1(1),v1(2),rules(r1),q1b,edgeTxt(v1(1),g1{1},'nfeat'),edgeTxt(v1(2),g1{2},'lambda'))};
fprintf('%s (%.0f s)\n',logs{end},toc(T0)); for kk = keys(R1), sk = R1(kk{1}); fprintf('   nfeat/lambda %s: Q20 (K^h, clipped) %s, %.0f s per network\n',kk{1},mat2str(sk.q,4),sk.tf); end
%% 5. Step 2 (5 seeds): the chosen network, rule re-chosen on the 5-seed forecast
v2 = cached(Cm,sprintf('B|%s',keyOf(v1)),@() nnEval(v1,1:NS,Sall,nextOK,msOK,cfg,D),sf); [q2,r2] = min(v2.q);
logs{end+1} = sprintf('step 2 (%d seeds): nfeat %d, lambda %.3g: hold-out Q20 %s (K^h, clipped) -> %s, %.4f (baseline %.4f)',NS,v1(1),v1(2),mat2str(v2.q,4),rules(r2),q2,qb); fprintf('%s (%.0f s)\n',logs{end},toc(T0));
ch = struct('nfeat',v1(1),'lambda',v1(2),'rule',r2,'q',q2,'qb',qb,'lb',lb,'g1',{g1}); Mn = v2.M;
save(fullfile(out,'choices_152.mat'),'ch','logs','c150','-v7'); fprintf('all choices fixed and saved (%.0f s)\n',toc(T0));
%% 6. Refit the baseline (training runs only) and check both models reproduce their hold-out scores
Mb = cell(1,NS); tfb = zeros(1,NS); Yh = cell(1,30); for i = HO, Yh{i} = 0; end
for q = 1:NS
    rf = rfMakeT(c150.type,c150.scale,c150.N,200,pL,q); tic; K = rfFitR(U(TRN),rf,200,lb); tfb(q) = toc; Mb{q} = struct('K',K{1},'rf',rf); clear K
    for i = HO, Yh{i} = Yh{i}+rfFore(Mb{q}.K,rf,U{i}(:,org{i}),20,stL)/NS; end
end
assert(abs(hoQ(Yh,X,FE,mL,sL,HO,org,20)-qb) <= 1e-9*qb,'baseline refit does not reproduce its hold-out score');
Yh = cell(1,30); for i = HO, Yh{i} = 0; for q = 1:NS, Yh{i} = Yh{i}+nnFore(Mn{q},U{i}(:,org{i}),20,r2,stL)/NS; end, end
assert(abs(hoQ(Yh,X,FE,mL,sL,HO,org,20)-q2) <= 1e-9*q2,'NN models do not reproduce their hold-out score');
Ufr = {squeeze(rfFore(Mb{1}.K,Mb{1}.rf,U{1}(:,i0),nfr,stL)), squeeze(nnFore(Mn{1},U{1}(:,i0),nfr,r2,stL))};
%% 7. Sealed test: read run 29 once (dry run: runs 6-7)
if ~DRY, fid = fopen(flagF,'w'); fprintf(fid,'run 29 read by Code 152 at %s\n',char(datetime('now'))); fclose(fid); end
Y = cell(2,30); tp = zeros(20,2);
for i = TE
    [Xi,FE{i}] = projRun(root,i,[],bases{2},dop,batch,Inf); X{i} = Xi(big,:); U{i} = (X{i}-mL)./sL; org{i} = 51:20:size(X{i},2)-H; clear Xi
    Y{1,i} = 0; Y{2,i} = 0; for q = 1:NS, Y{1,i} = Y{1,i}+rfFore(Mb{q}.K,Mb{q}.rf,U{i}(:,org{i}),H,stL)/NS; Y{2,i} = Y{2,i}+nnFore(Mn{q},U{i}(:,org{i}),H,r2,stL)/NS; end
    if i == TE(1)
        oo = org{i}(round(linspace(1,numel(org{i}),20)));
        for j = 1:20, tic; for q = 1:NS, rfFore(Mb{q}.K,Mb{q}.rf,U{i}(:,oo(j)),20,stL); end; tp(j,1) = toc; tic; for q = 1:NS, nnFore(Mn{q},U{i}(:,oo(j)),20,r2,stL); end; tp(j,2) = toc; end
    end
    fprintf('test run %d projected and forecast (%d saves, %d origins) (%.0f s)\n',i,size(X{i},2),numel(org{i}),toc(T0));
end
%% 8. Scores and decision
R = struct();
for i = TE
    no = numel(org{i}); E = zeros(H,no,2); eb = E; nb = zeros(H,no); fe = nb;
    for j = 1:no
        o = org{i}(j); T = X{i}(:,o+(1:H)); fe(:,j) = FE{i}(o+(1:H))'; pe1 = max(fe(:,j)-sum(T.^2,1)',0); nb(:,j) = sum(T.^2,1)';
        for a = 1:2, d = sum((mL+sL.*Y{a,i}(:,:,j)-T).^2,1)'; eb(:,j,a) = d; E(:,j,a) = d+pe1; end
    end
    for f = ["Q2","Q5","Q20","Q40"], hh = str2double(extractAfter(f,1)); for a = 1:2, R(i).(f)(a,:) = sqrt(sum(E(1:hh,:,a),1)./sum(fe(1:hh,:),1)); end, end
    R(i).eb = eb; R(i).nb = nb;
end
Pq = @(f,a) cell2mat(arrayfun(@(i) R(i).(f)(a,:),TE,'UniformOutput',false));
g = bootGain(Pq('Q20',2),Pq('Q20',1)); v = three(g,"NN dictionary better","rank-200 model better");
fprintf('\nHold-out choices:\n'); fprintf('  %s\n',logs{:});
fprintf('Decision (Q20, NN dictionary vs tuned rank 200): %+.1f%% [%+.1f, %+.1f] -> %s\n',100*g,v);
nm = ["rank 200 (Code 150)","NN dictionary"];
for f = ["Q2","Q5","Q20","Q40"], gf = bootGain(Pq(f,2),Pq(f,1)); fprintf('%-3s rank 200 %.4f, NN dictionary %.4f (%+.1f%% [%+.1f, %+.1f])\n',f,rms(Pq(f,1)),rms(Pq(f,2)),100*gf); end
hs = [1 2 5 10 20 40]; EB = cell2mat(arrayfun(@(i) R(i).eb,TE,'UniformOutput',false)); NB = sum(cell2mat(arrayfun(@(i) R(i).nb,TE,'UniformOutput',false)),2)';
hf = nfr/2+1:nfr;
for a = 1:2, fprintf('%-20s large-scale error at h = %s: %s; free-run energy ratio %.3f\n',nm(a),mat2str(hs),mat2str(sqrt(sum(EB(hs,:,a),2)'./NB(hs)),3),mean(sum((mL+sL.*Ufr{a}(:,hf)).^2,1))/EtrL); end
fprintf('cost: rank 200 fit %.1f s per seed; NN training %.0f s per network (%d networks in step 2); one 20-save forecast (whole model) %.1f / %.1f ms\n',mean(tfb),v2.tf,NS,1e3*median(tp));
for i = TE, fprintf('run %d: %d origins\n',i,numel(org{i})); end
if DRY, nmf = 'long_152_dry_results.mat'; else, nmf = 'long_152_results.mat'; end
save(fullfile(out,nmf),'R','ch','logs','g','v','tfb','tp','-v7'); save(fullfile(out,'models_152.mat'),'Mn','-v7'); fprintf('Code 152 finished (%.0f s).\n',toc(T0));

% ============================================================== helpers: Code 152
function [S,nextOK,msOK] = stackRuns(segs,Htr)
S = []; nextOK = []; msOK = [];
for q = 1:numel(segs), n = size(segs{q},2); S = [S segs{q}]; nextOK = [nextOK true(1,n-1) false]; msOK = [msOK true(1,max(n-Htr,0)) false(1,min(Htr,n))]; end %#ok<AGROW>
end
function v = nnEval(vv,seeds,Sall,nextOK,msOK,cfg,D)
nf = vv(1); lw = vv(2); M = cell(1,numel(seeds)); tf = zeros(1,numel(seeds)); Ys = {cell(1,30),cell(1,30)};
for a = 1:2, for i = D.HO, Ys{a}{i} = 0; end, end
for qq = 1:numel(seeds)
    tic; M{qq} = trainNet(Sall,nextOK,msOK,cfg,nf,lw,seeds(qq)); tf(qq) = toc;
    for a = 1:2, for i = D.HO, Ys{a}{i} = Ys{a}{i}+nnFore(M{qq},D.U{i}(:,D.org{i}),20,a,D.st)/numel(seeds); end, end
end
q = inf(1,2); for a = 1:2, if all(cellfun(@(y) all(isfinite(y(:))),Ys{a}(D.HO))), q(a) = hoQ(Ys{a},D.X,D.FE,D.m,D.s,D.HO,D.org,20); end, end
v = struct('q',q,'lam',[1 2],'tf',mean(tf),'M',{M}); fprintf('   nfeat %d lambda %.3g seeds %s: Q20 (K^h, clipped) %s (%.0f s per network)\n',nf,lw,mat2str(seeds),mat2str(q,4),mean(tf));
end
function M = trainNet(Sall,nextOK,msOK,cfg,nfeat,lw,seed)
r = size(Sall,1); idx = find(msOK); cfg.nfeat = nfeat; cfg.lambda = lw;
rng(seed); layers = featureInputLayer(r,Normalization="none");
for w = cfg.hidden, layers = [layers; fullyConnectedLayer(w); geluLayer]; end %#ok<AGROW>
net = dlupdate(@double,dlnetwork([layers; fullyConnectedLayer(nfeat)]));
nb = floor(numel(idx)/cfg.batch); total = cfg.epochs*nb; it = 0; avg = []; avgsq = [];
for ep = 1:cfg.epochs
    perm = idx(randperm(numel(idx)));
    for b = 1:nb
        it = it+1; j = perm((b-1)*cfg.batch+(1:cfg.batch)); lr = oneCycle(it,total,cfg.lr_max);
        T = zeros(r,numel(j),cfg.Htr); for h = 1:cfg.Htr, T(:,:,h) = Sall(:,j+h); end
        [loss,gr] = dlfeval(@kLoss,net,dlarray(Sall(:,j),"CB"),dlarray(Sall(:,j+1),"CB"),T,r,cfg);
        [net,avg,avgsq] = adamupdate(net,gr,avg,avgsq,it,lr);
    end
    if mod(ep,100) == 0, fprintf('     seed %d epoch %d loss %.4f\n',seed,ep,double(extractdata(loss))); end
end
j = find(nextOK); PX = [Sall(:,j); nnFeat(net,Sall(:,j))]; PY = [Sall(:,j+1); nnFeat(net,Sall(:,j+1))];
M = struct('net',net,'K',PY*pinv(PX));
end
function [loss,g] = kLoss(net,X,Y,T,nu,cfg)
FX = stripdims(forward(net,X)); FY = stripdims(forward(net,Y)); X = stripdims(X); Y = stripdims(Y);
PX = [X; FX]; PY = [Y; FY]; K = PY*pinv(PX); P1 = K*PX; nfx = size(FX,1);
Zs = PX; e1 = 0;
for h = 1:size(T,3), Zs = K*Zs; Th = T(:,:,h); e1 = e1+mean(sqrt(sum((Th-Zs(1:nu,:)).^2,1))./(sqrt(sum(Th.^2,1))+1e-6)); end
e1 = e1/size(T,3); e2 = mean(sqrt(sum((FY-P1(end-nfx+1:end,:)).^2,1))./(sqrt(sum(FY.^2,1))+1e-6));
loss = e1+cfg.lambda*e2;
for q = 1:height(net.Learnables)
    if strcmp(net.Learnables.Parameter{q},'Weights'), loss = loss+0.5*cfg.wd*sum(net.Learnables.Value{q}.^2,'all'); end
end
g = dlgradient(loss,net.Learnables);
end
function F = nnFeat(net,Xs), F = double(extractdata(forward(net,dlarray(Xs,"CB")))); end
function Y = nnFore(M,U0,H,rule,st)
r = size(U0,1); no = size(U0,2); Y = zeros(r,H,no); u = U0; Z = [u; nnFeat(M.net,u)];
for h = 1:H
    if rule == 1, Z = M.K*Z; u = Z(1:r,:); else, z = M.K*[u; nnFeat(M.net,u)]; u = min(max(z(1:r,:),st.lo),st.hi); end
    Y(:,h,:) = reshape(u,r,1,no);
end
end
function lr = oneCycle(it,total,lmax)
w = round(0.3*total);
if it <= w, lr = lmax*(0.04+0.96*it/w); else, lr = max(lmax*0.5*(1+cos(pi*(it-w)/(total-w))),1e-6); end
end
function v = rfEval(c,seeds,lam,D)
r = D.r; nl = numel(lam); Ys = cell(nl,1); ok = true(1,nl); tf = zeros(1,numel(seeds));
for a = 1:nl, for i = D.HO, Ys{a}{i} = 0; end, end
for qq = 1:numel(seeds)
    rf = rfMakeT(c.type,c.scale,c.N,r,D.pre,seeds(qq)); tic; K = rfFitR(D.U(D.TRN),rf,r,lam); tf(qq) = toc;
    for a = 1:nl
        if isempty(K{a}) || ~all(isfinite(K{a}(:))), ok(a) = false; continue; end
        for i = D.HO, Ys{a}{i} = Ys{a}{i}+rfFore(K{a},rf,D.U{i}(:,D.org{i}),20,D.st)/numel(seeds); end
    end
    clear K
end
q = inf(1,nl); for a = find(ok), q(a) = hoQ(Ys{a},D.X,D.FE,D.m,D.s,D.HO,D.org,20); end
v = struct('q',q,'tf',mean(tf),'lam',lam); fprintf('   baseline seeds %s: ridge %s, Q20 %s (%.0f s per fit)\n',mat2str(seeds),mat2str(lam),mat2str(q,4),mean(tf));
end
function nv = extHalf(v,dr,base,maxExt), nv = v*10^(dr/2); if nv < min(base)/10^(maxExt/2)*(1-1e-9) || nv > max(base)*10^(maxExt/2)*(1+1e-9), nv = NaN; end, end
function nv = extPow2Lim(v,dr,lo,hi), nv = v*2^dr; if nv < lo || nv > hi, nv = NaN; end, end
% ============================================================== helpers shared with Code 150 (copied unchanged)
function v = cached(Cm,key,fn,sf)
if isKey(Cm,key), v = Cm(key); return; end
v = fn(); Cm(key) = v; Cs = Cm; save(sf,'Cs','-v7');
end
function [G,R] = gridSearch(G,ext,evalFn)
R = containers.Map();
while true
    C = allCombos(G);
    for c = 1:size(C,1), kk = keyOf(C(c,:)); if ~isKey(R,kk), R(kk) = evalFn(C(c,:)); end, end
    [~,bv] = bestCombo(G,R); added = false;
    for dm = 1:numel(G)
        if isempty(ext{dm}), continue; end
        v = G{dm};
        if bv(dm) == v(1), nv = ext{dm}(v(1),-1); if ~isnan(nv), G{dm} = [nv v]; added = true; end
        elseif bv(dm) == v(end), nv = ext{dm}(v(end),1); if ~isnan(nv), G{dm} = [v nv]; added = true; end
        end
    end
    if ~added, break; end
end
end
function C = allCombos(G)
n = numel(G); ix = cell(1,n); [ix{:}] = ndgrid(G{:}); C = zeros(numel(ix{1}),n); for d = 1:n, C(:,d) = ix{d}(:); end
end
function [best,bv,lb] = bestCombo(G,R)
C = allCombos(G); best = inf; bv = C(1,:); lb = NaN;
for c = 1:size(C,1), s = R(keyOf(C(c,:))); [mq,a] = min(s.q); if mq < best, best = mq; bv = C(c,:); lb = s.lam(a); end, end
end
function k = keyOf(v), k = sprintf('%.12g,',v); k = k(1:end-1); end
function v = lamExtend(fn,lam,cap,v0)
if nargin > 3, v = v0; else, v = fn(lam); end
while true
    [mq,a] = min(v.q); if ~isfinite(mq), break; end
    e = round(log10(v.lam));
    if a == 1 && e(1)-1 >= round(log10(cap(1))), w = fn(lits(e(1)-1));
    elseif a == numel(v.lam) && e(end)+1 <= round(log10(cap(2))), w = fn(lits(e(end)+1));
    else, break; end
    [lm,o] = sort([v.lam w.lam]); q = [v.q w.q]; v.q = q(o); if isfield(v,'q1'), q1 = [v.q1 w.q1]; v.q1 = q1(o); end; v.lam = lm;
end
end
function ix = li(g,v), ix = find(abs(log10(g)-log10(v)) < 1e-9,1); assert(~isempty(ix),'value %g not in grid',v); end
function l = lits(e), l = arrayfun(@(x) str2double(sprintf('1e%d',x)),e); end
function y = subRows(x,r), if isempty(x), y = []; else, y = x(r,:); end, end
function s = edgeTxt(v,g,name)
if numel(g) > 1 && v ~= g(1) && v ~= g(end), s = ''; else, s = sprintf(' [%s %g at the end of its grid]',name,v); end
end
function s = three(g,a,b), if g(1) < -0.01 && g(3) < 0, s = a; elseif g(1) > 0.01 && g(2) > 0, s = b; else, s = "no meaningful difference"; end, end
function q = hoQ(Y,X,FE,m,s,HO,org,hh)
v = [];
for i = HO
    for j = 1:numel(org{i})
        o = org{i}(j); Xt = X{i}(:,o+(1:hh)); Fc = m+s.*Y{i}(:,1:hh,j); e = sum((Fc-Xt).^2,1); fe = FE{i}(o+(1:hh)); pe = max(fe-sum(Xt.^2,1),0);
        v(end+1) = sqrt((sum(e)+sum(pe))/sum(fe)); %#ok<AGROW>
    end
end
q = sqrt(mean(v.^2));
end
function rf = rfMakeT(ty,sc,N,r,pre,seed)
rng(seed); rf.W = sc*randn(N,r)/sqrt(r); rf.sel = 1:r; rf.pre = pre; rf.type = ty;
if ty == "cos", rf.b = 2*pi*rand(N,1); elseif ty == "quad", rf.C = randn(N,r)/sqrt(r); rf.b = zeros(N,1); else, rf.b = 2*rand(N,1)-1; end
end
function F = rfFeat(U,rf)
Z = rf.pre.*U(rf.sel,:); N = size(rf.W,1);
switch rf.type
    case "cos", F = sqrt(2/N)*cos(rf.W*Z+rf.b);
    case "relu", F = sqrt(2/N)*max(0,rf.W*Z+rf.b);
    case "tanh", F = sqrt(1/N)*tanh(rf.W*Z+rf.b);
    case "quad", F = sqrt(1/N)*(rf.W*Z).*(rf.C*Z);
end
end
function K = rfFitR(segs,rf,r,lam)
n = size(rf.W,1)+r; G = zeros(n); A = zeros(r,n); ch = 2000;
for q = 1:numel(segs)
    Zs = segs{q}; nt = size(Zs,2);
    for f = 1:ch:nt-1, c = f:min(f+ch,nt); P = [Zs(:,c); rfFeat(Zs(:,c),rf)]; G = G+P(:,1:end-1)*P(:,1:end-1)'; A = A+Zs(:,c(2:end))*P(:,1:end-1)'; end
end
dg = diag(G); dm = mean(dg); id = 1:n+1:n*n; K = cell(numel(lam),1);
oT = struct('UT',true,'TRANSA',true); oU = struct('UT',true);
for a = 1:numel(lam), G(id) = dg+lam(a)*dm; [Rc,p] = chol(G); if p == 0, K{a} = linsolve(Rc,linsolve(Rc,A',oT),oU)'; end; clear Rc; end
end
function Y = rfFore(K,rf,U0,H,st)
r = size(K,1); no = size(U0,2); Y = zeros(r,H,no); u = U0;
for h = 1:H, u = K*[u; rfFeat(u,rf)]; u = min(max(u,st.lo),st.hi); Y(:,h,:) = reshape(u,r,1,no); end
end
function g = memUsed(), try, [u,~] = memory; g = u.MemUsedMATLAB/2^30; catch, g = NaN; end, end
function g = bootGain(a,b)
no = numel(a); d = a-b; rng(1); nb = ceil(no/5); bt = zeros(10000,1);
for t = 1:10000, s0 = randi(no-4,nb,1); ix = reshape((s0+(0:4))',[],1); ix = ix(1:no); bt(t) = mean(d(ix))/mean(b(ix)); end
g = [mean(d)/mean(b), prctile(bt,[2.5 97.5])];
end
function [Xc,fe] = projRun(root,i,steps,bas,dop,batch,maxTr)
if i <= 4 && ~isempty(steps), s = steps{i}; else, s = stepsOf(root,i); end
s = s(1:min(end,maxTr)); n = numel(s); Xc = zeros(1000,n); fe = zeros(1,n);
for f = 1:batch:n, c = f:min(f+batch-1,n); Q = readQ(root,i,s(c),dop); fe(c) = sum(Q.^2,1); Xc(:,c) = projectQ(Q,bas); end
end
function big = bigRows(bases)
big = [];
for t = 1:numel(bases{1}.blocks)
    b1 = bases{1}.blocks{t}; b2 = bases{2}.blocks{cellfun(@(x) x.f,bases{2}.blocks) == b1.f}; m = b1.m;
    if b1.real_mode, big = [big b2.rows(1:m)]; else, big = [big b2.rows(1:m) b2.rows(b2.m+(1:m))]; end %#ok<AGROW>
end
end
function counts = allocateRanks(s,weights,budget)
singles = zeros(0,2); pairs = zeros(0,2);
for j = 1:numel(s)
    keep = min(numel(s{j}),floor(budget/weights(j))); values = [s{j}(1:keep).^2,repmat(j,keep,1)];
    if weights(j) == 1, singles = [singles;values]; else, pairs = [pairs;values]; end %#ok<AGROW>
end
[~,order] = sort(singles(:,1),'descend'); singles = singles(order,:); [~,order] = sort(pairs(:,1),'descend'); pairs = pairs(order,:);
e1 = [0;cumsum(singles(:,1))]; e2 = [0;2*cumsum(pairs(:,1))]; best = -Inf; chosen = [];
for n1 = 0:min(budget,size(singles,1))
    n2 = (budget-n1)/2;
    if n2 ~= floor(n2) || n2 > size(pairs,1), continue; end
    if e1(n1+1)+e2(n2+1) > best, best = e1(n1+1)+e2(n2+1); chosen = [singles(1:n1,2);pairs(1:n2,2)]; end
end
counts = accumarray(chosen,1,[numel(s),1]); assert(sum(weights.*counts) == budget);
end
function s = stepsOf(root,i)
d = dir(fullfile(root,sprintf('long_run_%d',i),'diablo.saved.*')); s = sort(cellfun(@(x) str2double(x(end-6:end)),{d.name})); s = s(251:end);
end
function [m,s,p] = stats(segs), X = [segs{:}]; m = mean(X,2); s = std(X,0,2); p = s/sqrt(mean(s.^2)); end
function b = bounds(segs,m,s), U = ([segs{:}]-m)./s; b.lo = min(U,[],2); b.hi = max(U,[],2); end
function C = projectQ(Q,bas)
F = fft(reshape(Q,256,256,2,[]),[],2)/sqrt(256); C = zeros(bas.r,size(Q,2));
for t = 1:numel(bas.blocks)
    b = bas.blocks{t}; fb = reshape(F(:,b.f,:,:),512,[]);
    if b.real_mode, C(b.rows,:) = b.U'*real(fb); else, c = b.U'*fb; C(b.rows,:) = sqrt(2)*[real(c);imag(c)]; end
end
end
function Q = readQ(root,i,ts,op)
Q = zeros(2*256*256,numel(ts));
for j = 1:numel(ts)
    s = diablo_restart('read',fullfile(root,sprintf('long_run_%d',i),sprintf('diablo.saved.%07d',ts(j))));
    Q(:,j) = [reshape(diablo_transform('inverse',s.u_hat,op),[],1); reshape(diablo_transform('inverse',s.w_hat,op),[],1)];
end
end

