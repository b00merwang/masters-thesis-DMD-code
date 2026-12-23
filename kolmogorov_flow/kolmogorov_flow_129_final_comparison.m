% Code 129: sealed final comparison on runs 8 and 9 (PROTOCOL_129_final_comparison.md, approved before any read of runs 8-9).
% Training data: runs 1, 2, 10, 11. Selection: last 1000 saves of run 2. Test (read once, in section 6): runs 8 and 9.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
DRY = strcmp(getenv('C129_DRY'),'1'); TR = [8 9]; NS = 5; if DRY, TR = [6 7]; NS = 2; end
out = fullfile(root,'long_129'); if DRY, out = fullfile(root,'long_129_dry'); end; if ~isfolder(out), mkdir(out); end
if DRY, fprintf('DRY RUN: tiny models, development runs 6-7 stand in for the test\n'); end
assert(~isfile(fullfile(out,'long_129_results.mat')),'Code 129 has already been run.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','cfg'); ri = find(L.cfg.ranks == 200); bas = L.bases{ri}; r = bas.r;
st = @(i) stepsOf(root,i); H = 80; Hs = 40; holdout = 1000; batch = 50; cost = struct(); tic;

%% 1. Training data
B = cell(11,1); B{1} = L.Bs{ri,1}; B{2} = L.Bs{ri,2};
for i = [10 11], s = st(i); B{i} = zeros(r,numel(s)); for f = 1:batch:numel(s), c = f:min(f+batch-1,numel(s)); B{i}(:,c) = projectQ(readQ(root,i,s(c),dop),bas); end, end
n2 = size(B{2},2); Bh = B{2}(:,n2-holdout+1:end);
segF = {B{1},B{2},B{10},B{11}}; segS = {B{1},B{2}(:,1:n2-holdout),B{10},B{11}};
fprintf('training saves: %s (selection drops the last %d of run 2) (%.0f s)\n',mat2str(cellfun(@(x) size(x,2),segF)),holdout,toc);
[mS,sS,pS] = stats(segS); [mF,sF,pF] = stats(segF); ho = 1:20:holdout-H;
hoQ = @(F,o) sqrt(sum((F-Bh(:,o+(1:Hs))).^2,'all')/sum(Bh(:,o+(1:Hs)).^2,'all'));

%% 2. Analog forecaster: k on the hold-out
bkS = analogBank(segS,mS,sS,pS,H); q4 = zeros(3,1); kk = [1 5 20];
for a = 1:3, q4(a) = mean(arrayfun(@(o) hoQ(analogF(bkS,(Bh(:,o)-mS)./sS.*pS,kk(a),Hs,mS,sS),o),ho)); end
[~,a] = min(q4); kA = kk(a); fprintf('analog: hold-out Q40 %s -> k = %d\n',mat2str(q4',4),kA);
tic0 = toc; bkF = analogBank(segF,mF,sF,pF,H); clear bkS; cost.analog_fit = toc-tic0;

%% 3. Global DMD (rank 200)
tic0 = toc; A = dmdFit(segF,mF,sF); cost.dmd_fit = toc-tic0;

%% 4. Random-feature EDMD, final version: ridge (K^h), then forecast rule, on the hold-out
lams = [1e-7 1e-6 1e-5]; N = 10000; if DRY, N = 300; end; stS = bounds(segS,mS,sS); qL = zeros(3,1); U0 = (Bh(:,ho)-mS)./sS;
for q = 1:NS
    rf = rfMake(0.25,N,1:r,pS,q); [G,Am] = rfGram(cellfun(@(x) (x-mS)./sS,segS,'UniformOutput',false),rf);
    for l = 1:3, M = rfSolve(G,Am,lams(l),rf,r); Y = mS+sS.*rfBatch(M,U0,Hs,0,false,stS); qL(l) = qL(l)+sum(arrayfun(@(j) hoQ(Y(:,:,j),ho(j)),1:numel(ho)))/NS/numel(ho); end
    clear G Am M
end
[~,l] = min(qL); lamF = lams(l); fprintf('RF final: hold-out Q40 by ridge %s -> %g (%.0f s)\n',mat2str(qL',4),lamF,toc);
rules = {"K^h",0,false; "clipped reprojection",1,true; "relaxed beta = 0.1",0.1,false}; qR = zeros(3,1);
for q = 1:NS
    rf = rfMake(0.25,N,1:r,pS,q); [G,Am] = rfGram(cellfun(@(x) (x-mS)./sS,segS,'UniformOutput',false),rf); M = rfSolve(G,Am,lamF,rf,r); clear G Am
    for k = 1:3, Y = mS+sS.*rfBatch(M,U0,Hs,rules{k,2},rules{k,3},stS); qR(k) = qR(k)+sum(arrayfun(@(j) hoQ(Y(:,:,j),ho(j)),1:numel(ho)))/NS/numel(ho); end
    clear M
end
[~,kR] = min(qR); fprintf('RF final: hold-out Q40 by rule %s -> %s (%.0f s)\n',mat2str(qR',4),rules{kR,1},toc);

%% 5. Neural networks, retrained on runs 1, 2, 10, 11 with their earlier settings (Codes 103 and 98)
c103.d = 5; c103.width = 256; c103.Htr = 20; c103.lr_max = 1e-3; c103.lr_fallback = 3e-4; c103.batch = 5000; c103.epochs = 100; c103.l2 = 1e-6; if DRY, c103.epochs = 1; end
[S0,T] = msSeqs(cellfun(@(x) (x-mF)./sF,segF,'UniformOutput',false),c103.d,c103.Htr); nets = cell(NS,1); tic0 = toc;
for q = 1:NS
    [net,~,ok] = trainMS(S0,T,r,c103,q,c103.lr_max); if ~ok, [net,~,ok] = trainMS(S0,T,r,c103,q,c103.lr_fallback); end
    nets{q} = net; fprintf('snapshot NN seed %d (finite %d), %.0f s\n',q,ok,toc-tic0);
end
cost.snapnn_fit = toc-tic0; clear S0 T
c98.nfeat = 200; c98.hidden = [200 200 200 200]; c98.lambda = 1; c98.wd = 1e-6; c98.lr_max = 1e-3; c98.batch = 5000; c98.epochs = 300; c98.Htr = 20; if DRY, c98.epochs = 1; end
cf = struct('name',"multistep",'const',0,'d',1,'multistep',1,'dmd',0); tic0 = toc;
[mods98,R98] = trainConf(cf,segF,[],c98,1:NS); cost.edmdnn_fit = toc-tic0; fprintf('EDMD with NN trained, %.0f s\n',cost.edmdnn_fit);
save(fullfile(out,'models_129.mat'),'nets','mods98','R98','kA','lamF','kR','qL','qR','q4','-v7');

%% 6. Test data (runs 8 and 9; runs 6 and 7 in a dry run), read once
TD = struct();
for i = TR
    s = st(i); n = numel(s); TD(i).B = zeros(r,n); TD(i).FE = zeros(1,n);
    for f = 1:batch:n, c = f:min(f+batch-1,n); Q = readQ(root,i,s(c),dop); TD(i).FE(c) = sum(Q.^2,1); TD(i).B(:,c) = projectQ(Q,bas); end
    TD(i).org = 51:20:n-H; fprintf('run %d: %d saves, %d origins (%.0f s)\n',i,n,numel(TD(i).org),toc);
end

%% 7. Forecasts on runs 8 and 9 (all origins batched)
nm = ["Persistence","Climatology","Global DMD","Analog k="+kA,"Snapshot NN","EDMD with NN","RF thesis (N=5000, K^h)", ...
      "RF final ("+rules{kR,1}+")","RF final rule: K^h","RF final rule: clipped","RF final rule: beta=0.1"];
F = cell(numel(nm),11); stF = bounds(segF,mF,sF);
for i = TR
    X0 = TD(i).B(:,TD(i).org); no = numel(TD(i).org); U0 = (X0-mF)./sF;
    F{1,i} = repmat(reshape(X0,r,1,no),1,H,1); F{2,i} = repmat(mF,1,H,no);
    t0 = toc; Ud = zeros(r,H,no); u = U0; for h = 1:H, u = A*u; Ud(:,h,:) = reshape(u,r,1,no); end, F{3,i} = mF+sF.*Ud; cost.dmd_f20(i) = (toc-t0)/no/4;
    t0 = toc; F{4,i} = zeros(r,H,no); for j = 1:no, F{4,i}(:,:,j) = analogF(bkF,U0(:,j).*pF,kA,H,mF,sF); end, cost.analog_f20(i) = (toc-t0)/no/4;
    t0 = toc; F{5,i} = snapF(nets,TD(i).B,TD(i).org,mF,sF,H,c103.d); cost.snapnn_f20(i) = (toc-t0)/no/4;
    t0 = toc; F{6,i} = edmdnnF(mods98,R98,X0,H); cost.edmdnn_f20(i) = (toc-t0)/no/4;
end
t0 = toc; Y8 = 0; Y9 = 0;
for q = 1:NS
    Nt = 5000; if DRY, Nt = 300; end; rf = rfMake(0.25,Nt,1:r,ones(r,1),q); [G,Am] = rfGram(cellfun(@(x) (x-mF)./sF,segF,'UniformOutput',false),rf); M = rfSolve(G,Am,1e-6,rf,r); clear G Am
    Y8 = Y8+rfBatch(M,(TD(TR(1)).B(:,TD(TR(1)).org)-mF)./sF,H,0,false,stF)/NS; Y9 = Y9+rfBatch(M,(TD(TR(2)).B(:,TD(TR(2)).org)-mF)./sF,H,0,false,stF)/NS; clear M
end
F{7,TR(1)} = mF+sF.*Y8; F{7,TR(2)} = mF+sF.*Y9; cost.rfthesis_total = toc-t0;
Yr = cell(3,11); for k = 1:3, for i = TR, Yr{k,i} = 0; end, end; t0 = toc; tfit = 0; tfc = 0;
for q = 1:NS
    t1 = toc; rf = rfMake(0.25,N,1:r,pF,q); [G,Am] = rfGram(cellfun(@(x) (x-mF)./sF,segF,'UniformOutput',false),rf); M = rfSolve(G,Am,lamF,rf,r); clear G Am; tfit = tfit+toc-t1;
    for k = 1:3, for i = TR
        t1 = toc; Yr{k,i} = Yr{k,i}+rfBatch(M,(TD(i).B(:,TD(i).org)-mF)./sF,H,rules{k,2},rules{k,3},stF)/NS; if k == kR, tfc = tfc+toc-t1; end
    end, end
    if q == 1, M1 = M; end
    clear M
end
for i = TR, for k = 1:3, F{8+k,i} = mF+sF.*Yr{k,i}; end, F{8,i} = F{8+kR,i}; end
cost.rffinal_fit_per_seed = tfit/NS; cost.rffinal_f20 = tfc/(numel(TD(TR(1)).org)+numel(TD(TR(2)).org))/4; fprintf('all forecasts done (%.0f s)\n',toc);

%% 8. Scores
S = struct();
for i = TR
    no = numel(TD(i).org); fe = zeros(H,no); pe = fe; cl = fe;
    for j = 1:no, o = TD(i).org(j); X = TD(i).B(:,o+(1:H)); fe(:,j) = TD(i).FE(o+(1:H))'; pe(:,j) = max(fe(:,j)-sum(X.^2,1)',0); end
    for m = 1:numel(nm)
        e = zeros(H,no); for j = 1:no, o = TD(i).org(j); e(:,j) = sum((F{m,i}(:,:,j)-TD(i).B(:,o+(1:H))).^2,1)'; end
        S(m,i).e = e; S(m,i).Q40 = sqrt((sum(e(1:40,:),1)+sum(pe(1:40,:),1))./sum(fe(1:40,:),1)); S(m,i).Q20 = sqrt((sum(e(1:20,:),1)+sum(pe(1:20,:),1))./sum(fe(1:20,:),1));
        S(m,i).curve = sqrt(sum(e+pe,2)./sum(fe,2))'; S(m,i).run = sum(any(sqrt((e+pe)./fe) > 2,1));
    end
    S(1,i).pe = pe; S(1,i).fe = fe;
end
a1 = TR(1); a2 = TR(2); cv = @(m) sqrt((sum(S(m,a1).e+S(1,a1).pe,2)+sum(S(m,a2).e+S(1,a2).pe,2))./(sum(S(1,a1).fe,2)+sum(S(1,a2).fe,2)))';
pq = @(m,f) [S(m,a1).(f) S(m,a2).(f)]; clim = cv(2);
fprintf('\n%-34s %7s %7s %8s  error at h = 5/10/20/40/80      useful horizon\n','model (runs 8+9)','Q20','Q40','runaways');
tab = zeros(numel(nm),9);
for m = 1:numel(nm)
    c = cv(m); k = find(c >= clim,1,'first'); if isempty(k) || m == 2, k = NaN; end
    tab(m,:) = [sqrt(mean(pq(m,'Q20').^2)) sqrt(mean(pq(m,'Q40').^2)) S(m,a1).run+S(m,a2).run c([5 10 20 40 80]) k];
    fprintf('%-34s %7.4f %7.4f %8d  %.3f/%.3f/%.3f/%.3f/%.3f  %g\n',nm(m),tab(m,:));
end

%% 9. Decisions
fprintf('\nC1/C2: final model vs each model (per-origin, runs 8+9 pooled; negative = final better)\n');
dec = strings(7,2); G1 = zeros(7,2,3);
for m = 1:7
    for f = 1:2
        fl = ["Q40","Q20"]; g = bootGain(pq(8,fl(f)),pq(m,fl(f))); G1(m,f,:) = g; dec(m,f) = "not better"; if g(1) < -0.01 && g(3) < 0, dec(m,f) = "better"; end
    end
    fprintf('  vs %-30s Q40 %+.1f%% [%+.1f, %+.1f] %s | Q20 %+.1f%% [%+.1f, %+.1f] %s\n',nm(m),100*squeeze(G1(m,1,:)),dec(m,1),100*squeeze(G1(m,2,:)),dec(m,2));
end
fprintf('C3: RF final rules, Q40 runs 8+9: K^h %.4f, clipped %.4f, beta=0.1 %.4f (chosen on hold-out: %s)\n',tab(9,2),tab(10,2),tab(11,2),rules{kR,1});
c8 = cv(8); c1 = cv(1); c4a = all(c8 < c1 & c8 < clim); fprintf('C4a: final beats persistence and climatology at every h <= 80: %d\n',c4a);
[ek,ekP,ekT] = spectra(F{8,a1},TD(a1).B,TD(a1).org,bas,root,st(a1),dop,a1); fprintf('C4b: energy in top 25%% of wavenumbers, forecast / truth at h = 20, 40: %.3f, %.3f; forecast / rank-200 truth: %.3f, %.3f\n',ek(1),ek(2),ekP(1),ekP(2));
nfr = 5000; if DRY, nfr = 200; end; uf = (B{1}(:,1001)-mF)./sF; Ufr = rfBatch(M1,uf,nfr,rules{kR,2},rules{kR,3},stF); Xfr = mF+sF.*Ufr; eRatio = mean(sum(Xfr(:,round(nfr/2)+1:end).^2,1))/mean(sum([segF{:}].^2,1));
c4c = abs(eRatio-1) <= 0.1; fprintf('C4c: free run (seed 1, 1000 time units) mean energy / training mean = %.3f -> within 10%%: %d\n',eRatio,c4c);
fprintf('C5: final error at t = 1, 2, 4, 8: %.3f %.3f %.3f %.3f (T200, Code 122 run 3: 0.070 0.093 0.169 0.452)\n',c8([5 10 20 40]));
fprintf('Cost: analog fit %.1f s; DMD fit %.2f s; snapshot NN training %.0f s (%d seeds); EDMD with NN training %.0f s (%d seeds); RF final fit %.0f s per seed\n',cost.analog_fit,cost.dmd_fit,cost.snapnn_fit,NS,cost.edmdnn_fit,NS,cost.rffinal_fit_per_seed);
fprintf('Cost per 20-step forecast (ms, batched over origins): DMD %.3f, analog %.2f, snapshot NN %.2f, EDMD with NN %.2f, RF final %.2f (%d seeds)\n',1e3*mean(cost.dmd_f20(TR)),1e3*mean(cost.analog_f20(TR)),1e3*mean(cost.snapnn_f20(TR)),1e3*mean(cost.edmdnn_f20(TR)),1e3*cost.rffinal_f20,NS);
save(fullfile(out,'long_129_results.mat'),'tab','nm','G1','dec','c4a','ek','ekP','ekT','eRatio','c4c','cost','kA','lamF','kR','qL','qR','q4','-v7');
fprintf('Code 129 finished (%.0f s).\n',toc);

% =============================================================== Code 129 helpers
function s = stepsOf(root,i)
d = dir(fullfile(root,sprintf('long_run_%d',i),'diablo.saved.*')); s = sort(cellfun(@(x) str2double(x(end-6:end)),{d.name})); s = s(251:end);
end
function [m,s,p] = stats(segs), X = [segs{:}]; m = mean(X,2); s = std(X,0,2); p = s/sqrt(mean(s.^2)); end
function b = bounds(segs,m,s), U = ([segs{:}]-m)./s; b.lo = min(U,[],2); b.hi = max(U,[],2); end
function A = dmdFit(segs,m,s)
X = []; Y = []; for q = 1:numel(segs), U = (segs{q}-m)./s; X = [X U(:,1:end-1)]; Y = [Y U(:,2:end)]; end %#ok<AGROW>
G = X*X'; A = (Y*X')/(G+1e-6*mean(diag(G))*eye(size(G)));
end
function bank = analogBank(segs,m,s,p,H)
bank.U = []; bank.v = []; off = 0;
for q = 1:numel(segs), U = (segs{q}-m)./s; n = size(U,2); bank.U = [bank.U U]; bank.v = [bank.v off+(1:n-H)]; off = off+n; end %#ok<AGROW>
bank.Z = p.*bank.U(:,bank.v); bank.zz = sum(bank.Z.^2,1);
end
function X = analogF(bank,z,k,Hs,m,s)
[~,nn] = mink(bank.zz-2*(z'*bank.Z),k); st = bank.v(nn); Fm = 0;
for a = 1:k, Fm = Fm+bank.U(:,st(a)+(1:Hs))/k; end
X = m+s.*Fm;
end
function Y = rfBatch(M,U,H,beta,clip,stb)
r = M.r; K = M.K; rf = M.rf; no = size(U,2); Y = zeros(r,H,no); psi = [U; rfFeat(U,rf)];
for h = 1:H
    p = K*psi; u = p(1:r,:); if clip, u = min(max(u,stb.lo),stb.hi); end
    if beta == 1, psi = [u; rfFeat(u,rf)]; elseif beta == 0, psi = p; else, psi = (1-beta)*p+beta*[u; rfFeat(u,rf)]; end
    Y(:,h,:) = reshape(u,r,1,no);
end
end
function Fo = snapF(nets,Bt,org,m,s,H,d)
r = size(Bt,1); no = numel(org); Uw = zeros(r,d,no); for j = 1:no, Uw(:,:,j) = (Bt(:,org(j)-d+1:org(j))-m)./s; end
Fo = zeros(r,H,no);
for h = 1:H
    x = zeros(d*r,no); for k = 0:d-1, x(k*r+(1:r),:) = squeeze(Uw(:,d-k,:)); end
    v = 0; for q = 1:numel(nets), v = v+double(extractdata(forward(nets{q},dlarray(x,"CB")))); end
    u = squeeze(Uw(:,d,:))+v/numel(nets); Uw = cat(2,Uw(:,2:end,:),reshape(u,r,1,no)); Fo(:,h,:) = reshape(m+s.*u,r,1,no);
end
end
function Fo = edmdnnF(mods,R,X0,H)
no = size(X0,2); U = 0; v0 = R.enc(X0);
for q = 1:numel(mods)
    p = liftC(mods{q}.net,v0,0); Uq = zeros(R.nu,H,no);
    for h = 1:H, p = mods{q}.K*p; Uq(:,h,:) = reshape(p(1:R.nu,:),R.nu,1,no); end
    U = U+Uq/numel(mods);
end
Fo = zeros(size(X0,1),H,no); for j = 1:no, Fo(:,:,j) = R.dec(U(:,:,j)); end
end
function [ek,ekP,ekT] = spectra(Fc,Bt,org,bas,root,s,dop,ir)
hs = [20 40]; js = round(linspace(1,numel(org),20)); ek = zeros(1,2); ekP = ek; ekT = ek;
for a = 1:2
    Ef = 0; Et = 0; Ep = 0;
    for j = js
        o = org(j); h = hs(a); Ef = Ef+shell(recon(Fc(:,h,j),bas)); Ep = Ep+shell(recon(Bt(:,o+h),bas)); Et = Et+shell(readQ(root,ir,s(o+h),dop));
    end
    kc = numel(Et); top = round(0.75*kc):kc; ek(a) = sum(Ef(top))/sum(Et(top)); ekP(a) = sum(Ef(top))/sum(Ep(top)); ekT(a) = sum(Et(top));
end
end
function E = shell(Q)
U = reshape(Q,256,256,2); E2 = sum(abs(fft2(U)).^2,3)/256^4; k = [0:127 -128:-1]; [kx,ky] = meshgrid(k,k); kr = round(sqrt(kx.^2+ky.^2));
E = accumarray(kr(:)+1,E2(:)); E = E(1:86)';
end

function F = rfFeat(U,rf), F = sqrt(2/size(rf.W,1))*cos(rf.W*(rf.pre.*U(rf.sel,:))+rf.b); end
function rf = rfMake(scale,N,sel,pre,seed), d = numel(sel); rng(seed); rf.W = scale*randn(N,d)/sqrt(d); rf.b = 2*pi*rand(N,1); rf.sel = sel; rf.pre = pre; end
function [G,A] = rfGram(segs,rf)
n = size(rf.W,1)+size(segs{1},1); G = zeros(n); A = zeros(n);
for q = 1:numel(segs), P = [segs{q}; rfFeat(segs{q},rf)]; X = P(:,1:end-1); Y = P(:,2:end); G = G+X*X'; A = A+Y*X'; end
end
function M = rfSolve(G,A,lam,rf,r), M.rf = rf; M.r = r; M.K = A/(G+lam*mean(diag(G))*eye(size(G))); end
function U = rfRoll(Ms,u,H)
U = zeros(numel(u),H); ps = cellfun(@(m) [u; rfFeat(u,m.rf)],Ms,'UniformOutput',false);
for h = 1:H, v = 0; for q = 1:numel(Ms), ps{q} = Ms{q}.K*ps{q}; v = v+ps{q}(1:Ms{q}.r); end, U(:,h) = v/numel(Ms); end
end
function g = bootGain(a,b)
no = numel(a); d = a-b; rng(1); nb = ceil(no/5); bt = zeros(10000,1);
for t = 1:10000, s0 = randi(no-4,nb,1); ix = reshape((s0+(0:4))',[],1); ix = ix(1:no); bt(t) = mean(d(ix))/mean(b(ix)); end
g = [mean(d)/mean(b), prctile(bt,[2.5 97.5])];
end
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
function Qr = recon(x,bas)
F = zeros(256,256,2);
for t = 1:numel(bas.blocks)
    b = bas.blocks{t}; xb = x(b.rows); k = size(b.U,2);
    if b.real_mode, v = b.U*xb; else, v = b.U*((xb(1:k)+1i*xb(k+1:end))/sqrt(2)); end
    F(:,b.f,:) = reshape(v,256,1,2);
end
Qr = ifft(F*sqrt(256),[],2,'symmetric');
end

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

function lr = oneCycle(it,total,lmax)
w = round(0.3*total);
if it <= w, lr = lmax*(0.04+0.96*it/w); else, lr = max(lmax*0.5*(1+cos(pi*(it-w)/(total-w))),1e-6); end
end


function [S0,T] = msSeqs(segs,d,Htr)
S0 = []; T = [];
for q = 1:numel(segs)
    U = segs{q}; [r,n] = size(U); t = d:n-Htr; Sx = zeros(d*r,numel(t));
    for k = 0:d-1, Sx(k*r+(1:r),:) = U(:,t-k); end
    Tq = zeros(r,numel(t),Htr); for h = 1:Htr, Tq(:,:,h) = U(:,t+h); end
    S0 = [S0 Sx]; T = cat(2,T,Tq); %#ok<AGROW>
end
end

function [net,hist,ok] = trainMS(S0,T,r,cfg,seed,lrmax)
rng(seed);
layers = [featureInputLayer(cfg.d*r,Normalization="none"); fullyConnectedLayer(cfg.width); tanhLayer
    fullyConnectedLayer(r,WeightsInitializer="zeros",BiasInitializer="zeros")];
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

