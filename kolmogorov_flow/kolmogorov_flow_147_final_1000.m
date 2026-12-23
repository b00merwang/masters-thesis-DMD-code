% Code 147: final 1000-mode model: tuned rank-200 large scales (feature type chosen on runs 8+9) + the Code 136
% small-scale model with stochastic closure; tested once on sealed run 26 (PROTOCOL_147_final_1000_mode.md).
% Dry run (C147_DRY=1): tiny settings, short training, runs 6-7 stand in for run 26.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
DRY = strcmp(getenv('C147_DRY'),'1'); dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_147'); if DRY, out = fullfile(root,'long_147_dry'); end; if ~isfolder(out), mkdir(out); end
assert(DRY || ~isfile(fullfile(out,'long_147_results.mat')),'Code 147 has already been run.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg'); steps = L.steps; holdout = 1000;
TRN = [1 2 10 11 12 13 14 15]; HO = [8 9]; TE = 26; NS = 5; NL = 20000; Nsm = 2000; nfr = 2000; NM = 20; maxTr = Inf;
if DRY, TE = [6 7]; NS = 2; NL = 600; Nsm = 200; nfr = 200; NM = 5; maxTr = 600; fprintf('DRY RUN: tiny settings, short training, runs 6-7 stand in for run 26\n'); end
H = 40; k = 256; nq = k/2+1; fw = 2*ones(nq,1); fw([1 end]) = 1; batch = 50; T0 = tic; lamL = 1e-7; BETA = 1; CLIP = true; peak = 0; types = ["cos","relu","tanh","quad"];
%% 1. Basis (as Code 135, with Code 71's stored rank-200 vectors first in each block)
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
bases = cell(2,1); rk = [200 1000];
for iR = 1:2
    counts = allocateRanks(sv,fw,rk(iR)); bl = {}; next = 1;
    for j = find(counts)', m = counts(j); wgt = 2-(fw(j) == 1); rows = next:next+wgt*m-1; next = rows(end)+1; bl{end+1} = struct('f',j,'rows',rows,'m',m,'real_mode',fw(j) == 1,'U',vec{j}(:,1:m)); end %#ok<SAGROW>
    bases{iR} = struct('r',rk(iR),'counts',counts,'blocks',{bl});
end
assert(isequal(bases{1}.counts,B71.counts),'rank-200 allocation differs from Code 71');
c2 = bases{1}.counts; small = [];
for t = 1:numel(bases{2}.blocks), b = bases{2}.blocks{t}; extra = (c2(b.f)+1):b.m; if b.real_mode, small = [small b.rows(extra)]; else, small = [small b.rows(extra) b.rows(b.m+extra)]; end, end %#ok<AGROW>
big = bigRows(bases); assert(numel(small) == 800 && numel(big) == 200); fprintf('bases built (%.0f s)\n',toc(T0));
%% 2. Project training and hold-out runs (run 26 is not read here)
X = cell(1,26); FE = cell(1,26);
for i = [TRN HO], [X{i},FE{i}] = projRun(root,i,steps,bases{2},dop,batch,maxTr); fprintf('run %d projected (%d saves) (%.0f s)\n',i,size(X{i},2),toc(T0)); end
assert(max(abs(X{1}(big,:)-L.Bs{L.cfg.ranks == 200,1}(:,1:size(X{1},2))),[],'all') < 1e-8,'rank-200 coordinates differ from Code 71');
trL = cellfun(@(x) x(big,:),X(TRN),'UniformOutput',false); trS = cellfun(@(x) x(small,:),X(TRN),'UniformOutput',false);
[mL,sL,pL] = stats(trL); stL = bounds(trL,mL,sL); [mS,sS] = stats(trS);
EtrL = mean(cell2mat(cellfun(@(x) sum(x.^2,1),trL,'UniformOutput',false))); EtrS = mean(cell2mat(cellfun(@(x) sum(x.^2,1),trS,'UniformOutput',false))); clear trL trS
U = cell(1,26); Sg = cell(1,26); for i = [TRN HO], U{i} = (X{i}(big,:)-mL)./sL; Sg{i} = (X{i}(small,:)-mS)./sS; end
org = cell(1,26); for i = HO, org{i} = 51:20:size(X{i},2)-H; end
i0 = min(1001,size(U{1},2));
%% 3. Large scales: feature type chosen on the hold-out Q20 (runs 8+9); N, ridge, rule fixed at Code 138's values
Yt = cell(1,4); Ufrt = cell(1,4); qho = inf(1,4); tlog = {};
for ty = 1:4
    Yty = cell(1,26); for i = HO, Yty{i} = 0; end
    for q = 1:NS
        rf = rfMakeT(types(ty),NL,pL,q); [G,Am] = rfGram(U(TRN),rf); Mq = rfSolve(G,Am,lamL,rf,200); clear G Am; peak = max(peak,memUsed());
        for i = HO, Yty{i} = Yty{i}+rfBatch(Mq,U{i}(:,org{i}),H,BETA,CLIP,stL)/NS; end
        if q == 1, Ufrt{ty} = [U{1}(:,i0) squeeze(rfBatch(Mq,U{1}(:,i0),nfr,BETA,CLIP,stL))]; end
        clear Mq
    end
    Yt{ty} = Yty; qho(ty) = hoQ20(Yty,X,FE,big,mL,sL,HO,org);
    tlog{end+1} = sprintf('%s %.4f',types(ty),qho(ty)); fprintf('feature type %s: hold-out Q20 %.4f (%.0f s)\n',types(ty),qho(ty),toc(T0)); %#ok<SAGROW>
end
[~,tyb] = min(qho); Yl = Yt{tyb}; Ufr = Ufrt{tyb}; clear Yt
fprintf('Large-scale feature type fixed: %s\n',types(tyb));
%% 4. Small-scale model: choices on the hold-out (small-scale error over h = 1..5 saves), driven by the chosen model
phi = rfMake(0.25,Nsm,1:200,pL,1); clog = {}; best = struct('d',1,'lam',1e-4);
cand = {}; for d = 1:3, cand{end+1} = struct('d',d,'lam',1e-4); end %#ok<SAGROW>
[best,clog] = choose(cand,best,clog,'delays',Sg,U,Yl,TRN,HO,org,phi,Ufr,i0);
cand = {}; for lam = [1e-6 1e-4 1e-2], cand{end+1} = struct('d',best.d,'lam',lam); end %#ok<SAGROW>
[best,clog] = choose(cand,best,clog,'ridge',Sg,U,Yl,TRN,HO,org,phi,Ufr,i0);
fprintf('Small-scale model fixed: d = %d, ridge %g\n',best.d,best.lam);
tic; [Ksm,Sig] = smallFit(Sg,U,TRN,best.d,best.lam,phi); tfS = toc; Ch = chol(Sig+1e-10*eye(800),'lower');
a1 = arFit(Sg,TRN);
save(fullfile(out,'choices_147.mat'),'tyb','qho','tlog','best','clog','-v7');
%% 5. Sealed test: read run 26 once (dry run: runs 6-7); refit the chosen type and the cosine baseline (same seeds)
for i = TE
    [X{i},FE{i}] = projRun(root,i,[],bases{2},dop,batch,Inf); U{i} = (X{i}(big,:)-mL)./sL; Sg{i} = (X{i}(small,:)-mS)./sS; org{i} = 51:20:size(X{i},2)-H;
    fprintf('test run %d projected (%d saves, %d origins) (%.0f s)\n',i,size(X{i},2),numel(org{i}),toc(T0));
end
Yc = cell(1,26); Yb = cell(1,26); for i = TE, Yc{i} = 0; Yb{i} = 0; end; tfL = zeros(NS,1); tpL = zeros(NS,1);
for q = 1:NS
    rf = rfMakeT(types(tyb),NL,pL,q); tic; [G,Am] = rfGram(U(TRN),rf); Mq = rfSolve(G,Am,lamL,rf,200); tfL(q) = toc; clear G Am; peak = max(peak,memUsed());
    for i = TE, Yc{i} = Yc{i}+rfBatch(Mq,U{i}(:,org{i}),H,BETA,CLIP,stL)/NS; end
    o20 = org{TE(1)}(round(linspace(1,numel(org{TE(1)}),20))); t1 = zeros(20,1);
    for j = 1:20, tic; rfBatch(Mq,U{TE(1)}(:,o20(j)),20,BETA,CLIP,stL); t1(j) = toc; end; tpL(q) = median(t1); clear Mq
    if tyb > 1
        rf = rfMakeT("cos",NL,pL,q); [G,Am] = rfGram(U(TRN),rf); Mq = rfSolve(G,Am,lamL,rf,200); clear G Am
        for i = TE, Yb{i} = Yb{i}+rfBatch(Mq,U{i}(:,org{i}),H,BETA,CLIP,stL)/NS; end; clear Mq
    end
    fprintf('test-stage large-scale seed %d (%.0f s)\n',q,toc(T0));
end
if tyb == 1, Yb = Yc; end
%% 6. Small-scale forecasts and scores on the test run
R = struct(); tens = zeros(20,1);
for i = TE
    no = numel(org{i}); Ys = smallFore(Ksm,Sg{i},U{i},Yc{i},org{i},H,best.d,phi);
    Yar = zeros(800,H,no); for h = 1:H, Yar(:,h,:) = reshape((a1.^h).*Sg{i}(:,org{i}),800,1,no); end
    Ens = zeros(800,H,no,NM); rng(1); for e = 1:NM, Ens(:,:,:,e) = smallFore(Ksm,Sg{i},U{i},Yc{i},org{i},H,best.d,phi,Ch); end
    if i == TE(1), oo = org{i}(round(linspace(1,no,20))); for j = 1:20, jj = find(org{i} == oo(j),1); tic; for e = 1:NM, smallFore(Ksm,Sg{i},U{i},Yc{i}(:,1:20,jj),oo(j),20,best.d,phi,Ch); end; tens(j) = toc; end; end
    Str = X{i}(small,:); Ltr = X{i}(big,:); es = zeros(H,no,4); fullE = zeros(H,no,3); fe = zeros(H,no);
    for j = 1:no
        o = org{i}(j); T = Str(:,o+(1:H)); Tl = Ltr(:,o+(1:H)); fe(:,j) = FE{i}(o+(1:H))';
        Fs = {mS+sS.*Ys(:,:,j), mS+sS.*Yar(:,:,j), repmat(Str(:,o),1,H), repmat(mS,1,H)};
        for a = 1:4, es(:,j,a) = sum((Fs{a}-T).^2,1)'; end
        el = sum((mL+sL.*Yc{i}(:,:,j)-Tl).^2,1)'; elb = sum((mL+sL.*Yb{i}(:,:,j)-Tl).^2,1)';
        pe2 = max(fe(:,j)-sum(X{i}(:,o+(1:H)).^2,1)',0); pe1 = max(fe(:,j)-sum(Tl.^2,1)',0);
        fullE(:,j,1) = el+es(:,j,1)+pe2; fullE(:,j,2) = elb+pe1; fullE(:,j,3) = el+pe1;   % full model, baseline, chosen large part alone
    end
    Qh = @(E,hh) sqrt(sum(E(hh,:),1)./sum(fe(hh,:),1));
    for a = 1:3, R(i).Q2(a,:) = Qh(fullE(:,:,a),1:2); R(i).Q5(a,:) = Qh(fullE(:,:,a),1:5); R(i).Q20(a,:) = Qh(fullE(:,:,a),1:20); R(i).Q40(a,:) = Qh(fullE(:,:,a),1:H); end
    R(i).es = es; R(i).sprd = squeeze(mean(sum(var(Ens,0,4).*sS.^2,1),3)); R(i).rmseEM = squeeze(mean(sum((mS+sS.*mean(Ens,4)-reshape(Str(:,org{i}+(1:H)'),800,H,no)).^2,1),3));
end
%% 7. Decisions
P = @(f,a) cell2mat(arrayfun(@(i) R(i).(f)(a,:),TE,'UniformOutput',false));
g20 = bootGain(P('Q20',1),P('Q20',2)); g2 = bootGain(P('Q2',1),P('Q2',2)); g5 = bootGain(P('Q5',1),P('Q5',2)); g40 = bootGain(P('Q40',1),P('Q40',2));
rng(1); Sfr = smallRun(Ksm,Sg{1}(:,i0-best.d+1:i0),Ufr,best.d,phi,Ch); hf = nfr/2+2:nfr+1;
eS = mean(sum((mS+sS.*Sfr(:,hf)).^2,1))/EtrS; eL = mean(sum((mL+sL.*Ufr(:,hf)).^2,1))/EtrL;
acT = [acMean(Sg(TRN),1) acMean(Sg(TRN),5)]; acM = [acMean({Sfr(:,hf)},1) acMean({Sfr(:,hf)},5)];
p1 = g20(3) < 0.01; p2 = g2(1) < -0.01 && g2(3) < 0; p3 = eS >= 0.8 && eS <= 1.2 && all(abs(acM-acT) <= 0.1);
fprintf('\nLarge-scale feature type (hold-out Q20): %s -> %s\n',strjoin(string(tlog),', '),types(tyb));
fprintf('Decision 1 (Q20 not worse than the baseline by more than 1%%): %+.1f%% [%+.1f, %+.1f] -> %s\n',100*g20,pf(p1));
fprintf('Decision 2 (Q2 better than the baseline by more than 1%%): %+.1f%% [%+.1f, %+.1f] -> %s\n',100*g2,pf(p2));
fprintf('Decision 3 (free run: small-scale energy ratio %.3f; lag-1/lag-5 autocorrelation %.3f/%.3f vs training %.3f/%.3f) -> %s\n',eS,acM,acT,pf(p3));
fprintf('All three: %s. Large-scale free-run energy ratio %.3f. Q5 %+.1f%% [%+.1f, %+.1f]; Q40 %+.1f%% [%+.1f, %+.1f]\n',pf(p1 && p2 && p3),eL,100*g5,100*g40);
nm3 = ["full model","baseline (rank 200 cosine)","chosen large part alone"];
for a = 1:3, fprintf('%-28s Q2 %.4f Q5 %.4f Q20 %.4f Q40 %.4f\n',nm3(a),rms(P('Q2',a)),rms(P('Q5',a)),rms(P('Q20',a)),rms(P('Q40',a))); end
hs = [1 2 5 10 20 40]; ES = cell2mat(arrayfun(@(i) R(i).es,TE,'UniformOutput',false)); cl = sum(ES(:,:,4),2)'; nm = ["small-scale model","AR(1)","persistence"];
for a = 1:3, fprintf('small-scale skill vs climatology, %-17s at h = %s: %s\n',nm(a),mat2str(hs),mat2str(1-sum(ES(hs,:,a),2)'./cl(hs),3)); end
E2 = @(a) ES(2,:,a); [s1,c1] = bootRatio(E2(1),E2(2)); fprintf('small-scale skill at h = 2 vs AR(1): %.3f [%.3f, %.3f]\n',s1,c1);
sp = mean(cell2mat(arrayfun(@(i) R(i).sprd(:),TE,'UniformOutput',false)),2)'; rm = mean(cell2mat(arrayfun(@(i) R(i).rmseEM(:),TE,'UniformOutput',false)),2)';
fprintf('small-scale spread/skill (ensemble of %d) at h = %s: %s\n',NM,mat2str(hs),mat2str(sqrt(sp(hs)./rm(hs)),3));
fprintf('cost: large model fit %.1f s/seed, %.1f ms per 20-step forecast/seed; small model fit %.1f s; %d-member small-scale ensemble %.1f ms per 20-step forecast; peak MATLAB memory %.1f GB\n',mean(tfL),1e3*mean(tpL),tfS,NM,1e3*median(tens),peak);
for i = TE, fprintf('run %d: %d origins\n',i,numel(org{i})); end
if DRY, nmf = 'long_147_dry_results.mat'; else, nmf = 'long_147_results.mat'; end
save(fullfile(out,nmf),'R','tyb','qho','best','clog','g2','g5','g20','g40','eS','eL','acT','acM','p1','p2','p3','-v7'); fprintf('Code 147 finished (%.0f s).\n',toc(T0));

% ============================================================== helpers
function g = memUsed(), try, [u,~] = memory; g = u.MemUsedMATLAB/2^30; catch, g = NaN; end, end
function [best,clog] = choose(cand,best,clog,name,Sg,U,Yl,TRN,HO,org,phi,Ufr,i0)
q = inf(1,numel(cand));
for a = 1:numel(cand)
    c = cand{a}; K = smallFit(Sg,U,TRN,c.d,c.lam,phi);
    Sf = smallRun(K,Sg{1}(:,i0-c.d+1:i0),Ufr,c.d,phi,[]); if ~all(isfinite(Sf(:))) || mean(sum(Sf(:,end-99:end).^2,1)) > 100*800, fprintf('  %s: d = %d, ridge %g excluded (free run grows)\n',name,c.d,c.lam); continue; end
    num = 0; den = 0;
    for i = HO, Y = smallFore(K,Sg{i},U{i},Yl{i}(:,1:5,:),org{i},5,c.d,phi); for h = 1:5, T = Sg{i}(:,org{i}+h); num = num+sum((squeeze(Y(:,h,:))-T).^2,'all'); den = den+sum(T.^2,'all'); end, end
    q(a) = sqrt(num/den);
end
[~,a] = min(q); best = cand{a}; clog{end+1} = sprintf('%s: %s -> d = %d, ridge %g',name,mat2str(q,4),best.d,best.lam); fprintf('%s\n',clog{end});
end
function [K,Sig] = smallFit(Sg,U,TRN,d,lam,phi)
nz = 800*d+size(phi.W,1)+1; G = zeros(nz); A = zeros(800,nz);
for t = TRN, [Z,T] = smallDesign(Sg{t},U{t},d,phi); G = G+Z*Z'; A = A+T*Z'; end
K = A/(G+lam*mean(diag(G))*eye(nz));
if nargout > 1, Sig = 0; n = 0; for t = TRN, [Z,T] = smallDesign(Sg{t},U{t},d,phi); Rr = T-K*Z; Sig = Sig+Rr*Rr'; n = n+size(Rr,2); end, Sig = Sig/n; end
end
function [Z,T] = smallDesign(S,U,d,phi)
n = size(S,2); ks = d:n-1; Z = zeros(800*d+size(phi.W,1)+1,numel(ks));
for l = 0:d-1, Z(800*l+(1:800),:) = S(:,ks-l); end
Z(800*d+1:end-1,:) = rfFeat(U(:,ks),phi); Z(end,:) = 1; T = S(:,ks+1);
end
function Y = smallFore(K,S,U,Yl,org,H,d,phi,Ch)
no = numel(org); Y = zeros(800,H,no); hist = zeros(800*d,no); for l = 0:d-1, hist(800*l+(1:800),:) = S(:,org-l); end
u = U(:,org); noisy = nargin > 8 && ~isempty(Ch);
for h = 1:H
    s = K*[hist; rfFeat(u,phi); ones(1,no)]; if noisy, s = s+Ch*randn(800,no); end
    Y(:,h,:) = reshape(s,800,1,no); hist = [s; hist(1:800*(d-1),:)]; u = reshape(Yl(:,h,:),[],no);
end
end
function S = smallRun(K,S0,Ufr,d,phi,Ch)
n = size(Ufr,2)-1; S = zeros(800,n+1); S(:,1) = S0(:,end); hist = reshape(fliplr(S0),[],1); noisy = ~isempty(Ch);
for t = 1:n
    s = K*[hist; rfFeat(Ufr(:,t),phi); 1]; if noisy, s = s+Ch*randn(800,1); end
    S(:,t+1) = s; hist = [s; hist(1:800*(d-1))];
end
end
function a = arFit(Sg,TRN), num = 0; den = 0; for t = TRN, num = num+sum(Sg{t}(:,2:end).*Sg{t}(:,1:end-1),2); den = den+sum(Sg{t}(:,1:end-1).^2,2); end, a = num./den; end
function s = arNoise(Sg,TRN,a), v = 0; n = 0; for t = TRN, r = Sg{t}(:,2:end)-a.*Sg{t}(:,1:end-1); v = v+sum(r.^2,2); n = n+size(r,2); end, s = sqrt(v/n); end
function c = acMean(Ss,lag)
num = 0; den = 0;
for q = 1:numel(Ss), Z = Ss{q}-mean(Ss{q},2); num = num+sum(Z(:,1+lag:end).*Z(:,1:end-lag),2); den = den+sum(Z(:,1:end-lag).^2,2); end
c = mean(num./den);
end
function [s,ci] = bootRatio(a,b)
s = 1-sum(a)/sum(b); no = numel(a); rng(1); nb = ceil(no/5); bt = zeros(10000,1);
for t = 1:10000, s0 = randi(no-4,nb,1); ix = reshape((s0+(0:4))',[],1); ix = ix(1:no); bt(t) = 1-sum(a(ix))/sum(b(ix)); end
ci = prctile(bt,[2.5 97.5]);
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
function Y = rfBatch(M,U,H,beta,clip,stb,org,H2,beta2)
if nargin > 6, U = U(:,org); H = H2; beta = beta2; end
r = M.r; K = M.K; rf = M.rf; no = size(U,2); Y = zeros(r,H,no); psi = [U; rfFeat(U,rf)];
for h = 1:H
    p = K*psi; u = p(1:r,:); if clip, u = min(max(u,stb.lo),stb.hi); end
    if beta == 1, psi = [u; rfFeat(u,rf)]; elseif beta == 0, psi = p; else, psi = (1-beta)*p+beta*[u; rfFeat(u,rf)]; end
    Y(:,h,:) = reshape(u,r,1,no);
end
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
function rf = rfMakeT(type,N,pre,seed)
if type == "cos", rf = rfMake(0.25,N,1:200,pre,seed); return; end
d = 200; rng(seed); rf.W = randn(N,d)/sqrt(d); rf.sel = 1:d; rf.pre = pre; rf.type = type;
if type == "quad", rf.C = randn(N,d)/sqrt(d); rf.b = zeros(N,1); else, rf.b = 2*rand(N,1)-1; end
end
function q = hoQ20(Y,X,FE,big,mL,sL,HO,org)
v = [];
for i = HO
    for j = 1:numel(org{i})
        o = org{i}(j); Xt = X{i}(big,o+(1:20)); Fc = mL+sL.*Y{i}(:,1:20,j); e = sum((Fc-Xt).^2,1); fe = FE{i}(o+(1:20)); pe = max(fe-sum(Xt.^2,1),0);
        v(end+1) = sqrt((sum(e)+sum(pe))/sum(fe)); %#ok<AGROW>
    end
end
q = sqrt(mean(v.^2));
end
function s = pf(b), if b, s = "PASS"; else, s = "FAIL"; end, end
function rf = rfMake(scale,N,sel,pre,seed), d = numel(sel); rng(seed); rf.W = scale*randn(N,d)/sqrt(d); rf.b = 2*pi*rand(N,1); rf.sel = sel; rf.pre = pre; rf.type = "cos"; end
function [G,A] = rfGram(segs,rf)
n = size(rf.W,1)+size(segs{1},1); G = zeros(n); A = zeros(n); ch = 2000;
for q = 1:numel(segs)
    Z = segs{q}; nt = size(Z,2);
    for f = 1:ch:nt-1, c = f:min(f+ch,nt); P = [Z(:,c); rfFeat(Z(:,c),rf)]; G = G+P(:,1:end-1)*P(:,1:end-1)'; A = A+P(:,2:end)*P(:,1:end-1)'; end
end
end
function M = rfSolve(G,A,lam,rf,r), M.rf = rf; M.r = r; M.K = A/(G+lam*mean(diag(G))*eye(size(G))); end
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
