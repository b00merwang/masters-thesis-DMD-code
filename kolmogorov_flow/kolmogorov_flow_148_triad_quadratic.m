% Code 148: data-driven quadratic model with triad structure at rank 1000 (operator inference), choices on runs 8+9,
% tested once on sealed run 27 (PROTOCOL_148_triad_quadratic.md).
% Dry run (C148_DRY=1): shortened training, 10 driving coordinates, runs 6-7 stand in for run 27.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
DRY = strcmp(getenv('C148_DRY'),'1'); dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_148'); if DRY, out = fullfile(root,'long_148_dry'); end; if ~isfolder(out), mkdir(out); end
assert(DRY || ~isfile(fullfile(out,'long_148_results.mat')),'Code 148 has already been run.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg'); steps = L.steps; holdout = 1000;
TRN = [1 2 10 11 12 13 14 15]; HO = [8 9]; TE = 27; NS = 5; NL = 20000; ND = 50; nfr = 2000; maxTr = Inf;
if DRY, TE = [6 7]; NS = 2; NL = 600; ND = 10; nfr = 200; maxTr = 600; fprintf('DRY RUN: shortened training, 10 driving coordinates, runs 6-7 stand in for run 27\n'); end
H = 40; k = 256; nq = k/2+1; fw = 2*ones(nq,1); fw([1 end]) = 1; batch = 50; T0 = tic; lamL = 1e-7; BETA = 1; CLIP = true; peak = 0; dtS = 0.2; nsub = 10; lams = [1e-6 1e-4 1e-2]; tgts = ["discrete","vector field"];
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
blkOf = zeros(1000,1); kxOf = zeros(1000,1); for t = 1:numel(bases{2}.blocks), b = bases{2}.blocks{t}; blkOf(b.rows) = t; kxOf(b.rows) = b.f-1; end
%% 2. Project training and hold-out runs (run 27 is not read here)
X = cell(1,27); FE = cell(1,27);
for i = [TRN HO], [X{i},FE{i}] = projRun(root,i,steps,bases{2},dop,batch,maxTr); fprintf('run %d projected (%d saves) (%.0f s)\n',i,size(X{i},2),toc(T0)); end
assert(max(abs(X{1}(big,:)-L.Bs{L.cfg.ranks == 200,1}(:,1:size(X{1},2))),[],'all') < 1e-8,'rank-200 coordinates differ from Code 71');
[m,s] = stats(X(TRN)); stZ = bounds(X(TRN),m,s); Z = cell(1,27); for i = [TRN HO], Z{i} = (X{i}-m)./s; end
[~,ord] = sort(s.^2,'descend'); Dset = ord(1:ND);
St = quadStructure(blkOf,kxOf,Dset); fprintf('%d blocks; features per block: min %d, median %d, max %d (%.0f s)\n',numel(St),min([St.nf]),median([St.nf]),max([St.nf]),toc(T0));
org = cell(1,27); for i = HO, org{i} = 51:20:size(X{i},2)-H; end
i0 = min(1001,size(Z{1},2)); EtrL = mean(cell2mat(cellfun(@(x) sum(x(big,:).^2,1),X(TRN),'UniformOutput',false))); EtrS = mean(cell2mat(cellfun(@(x) sum(x(small,:).^2,1),X(TRN),'UniformOutput',false)));
%% 3. Quadratic models: two targets x three ridges, chosen on the hold-out small-scale error at h = 5
Mq = cell(2,3); qho = inf(2,3); tfit = zeros(1,2); clog = {};
for tg = 1:2
    tic; [G,A] = quadGram(Z(TRN),St,tg,dtS); tfit(tg) = toc; peak = max(peak,memUsed());
    for il = 1:3
        Mq{tg,il} = quadSolve(G,A,lams(il),St,tg);
        num = 0; ok = true;
        for i = HO
            Y = quadFore(Mq{tg,il},Z{i}(:,org{i}),5,dtS,nsub,stZ,St); if ~all(isfinite(Y(:))), ok = false; break; end
            T = Z{i}(:,org{i}+5); num = num+sum(((Y(small,5,:)-reshape(T(small,:),800,1,[])).*s(small)).^2,'all');
        end
        if ok, qho(tg,il) = num; end
        clog{end+1} = sprintf('%s, ridge %g: hold-out h=5 small-scale SSE %.6g',tgts(tg),lams(il),qho(tg,il)); fprintf('%s (%.0f s)\n',clog{end},toc(T0)); %#ok<SAGROW>
    end
    clear G A
end
assert(any(isfinite(qho(:))),'every setting produced non-finite hold-out forecasts');
[~,kb] = min(reshape(qho',1,[])); il = mod(kb-1,3)+1; tg = (kb-il)/3+1; MQ = Mq{tg,il}; clear Mq
fprintf('Quadratic model fixed: %s, ridge %g\n',tgts(tg),lams(il));
a1 = arFit(cellfun(@(x) x(small,:),Z(TRN),'UniformOutput',false),1:numel(TRN));
save(fullfile(out,'choices_148.mat'),'tg','il','qho','clog','Dset','-v7');
%% 4. Sealed test: read run 27 once (dry run: runs 6-7)
for i = TE, [X{i},FE{i}] = projRun(root,i,[],bases{2},dop,batch,Inf); Z{i} = (X{i}-m)./s; org{i} = 51:20:size(X{i},2)-H; fprintf('test run %d projected (%d saves, %d origins) (%.0f s)\n',i,size(X{i},2),numel(org{i}),toc(T0)); end
Yq = cell(1,27); tq = zeros(20,1);
for i = TE
    Yq{i} = quadFore(MQ,Z{i}(:,org{i}),H,dtS,nsub,stZ,St);
    if i == TE(1), o20 = org{i}(round(linspace(1,numel(org{i}),20))); for j = 1:20, tic; quadFore(MQ,Z{i}(:,o20(j)),20,dtS,nsub,stZ,St); tq(j) = toc; end; end
end
fprintf('quadratic test forecasts done (%.0f s)\n',toc(T0));
% baseline: tuned rank-200 cosine random-feature model (Codes 138/139 settings), refitted on the same runs
trL = cellfun(@(x) x(big,:),X(TRN),'UniformOutput',false); [mL,sL,pL] = stats(trL); stL = bounds(trL,mL,sL); UL = cellfun(@(x) (x-mL)./sL,trL,'UniformOutput',false); clear trL
Yb = cell(1,27); for i = TE, Yb{i} = 0; end; tfL = zeros(NS,1);
for q = 1:NS
    rf = rfMakeT("cos",NL,pL,q); tic; [G,Am] = rfGram(UL,rf); Mb = rfSolve(G,Am,lamL,rf,200); tfL(q) = toc; clear G Am; peak = max(peak,memUsed());
    for i = TE, Yb{i} = Yb{i}+rfBatch(Mb,(X{i}(big,org{i})-mL)./sL,H,BETA,CLIP,stL)/NS; end; clear Mb
    fprintf('baseline seed %d (%.0f s)\n',q,toc(T0));
end
%% 5. Scores
R = struct();
for i = TE
    no = numel(org{i}); es = zeros(H,no,3); eq = zeros(H,no); eb = eq; fe = eq; elq = eq; nb = eq;
    for j = 1:no
        o = org{i}(j); T = X{i}(:,o+(1:H)); fe(:,j) = FE{i}(o+(1:H))'; Fq = m+s.*Yq{i}(:,:,j); Fb = mL+sL.*Yb{i}(:,:,j);
        Far = m(small)+s(small).*((a1.^(1:H)).*Z{i}(small,o)); Fcl = repmat(m(small),1,H);
        es(:,j,1) = sum((Fq(small,:)-T(small,:)).^2,1)'; es(:,j,2) = sum((Far-T(small,:)).^2,1)'; es(:,j,3) = sum((Fcl-T(small,:)).^2,1)';
        pe2 = max(fe(:,j)-sum(T.^2,1)',0); pe1 = max(fe(:,j)-sum(T(big,:).^2,1)',0);
        eq(:,j) = sum((Fq-T).^2,1)'+pe2; eb(:,j) = sum((Fb-T(big,:)).^2,1)'+pe1;
        elq(:,j) = sum((Fq(big,:)-T(big,:)).^2,1)'; nb(:,j) = sum(T(big,:).^2,1)'; R(i).elb(:,j) = sum((Fb-T(big,:)).^2,1)';
    end
    Qh = @(E,hh) sqrt(sum(E(hh,:),1)./sum(fe(hh,:),1));
    for f = ["Q2","Q5","Q20","Q40"], hh = 1:str2double(extractAfter(f,1)); R(i).(f) = [Qh(eq,hh); Qh(eb,hh)]; end
    R(i).es = es; R(i).elq = elq; R(i).nb = nb;
end
P = @(f,a) cell2mat(arrayfun(@(i) R(i).(f)(a,:),TE,'UniformOutput',false));
ES = cell2mat(arrayfun(@(i) R(i).es,TE,'UniformOutput',false));
[s5,c5] = bootRatio(ES(5,:,1),ES(5,:,2)); p1 = s5 >= 0.01 && c5(1) > 0;
g = bootGain(P('Q20',1),P('Q20',2)); if g(1) < -0.01 && g(3) < 0, v = "quadratic model better"; elseif g(1) > 0.01 && g(2) > 0, v = "rank-200 model better"; else, v = "no meaningful difference"; end
fprintf('\nHold-out choices: %s\n',strjoin(string(clog),' | '));
fprintf('Decision 1 (small-scale skill at h = 5 vs AR(1)): %.3f [%.3f, %.3f] -> %s\n',s5,c5,pf(p1));
fprintf('Decision 2 (Q20, quadratic vs tuned rank 200): %+.1f%% [%+.1f, %+.1f] -> %s\n',100*g,v);
for f = ["Q2","Q5","Q20","Q40"], gf = bootGain(P(f,1),P(f,2)); fprintf('%-3s quadratic %.4f, rank 200 %.4f (%+.1f%% [%+.1f, %+.1f])\n',f,rms(P(f,1)),rms(P(f,2)),100*gf); end
hs = [1 2 5 10 20 40]; cl = sum(ES(:,:,3),2)';
fprintf('small-scale skill vs climatology at h = %s: quadratic %s, AR(1) %s\n',mat2str(hs),mat2str(1-sum(ES(hs,:,1),2)'./cl(hs),3),mat2str(1-sum(ES(hs,:,2),2)'./cl(hs),3));
fprintf('small-scale skill vs AR(1) at h = %s: %s\n',mat2str(hs),mat2str(1-sum(ES(hs,:,1),2)'./sum(ES(hs,:,2),2)',3));
NB = sum(cell2mat(arrayfun(@(i) R(i).nb,TE,'UniformOutput',false)),2)';
fprintf('large-scale error at h = %s: quadratic %s, rank 200 %s\n',mat2str(hs),mat2str(sqrt(sum(cell2mat(arrayfun(@(i) R(i).elq,TE,'UniformOutput',false)),2)'./NB),3),mat2str(sqrt(sum(cell2mat(arrayfun(@(i) R(i).elb,TE,'UniformOutput',false)),2)'./NB),3));
Zf = quadFore(MQ,Z{1}(:,i0),nfr,dtS,nsub,stZ,St); Zf = squeeze(Zf); hf = nfr/2+1:nfr; Xf = m+s.*Zf(:,hf);
eL = mean(sum(Xf(big,:).^2,1))/EtrL; eS = mean(sum(Xf(small,:).^2,1))/EtrS;
acT = [acMean(cellfun(@(x) x(small,:),Z(TRN),'UniformOutput',false),1) acMean(cellfun(@(x) x(small,:),Z(TRN),'UniformOutput',false),5)]; acM = [acMean({Zf(small,hf)},1) acMean({Zf(small,hf)},5)];
fprintf('free run: energy ratio large %.3f small %.3f; small-scale lag-1/lag-5 autocorrelation %.3f/%.3f vs training %.3f/%.3f; clipped fraction %.3f\n',eL,eS,acM,acT,mean(Zf(:,hf) <= stZ.lo | Zf(:,hf) >= stZ.hi,'all'));
fprintf('cost: quadratic Gram %.1f / %.1f s (discrete / vector field), %.1f ms per 20-save forecast; rank 200 fit %.1f s/seed; peak MATLAB memory %.1f GB\n',tfit,1e3*median(tq),mean(tfL),peak);
for i = TE, fprintf('run %d: %d origins\n',i,numel(org{i})); end
if DRY, nmf = 'long_148_dry_results.mat'; else, nmf = 'long_148_results.mat'; end
save(fullfile(out,nmf),'R','tg','il','qho','clog','s5','c5','p1','g','v','eL','eS','acT','acM','-v7'); fprintf('Code 148 finished (%.0f s).\n',toc(T0));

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
% ============================================================== quadratic-model helpers
function St = quadStructure(blkOf,kxOf,Dset)
nb = max(blkOf); St = struct('rows',{},'P',{},'nf',{}); isD = false(numel(blkOf),1); isD(Dset) = true;
for b = 1:nb
    rows = find(blkOf == b)'; kb = kxOf(rows(1)); P = zeros(0,2);
    for i = Dset(:)'
        j = find(kxOf(i)+kxOf == kb | abs(kxOf(i)-kxOf) == kb); j = j(~isD(j) | j >= i); P = [P; repmat(i,numel(j),1) j(:)]; %#ok<AGROW>
    end
    St(b).rows = rows; St(b).P = P; St(b).nf = 1+numel(rows)+size(P,1);
end
end
function F = quadFeat(Zs,S), F = [ones(1,size(Zs,2)); Zs(S.rows,:); Zs(S.P(:,1),:).*Zs(S.P(:,2),:)]; end
function [G,A] = quadGram(Zr,St,tg,dtS)
nb = numel(St); G = cell(nb,1); A = cell(nb,1); for b = 1:nb, G{b} = zeros(St(b).nf); A{b} = zeros(numel(St(b).rows),St(b).nf); end
for q = 1:numel(Zr)
    Zq = Zr{q}; n = size(Zq,2); if tg == 1, k = 1:n-1; else, k = 2:n-1; end
    for f = 1:2000:numel(k)
        kk = k(f:min(f+1999,end)); if tg == 1, T = Zq(:,kk+1); else, T = (Zq(:,kk+1)-Zq(:,kk-1))/(2*dtS); end
        for b = 1:nb, Fb = quadFeat(Zq(:,kk),St(b)); G{b} = G{b}+Fb*Fb'; A{b} = A{b}+T(St(b).rows,:)*Fb'; end
    end
end
end
function M = quadSolve(G,A,lam,St,tg)
M.tg = tg; M.W = cell(numel(St),1);
for b = 1:numel(St), M.W{b} = A{b}/(G{b}+lam*mean(diag(G{b}))*eye(size(G{b}))); end
end
function V = quadRHS(M,Zs,St), V = zeros(size(Zs)); for b = 1:numel(St), V(St(b).rows,:) = M.W{b}*quadFeat(Zs,St(b)); end, end
function Y = quadFore(M,Z0,H,dtS,nsub,stZ,St)
no = size(Z0,2); Y = zeros(size(Z0,1),H,no); z = Z0; dt = dtS/nsub;
for h = 1:H
    if M.tg == 1, z = quadRHS(M,z,St);
    else
        for u = 1:nsub, k1 = quadRHS(M,z,St); k2 = quadRHS(M,z+dt/2*k1,St); k3 = quadRHS(M,z+dt/2*k2,St); k4 = quadRHS(M,z+dt*k3,St); z = z+dt/6*(k1+2*k2+2*k3+k4); end
    end
    if ~all(isfinite(z(:))), Y(:) = NaN; return; end   % diverged: reported as non-finite (clipping would hide NaN)
    z = min(max(z,stZ.lo),stZ.hi); Y(:,h,:) = reshape(z,[],1,no);
end
end
