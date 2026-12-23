% Code 138: rank 1000 vs rank 200 with equal tuning (same choice procedure on runs 8+9), tested once on sealed run 19
% (PROTOCOL_138_fair_rank_comparison.md). Dry run (C138_DRY=1): tiny models, short training, runs 6-7 stand in for run 19.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
DRY = strcmp(getenv('C138_DRY'),'1'); dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_138'); if DRY, out = fullfile(root,'long_138_dry'); end; if ~isfolder(out), mkdir(out); end
assert(DRY || ~isfile(fullfile(out,'long_138_results.mat')),'Code 138 has already been run.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg'); steps = L.steps; holdout = 1000;
M129 = load(fullfile(root,'long_129','models_129.mat'),'lamF','kR'); assert(abs(M129.lamF-1e-6) < 1e-15 && M129.kR == 3,'Code 129 settings changed');
rules = {"K^h",0,false; "clipped reprojection",1,true; "relaxed beta = 0.1",0.1,false};
TRN = [1 2 10 11 12 13 14 15]; HO = [8 9]; TE = 19; NS = 5; Ns = [10000 15000 20000]; N129 = 10000; nfr = 2000; maxTr = Inf;
if DRY, TE = [6 7]; NS = 2; Ns = [300 450 600]; N129 = 300; nfr = 200; maxTr = 600; fprintf('DRY RUN: tiny models, short training, runs 6-7 stand in for run 19\n'); end
ranks = [200 1000]; H = 40; k = 256; nq = k/2+1; fw = 2*ones(nq,1); fw([1 end]) = 1; batch = 50; T0 = tic;
%% 1. Bases (exactly as Code 133 / Code 120)
pool = {steps{1}, steps{2}(1:end-holdout)}; Cov = cell(nq,1); for j = 1:nq, Cov{j} = complex(zeros(2*k)); end; Etot = 0;
for i = 1:2
    for first = 1:batch:numel(pool{i})
        Q = readQ(root,i,pool{i}(first:min(first+batch-1,end)),dop); Etot = Etot+sum(Q(:).^2); F = fft(reshape(Q,k,k,2,[]),[],2)/sqrt(k);
        for j = 1:nq, f = reshape(F(:,j,:,:),2*k,[]); if fw(j) == 1, f = real(f); end, Cov{j} = Cov{j}+f*f'; end
    end
end
sv = cell(nq,1); vec = cell(nq,1);
for j = 1:nq, [Ev,D] = eig((Cov{j}+Cov{j}')/2,'vector'); [D,o] = sort(real(D),'descend'); keep = 1:min(max(ranks),numel(D)); sv{j} = sqrt(max(D(keep),0)); vec{j} = Ev(:,o(keep)); end
clear Cov
B71 = L.bases{L.cfg.ranks == 200}; % platform fix: first modes of each block are Code 71's stored vectors, the rest orthogonalized to them
for t = 1:numel(B71.blocks), b = B71.blocks{t}; R = vec{b.f}(:,b.m+1:end); R = R-b.U*(b.U'*R); [R,~] = qr(R,0); vec{b.f} = [b.U R]; end
bases = cell(2,1);
for iR = 1:2
    counts = allocateRanks(sv,fw,ranks(iR)); bl = {}; next = 1; en = 0;
    for j = find(counts)'
        m = counts(j); wgt = 2-(fw(j) == 1); rows = next:next+wgt*m-1; next = rows(end)+1; en = en+wgt*sum(sv{j}(1:m).^2);
        bl{end+1} = struct('f',j,'rows',rows,'m',m,'real_mode',fw(j) == 1,'U',vec{j}(:,1:m)); %#ok<SAGROW>
    end
    bases{iR} = struct('r',ranks(iR),'counts',counts,'blocks',{bl});
    fprintf('rank %d: training energy captured %.4f (%.0f s)\n',ranks(iR),en/Etot,toc(T0));
end
assert(isequal(bases{1}.counts,L.bases{L.cfg.ranks == 200}.counts),'rank-200 allocation differs from Code 71');
c2 = bases{1}.counts; small = []; grp = zeros(1000,1);
for t = 1:numel(bases{2}.blocks)
    b = bases{2}.blocks{t}; grp(b.rows) = t; extra = (c2(b.f)+1):b.m;
    if b.real_mode, small = [small b.rows(extra)]; else, small = [small b.rows(extra) b.rows(b.m+extra)]; end %#ok<AGROW>
end
big = bigRows(bases); assert(numel(small) == 800 && numel(big) == 200);
%% 2. Project training and hold-out runs (run 19 is not read here)
X = cell(2,19); FE = cell(1,19);
for i = [TRN HO], [X(:,i),FE{i}] = projRun(root,i,steps,bases,dop,batch,maxTr); fprintf('run %d projected (%d saves) (%.0f s)\n',i,size(X{1,i},2),toc(T0)); end
assert(max(abs(X{1,1}-L.Bs{L.cfg.ranks == 200,1}(:,1:size(X{1,1},2))),[],'all') < 1e-8,'rank-200 projection differs from Code 71');
assert(max(abs(X{2,1}(big,:)-X{1,1}),[],'all') < 1e-8,'rank-200 rows not nested in rank 1000');
S = struct(); for iR = 1:2, seg = X(iR,TRN); [S(iR).m,S(iR).s,S(iR).pE] = stats(seg); S(iR).st = bounds(seg,S(iR).m,S(iR).s); end
U = cell(2,19); for iR = 1:2, for i = [TRN HO], U{iR,i} = (X{iR,i}-S(iR).m)./S(iR).s; end, end
org = cell(1,19); for i = HO, org{i} = 51:20:size(X{1,i},2)-H; end
% scale-aware weights: each wavenumber block of the rank-1000 basis gets equal energy, relative weights kept within it
pS = S(2).s; for t = unique(grp)', ix = grp == t; pS(ix) = pS(ix)/sqrt(sum(pS(ix).^2)); end; pS = pS/sqrt(mean(pS.^2));
g2 = grp(big); pS1 = S(1).s; for t = unique(g2)', ix = g2 == t; pS1(ix) = pS1(ix)/sqrt(sum(pS1(ix).^2)); end; pS1 = pS1/sqrt(mean(pS1.^2)); % same rule, rank-200 basis
%% 3. Choices: rank 1000 from Code 135 (same procedure, data and code); rank 200 by the same procedure now
if DRY, c1k = struct('w',"energy",'N',Ns(3),'lam',1e-7,'rule',2); clog1k = {'dry run: dry-grid equivalent of the Code 135 choices'};
else, S135 = load(fullfile(root,'long_135','choices_135.mat'),'c','clog'); c1k = S135.c; clog1k = S135.clog; end
fprintf('rank 1000 choices (Code 135):\n'); fprintf('  %s\n',clog1k{:});
c = struct('w',"energy",'N',N129,'lam',1e-6,'rule',3); clog = {}; cache = containers.Map();
hoQ = @(cf) hoScore(cf,U(1,:),X(1,:),FE,S(1),pS1,TRN,HO,org,H,NS,rules,cache);
cand = ["energy","scale-aware"]; q = zeros(1,2); for a = 1:2, cf = c; cf.w = cand(a); q(a) = hoQ(cf); end; [~,a] = min(q); c.w = cand(a); clog{end+1} = sprintf('weighting: energy %.4f, scale-aware %.4f -> %s',q,c.w); fprintf('rank 200 %s (%.0f s)\n',clog{end},toc(T0));
q = zeros(1,3); for a = 1:3, cf = c; cf.N = Ns(a); q(a) = hoQ(cf); end; [~,a] = min(q); c.N = Ns(a); clog{end+1} = sprintf('N: %s -> %d',mat2str(q,4),c.N); fprintf('rank 200 %s (%.0f s)\n',clog{end},toc(T0));
lams = [1e-7 1e-6 1e-5]; q = zeros(1,3); for a = 1:3, cf = c; cf.lam = lams(a); q(a) = hoQ(cf); end; [~,a] = min(q); c.lam = lams(a); clog{end+1} = sprintf('ridge: %s -> %g',mat2str(q,4),c.lam); fprintf('rank 200 %s (%.0f s)\n',clog{end},toc(T0));
q = zeros(1,3); for a = 1:3, cf = c; cf.rule = a; q(a) = hoQ(cf); end; [~,a] = min(q); c.rule = a; clog{end+1} = sprintf('rule: %s -> %s',mat2str(q,4),rules{a,1}); fprintf('rank 200 %s (%.0f s)\n',clog{end},toc(T0));
c200 = c; clog200 = clog; clear cache
fprintf('Rank 200 fixed: %s weighting, N = %d, ridge %g, %s\n',c200.w,c200.N,c200.lam,rules{c200.rule,1});
save(fullfile(out,'choices_138.mat'),'c200','clog200','c1k','clog1k','-v7');
%% 4. Sealed test: read run 19 once (dry run: runs 6-7)
for i = TE, [X(:,i),FE{i}] = projRun(root,i,[],bases,dop,batch,Inf); for iR = 1:2, U{iR,i} = (X{iR,i}-S(iR).m)./S(iR).s; end, org{i} = 51:20:size(X{1,i},2)-H; fprintf('test run %d projected (%d saves, %d origins) (%.0f s)\n',i,size(X{1,i},2),numel(org{i}),toc(T0)); end
mods = {struct('name',"rank 1000 (tuned)",'iR',2,'cf',c1k), struct('name',"rank 200 (tuned)",'iR',1,'cf',c200)};
Etr = [X{2,TRN}]; Et = [mean(sum(Etr(big,:).^2,1)) mean(sum(Etr(small,:).^2,1))]; msm = mean(Etr(small,:),2); clear Etr
R = struct(); cost = zeros(2,3); Efr = zeros(2,2);
for a = 1:2
    md = mods{a}; iR = md.iR; r = ranks(iR); pre = S(iR).pE; if md.cf.w == "scale-aware", if iR == 2, pre = pS; else, pre = pS1; end, end
    Y = cell(1,19); for i = TE, Y{i} = 0; end; tf = zeros(NS,1); tp = zeros(NS,1); peak = 0;
    for qs = 1:NS
        rf = rfMake(0.25,md.cf.N,1:r,pre,qs); tic; [G,Am] = rfGram(U(iR,TRN),rf); M = rfSolve(G,Am,md.cf.lam,rf,r); tf(qs) = toc; clear G Am
        peak = max(peak,memUsed());
        for i = TE, Y{i} = Y{i}+rfBatch(M,U{iR,i}(:,org{i}),H,rules{md.cf.rule,2},rules{md.cf.rule,3},S(iR).st)/NS; end
        o20 = org{TE(1)}(round(linspace(1,numel(org{TE(1)}),20))); t1 = zeros(20,1);
        for j = 1:20, tic; rfBatch(M,U{iR,TE(1)}(:,o20(j)),20,rules{md.cf.rule,2},rules{md.cf.rule,3},S(iR).st); t1(j) = toc; end; tp(qs) = median(t1);
        if qs == 1
            Ufr = rfBatch(M,U{iR,1}(:,min(1001,size(U{iR,1},2))),nfr,rules{md.cf.rule,2},rules{md.cf.rule,3},S(iR).st); Xfr = S(iR).m+S(iR).s.*squeeze(Ufr); Xfr = Xfr(:,nfr/2+1:end);
            if iR == 2, Efr(a,:) = [mean(sum(Xfr(big,:).^2,1)) mean(sum(Xfr(small,:).^2,1))]; else, Efr(a,:) = [mean(sum(Xfr.^2,1)) 0]; end
        end
        clear M; fprintf('%s seed %d (%.0f s)\n',md.name,qs,toc(T0));
    end
    cost(a,:) = [mean(tf) 1e3*mean(tp) peak];
    for i = TE, R(a,i).sc = scoreRun(Y{i},X(:,i),FE{i},org{i},S(iR),iR,big,small,msm,H); end
end
%% 5. Decision and descriptions
P = @(a,f) cell2mat(arrayfun(@(i) R(a,i).sc.(f),TE,'UniformOutput',false));
Fl = cell(1,19); for i = TE, Fl{i} = floorQ(X{2,i},FE{i},org{i},S(2).m,H); end; PF = @(f) cell2mat(arrayfun(@(i) Fl{i}.(f),TE,'UniformOutput',false));
g = bootGain(P(1,'Q20'),P(2,'Q20'));
if g(1) < -0.01 && g(3) < 0, v = "rank 1000 better"; elseif g(1) > 0.01 && g(2) > 0, v = "rank 200 better"; else, v = "no meaningful difference"; end
fprintf('\nDecision (Q20, tuned rank 1000 vs tuned rank 200): %+.1f%% [%+.1f, %+.1f] -> %s\n',100*g,v);
for f = ["Q2","Q5","Q20","Q40"]
    gf = bootGain(P(1,f),P(2,f)); fprintf('%-3s rank 1000 %.4f, rank 200 %.4f (%+.1f%% [%+.1f, %+.1f]) | persistence %.4f, climatology %.4f\n',f,rms(P(1,f)),rms(P(2,f)),100*gf,rms(PF("p"+f)),rms(PF("c"+f)));
end
hs = [1 2 5 10 20 40];
for a = 1:2
    sk = 1-sum(P(a,'esH'),2)'./sum(P(a,'ecH'),2)'; be = sqrt(sum(P(a,'ebH'),2)'./sum(P(a,'nbH'),2)'); k0 = find(sk < 0.1,1); if isempty(k0), k0 = H+1; end
    fprintf('%s: large-scale error at h = %s: %s; small-scale skill %s (above 0.1 for %d saves); free-run energy ratio large %.3f small %.3f\n', ...
        mods{a}.name,mat2str(hs),mat2str(be(hs),3),mat2str(sk(hs),3),k0-1,Efr(a,1)/Et(1),Efr(a,2)/Et(2));
end
fprintf('rank 200 choices: %s\n',strjoin(string(clog200),' | '));
for a = 1:2, fprintf('cost %s: fit %.1f s per seed, %.1f ms per 20-step forecast per seed, peak MATLAB memory %.1f GB\n',mods{a}.name,cost(a,1),cost(a,2),cost(a,3)); end
for i = TE, fprintf('run %d: %d origins\n',i,numel(org{i})); end
if DRY, nm = 'long_138_dry_results.mat'; else, nm = 'long_138_results.mat'; end
save(fullfile(out,nm),'R','c200','clog200','c1k','g','v','Efr','Et','cost','-v7'); fprintf('Code 138 finished (%.0f s).\n',toc(T0));

% ============================================================== helpers
function F = floorQ(X2,FEi,org,m,H)
no = numel(org); ep = zeros(H,no); ec = ep; pe = ep; fe = ep;
for j = 1:no, o = org(j); T = X2(:,o+(1:H)); fe(:,j) = FEi(o+(1:H))'; pe(:,j) = max(fe(:,j)-sum(T.^2,1)',0); ep(:,j) = sum((X2(:,o)-T).^2,1)'; ec(:,j) = sum((m-T).^2,1)'; end
q = @(E,h) sqrt((sum(E(1:h,:),1)+sum(pe(1:h,:),1))./sum(fe(1:h,:),1));
F.pQ2 = q(ep,2); F.pQ5 = q(ep,5); F.pQ20 = q(ep,20); F.pQ40 = q(ep,H); F.cQ2 = q(ec,2); F.cQ5 = q(ec,5); F.cQ20 = q(ec,20); F.cQ40 = q(ec,H);
end
function q = hoScore(cf,U,X,FE,S,pS,TRN,HO,org,H,NS,rules,cache)
key = sprintf('%s|%d|%g',cf.w,cf.N,cf.lam);
if isKey(cache,key), Yr = cache(key); else
    pre = S.pE; if cf.w == "scale-aware", pre = pS; end; r = size(U{TRN(1)},1); Yr = cell(3,16);
    for a = 1:3, for i = HO, Yr{a,i} = 0; end, end
    for qs = 1:NS
        rf = rfMake(0.25,cf.N,1:r,pre,qs); [G,Am] = rfGram(U(TRN),rf); M = rfSolve(G,Am,cf.lam,rf,r); clear G Am
        for a = 1:3, for i = HO, Yr{a,i} = Yr{a,i}+rfBatch(M,U{i}(:,org{i}),20,rules{a,2},rules{a,3},S.st)/NS; end, end
        clear M
    end
    cache(key) = Yr; %#ok<NASGU>
end
v = [];
for i = HO
    Y = Yr{cf.rule,i};
    for j = 1:numel(org{i})
        o = org{i}(j); Xt = X{i}(:,o+(1:20)); Fc = S.m+S.s.*Y(:,:,j); e = sum((Fc-Xt).^2,1); fe = FE{i}(o+(1:20)); pe = max(fe-sum(Xt.^2,1),0);
        v(end+1) = sqrt((sum(e)+sum(pe))/sum(fe)); %#ok<AGROW>
    end
end
q = sqrt(mean(v.^2));
end
function sc = scoreRun(Y,Xi,FEi,org,S,iR,big,small,msm,H)
no = numel(org); e = zeros(H,no); fe = e; pe = e; es = e; ec = e; eb = e; nb = e; Xr = Xi{iR}; X2 = Xi{2};
for j = 1:no
    o = org(j); Xt = Xr(:,o+(1:H)); Fc = S.m+S.s.*Y(:,:,j); e(:,j) = sum((Fc-Xt).^2,1)'; fe(:,j) = FEi(o+(1:H))'; pe(:,j) = max(fe(:,j)-sum(Xt.^2,1)',0);
    if iR == 2, Fs = Fc(small,:); Fb = Fc(big,:); else, Fs = zeros(numel(small),H); Fb = Fc; end
    T2 = X2(:,o+(1:H)); es(:,j) = sum((Fs-T2(small,:)).^2,1)'; ec(:,j) = sum((msm-T2(small,:)).^2,1)'; eb(:,j) = sum((Fb-T2(big,:)).^2,1)'; nb(:,j) = sum(T2(big,:).^2,1)';
end
sc.Q2 = sqrt((sum(e(1:2,:),1)+sum(pe(1:2,:),1))./sum(fe(1:2,:),1)); sc.Q5 = sqrt((sum(e(1:5,:),1)+sum(pe(1:5,:),1))./sum(fe(1:5,:),1));
sc.Q20 = sqrt((sum(e(1:20,:),1)+sum(pe(1:20,:),1))./sum(fe(1:20,:),1)); sc.Q40 = sqrt((sum(e,1)+sum(pe,1))./sum(fe,1));
sc.es5 = es(5,:); sc.ec5 = ec(5,:); sc.esH = es; sc.ecH = ec; sc.ebH = eb; sc.nbH = nb;
end
function [Xc,fe] = projRun(root,i,steps,bases,dop,batch,maxTr)
if i <= 4 && ~isempty(steps), s = steps{i}; else, s = stepsOf(root,i); end
s = s(1:min(end,maxTr)); n = numel(s); Xc = {zeros(200,n); zeros(1000,n)}; fe = zeros(1,n);
for f = 1:batch:n, c = f:min(f+batch-1,n); Q = readQ(root,i,s(c),dop); fe(c) = sum(Q.^2,1); Xc{1}(:,c) = projectQ(Q,bases{1}); Xc{2}(:,c) = projectQ(Q,bases{2}); end
end
function big = bigRows(bases)
big = [];
for t = 1:numel(bases{1}.blocks)
    b1 = bases{1}.blocks{t}; b2 = bases{2}.blocks{cellfun(@(x) x.f,bases{2}.blocks) == b1.f}; m = b1.m;
    if b1.real_mode, big = [big b2.rows(1:m)]; else, big = [big b2.rows(1:m) b2.rows(b2.m+(1:m))]; end %#ok<AGROW>
end
end
function g = memUsed(), try, [u,~] = memory; g = u.MemUsedMATLAB/2^30; catch, g = NaN; end, end
function ci = bootSkill(es,ec)
no = numel(es); rng(1); nb = ceil(no/5); bt = zeros(10000,1);
for t = 1:10000, s0 = randi(no-4,nb,1); ix = reshape((s0+(0:4))',[],1); ix = ix(1:no); bt(t) = 1-sum(es(ix))/sum(ec(ix)); end
ci = prctile(bt,[2.5 97.5]);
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
function Y = rfBatch(M,U,H,beta,clip,stb)
r = M.r; K = M.K; rf = M.rf; no = size(U,2); Y = zeros(r,H,no); psi = [U; rfFeat(U,rf)];
for h = 1:H
    p = K*psi; u = p(1:r,:); if clip, u = min(max(u,stb.lo),stb.hi); end
    if beta == 1, psi = [u; rfFeat(u,rf)]; elseif beta == 0, psi = p; else, psi = (1-beta)*p+beta*[u; rfFeat(u,rf)]; end
    Y(:,h,:) = reshape(u,r,1,no);
end
end
function F = rfFeat(U,rf), F = sqrt(2/size(rf.W,1))*cos(rf.W*(rf.pre.*U(rf.sel,:))+rf.b); end
function rf = rfMake(scale,N,sel,pre,seed), d = numel(sel); rng(seed); rf.W = scale*randn(N,d)/sqrt(d); rf.b = 2*pi*rand(N,1); rf.sel = sel; rf.pre = pre; end
function [G,A] = rfGram(segs,rf)
n = size(rf.W,1)+size(segs{1},1); G = zeros(n); A = zeros(n); ch = 2000;
for q = 1:numel(segs)
    Z = segs{q}; nt = size(Z,2);
    for f = 1:ch:nt-1
        c = f:min(f+ch,nt); P = [Z(:,c); rfFeat(Z(:,c),rf)]; G = G+P(:,1:end-1)*P(:,1:end-1)'; A = A+P(:,2:end)*P(:,1:end-1)';
    end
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
