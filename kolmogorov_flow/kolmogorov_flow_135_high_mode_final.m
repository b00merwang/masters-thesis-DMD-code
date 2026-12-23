% Code 135: high-mode (rank 1000) model on 8 training runs, choices on runs 8+9, tested once on sealed run 16
% (PROTOCOL_135_high_mode_final.md). Dry run (C135_DRY=1): tiny models, short training, runs 6-7 stand in for run 16.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
DRY = strcmp(getenv('C135_DRY'),'1'); dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_135'); if DRY, out = fullfile(root,'long_135_dry'); end; if ~isfolder(out), mkdir(out); end
assert(DRY || ~isfile(fullfile(out,'long_135_results.mat')),'Code 135 has already been run.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg'); steps = L.steps; holdout = 1000;
M129 = load(fullfile(root,'long_129','models_129.mat'),'lamF','kR'); assert(abs(M129.lamF-1e-6) < 1e-15 && M129.kR == 3,'Code 129 settings changed');
rules = {"K^h",0,false; "clipped reprojection",1,true; "relaxed beta = 0.1",0.1,false};
TRN = [1 2 10 11 12 13 14 15]; HO = [8 9]; TE = 16; NS = 5; Ns = [10000 15000 20000]; N129 = 10000; nfr = 2000; maxTr = Inf;
if DRY, TE = [6 7]; NS = 2; Ns = [300 450 600]; N129 = 300; nfr = 200; maxTr = 600; fprintf('DRY RUN: tiny models, short training, runs 6-7 stand in for run 16\n'); end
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
%% 2. Project training and hold-out runs (run 16 is not read here)
X = cell(2,16); FE = cell(1,16);
for i = [TRN HO], [X(:,i),FE{i}] = projRun(root,i,steps,bases,dop,batch,maxTr); fprintf('run %d projected (%d saves) (%.0f s)\n',i,size(X{1,i},2),toc(T0)); end
assert(max(abs(X{1,1}-L.Bs{L.cfg.ranks == 200,1}(:,1:size(X{1,1},2))),[],'all') < 1e-8,'rank-200 projection differs from Code 71');
assert(max(abs(X{2,1}(big,:)-X{1,1}),[],'all') < 1e-8,'rank-200 rows not nested in rank 1000');
S = struct(); for iR = 1:2, seg = X(iR,TRN); [S(iR).m,S(iR).s,S(iR).pE] = stats(seg); S(iR).st = bounds(seg,S(iR).m,S(iR).s); end
U = cell(2,16); for iR = 1:2, for i = [TRN HO], U{iR,i} = (X{iR,i}-S(iR).m)./S(iR).s; end, end
org = cell(1,16); for i = HO, org{i} = 51:20:size(X{1,i},2)-H; end
% scale-aware weights: each wavenumber block of the rank-1000 basis gets equal energy, relative weights kept within it
pS = S(2).s; for t = unique(grp)', ix = grp == t; pS(ix) = pS(ix)/sqrt(sum(pS(ix).^2)); end; pS = pS/sqrt(mean(pS.^2));
%% 3. Choices for model 1, one at a time, on hold-out Q20 (runs 8+9)
chf = fullfile(out,'choices_135.mat');
if ~DRY && isfile(chf) % resume after the 2026-12-19 interruption: the choices were saved before run 16 was read
    load(chf,'c','clog'); fprintf('choices loaded from %s (saved before run 16 was read)\n',chf); fprintf('%s\n',clog{:});
else
c = struct('w',"energy",'N',N129,'lam',1e-6,'rule',3); clog = {}; cache = containers.Map();
hoQ = @(cf) hoScore(cf,U(2,:),X(2,:),FE,S(2),pS,TRN,HO,org,H,NS,rules,cache);
cand = ["energy","scale-aware"]; q = zeros(1,2); for a = 1:2, cf = c; cf.w = cand(a); q(a) = hoQ(cf); end; [~,a] = min(q); c.w = cand(a); clog{end+1} = sprintf('weighting: energy %.4f, scale-aware %.4f -> %s',q,c.w); fprintf('%s (%.0f s)\n',clog{end},toc(T0));
q = zeros(1,3); for a = 1:3, cf = c; cf.N = Ns(a); q(a) = hoQ(cf); end; [~,a] = min(q); c.N = Ns(a); clog{end+1} = sprintf('N: %s -> %d',mat2str(q,4),c.N); fprintf('%s (%.0f s)\n',clog{end},toc(T0));
lams = [1e-7 1e-6 1e-5]; q = zeros(1,3); for a = 1:3, cf = c; cf.lam = lams(a); q(a) = hoQ(cf); end; [~,a] = min(q); c.lam = lams(a); clog{end+1} = sprintf('ridge: %s -> %g',mat2str(q,4),c.lam); fprintf('%s (%.0f s)\n',clog{end},toc(T0));
q = zeros(1,3); for a = 1:3, cf = c; cf.rule = a; q(a) = hoQ(cf); end; [~,a] = min(q); c.rule = a; clog{end+1} = sprintf('rule: %s -> %s',mat2str(q,4),rules{a,1}); fprintf('%s (%.0f s)\n',clog{end},toc(T0));
fprintf('Model 1 fixed: %s weighting, N = %d, ridge %g, %s\n',c.w,c.N,c.lam,rules{c.rule,1});
save(fullfile(out,'choices_135.mat'),'c','clog','-v7');
end
%% 4. Sealed test: read run 16 once (dry run: runs 6-7)
for i = TE, [X(:,i),FE{i}] = projRun(root,i,[],bases,dop,batch,Inf); for iR = 1:2, U{iR,i} = (X{iR,i}-S(iR).m)./S(iR).s; end, org{i} = 51:20:size(X{1,i},2)-H; fprintf('test run %d projected (%d saves, %d origins) (%.0f s)\n',i,size(X{1,i},2),numel(org{i}),toc(T0)); end
mods = {struct('name',"1 high-mode (tuned)",'iR',2,'cf',c), ...
        struct('name',"2 rank 1000 untuned",'iR',2,'cf',struct('w',"energy",'N',N129,'lam',1e-6,'rule',3)), ...
        struct('name',"3 rank 200 final",'iR',1,'cf',struct('w',"energy",'N',N129,'lam',1e-6,'rule',3))};
Etr = [X{2,TRN}]; Et = [mean(sum(Etr(big,:).^2,1)) mean(sum(Etr(small,:).^2,1))]; msm = mean(Etr(small,:),2); clear Etr
R = struct(); cost = zeros(3,3); Efr = zeros(3,2);
for a = 1:3
    md = mods{a}; iR = md.iR; r = ranks(iR); pre = S(iR).pE; if md.cf.w == "scale-aware", pre = pS; end
    Y = cell(1,16); for i = TE, Y{i} = 0; end; tf = zeros(NS,1); tp = zeros(NS,1); peak = 0;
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
%% 5. Decisions and descriptions
P = @(a,f) cell2mat(arrayfun(@(i) R(a,i).sc.(f),TE,'UniformOutput',false));
es5 = P(1,'es5'); ec5 = P(1,'ec5'); sk5 = 1-sum(es5)/sum(ec5); ci5 = bootSkill(es5,ec5);
rS = Efr(1,2)/Et(2); pass1 = ci5(1) > 0 && rS >= 0.8 && rS <= 1.2;
fprintf('\nDecision 1 (dynamics capture, model 1): small-scale skill vs climatology at h = 5: %.3f [%.3f, %.3f]; free-run small-scale energy ratio %.3f -> %s\n', ...
    sk5,ci5,rS,string(pass1).replace("true","PASS").replace("false","FAIL"));
for f = ["Q20","Q40"]
    g = bootGain(P(1,f),P(3,f)); fprintf('%s: model 1 %.4f, model 2 %.4f, model 3 %.4f | model 1 vs 3 %+.1f%% [%+.1f, %+.1f]',f,rms(P(1,f)),rms(P(2,f)),rms(P(3,f)),100*g);
    g2 = bootGain(P(2,f),P(3,f)); fprintf(' | model 2 vs 3 %+.1f%% [%+.1f, %+.1f]\n',100*g2);
    if f == "Q20", G20 = g; end
end
win = G20(1) < -0.01 && G20(3) < 0; fprintf('Decision 2 (accuracy, model 1 vs model 3, Q20): %s\n',string(win).replace("true","model 1 wins").replace("false","model 1 does not win"));
hs = [1 2 5 10 20 40];
for a = 1:3
    sk = 1-sum(P(a,'esH'),2)'./sum(P(a,'ecH'),2)'; be = sqrt(sum(P(a,'ebH'),2)'./sum(P(a,'nbH'),2)'); k0 = find(sk < 0.1,1); if isempty(k0), k0 = H+1; end
    fprintf('%s: small-scale skill at h = %s: %s (above 0.1 for %d saves); large-scale error %s; free-run energy ratio large %.3f small %.3f\n', ...
        mods{a}.name,mat2str(hs),mat2str(sk(hs),3),k0-1,mat2str(be(hs),3),Efr(a,1)/Et(1),Efr(a,2)/Et(2));
end
for a = 1:3, fprintf('cost %s: fit %.1f s per seed, %.1f ms per 20-step forecast per seed, peak MATLAB memory %.1f GB\n',mods{a}.name,cost(a,1),cost(a,2),cost(a,3)); end
for i = TE, fprintf('run %d: %d origins\n',i,numel(org{i})); end
if DRY, nm = 'long_135_dry_results.mat'; else, nm = 'long_135_results.mat'; end
save(fullfile(out,nm),'R','c','clog','sk5','ci5','rS','pass1','G20','win','Efr','Et','cost','-v7'); fprintf('Code 135 finished (%.0f s).\n',toc(T0));

% ============================================================== helpers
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
