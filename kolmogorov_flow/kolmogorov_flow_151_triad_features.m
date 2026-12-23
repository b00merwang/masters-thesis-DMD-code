% Code 151 (A): physics-shaped EDMD at rank 200: Code 150's tuned random-feature dictionary plus exact triad products
% of the most energetic modes, chosen on runs 8+9 by Code 150's rule, tested once on sealed run 28
% (PROTOCOL_151_triad_features.md). Dry run (C151_DRY=1): tiny settings, short training, runs 6-7 stand in for run 28.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
DRY = strcmp(getenv('C151_DRY'),'1'); dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_151'); if DRY, out = fullfile(root,'long_151_dry'); end; if ~isfolder(out), mkdir(out); end
assert(DRY || ~isfile(fullfile(out,'long_151_results.mat')),'Code 151 has already been run.');
flagF = fullfile(out,'test_read_151.txt'); assert(DRY || ~isfile(flagF),'Run 28 has already been read by Code 151.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg'); steps = L.steps; holdout = 1000;
TRN = [1 2 10 11 12 13 14 15]; HO = [8 9]; TE = 28; NS = 5; maxTr = Inf; nfr = 2000; memCap = 18e9;
lamR = lits(-12:-3); lamRc = [1e-15 10]; ND0 = [25 50 75]; NDst = 25; NDlo = 5; NDmax = Inf; g0 = 10.^[-1 -0.5 0]; maxExt = 2;
if DRY
    TE = [6 7]; NS = 2; maxTr = 600; nfr = 200; ND0 = [5 10 15]; NDst = 5; NDlo = 2; NDmax = 25;
    c150 = struct('type',"cos",'scale',0.25,'N',300,'lam',1e-7,'q',NaN); fprintf('DRY RUN: tiny settings, short training, runs 6-7 stand in for run 28\n');
else
    S150 = load(fullfile(root,'long_150','choices_150.mat'),'ch'); c150 = S150.ch(1);
end
fprintf('baseline (Code 150 rank 200): %s features, scale %g, N = %d, ridge %g\n',c150.type,c150.scale,c150.N,c150.lam);
H = 40; k = 256; nq = k/2+1; fw = 2*ones(nq,1); fw([1 end]) = 1; batch = 50; T0 = tic; rks = [200 1000];
sf = fullfile(out,'state_151.mat'); if isfile(sf), S0 = load(sf,'Cs'); Cm = S0.Cs; fprintf('resuming: %d cached hold-out evaluations\n',Cm.Count); else, Cm = containers.Map(); end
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
%% 2. Project training and hold-out runs (run 28 is not read here)
X = cell(1,30); FE = cell(1,30);
for i = [TRN HO], [X{i},FE{i}] = projRun(root,i,steps,bases{2},dop,batch,maxTr); X{i} = X{i}(big,:); fprintf('run %d projected (%d saves) (%.0f s)\n',i,size(X{i},2),toc(T0)); end
assert(max(abs(X{1}-L.Bs{L.cfg.ranks == 200,1}(:,1:size(X{1},2))),[],'all') < 1e-8,'rank-200 coordinates differ from Code 71');
[mL,sL,pL] = stats(X(TRN)); stL = bounds(X(TRN),mL,sL); U = cell(1,30); for i = [TRN HO], U{i} = (X{i}-mL)./sL; end
org = cell(1,30); for i = HO, org{i} = 51:20:size(X{i},2)-H; end
i0 = min(1001,size(U{1},2)); EtrL = mean(cell2mat(cellfun(@(x) sum(x.^2,1),X(TRN),'UniformOutput',false)));
D = struct('r',200,'U',{U},'X',{X},'FE',{FE},'m',mL,'s',sL,'pre',pL,'st',stL,'TRN',TRN,'HO',HO,'org',{org});
kx2 = kxOf(big); [~,ord] = sort(sL.^2,'descend');
for nd = ND0, fprintf('ND = %d: %d triad-compatible products\n',nd,size(triadPairs(ord(1:nd),kx2),1)); end
%% 3. Baseline on the hold-out (5 seeds, Code 150's setting, ridge grid with extension): must reproduce Code 150
vb = cached(Cm,'base',@() lamExtend(@(l) rfEvalP(c150,zeros(0,2),0,1:NS,l,D),lamR,lamRc),sf); [qb,ib] = min(vb.q); lb = vb.lam(ib);
fprintf('baseline hold-out Q20 %.4f at ridge %g (Code 150: %.4f at %g); seed 1 alone %.4f (%.0f s)\n',qb,lb,c150.q,c150.lam,min(vb.q1),toc(T0));
if ~DRY, assert(abs(qb-c150.q) <= 1e-9*c150.q && abs(log10(lb/c150.lam)) < 1e-9,'baseline does not reproduce Code 150'); end
%% 4. Step 1 (seed 1): number of product modes ND x product scale gamma x ridge
ext = {@(v,dr) extNDp(v,dr,NDst,NDlo,NDmax,memCap,ord,kx2,c150.N), @(v,dr) extHalf(v,dr,g0,maxExt)};
ev = @(v) cached(Cm,sprintf('A|%s',keyOf(v)),@() lamExtend(@(l) rfEvalP(c150,triadPairs(ord(1:v(1)),kx2),v(2),1,l,D),lamR,lamRc),sf);
[g1,R1] = gridSearch({ND0,g0},ext,ev); [q1b,v1,l1] = bestCombo(g1,R1); s1 = R1(keyOf(v1));
logs = {sprintf('step 1 (seed 1): ND %s x gamma %s -> ND = %d, gamma %.3g, ridge %g, seed-1 hold-out Q20 %.4f (baseline seed 1 %.4f)%s%s%s', ...
    mat2str(g1{1}),mat2str(g1{2},3),v1(1),v1(2),l1,q1b,min(vb.q1),edgeTxt(v1(1),g1{1},'ND'),edgeTxt(v1(2),g1{2},'gamma'),edgeTxt(l1,s1.lam,'ridge'))};
fprintf('%s (%.0f s)\n',logs{end},toc(T0)); for kk = keys(R1), sk = R1(kk{1}); fprintf('   ND/gamma %s: ridge %s, Q20 %s\n',kk{1},mat2str(sk.lam),mat2str(sk.q,4)); end
%% 5. Step 2 (5 seeds): the chosen products, ridge re-chosen; kept only if better than the baseline on the hold-out
P = triadPairs(ord(1:v1(1)),kx2);
v2 = cached(Cm,sprintf('B|%s',keyOf(v1)),@() lamExtend(@(l) rfEvalP(c150,P,v1(2),1:NS,l,D),lamR,lamRc),sf); [q2,i2] = min(v2.q); l2 = v2.lam(i2);
useP = q2 < qb; logs{end+1} = sprintf('step 2 (%d seeds): ND = %d (%d products), gamma %.3g, ridge %g, hold-out Q20 %.4f vs baseline %.4f -> %s%s', ...
    NS,v1(1),size(P,1),v1(2),l2,q2,qb,tern(useP,"products kept","baseline kept"),edgeTxt(l2,v2.lam,'ridge')); fprintf('%s (%.0f s)\n',logs{end},toc(T0));
ch = struct('ND',v1(1),'gamma',v1(2),'lam',l2,'q',q2,'nP',size(P,1),'useP',useP,'qb',qb,'lb',lb,'g1',{g1});
save(fullfile(out,'choices_151.mat'),'ch','logs','c150','-v7'); fprintf('all choices fixed and saved (%.0f s)\n',toc(T0));
%% 6. Refit the baseline and the product model (training runs only); both must reproduce their hold-out scores
mods = {struct('P',zeros(0,2),'g',0,'lam',lb,'q',qb), struct('P',P,'g',v1(2),'lam',l2,'q',q2)}; Mr = {cell(1,NS),cell(1,NS)}; tfit = zeros(2,NS); peak = 0; Ufr = cell(1,2);
for a = 1:2
    Yh = cell(1,30); for i = HO, Yh{i} = 0; end
    for q = 1:NS
        rf = rfMakeT(c150.type,c150.scale,c150.N,200,pL,q); rf.P = mods{a}.P; rf.g = mods{a}.g; tic; K = rfFitR(U(TRN),rf,200,mods{a}.lam); tfit(a,q) = toc; peak = max(peak,memUsed());
        Mr{a}{q} = struct('K',K{1},'rf',rf); for i = HO, Yh{i} = Yh{i}+rfFore(K{1},rf,U{i}(:,org{i}),20,stL)/NS; end; clear K
    end
    qr0 = hoQ(Yh,X,FE,mL,sL,HO,org,20); assert(abs(qr0-mods{a}.q) <= 1e-9*mods{a}.q,'model %d refit does not reproduce its hold-out score',a);
    Ufr{a} = squeeze(rfFore(Mr{a}{1}.K,Mr{a}{1}.rf,U{1}(:,i0),nfr,stL)); fprintf('model %d refitted: hold-out Q20 %.4f (%.0f s)\n',a,qr0,toc(T0));
end
%% 7. Sealed test: read run 28 once (dry run: runs 6-7)
if ~DRY, fid = fopen(flagF,'w'); fprintf(fid,'run 28 read by Code 151 at %s\n',char(datetime('now'))); fclose(fid); end
Y = cell(2,30); tp = zeros(20,2);
for i = TE
    [Xi,FE{i}] = projRun(root,i,[],bases{2},dop,batch,Inf); X{i} = Xi(big,:); U{i} = (X{i}-mL)./sL; org{i} = 51:20:size(X{i},2)-H; clear Xi
    for a = 1:2, Y{a,i} = 0; for q = 1:NS, Y{a,i} = Y{a,i}+rfFore(Mr{a}{q}.K,Mr{a}{q}.rf,U{i}(:,org{i}),H,stL)/NS; end, end
    if i == TE(1), oo = org{i}(round(linspace(1,numel(org{i}),20))); for a = 1:2, for j = 1:20, tic; for q = 1:NS, rfFore(Mr{a}{q}.K,Mr{a}{q}.rf,U{i}(:,oo(j)),20,stL); end; tp(j,a) = toc; end, end, end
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
g = bootGain(Pq('Q20',2),Pq('Q20',1)); v = three(g,"triad-feature model better","rank-200 model better"); if ~useP, v = "products not kept on the hold-out: the test model is the baseline (no difference by construction)"; end
fprintf('\nHold-out choices:\n'); fprintf('  %s\n',logs{:});
fprintf('Decision (Q20, triad-feature model vs tuned rank 200): %+.1f%% [%+.1f, %+.1f] -> %s\n',100*g,v);
nm = ["rank 200 (Code 150)","triad-feature model"]; if ~useP, nm(2) = "triad (not kept)"; end
for f = ["Q2","Q5","Q20","Q40"], gf = bootGain(Pq(f,2),Pq(f,1)); fprintf('%-3s rank 200 %.4f, %s %.4f (%+.1f%% [%+.1f, %+.1f])\n',f,rms(Pq(f,1)),nm(2),rms(Pq(f,2)),100*gf); end
hs = [1 2 5 10 20 40]; EB = cell2mat(arrayfun(@(i) R(i).eb,TE,'UniformOutput',false)); NB = sum(cell2mat(arrayfun(@(i) R(i).nb,TE,'UniformOutput',false)),2)';
hf = nfr/2+1:nfr;
for a = 1:2, fprintf('%-20s large-scale error at h = %s: %s; free-run energy ratio %.3f\n',nm(a),mat2str(hs),mat2str(sqrt(sum(EB(hs,:,a),2)'./NB(hs)),3),mean(sum((mL+sL.*Ufr{a}(:,hf)).^2,1))/EtrL); end
fprintf('cost: fit %.1f / %.1f s per seed (rank 200 / triad-feature, %d seeds); one 20-save forecast (whole model) %.1f / %.1f ms; peak MATLAB memory %.1f GB\n',mean(tfit(1,:)),mean(tfit(2,:)),NS,1e3*median(tp),peak);
for i = TE, fprintf('run %d: %d origins\n',i,numel(org{i})); end
if DRY, nmf = 'long_151_dry_results.mat'; else, nmf = 'long_151_results.mat'; end
save(fullfile(out,nmf),'R','ch','logs','g','v','tfit','tp','peak','-v7'); fprintf('Code 151 finished (%.0f s).\n',toc(T0));

% ============================================================== helpers: Code 151
function v = rfEvalP(c,P,g,seeds,lam,D)
r = D.r; nl = numel(lam); Ys = cell(nl,1); Y1 = cell(nl,1); ok = true(1,nl); tf = zeros(1,numel(seeds));
for a = 1:nl, for i = D.HO, Ys{a}{i} = 0; end, end
for qq = 1:numel(seeds)
    rf = rfMakeT(c.type,c.scale,c.N,r,D.pre,seeds(qq)); rf.P = P; rf.g = g; tic; K = rfFitR(D.U(D.TRN),rf,r,lam); tf(qq) = toc;
    for a = 1:nl
        if isempty(K{a}) || ~all(isfinite(K{a}(:))), ok(a) = false; continue; end
        for i = D.HO, y = rfFore(K{a},rf,D.U{i}(:,D.org{i}),20,D.st); Ys{a}{i} = Ys{a}{i}+y/numel(seeds); if qq == 1, Y1{a}{i} = y; end, end
    end
    clear K
end
q = inf(1,nl); q1 = inf(1,nl);
for a = find(ok), q(a) = hoQ(Ys{a},D.X,D.FE,D.m,D.s,D.HO,D.org,20); q1(a) = hoQ(Y1{a},D.X,D.FE,D.m,D.s,D.HO,D.org,20); end
v = struct('q',q,'q1',q1,'tf',mean(tf),'lam',lam); fprintf('   %d products, gamma %.3g, seeds %s: ridge %s, Q20 %s (%.0f s per fit)\n',size(P,1),g,mat2str(seeds),mat2str(lam),mat2str(q,4),mean(tf));
end
function P = triadPairs(Dm,kx)
Kset = unique(kx); P = zeros(0,2);
for a = 1:numel(Dm), for b = a:numel(Dm), i = Dm(a); j = Dm(b); if any(Kset == kx(i)+kx(j)) || any(Kset == abs(kx(i)-kx(j))), P(end+1,:) = [i j]; end, end, end %#ok<AGROW>
end
function nv = extNDp(v,dr,st,lo,hi,memCap,ord,kx,N)
if dr < 0, nv = floor(v/2); if nv < lo, nv = NaN; end, return; end
nv = v+st; if nv > hi || nv > numel(ord) || 2*8*(200+N+size(triadPairs(ord(1:nv),kx),1))^2 > memCap, nv = NaN; end
end
function nv = extHalf(v,dr,base,maxExt), nv = v*10^(dr/2); if nv < min(base)/10^(maxExt/2)*(1-1e-9) || nv > max(base)*10^(maxExt/2)*(1+1e-9), nv = NaN; end, end
function F = rfFeat(U,rf)
Z = rf.pre.*U(rf.sel,:); N = size(rf.W,1);
switch rf.type
    case "cos", F = sqrt(2/N)*cos(rf.W*Z+rf.b);
    case "relu", F = sqrt(2/N)*max(0,rf.W*Z+rf.b);
    case "tanh", F = sqrt(1/N)*tanh(rf.W*Z+rf.b);
    case "quad", F = sqrt(1/N)*(rf.W*Z).*(rf.C*Z);
end
if isfield(rf,'P') && ~isempty(rf.P), F = [F; rf.g*(Z(rf.P(:,1),:).*Z(rf.P(:,2),:))]; end
end
function K = rfFitR(segs,rf,r,lam)
n = size(rfFeat(segs{1}(:,1),rf),1)+r; G = zeros(n); A = zeros(r,n); ch = 2000;
for q = 1:numel(segs)
    Zs = segs{q}; nt = size(Zs,2);
    for f = 1:ch:nt-1, c = f:min(f+ch,nt); P = [Zs(:,c); rfFeat(Zs(:,c),rf)]; G = G+P(:,1:end-1)*P(:,1:end-1)'; A = A+Zs(:,c(2:end))*P(:,1:end-1)'; end
end
dg = diag(G); dm = mean(dg); id = 1:n+1:n*n; K = cell(numel(lam),1);
oT = struct('UT',true,'TRANSA',true); oU = struct('UT',true);
for a = 1:numel(lam), G(id) = dg+lam(a)*dm; [Rc,p] = chol(G); if p == 0, K{a} = linsolve(Rc,linsolve(Rc,A',oT),oU)'; end; clear Rc; end
end
function s = tern(c,a,b), if c, s = a; else, s = b; end, end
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

