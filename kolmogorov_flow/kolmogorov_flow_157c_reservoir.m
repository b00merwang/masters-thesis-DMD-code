% Code 157c: reservoir computer (echo state network) for the Code 157 head-to-head comparison
% (PROTOCOL_157_head_to_head.md): Code 155's model and rule, with the reservoir size extended by doubling up to the
% common 480 GB memory cap. Step 1 (spectral radius, input scale, leak) is Code 155's choice, and its step-2 hold-out
% evaluations (5,000, 10,000 and 20,000 nodes, 3 seeds, ridge rule) are reused from Code 155's state file. Stages
% (C157_MODE): 'eval' evaluates one reservoir size (C157_NR) on 3 seeds over the ridge grid, after checking that one
% fit is predicted to take at most 24 hours (the common time cap); one fit per seed covers the whole capped ridge range,
% and the ridge rule then reveals exactly the values Code 150's lamExtend would have evaluated; 'final' fits one seed
% (C157_SEED) of the chosen setting and saves it; 'choose' checks that Code 155's cached evaluations are reproduced on
% these coordinates, applies the rule and then combines the 5 final seeds. Missing evaluations or seeds are listed in
% missing.txt for the Sol wrapper, which runs them in parallel and reruns 'choose'. Coordinates are Code 157a's
% (rank-1000 rows of its rank-4000 projection). No sealed run is read here.
% Dry run (C157_DRY=1): Code 157a's dry-run coordinates, tiny reservoirs, the same Sol jobs.
clear; clc;
root = fullfile(userpath,'drive_mirror');
DRY = strcmp(getenv('C157_DRY'),'1'); MODE = getenv('C157_MODE');
out = fullfile(root,'long_157c'); ca = fullfile(root,'long_157a'); if DRY, out = fullfile(root,'long_157c_dry'); ca = fullfile(root,'long_157a_dry'); end
if ~isfolder(out), mkdir(out); end; ed = fullfile(out,'eval'); if ~isfolder(ed), mkdir(ed); end
TRN = [1 2 10 11 12 13 14 15]; HO = [8 9]; NSr = 3; NS = 5; memCap = 480e9; H = 40; wu = 50;
lamR = lits(-12:-3); lamRc = [1e-15 10]; lamAll = lits(round(log10(lamRc(1))):round(log10(lamRc(2)))); NrB0 = [5000 10000 20000]; NrLo = 1000; NrMax = Inf; capH = 24;
if DRY, HO = [6 7]; NSr = 2; NrB0 = [100 200 400]; NrLo = 25; NrMax = 3200; end
T0 = tic;
C = load(fullfile(ca,'coords_157a.mat')); D = dataFor(C,1000,TRN,HO,H,wu);
if DRY, v1 = [1.1 0.316 0.3]; Cm155 = containers.Map(); else
    S155 = load(fullfile(root,'long_155','choices_155.mat'),'ch'); v1 = [S155.ch.rho S155.ch.sigma S155.ch.leak];
    S0 = load(fullfile(root,'long_155','state_155.mat'),'Cs'); Cm155 = S0.Cs;
end
switch MODE
case 'eval'
    Nr = str2double(getenv('C157_NR')); f = evalFile(ed,Nr);
    tPred = predictFit(Nr,v1,D); fprintf('reservoir %d nodes: one fit predicted to take %.1f hours (cap %g)\n',Nr,tPred,capH);
    if DRY && Nr == 800, tPred = capH+1; fprintf('dry-run test of the time-cap path: predicted time set to %.1f hours\n',tPred); end
    if tPred > capH
        v = struct('q',Inf(1,numel(lamR)),'q1',Inf(1,numel(lamR)),'tf',NaN,'lam',lamR,'capped',true,'tPred',tPred); saveAtomic(f,v);
        fprintf('reservoir %d nodes: over the %g-hour cap, not evaluated -> %s\n',Nr,capH,f); return
    end
    vAll = esnEval([Nr v1],1:NSr,lamAll,D); v = lamExtend(@(l) subLam(vAll,l),lamR,lamRc); v.capped = false; v.tPred = tPred; v.all = vAll; saveAtomic(f,v);
    fprintf('reservoir %d nodes: ridge %s, Q20 %s (%.0f s) -> %s\n',Nr,mat2str(v.lam),mat2str(v.q,5),toc(T0),f);
case 'final'
    S = load(fullfile(out,'choice_157c.mat'),'ch'); ch = S.ch; q = str2double(getenv('C157_SEED')); f = finalFile(out,ch.Nr,q);
    E = esnMake(ch.Nr,ch.rho,ch.sigma,ch.leak,1000,D.pre,q); tic; K = esnFit(E,D.U(TRN),ch.lam,wu); tf = toc; K = K{1}; assert(~isempty(K) && all(isfinite(K(:))),'final fit failed');
    Y = cell(1,15); for i = HO, Y{i} = esnFore(K,E,D.U{i},D.org{i},20,D.st,wu); end
    v = struct('K',K,'Y',{Y},'tf',tf,'seed',q); saveAtomic(f,v); fprintf('final seed %d: %d nodes, ridge %g, fitted in %.0f s -> %s\n',q,ch.Nr,ch.lam,tf,f);
case 'choose'
    mf = fullfile(out,'missing.txt'); if isfile(mf), delete(mf); end
    logs = {sprintf('step 1 (Code 155): rho %g, sigma %.3g, leak %g',v1)};
    reuseCheck(out,ed,v1,Cm155,NrB0(1),D,DRY);
    getV = @(Nr) getEval(ed,Nr,v1,Cm155);
    [g2,R2,miss] = searchFiles({NrB0},{@(v,dr) extNr(v,dr,NrLo,NrMax,memCap)},getV);
    if ~isempty(miss), writeMissing(mf,[miss zeros(numel(miss),1)],'eval'); return; end
    [q2,Nb,l2] = bestCombo(g2,R2); s2 = R2(keyOf(Nb)); assert(isfinite(q2),'step 2: no finite setting');
    ch = struct('Nr',Nb,'rho',v1(1),'sigma',v1(2),'leak',v1(3),'lam',l2,'q3',q2,'g2',{g2});
    logs{end+1} = sprintf('step 2 (%d seeds): reservoir size %s -> %d, ridge %g, hold-out Q20 %.4f%s%s%s',NSr,mat2str(g2{1}),Nb,l2,q2,edgeTxt(Nb,g2{1},'size'),edgeTxt(l2,s2.lam,'ridge'),capTxt(R2,g2{1}));
    fprintf('%s\n',logs{end}); for kk = keys(R2), sk = R2(kk{1}); fprintf('   size %s: ridge %s, Q20 %s\n',kk{1},mat2str(sk.lam),mat2str(sk.q,4)); end
    save(fullfile(out,'choice_157c.mat'),'ch','logs','-v7');
    miss = zeros(0,1); for q = 1:NS, if ~isfile(finalFile(out,ch.Nr,q)), miss(end+1,1) = q; end, end %#ok<AGROW>
    if ~isempty(miss), writeMissing(mf,[miss repmat(ch.Nr,numel(miss),1)],'final'); return; end
    Ks = cell(1,NS); Y3 = cell(1,15); Y5 = cell(1,15); for i = HO, Y3{i} = 0; Y5{i} = 0; end; tfs = zeros(1,NS);
    for q = 1:NS
        S = load(finalFile(out,ch.Nr,q),'v'); Ks{q} = S.v.K; tfs(q) = S.v.tf;
        for i = HO, Y5{i} = Y5{i}+S.v.Y{i}/NS; if q <= NSr, Y3{i} = Y3{i}+S.v.Y{i}/NSr; end, end
    end
    q3 = hoQ(Y3,D.X,D.FE,D.m,D.s,HO,D.org,20); fprintf('final seeds 1-%d reproduce the step-2 score: %.6f vs %.6f\n',NSr,q3,ch.q3);
    assert(abs(q3-ch.q3) <= 1e-6*ch.q3,'final fits do not reproduce the step-2 hold-out score');
    ch.q = hoQ(Y5,D.X,D.FE,D.m,D.s,HO,D.org,20); ch.tf = tfs; seeds = 1:NS; pre = D.pre; st = D.st; m1 = D.m; s1 = D.s;
    logs{end+1} = sprintf('final (%d seeds): %d nodes, ridge %g: hold-out Q20 %.4f; fit %.0f s per seed',NS,ch.Nr,ch.lam,ch.q,mean(tfs)); fprintf('%s\n',logs{end});
    save(fullfile(out,'models_157c.mat'),'ch','Ks','seeds','pre','st','m1','s1','wu','logs','-v7.3'); save(fullfile(out,'choices_157c.mat'),'ch','logs','-v7');
    fprintf('Code 157c choices fixed and models saved (%.0f s)\n',toc(T0));
otherwise
    error('set C157_MODE to eval, final or choose');
end

% ============================================================== Code 157c helpers
function D = dataFor(C,r,TRN,HO,H,wu)
iC = find(C.rkAll == r); X = cellfun(@(x) subRows(x,C.sel{iC}),C.X,'UniformOutput',false); [m,s,p] = stats(X(TRN)); st = bounds(X(TRN),m,s);
U = cell(1,numel(X)); org = cell(1,numel(X)); for i = [TRN HO], U{i} = (X{i}-m)./s; end, for i = HO, org{i} = 51:20:size(X{i},2)-H; end
D = struct('U',{U},'X',{X},'FE',{C.FE},'m',m,'s',s,'pre',p,'st',st,'TRN',TRN,'HO',HO,'org',{org},'wu',wu);
end
function f = evalFile(ed,Nr), f = fullfile(ed,sprintf('R_%d.mat',Nr)); end
function f = finalFile(out,Nr,q), f = fullfile(out,sprintf('final_%d_seed%d.mat',Nr,q)); end
function v = getEval(ed,Nr,v1,Cm155)
% a reservoir size: Code 155's cached evaluation if it has one, else this code's eval file, else [] (missing)
kk = sprintf('B|%s|%s',keyOf(Nr),keyOf(v1)); if isKey(Cm155,kk), v = Cm155(kk); return; end
f = evalFile(ed,Nr); if isfile(f), S = load(f,'v'); v = S.v; return; end
v = [];
end
function reuseCheck(out,ed,v1,Cm155,Nr,D,DRY)
% before any reuse: Code 155's cached seed-1 evaluation at its smallest size, refitted here on Code 157a's coordinates,
% must reproduce to 1e-6 relative (dry run: this code's own evaluation file, once it exists). Done once.
cf = fullfile(out,'reuse_check_157c.mat'); if isfile(cf), return; end
kk = sprintf('B|%s|%s',keyOf(Nr),keyOf(v1));
if DRY, f = evalFile(ed,Nr); if ~isfile(f), return; end; S = load(f,'v'); c = S.v; src = 'this code''s dry-run evaluation';
else, assert(isKey(Cm155,kk),'Code 155''s state file has no step-2 evaluation at %d nodes',Nr); c = Cm155(kk); src = 'Code 155''s cached evaluation'; end
ok = isfinite(c.q1); v = esnEval([Nr v1],1,c.lam(ok),D); d = max(abs(v.q-c.q1(ok))./c.q1(ok));
fprintf('reuse check: %d nodes, seed 1, ridge %s: Q20 %s here vs %s in %s; largest relative difference %.2e\n',Nr,mat2str(c.lam(ok)),mat2str(v.q,6),mat2str(c.q1(ok),6),src,d);
assert(d <= 1e-6,'Code 155''s cached evaluations are not reproduced on Code 157a''s coordinates: stop and ask Brandon');
save(cf,'v','c','d','-v7');
end
function w = subLam(v,l), ix = arrayfun(@(x) li(v.lam,x),l); w = struct('q',v.q(ix),'q1',v.q1(ix),'tf',v.tf,'lam',l); end
function t = predictFit(Nr,v1,D)
% predicted wall-clock hours of one fit (one seed, one ridge value) on this node: reservoir updates timed over 200 steps,
% Gram accumulation and Cholesky factorization from their flop counts at dense rates measured here
E = esnMake(Nr,v1(1),v1(2),v1(3),size(D.U{D.TRN(1)},1),D.pre,1); Z = D.U{D.TRN(1)}(:,1:201); tic; esnRun(E,Z,zeros(Nr,1)); tStep = toc/201;
nT = sum(cellfun(@(u) size(u,2)-1,D.U(D.TRN))); nG = sum(cellfun(@(u) size(u,2)-1-D.wu,D.U(D.TRN))); n = Nr+size(Z,1);
m0 = 12000; P = randn(m0,2000); tic; G = P*P'; rG = 2*m0^2*2000/toc; G = G+m0*eye(m0); tic; chol(G); rC = m0^3/3/toc; clear P G
t = (nT*tStep+2*n^2*nG/rG+n^3/3/rC+2*n^2*size(Z,1)/rC)/3600;
fprintf('   timing: %.4f s per reservoir step (%d steps), Gram %.2f TFLOP/s, Cholesky %.2f TFLOP/s\n',tStep,nT,rG/1e12,rC/1e12);
end
function s = capTxt(R,g)
s = ''; for x = g, v = R(keyOf(x)); if isfield(v,'capped') && v.capped, s = [s sprintf(' [size %d over the 24-hour cap: %.0f hours predicted]',x,v.tPred)]; end, end %#ok<AGROW>
end
function [G,R,miss] = searchFiles(G,ext,getV)
R = containers.Map(); miss = zeros(0,1);
while true
    Cc = allCombos(G);
    for c = 1:size(Cc,1), kk = keyOf(Cc(c,:)); if isKey(R,kk), continue; end, v = getV(Cc(c,:)); if isempty(v), miss(end+1,1) = Cc(c,1); else, R(kk) = v; end, end %#ok<AGROW>
    if ~isempty(miss), return; end
    [~,bv] = bestCombo(G,R); added = false;
    for dm = 1:numel(G)
        v = G{dm};
        if bv(dm) == v(1), nv = ext{dm}(v(1),-1); if ~isnan(nv), G{dm} = [nv v]; added = true; end
        elseif bv(dm) == v(end), nv = ext{dm}(v(end),1); if ~isnan(nv), G{dm} = [v nv]; added = true; end
        end
    end
    if ~added, break; end
end
end
function writeMissing(mf,miss,kind)
% one line per job: "eval <nodes> 0" or "final <seed> <nodes>"
fid = fopen(mf,'w'); for j = 1:size(miss,1), fprintf(fid,'%s %d %d\n',kind,miss(j,1),miss(j,2)); end; fclose(fid);
fprintf('%d %s jobs needed (listed in %s); the Sol wrapper runs them and reruns this stage\n',size(miss,1),kind,mf);
end
function saveAtomic(f,v), tmp = [f(1:end-4) '_tmp.mat']; save(tmp,'v','-v7.3'); movefile(tmp,f,'f'); end

% ============================================================== helpers shared with Code 155 (copied unchanged)
function E = esnMake(Nr,rho,sigma,leak,r,pre,seed)
rng(seed); W = sprandn(Nr,Nr,0.01); if rho > 0, ev = abs(eigs(W,1,'largestabs','StartVector',ones(Nr,1)/sqrt(Nr),'MaxIterations',1000)); W = W*(rho/ev); else, W = sparse(Nr,Nr); end
E = struct('W',W,'Win',sigma*randn(Nr,r)/sqrt(r),'b',2*rand(Nr,1)-1,'leak',leak,'pre',pre);
end
function Rs = esnRun(E,Z,r0)
n = size(Z,2); Nr = size(E.W,1); Rs = zeros(Nr,n); r = r0; a = E.leak; ch = 2000;
for f = 1:ch:n
    c = f:min(f+ch-1,n); In = E.Win*(E.pre.*Z(:,c))+E.b;
    for t = 1:numel(c), r = (1-a)*r+a*tanh(E.W*r+In(:,t)); Rs(:,c(t)) = r; end
end
end
function K = esnFit(E,segs,lam,wu)
Nr = size(E.W,1); r = size(segs{1},1); n = Nr+r; G = zeros(n); A = zeros(r,n);
for q = 1:numel(segs)
    Zs = segs{q}; Rs = esnRun(E,Zs(:,1:end-1),zeros(Nr,1)); k = wu+1:size(Zs,2)-1; ch = 2000;
    for f = 1:ch:numel(k), kk = k(f:min(f+ch-1,end)); P = [Rs(:,kk); Zs(:,kk)]; G = G+P*P'; A = A+Zs(:,kk+1)*P'; end
end
dg = diag(G); dm = mean(dg); id = 1:n+1:n*n; K = cell(numel(lam),1); oT = struct('UT',true,'TRANSA',true); oU = struct('UT',true);
for a = 1:numel(lam), G(id) = dg+lam(a)*dm; [Rc,p] = chol(G); if p == 0, K{a} = linsolve(Rc,linsolve(Rc,A',oT),oU)'; end; clear Rc; end
end
function Y = esnFore(K,E,Zrun,org,H,st,wu)
r = size(Zrun,1); no = numel(org); Nr = size(E.W,1); Y = zeros(r,H,no); a = E.leak; rr = zeros(Nr,no);
for t = -wu:0, rr = (1-a)*rr+a*tanh(E.W*rr+E.Win*(E.pre.*Zrun(:,org+t))+E.b); end
u = Zrun(:,org);
for h = 1:H
    u = K*[rr; u]; u = min(max(u,st.lo),st.hi); Y(:,h,:) = reshape(u,r,1,no);
    rr = (1-a)*rr+a*tanh(E.W*rr+E.Win*(E.pre.*u)+E.b);
end
end
function Zf = esnFreeRun(K,E,Zw,n,st)
Nr = size(E.W,1); a = E.leak; rr = zeros(Nr,1); for t = 1:size(Zw,2), rr = (1-a)*rr+a*tanh(E.W*rr+E.Win*(E.pre.*Zw(:,t))+E.b); end
u = Zw(:,end); Zf = zeros(size(Zw,1),n);
for t = 1:n, u = K*[rr; u]; u = min(max(u,st.lo),st.hi); Zf(:,t) = u; rr = (1-a)*rr+a*tanh(E.W*rr+E.Win*(E.pre.*u)+E.b); end
end
function v = esnEval(vv,seeds,lam,D)
nl = numel(lam); Ys = cell(nl,1); Y1 = cell(nl,1); ok = true(1,nl); tf = zeros(1,numel(seeds)); r = size(D.U{D.TRN(1)},1);
for a = 1:nl, for i = D.HO, Ys{a}{i} = 0; end, end
for qq = 1:numel(seeds)
    E = esnMake(vv(1),vv(2),vv(3),vv(4),r,D.pre,seeds(qq)); tic; K = esnFit(E,D.U(D.TRN),lam,D.wu); tf(qq) = toc;
    for a = 1:nl
        if isempty(K{a}) || ~all(isfinite(K{a}(:))), ok(a) = false; continue; end
        for i = D.HO, y = esnFore(K{a},E,D.U{i},D.org{i},20,D.st,D.wu); Ys{a}{i} = Ys{a}{i}+y/numel(seeds); if qq == 1, Y1{a}{i} = y; end, end
    end
    clear K
end
q = inf(1,nl); q1 = inf(1,nl);
for a = find(ok), q(a) = hoQ(Ys{a},D.X,D.FE,D.m,D.s,D.HO,D.org,20); q1(a) = hoQ(Y1{a},D.X,D.FE,D.m,D.s,D.HO,D.org,20); end
v = struct('q',q,'q1',q1,'tf',mean(tf),'lam',lam); fprintf('   reservoir %d nodes, rho %g, sigma %.3g, leak %g, seeds %s: ridge %s, Q20 %s (%.0f s per fit)\n',vv,mat2str(seeds),mat2str(lam),mat2str(q,4),mean(tf));
end
function nv = extNr(v,dr,lo,hi,memCap), nv = v*2^dr; if nv < lo || nv > hi || 2*8*(nv+1000)^2 > memCap, nv = NaN; end, end
% ============================================================== helpers shared with Code 150 (copied unchanged)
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
function k = keyOf(v), k = sprintf('%.12g,',v); k = k(1:end-1); end
function C = allCombos(G)
n = numel(G); ix = cell(1,n); [ix{:}] = ndgrid(G{:}); C = zeros(numel(ix{1}),n); for d = 1:n, C(:,d) = ix{d}(:); end
end
function [best,bv,lb] = bestCombo(G,R)
C = allCombos(G); best = inf; bv = C(1,:); lb = NaN;
for c = 1:size(C,1), s = R(keyOf(C(c,:))); [mq,a] = min(s.q); if mq < best, best = mq; bv = C(c,:); lb = s.lam(a); end, end
end
function s = edgeTxt(v,g,name)
if numel(g) > 1 && v ~= g(1) && v ~= g(end), s = ''; else, s = sprintf(' [%s %g at the end of its grid]',name,v); end
end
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
function [m,s,p] = stats(segs), X = [segs{:}]; m = mean(X,2); s = std(X,0,2); p = s/sqrt(mean(s.^2)); end
function b = bounds(segs,m,s), U = ([segs{:}]-m)./s; b.lo = min(U,[],2); b.hi = max(U,[],2); end
function y = subRows(x,r), if isempty(x), y = []; else, y = x(r,:); end, end
