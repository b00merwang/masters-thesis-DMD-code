% Code 158: random features against the learned dictionary of Code 152 at EQUAL size (PROTOCOL_158_equal_size.md). Rank
% 200, the same 8 training runs, hold-out runs 8+9 and sealed run 29 as Code 152. Stages (C158_MODE):
% 'choose' tunes random features at every dictionary size N on the hold-out (feature type, scale, ridge and forecast rule
% on seed 1, then ridge and rule again on 5 seeds) and saves the models; 'test' runs once, after Code 152 has finished:
% both dictionaries at the size Code 152 chose, forecast from every origin of run 29.
% Dry run (C158_DRY=1): 600 saves per run, runs 6-7 as stand-ins, tiny sizes.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
DRY = strcmp(getenv('C158_DRY'),'1'); MODE = getenv('C158_MODE'); sfx = ''; if DRY, sfx = '_dry'; end
out = fullfile(root,['long_158' sfx]); if ~isfolder(out), mkdir(out); end; mfile = fullfile(out,'models_158.mat'); T0 = tic;
TRN = [1 2 10 11 12 13 14 15]; HO = [8 9]; TE = 29; NS = 5; H = 40; Ns = [50 100 200 500 1000 2000 5000];
types = ["cos","relu","tanh","quad"]; scl0 = {[0.125 0.25 0.5],[0.5 1 2],[0.5 1 2],[0.5 1 2]}; maxExt = 2; rules = ["K^h","clipped reprojection"];
lamR = lits(-12:-3); lamRc = [1e-15 10]; lamAll = lits(-15:1);
if DRY, HO = [6 7]; TE = [6 7]; NS = 2; Ns = [10 20 40 80]; end
switch MODE
%% Stage 1: random features at every size, tuned on the hold-out
case 'choose'
    assert(DRY || ~isfile(mfile),'Code 158 has already made its choices.');
    C = load(fullfile(root,['long_157a' sfx],'coords_157a.mat')); D = dataFor(C,200,TRN,HO,H); clear C
    % checks: this code's solver against Code 150's, and Code 150's rank-200 hold-out score on these coordinates
    rf = rfMakeT("tanh",0.5,500,200,D.pre,1); Ka = rfFitR(D.U(TRN),rf,200,1e-6); Kb = fitFull(D.U(TRN),rf,1e-6);
    dK = max(abs(Kb{1}(1:200,:)-Ka{1}),[],'all')/max(abs(Ka{1}),[],'all'); fprintf('solver check: relative difference %.2e\n',dK); assert(dK < 1e-6,'solver differs from Code 150');
    if ~DRY
        S150 = load(fullfile(root,'long_150','choices_150.mat'),'ch'); c = S150.ch(1); Yh = cell(1,15); for i = HO, Yh{i} = 0; end
        for q = 1:NS, rf = rfMakeT(c.type,c.scale,c.N,200,D.pre,q); K = rfFitR(D.U(TRN),rf,200,c.lam); for i = HO, Yh{i} = Yh{i}+foreRule(K{1},rf,D.U{i}(:,D.org{i}),20,2,D.st)/NS; end, end
        qb = hoQ(Yh,D.X,D.FE,D.m,D.s,HO,D.org,20); fprintf('Code 150 rank 200 (%s, N = %d): hold-out Q20 %.5f (Code 150: %.5f) (%.0f s)\n',c.type,c.N,qb,c.q,toc(T0));
        assert(abs(qb-c.q) <= 1e-4*c.q,'Code 150 is not reproduced');
    end
    ch = struct([]); M = cell(1,numel(Ns)); logs = {};
    for iN = 1:numel(Ns)
        N = Ns(iN); best = inf; F = containers.Map();
        for ty = types
            for rl = 1:2
                ev = @(v) revealRule(getFit(F,ty,v,N,1,lamAll,D),rl,lamR,lamRc); g0 = scl0{types == ty};
                [g,R] = gridSearch({g0},{@(v,dr) extPow2(v,dr,g0,maxExt)},ev); [q1,sc,l1] = bestCombo(g,R);
                fprintf('   N %d %-4s %-20s: scales %s -> scale %g ridge %g, seed-1 hold-out Q20 %.4f\n',N,ty,rules(rl),mat2str(g{1}),sc,l1,q1);
                if q1 < best, best = q1; vb = {ty,sc,rl,edgeTxt(sc,g{1},'scale')}; end
            end
        end
        assert(isfinite(best),'N = %d: no finite setting',N); [v5,M5] = evalN(vb{1},vb{2},N,1:NS,lamAll,D);
        q5 = inf(1,2); l5 = zeros(1,2); ed5 = {'',''}; for rl = 1:2, w = revealRule(v5,rl,lamR,lamRc); [q5(rl),a] = min(w.q); l5(rl) = w.lam(a); ed5{rl} = edgeTxt(l5(rl),w.lam,'ridge'); end
        [qf,rf5] = min(q5); ia = li(lamAll,l5(rf5));
        c = struct('N',N,'type',vb{1},'scale',vb{2},'rule',rf5,'lam',l5(rf5),'q1',best,'q',qf,'q5',q5,'tf',v5.tf); if isempty(ch), ch = c; else, ch(end+1) = c; end %#ok<SAGROW>
        M{iN} = cell(1,NS); for q = 1:NS, K = M5{q}.K{ia}; if rf5 == 2, K = K(1:200,:); end; M{iN}{q} = struct('K',K,'rf',M5{q}.rf); end; clear M5 F
        logs{end+1} = sprintf('N = %d: %s, scale %g, ridge %g, %s: hold-out Q20 %.4f (%d seeds; K^h %.4f, clipped %.4f), seed 1 %.4f%s%s',N,c.type,c.scale,c.lam,rules(rf5),qf,NS,q5,best,vb{4},ed5{rf5}); %#ok<SAGROW>
        fprintf('%s (%.0f s)\n',logs{end},toc(T0));
        % the saved models must reproduce the score
        for i = HO, Yh{i} = 0; for q = 1:NS, Yh{i} = Yh{i}+foreRule(M{iN}{q}.K,M{iN}{q}.rf,D.U{i}(:,D.org{i}),20,rf5,D.st)/NS; end, end
        assert(abs(hoQ(Yh,D.X,D.FE,D.m,D.s,HO,D.org,20)-qf) <= 1e-8*qf,'saved models do not reproduce the hold-out score');
    end
    m = D.m; s = D.s; st = D.st; tmp = [mfile(1:end-4) '_tmp.mat']; save(tmp,'ch','M','logs','m','s','st','-v7.3'); movefile(tmp,mfile,'f');
    fprintf('\nCode 158 choices:\n'); fprintf('  %s\n',logs{:}); fprintf('Code 158 choices fixed and models saved (%.0f s)\n',toc(T0));
%% Stage 2: sealed run 29, once, after Code 152
case 'test'
    d2 = fullfile(root,['long_152' sfx]); rfile = fullfile(d2,['long_152' sfx '_results.mat']); assert(isfile(rfile),'Code 152 has not finished.');
    flagF = fullfile(out,'test_read_158.txt'); assert(DRY || ~isfile(flagF),'Run 29 has already been read by Code 158.');
    S = load(mfile); A = load(fullfile(d2,'models_152.mat'),'Mn'); B = load(rfile,'ch','R'); chN = B.ch; if DRY, chN.nfeat = 20; end
    iN = find([S.ch.N] == chN.nfeat); assert(isscalar(iN),'size %d was not tuned',chN.nfeat); dop = diablo_operators(diablo_config('case1'));
    L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','cfg'); b71 = L.bases{L.cfg.ranks == 200}; if ~isfield(b71,'r'), b71.r = 200; end
    if ~DRY, fid = fopen(flagF,'w'); fprintf(fid,'run 29 read by Code 158 at %s\n',char(datetime('now'))); fclose(fid); end
    nM = numel(S.ch)+1; Qv = struct(); R = cell(1,30);
    for i = TE
        sv = stepsOf(root,i); if DRY, sv = sv(1:min(end,600)); end; n = numel(sv); X = zeros(200,n); FE = zeros(1,n);
        for f = 1:50:n, c = f:min(f+49,n); Q = readQ(root,i,sv(c),dop); FE(c) = sum(Q.^2,1); X(:,c) = projectQ(Q,b71); end
        U = (X-S.m)./S.s; org = 51:20:n-H; no = numel(org); E = zeros(H,no,nM); fe = zeros(H,no); Y = cell(1,nM);
        for a = 1:numel(S.ch), Y{a} = 0; for q = 1:numel(S.M{a}), Y{a} = Y{a}+foreRule(S.M{a}{q}.K,S.M{a}{q}.rf,U(:,org),H,S.ch(a).rule,S.st)/numel(S.M{a}); end, end
        Y{nM} = 0; for q = 1:numel(A.Mn), Y{nM} = Y{nM}+nnFore(A.Mn{q},U(:,org),H,chN.rule,S.st)/numel(A.Mn); end
        for j = 1:no
            T = X(:,org(j)+(1:H)); fe(:,j) = FE(org(j)+(1:H))'; pe = max(fe(:,j)-sum(T.^2,1)',0);
            for a = 1:nM, E(:,j,a) = sum((S.m+S.s.*Y{a}(:,:,j)-T).^2,1)'+pe; end
        end
        for f = ["Q2","Q5","Q20","Q40"], hh = str2double(extractAfter(f,1)); R{i}.(f) = zeros(nM,no); for a = 1:nM, R{i}.(f)(a,:) = sqrt(sum(E(1:hh,:,a),1)./sum(fe(1:hh,:),1)); end, end
        fprintf('run %d: %d saves, %d origins\n',i,n,no);
    end
    for f = ["Q2","Q5","Q20","Q40"], Qv.(f) = cell2mat(arrayfun(@(i) R{i}.(f),TE,'UniformOutput',false)); end
    if ~DRY, q0 = rms(B.R(TE).Q20(2,:)); assert(abs(rms(Qv.Q20(nM,:))-q0) <= 1e-6*q0,'the learned dictionary does not reproduce its Code 152 score'); end
    g = bootGain(Qv.Q20(nM,:),Qv.Q20(iN,:)); v = three(g,"learned better","random better");
    fprintf('Decision (Q20, learned vs random, both with %d features): %+.1f%% [%+.1f, %+.1f] -> %s\n',chN.nfeat,100*g,v);
    fprintf('\n%-16s %7s %7s %7s %7s   learned vs this, Q20\n','model','Q2','Q5','Q20','Q40'); nm = [arrayfun(@(c) sprintf("random %d",c.N),S.ch) sprintf("learned %d",chN.nfeat)];
    for a = 1:nM, ga = bootGain(Qv.Q20(nM,:),Qv.Q20(a,:)); fprintf('%-16s %7.4f %7.4f %7.4f %7.4f   %+.1f%% [%+.1f, %+.1f]\n',nm(a),rms(Qv.Q2(a,:)),rms(Qv.Q5(a,:)),rms(Qv.Q20(a,:)),rms(Qv.Q40(a,:)),100*ga); end
    ch = S.ch; save(fullfile(out,'long_158_results.mat'),'Qv','g','v','nm','ch','chN','-v7'); fprintf('Code 158 finished (%.0f s).\n',toc(T0));
otherwise
    error('set C158_MODE to choose or test');
end

% ============================================================== helpers: Code 158
function v = getFit(F,ty,sc,N,seeds,lam,D)
% one evaluation per (type, scale), shared by the two forecast rules
k = sprintf('%s|%.12g',ty,sc); if ~isKey(F,k), F(k) = evalN(ty,sc,N,seeds,lam,D); end; v = F(k);
end
function w = revealRule(v,rl,lamR,lamRc)
% Code 150's ridge rule applied to the hold-out scores of one forecast rule
w = lamExtend(@(l) struct('q',v.q(rl,arrayfun(@(x) li(v.lam,x),l)),'lam',l),lamR,lamRc);
end
function [v,M] = evalN(ty,sc,N,seeds,lam,D)
% hold-out Q20 (2 forecast rules x ridge values) of the seed-mean forecast
nl = numel(lam); Y = cell(2,nl); ok = true(2,nl); tf = zeros(1,numel(seeds)); M = cell(1,numel(seeds));
for a = 1:2*nl, Y{a} = cell(1,15); for i = D.HO, Y{a}{i} = 0; end, end
for qq = 1:numel(seeds)
    rf = rfMakeT(ty,sc,N,200,D.pre,seeds(qq)); tic; K = fitFull(D.U(D.TRN),rf,lam); tf(qq) = toc;
    for a = 1:nl
        if isempty(K{a}) || ~all(isfinite(K{a}(:))), ok(:,a) = false; continue; end
        for rl = 1:2, Kr = K{a}; if rl == 2, Kr = Kr(1:200,:); end; for i = D.HO, Y{rl,a}{i} = Y{rl,a}{i}+foreRule(Kr,rf,D.U{i}(:,D.org{i}),20,rl,D.st)/numel(seeds); end, end
    end
    if nargout > 1, M{qq} = struct('K',{K},'rf',rf); end
end
q = inf(2,nl); for a = find(ok(:))', if all(cellfun(@(y) all(isfinite(y(:))),Y{a}(D.HO))), q(a) = hoQ(Y{a},D.X,D.FE,D.m,D.s,D.HO,D.org,20); end, end; q(~isfinite(q)) = Inf;
v = struct('q',q,'lam',lam,'tf',mean(tf));
end
function K = fitFull(segs,rf,lam)
% Code 150's rfFitR with every row of K (next state and next features), needed for forecasts by powers of K
r = size(segs{1},1); n = size(rf.W,1)+r; G = zeros(n); A = zeros(n); ch = 2000;
for q = 1:numel(segs)
    Zs = segs{q}; nt = size(Zs,2);
    for f = 1:ch:nt-1, c = f:min(f+ch,nt); P = [Zs(:,c); rfFeat(Zs(:,c),rf)]; G = G+P(:,1:end-1)*P(:,1:end-1)'; A = A+P(:,2:end)*P(:,1:end-1)'; end
end
dg = diag(G); dm = mean(dg); id = 1:n+1:n*n; K = cell(numel(lam),1); oT = struct('UT',true,'TRANSA',true); oU = struct('UT',true);
for a = 1:numel(lam), G(id) = dg+lam(a)*dm; [Rc,p] = chol(G); if p == 0, K{a} = linsolve(Rc,linsolve(Rc,A',oT),oU)'; end; clear Rc; end
end
function Y = foreRule(K,rf,U0,H,rl,st)
% rule 1: powers of K on the lifted state (as Code 152's K^h); rule 2: features recomputed each save, clipped
r = numel(st.lo); no = size(U0,2); Y = zeros(r,H,no); u = U0; Z = [u; rfFeat(u,rf)];
for h = 1:H
    if rl == 1, Z = K*Z; u = Z(1:r,:); else, u = K*[u; rfFeat(u,rf)]; u = min(max(u,st.lo),st.hi); end
    Y(:,h,:) = reshape(u,r,1,no);
end
end

% ============================================================== helpers copied unchanged from Codes 150, 152 and 157a
function D = dataFor(C,r,TRN,HO,H)
iC = find(C.rkAll == r); X = cellfun(@(x) subRows(x,C.sel{iC}),C.X,'UniformOutput',false); [m,s,p] = stats(X(TRN)); st = bounds(X(TRN),m,s);
U = cell(1,numel(X)); org = cell(1,numel(X)); for i = [TRN HO], U{i} = (X{i}-m)./s; end, for i = HO, org{i} = 51:20:size(X{i},2)-H; end
D = struct('r',r,'U',{U},'X',{X},'FE',{C.FE},'m',m,'s',s,'pre',p,'st',st,'TRN',TRN,'HO',HO,'org',{org});
end
function y = subRows(x,r), if isempty(x), y = []; else, y = x(r,:); end, end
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
function nv = extPow2(v,dr,base,maxExt), nv = v*2^dr; if nv < min(base)/2^maxExt*(1-1e-9) || nv > max(base)*2^maxExt*(1+1e-9), nv = NaN; end, end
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
function Y = nnFore(M,U0,H,rule,st)
r = size(U0,1); no = size(U0,2); Y = zeros(r,H,no); u = U0; Z = [u; nnFeat(M.net,u)];
for h = 1:H
    if rule == 1, Z = M.K*Z; u = Z(1:r,:); else, z = M.K*[u; nnFeat(M.net,u)]; u = min(max(z(1:r,:),st.lo),st.hi); end
    Y(:,h,:) = reshape(u,r,1,no);
end
end
function F = nnFeat(net,Xs), F = double(extractdata(forward(net,dlarray(Xs,"CB")))); end
function g = bootGain(a,b)
no = numel(a); d = a-b; rng(1); nb = ceil(no/5); bt = zeros(10000,1);
for t = 1:10000, s0 = randi(no-4,nb,1); ix = reshape((s0+(0:4))',[],1); ix = ix(1:no); bt(t) = mean(d(ix))/mean(b(ix)); end
g = [mean(d)/mean(b), prctile(bt,[2.5 97.5])];
end
function s = three(g,a,b), if g(1) < -0.01 && g(3) < 0, s = a; elseif g(1) > 0.01 && g(2) > 0, s = b; else, s = "no meaningful difference"; end, end
