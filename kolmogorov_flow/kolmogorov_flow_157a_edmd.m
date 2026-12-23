% Code 157a: random-feature EDMD and the two-scale model for the Code 157 head-to-head comparison
% (PROTOCOL_157_head_to_head.md), tuned on runs 8+9 by Code 150's rule up to Sol-sized caps. Three stages, chosen by
% C157_MODE: 'project' builds the nested POD bases (ranks 200/1000/2000/4000) and projects the training and hold-out
% runs once; 'eval' fits one setting (C157_RANK, C157_N, C157_SCALE) on 5 seeds over the ridge grid (one Sol job per
% setting); 'choose' applies the rule to the saved evaluations, listing any setting it still needs in missing.txt (the
% Sol wrapper evaluates them in parallel and reruns it) and, once the choice is settled, writes refit.txt; 'refit'
% refits the chosen model, re-tunes the two-scale small part on it, and saves every model for the common test
% (Code 157e). No sealed run is read here.
% Dry run (C157_DRY=1): tiny settings, 600 saves per run, runs 6-7 as hold-out stand-ins, the same Sol jobs.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
DRY = strcmp(getenv('C157_DRY'),'1'); MODE = getenv('C157_MODE'); dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_157a'); if DRY, out = fullfile(root,'long_157a_dry'); end; if ~isfolder(out), mkdir(out); end; ed = fullfile(out,'eval'); if ~isfolder(ed), mkdir(ed); end
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg'); steps = L.steps; holdout = 1000;
TRN = [1 2 10 11 12 13 14 15]; HO = [8 9]; NS = 5; maxTr = Inf; nfr = 2000; memCap = 480e9; H = 40;
rk0 = [1000 2000]; rkAll = [200 1000 2000 4000]; N0 = [30000 60000 120000]; sc0 = [0.0625 0.125 0.25]; maxExtS = 2; ty = "tanh";
lamR = lits(-12:-3); lamRc = [1e-15 10];
dS0 = 1:5; dCap = 8; NsS0 = [1000 2000 4000]; NsLo = 250; NsCap = 8000; phS0 = [0.125 0.25 0.5]; maxExt = 2; lamS = lits(-6:2); lamSc = [1e-9 1e5];

if DRY
    HO = [6 7]; NS = 2; maxTr = 600; nfr = 200; N0 = [300 600 1200]; NsS0 = [100 200 400]; NsLo = 25; NsCap = 800; memCap = 2*8*(9600+max(rkAll))^2;
    fprintf('DRY RUN: tiny settings, 600 saves per run, runs 6-7 stand in for runs 8+9\n');
end
k = 256; nq = k/2+1; fw = 2*ones(nq,1); fw([1 end]) = 1; batch = 50; T0 = tic; cf = fullfile(out,'coords_157a.mat');
switch MODE
%% ---------------------------------------------------------------- stage 1: bases and projections
case 'project'
    pool = {steps{1}, steps{2}(1:end-holdout)}; Cov = cell(nq,1); for j = 1:nq, Cov{j} = complex(zeros(2*k)); end
    for i = 1:2
        for first = 1:batch:numel(pool{i})
            Q = readQ(root,i,pool{i}(first:min(first+batch-1,end)),dop); F = fft(reshape(Q,k,k,2,[]),[],2)/sqrt(k);
            for j = 1:nq, f = reshape(F(:,j,:,:),2*k,[]); if fw(j) == 1, f = real(f); end, Cov{j} = Cov{j}+f*f'; end
        end
    end
    sv = cell(nq,1); vec = cell(nq,1);
    for j = 1:nq, [Ev,Dg] = eig((Cov{j}+Cov{j}')/2,'vector'); [Dg,o] = sort(real(Dg),'descend'); sv{j} = sqrt(max(Dg,0)); vec{j} = Ev(:,o); end
    clear Cov
    B71 = L.bases{L.cfg.ranks == 200};
    for t = 1:numel(B71.blocks), b = B71.blocks{t}; Rr = vec{b.f}(:,b.m+1:end); Rr = Rr-b.U*(b.U'*Rr); [Rr,~] = qr(Rr,0); vec{b.f} = [b.U Rr]; end
    bases = cell(numel(rkAll),1);
    for iR = 1:numel(rkAll)
        counts = allocateRanks(sv,fw,rkAll(iR)); bl = {}; next = 1;
        for j = find(counts)', m = counts(j); wgt = 2-(fw(j) == 1); rows = next:next+wgt*m-1; next = rows(end)+1; bl{end+1} = struct('f',j,'rows',rows,'m',m,'real_mode',fw(j) == 1,'U',vec{j}(:,1:m)); end %#ok<SAGROW>
        bases{iR} = struct('r',rkAll(iR),'counts',counts,'blocks',{bl});
    end
    assert(isequal(bases{1}.counts,B71.counts),'rank-200 allocation differs from Code 71');
    for iR = 2:numel(rkAll), assert(all(bases{iR}.counts >= bases{iR-1}.counts),'rank-%d basis does not contain the rank-%d basis',rkAll(iR),rkAll(iR-1)); end
    fprintf('bases built, nested (%.0f s)\n',toc(T0));
    X = cell(1,15); FE = cell(1,15); bt = bases{end};
    for i = [TRN HO], [X{i},FE{i}] = projRun(root,i,steps,bt,dop,batch,maxTr); fprintf('run %d projected at rank %d (%d saves) (%.0f s)\n',i,bt.r,size(X{i},2),toc(T0)); end
    sel = cell(1,numel(rkAll)); for iR = 1:numel(rkAll), sel{iR} = rowsIn(bases{iR},bt); end
    assert(max(abs(X{1}(sel{1},:)-L.Bs{L.cfg.ranks == 200,1}(:,1:size(X{1},2))),[],'all') < 1e-8,'rank-200 coordinates differ from Code 71');
    tmp = [cf(1:end-4) '_tmp.mat']; save(tmp,'bases','X','FE','sel','rkAll','-v7.3'); movefile(tmp,cf,'f'); fprintf('coordinates saved: %s (%.0f s)\n',cf,toc(T0));
%% ---------------------------------------------------------------- stage 2: one setting, 5 seeds, ridge grid
case 'eval'
    r = str2double(getenv('C157_RANK')); N = str2double(getenv('C157_N')); sc = str2double(getenv('C157_SCALE'));
    C = load(cf); D = dataFor(C,r,TRN,HO,H);
    v = lamExtend(@(l) rfEval(ty,sc,N,1:NS,l,D),lamR,lamRc); f = evalFile(ed,r,N,sc); saveAtomic(f,v);
    fprintf('rank %d N %d scale %g: ridge %s, Q20 %s (%.0f s) -> %s\n',r,N,sc,mat2str(v.lam),mat2str(v.q,5),toc(T0),f);
%% ---------------------------------------------------------------- stage 3: the rule
case 'choose'
    assert(isfile(cf),'%s does not exist: the projection stage has not finished',cf);
    logs = {}; mf = fullfile(out,'missing.txt'); rf = fullfile(out,'refit.txt'); if isfile(mf), delete(mf); end; if isfile(rf), delete(rf); end
    ext = {@(v,dr) extRank(v,dr,rkAll), @(v,dr) extPow2Mem(v,dr,v,memCap,max(rkAll)), @(v,dr) extPow2(v,dr,sc0,maxExtS)};
    [gE,RE,miss] = gridSearchFiles({rk0,N0,sc0},ext,ed,[]);
    if ~isempty(miss)
        fid = fopen(mf,'w'); fprintf(fid,'%d %d %.12g\n',miss'); fclose(fid);
        fprintf('grid extension needs %d settings not yet evaluated (listed in %s); the Sol wrapper submits them and reruns this stage\n',size(miss,1),mf); return
    end
    [qE,vE,lE] = bestCombo(gE,RE); sE = RE(keyOf(vE)); assert(isfinite(qE),'EDMD: no finite setting');
    ch = struct('type',ty,'r',vE(1),'N',vE(2),'scale',vE(3),'lam',lE,'q',qE,'g',{gE},'Rk',{keys(RE)},'Rv',{values(RE)});
    logs{end+1} = sprintf('EDMD: rank %s, N %s, scale %s -> rank %d, N %d, scale %g, ridge %g, hold-out Q20 %.4f%s%s%s%s',mat2str(gE{1}),mat2str(gE{2}),mat2str(gE{3}), ...
        vE,lE,qE,edgeTxt(vE(1),gE{1},'rank'),edgeTxt(vE(2),gE{2},'N'),edgeTxt(vE(3),gE{3},'scale'),edgeTxt(lE,sE.lam,'ridge')); fprintf('%s (%.0f s)\n',logs{end},toc(T0));
    for kk = keys(RE), sk = RE(kk{1}); fprintf('   rank/N/scale %s: ridge %s, Q20 %s\n',kk{1},mat2str(sk.lam),mat2str(sk.q,5)); end
    if ~DRY
        S150 = load(fullfile(root,'long_150','choices_150.mat'),'ch'); c150 = S150.ch(2); ref150 = struct('r',1000,'N',c150.N,'sc',c150.scale,'lam',c150.lam,'q',c150.q);
        assert(ref150.N == 30000 && abs(ref150.sc-0.125) < 1e-12 && string(c150.type) == "tanh",'unexpected Code 150 rank-1000 choice');
        s0 = RE(keyOf([ref150.r ref150.N ref150.sc])); q0 = s0.q(li(s0.lam,ref150.lam));
        fprintf('Code 150 setting (rank 1000, N %d, scale %g, ridge %g): hold-out Q20 %.5f (Code 150: %.5f), relative difference %.2e\n',ref150.N,ref150.sc,ref150.lam,q0,ref150.q,abs(q0-ref150.q)/ref150.q);
        assert(abs(q0-ref150.q) <= 1e-4*ref150.q,'the Code 150 setting does not reproduce its hold-out score');
    end
    if ch.r < 1000
        assert(DRY,'the rule chose rank %d: the two-scale model (modes 201-1000) is not defined for it; stop and ask Brandon',ch.r);
        % dry run only (tiny data can favour rank 200): the later stages are tested on the best setting of rank >= 1000
        best = Inf; for kk = keys(RE), v = sscanf(kk{1},'%f,')'; sk = RE(kk{1}); [mq,a] = min(sk.q); if v(1) >= 1000 && mq < best, best = mq; vB = v; lB = sk.lam(a); end, end
        fprintf('DRY RUN: the rule chose rank %d; the refit and two-scale stages are tested on rank %d, N %d, scale %g (hold-out Q20 %.4f)\n',ch.r,vB,best);
        ch.r = vB(1); ch.N = vB(2); ch.scale = vB(3); ch.lam = lB; ch.q = best;
    end
    save(fullfile(out,'choice_157a.mat'),'ch','logs','-v7'); fid = fopen(rf,'w'); fprintf(fid,'%d %d %.12g\n',ch.r,ch.N,ch.scale); fclose(fid);
    fprintf('EDMD choice settled (%.0f s): the Sol wrapper submits the refit job (%s)\n',toc(T0),rf);
%% ---------------------------------------------------------------- stage 4: refit, two-scale, models saved
case 'refit'
    C = load(cf); S = load(fullfile(out,'choice_157a.mat'),'ch','logs'); ch = S.ch; logs = S.logs; vE = [ch.r ch.N ch.scale];
    % refit the chosen model on 5 seeds (training runs only); it must reproduce its own hold-out score
    D = dataFor(C,ch.r,TRN,HO,H); Mr = cell(1,NS); tfit = zeros(1,NS); Yh = cell(1,15); for i = HO, Yh{i} = 0; end
    for q = 1:NS
        rf = rfMakeT(ty,ch.scale,ch.N,ch.r,D.pre,q); tic; K = rfFitR(D.U(TRN),rf,ch.r,ch.lam); tfit(q) = toc;
        Mr{q} = struct('K',K{1},'rf',rf); for i = HO, Yh{i} = Yh{i}+rfFore(K{1},rf,D.U{i}(:,D.org{i}),20,D.st)/NS; end; clear K
        fprintf('   refit seed %d (%.0f s)\n',q,tfit(q));
    end
    qr0 = hoQ(Yh,D.X,D.FE,D.m,D.s,HO,D.org,20); fprintf('EDMD refitted: hold-out Q20 %.5f (%.0f s)\n',qr0,toc(T0)); assert(abs(qr0-ch.q) <= 1e-4*ch.q,'EDMD refit does not reproduce its hold-out score');
    % two-scale: the chosen model's forecast with modes 201-1000 (Code 153's small part) replaced by the small-scale model
    iB = find(rkAll == 200); i1 = find(rkAll == 1000); iC = find(rkAll == ch.r);
    big = posIn(C.sel{iB},C.sel{iC}); s1000 = setdiff(C.sel{i1},C.sel{iB},'stable'); small = posIn(s1000,C.sel{iC}); assert(numel(big) == 200 && numel(small) == 800);
    Xb = cellfun(@(x) subRows(x,C.sel{iB}),C.X,'UniformOutput',false); [mL,sL,pL] = stats(Xb(TRN));
    Ub = cell(1,15); Sg = cell(1,15); for i = [TRN HO], Ub{i} = (Xb{i}-mL)./sL; Sg{i} = D.U{i}(small,:); end
    toL = @(Y) ((D.m(big)+D.s(big).*Y(big,:,:))-mL)./sL; Yl = cell(1,15); for i = HO, Yh5 = 0; for q = 1:NS, Yh5 = Yh5+rfFore(Mr{q}.K,Mr{q}.rf,D.U{i}(:,D.org{i}),5,D.st)/NS; end, Yl{i} = toL(Yh5); end
    i0 = min(1001,size(D.U{1},2)); Ufr = toL([D.U{1}(:,i0) squeeze(rfFore(Mr{1}.K,Mr{1}.rf,D.U{1}(:,i0),nfr,D.st))]);
    extS = {@(v,dr) extInt(v,dr,1,dCap), @(v,dr) extPow2Lim(v,dr,NsLo,NsCap), @(v,dr) extPow2(v,dr,phS0,maxExt)};
    Cm = containers.Map(); sfS = fullfile(out,'state_157a_small.mat'); if isfile(sfS), S0 = load(sfS,'Cs'); Cm = S0.Cs; end
    evS = @(v) cached(Cm,sprintf('S|%s|%s',keyOf(v),keyOf(vE)),@() lamExtend(@(l) smallEval(v,l,Sg,Ub,Yl,Ufr,TRN,HO,D.org,pL,i0),lamS,lamSc),sfS);
    [gS,RS] = gridSearch({dS0,NsS0,phS0},extS,evS); [qS,vS,lbS] = bestCombo(gS,RS); sS = RS(keyOf(vS)); assert(isfinite(qS),'small part: no finite setting');
    chS = struct('d',vS(1),'Ns',vS(2),'ph',vS(3),'lam',lbS,'q',qS,'g',{gS});
    logs{end+1} = sprintf('two-scale small part (driven by the chosen EDMD): d %s, N_s %s, scale %s -> d = %d, N_s = %d, scale %g, ridge %g, hold-out error %.4f%s%s%s%s', ...
        mat2str(gS{1}),mat2str(gS{2}),mat2str(gS{3}),vS,lbS,qS,edgeTxt(vS(1),gS{1},'d'),edgeTxt(vS(2),gS{2},'N_s'),edgeTxt(vS(3),gS{3},'scale'),edgeTxt(lbS,sS.lam,'ridge')); fprintf('%s (%.0f s)\n',logs{end},toc(T0));
    phi = rfMakeT("cos",chS.ph,chS.Ns,200,pL,1); tic; [Ksm,Sig] = smallFit(Sg,Ub,TRN,chS.d,chS.lam,phi); tfS = toc;
    st = D.st; m1 = D.m; s1 = D.s; pre = D.pre; r = ch.r; selC = C.sel{iC}; selB = C.sel{iB}; basC = C.bases{iC};
    Ks = cellfun(@(x) x.K,Mr,'UniformOutput',false); seeds = 1:NS; % random features are regenerated from (type, scale, N, rank, pre, seed) by rfMakeT
    save(fullfile(out,'models_157a.mat'),'ch','chS','Ks','seeds','Ksm','Sig','phi','st','m1','s1','pre','r','selC','selB','basC','big','small','mL','sL','pL','tfit','tfS','logs','-v7.3');
    save(fullfile(out,'choices_157a.mat'),'ch','chS','logs','tfit','tfS','-v7'); fprintf('Code 157a choices fixed and models saved (%.0f s)\n',toc(T0));
otherwise
    error('set C157_MODE to project, eval, choose or refit');
end

% ============================================================== Code 157a helpers
function D = dataFor(C,r,TRN,HO,H)
iC = find(C.rkAll == r); X = cellfun(@(x) subRows(x,C.sel{iC}),C.X,'UniformOutput',false); [m,s,p] = stats(X(TRN)); st = bounds(X(TRN),m,s);
U = cell(1,numel(X)); org = cell(1,numel(X)); for i = [TRN HO], U{i} = (X{i}-m)./s; end, for i = HO, org{i} = 51:20:size(X{i},2)-H; end
D = struct('r',r,'U',{U},'X',{X},'FE',{C.FE},'m',m,'s',s,'pre',p,'st',st,'TRN',TRN,'HO',HO,'org',{org});
end
function f = evalFile(ed,r,N,sc), f = fullfile(ed,sprintf('R_%d_%d_%s.mat',r,N,strrep(sprintf('%.12g',sc),'.','p'))); end
function [G,R,miss] = gridSearchFiles(G,ext,ed,inl)
% Code 150's gridSearch, reading each setting's result from its eval file. A setting without a file is returned in
% miss (the Sol wrapper evaluates all of them in parallel and reruns), or evaluated by inl when it is given.
R = containers.Map(); miss = zeros(0,3);
while true
    C = allCombos(G);
    for c = 1:size(C,1)
        kk = keyOf(C(c,:)); if isKey(R,kk), continue; end
        f = evalFile(ed,C(c,1),C(c,2),C(c,3));
        if isfile(f), S = load(f,'v'); R(kk) = S.v; elseif ~isempty(inl), R(kk) = inl(C(c,:)); else, miss(end+1,:) = C(c,:); end %#ok<AGROW>
    end
    if ~isempty(miss), return; end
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
function saveAtomic(f,v), tmp = [f(1:end-4) '_tmp.mat']; save(tmp,'v','-v7'); movefile(tmp,f,'f'); end
function rows = rowsIn(b,bt)
rows = [];
for t = 1:numel(b.blocks)
    bb = b.blocks{t}; B = bt.blocks{cellfun(@(x) x.f,bt.blocks) == bb.f}; m = bb.m;
    if bb.real_mode, rows = [rows B.rows(1:m)]; else, rows = [rows B.rows(1:m) B.rows(B.m+(1:m))]; end %#ok<AGROW>
end
end
function p = posIn(a,b), [ok,p] = ismember(a,b); assert(all(ok),'rows not contained'); end
function nv = extRank(v,dr,rks), i = find(rks == v)+dr; if i < 1 || i > numel(rks), nv = NaN; else, nv = rks(i); end, end
function nv = extPow2Mem(v,dr,~,memCap,rmax), nv = v*2^dr; if nv < 1000 || 2*8*(nv+rmax)^2 > memCap, nv = NaN; end, end

% ============================================================== helpers shared with Codes 150 and 153 (copied unchanged except projRun sizes its output by the basis rank)
function v = cached(Cm,key,fn,sf)
if isKey(Cm,key), v = Cm(key); return; end
v = fn(); Cm(key) = v; Cs = Cm; save(sf,'Cs','-v7');
end
function v = smallEval(vv,lam,Sg,U,Yl,Ufr,TRN,HO,org,pL,i0)
d = vv(1); phi = rfMakeT("cos",vv(3),vv(2),200,pL,1); [G,A] = smallGram(Sg,U,TRN,d,phi); nz = size(G,1); dm = mean(diag(G)); q = inf(1,numel(lam));
for a = 1:numel(lam)
    K = A/(G+lam(a)*dm*eye(nz)); if ~all(isfinite(K(:))), continue; end
    Sf = smallRun(K,Sg{1}(:,i0-d+1:i0),Ufr,d,phi,[]); if ~all(isfinite(Sf(:))) || mean(sum(Sf(:,end-99:end).^2,1)) > 100*800, continue; end
    num = 0; den = 0;
    for i = HO, Y = smallFore(K,Sg{i},U{i},Yl{i}(:,1:5,:),org{i},5,d,phi); for h = 1:5, T = Sg{i}(:,org{i}+h); num = num+sum((squeeze(Y(:,h,:))-T).^2,'all'); den = den+sum(T.^2,'all'); end, end
    q(a) = sqrt(num/den);
end
v = struct('q',q,'lam',lam); fprintf('   small part d %d N_s %d scale %g: %s\n',d,vv(2),vv(3),mat2str(q,4));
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
function nv = extPow2(v,dr,base,maxExt), nv = v*2^dr; if nv < min(base)/2^maxExt*(1-1e-9) || nv > max(base)*2^maxExt*(1+1e-9), nv = NaN; end, end
function nv = extPow2Lim(v,dr,lo,hi), nv = v*2^dr; if nv < lo || nv > hi, nv = NaN; end, end
function nv = extInt(v,dr,lo,hi), nv = v+dr; if nv < lo || nv > hi, nv = NaN; end, end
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
function Y = rfFore(K,rf,U0,H,st)
r = size(K,1); no = size(U0,2); Y = zeros(r,H,no); u = U0;
for h = 1:H, u = K*[u; rfFeat(u,rf)]; u = min(max(u,st.lo),st.hi); Y(:,h,:) = reshape(u,r,1,no); end
end
function [G,A] = smallGram(Sg,U,TRN,d,phi)
nz = 800*d+size(phi.W,1)+1; G = zeros(nz); A = zeros(800,nz);
for t = TRN, [Zd,T] = smallDesign(Sg{t},U{t},d,phi); G = G+Zd*Zd'; A = A+T*Zd'; end
end
function [K,Sig] = smallFit(Sg,U,TRN,d,lam,phi)
[G,A] = smallGram(Sg,U,TRN,d,phi); nz = size(G,1); K = A/(G+lam*mean(diag(G))*eye(nz));
Sig = 0; n = 0; for t = TRN, [Zd,T] = smallDesign(Sg{t},U{t},d,phi); Rr = T-K*Zd; Sig = Sig+Rr*Rr'; n = n+size(Rr,2); end, Sig = Sig/n;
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
function [Xc,fe] = projRun(root,i,steps,bas,dop,batch,maxTr)
if i <= 4 && ~isempty(steps), s = steps{i}; else, s = stepsOf(root,i); end
s = s(1:min(end,maxTr)); n = numel(s); Xc = zeros(bas.r,n); fe = zeros(1,n);
for f = 1:batch:n, c = f:min(f+batch-1,n); Q = readQ(root,i,s(c),dop); fe(c) = sum(Q.^2,1); Xc(:,c) = projectQ(Q,bas); end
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
function v = rfEval(ty,sc,N,seeds,lam,D)
r = D.r; nl = numel(lam); Ys = cell(nl,1); Y1 = cell(nl,1); ok = true(1,nl); tf = zeros(1,numel(seeds));
for a = 1:nl, for i = D.HO, Ys{a}{i} = 0; end, end
for qq = 1:numel(seeds)
    rf = rfMakeT(ty,sc,N,r,D.pre,seeds(qq)); tic; K = rfFitR(D.U(D.TRN),rf,r,lam); tf(qq) = toc;
    fprintf('   rank %d N %d scale %g seed %d fitted for %d ridge values (%.0f s)\n',r,N,sc,seeds(qq),nl,tf(qq));
    for a = 1:nl
        if isempty(K{a}) || ~all(isfinite(K{a}(:))), ok(a) = false; continue; end
        for i = D.HO, y = rfFore(K{a},rf,D.U{i}(:,D.org{i}),20,D.st); Ys{a}{i} = Ys{a}{i}+y/numel(seeds); if qq == 1, Y1{a}{i} = y; end, end
    end
    clear K
end
q = inf(1,nl); q1 = inf(1,nl);
for a = find(ok), q(a) = hoQ(Ys{a},D.X,D.FE,D.m,D.s,D.HO,D.org,20); q1(a) = hoQ(Y1{a},D.X,D.FE,D.m,D.s,D.HO,D.org,20); end
v = struct('q',q,'q1',q1,'tf',mean(tf),'lam',lam); fprintf('   rank %d %s scale %g N %d seeds %s: %s (%.0f s per fit)\n',r,ty,sc,N,mat2str(seeds),mat2str(q,4),mean(tf));
end
