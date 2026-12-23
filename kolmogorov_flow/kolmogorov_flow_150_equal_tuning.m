% Code 150: equal tuning of every model (rank-200 and rank-1000 random-feature EDMD, two-scale, triad-quadratic) by one
% rule on hold-out runs 8+9 (each chosen value inside its grid, or at a cap), each model on its own target; tested once
% on sealed run 30 (PROTOCOL_150_equal_tuning.md). Dry run (C150_DRY=1): tiny settings, short training, runs 6-7 stand
% in for run 30.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
DRY = strcmp(getenv('C150_DRY'),'1'); dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_150'); if DRY, out = fullfile(root,'long_150_dry'); end; if ~isfolder(out), mkdir(out); end
assert(DRY || ~isfile(fullfile(out,'long_150_results.mat')),'Code 150 has already been run.');
flagF = fullfile(out,'test_read_150.txt'); assert(DRY || ~isfile(flagF),'Run 30 has already been read by Code 150.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg'); steps = L.steps; holdout = 1000;
TRN = [1 2 10 11 12 13 14 15]; HO = [8 9]; TE = 30; NS = 5; maxTr = Inf; nfr = 2000; memCap = 18e9;
lamR = lits(-12:-3); Nscr = 20000; NB0 = [20000 25000 30000]; Nst = 5000; Nmax = Inf; types = ["cos","relu","tanh","quad"];
scl0 = {[0.125 0.25 0.5],[0.5 1 2],[0.5 1 2],[0.5 1 2]}; maxExt = 2;
dS0 = 1:5; dCap = 8; NsS0 = [1000 2000 4000]; NsLo = 250; NsCap = 8000; phS0 = [0.125 0.25 0.5]; lamS = lits(-6:2);
ND0 = [25 50 75]; NDst = 25; NDlo = 5; NDmax = Inf; lamQ = lits(-6:2); dtS = 0.2; nsub = 10; tgts = ["discrete","vector field"];
lamRc = [1e-15 10]; lamSc = [1e-9 1e5];
old = struct('N',20000,'lam',1e-7,'d',3,'Ns',2000,'ph',0.25,'lamS',1e-2,'tg',1,'ND',50,'lamQ',1e-2); ref = [0.2671 0.2787];
if DRY
    TE = [6 7]; NS = 2; maxTr = 600; nfr = 200; Nscr = 300; NB0 = [300 450 600]; Nst = 150; Nmax = 900; NsS0 = [100 200 400]; NsLo = 25;
    NsCap = 800; ND0 = [5 10 15]; NDst = 5; NDlo = 2; NDmax = 25; old.N = 300; old.Ns = 200; old.ND = 10;
    fprintf('DRY RUN: tiny settings, short training, runs 6-7 stand in for run 30\n');
end
H = 40; k = 256; nq = k/2+1; fw = 2*ones(nq,1); fw([1 end]) = 1; batch = 50; T0 = tic; rks = [200 1000];
sf = fullfile(out,'state_150.mat'); if isfile(sf), S0 = load(sf,'Cs'); Cm = S0.Cs; fprintf('resuming: %d cached hold-out evaluations\n',Cm.Count); else, Cm = containers.Map(); end
%% 1. Basis (as Codes 135-148, with Code 71's stored rank-200 vectors first in each block)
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
%% 2. Project training and hold-out runs (run 30 is not read here)
X = cell(1,30); FE = cell(1,30);
for i = [TRN HO], [X{i},FE{i}] = projRun(root,i,steps,bases{2},dop,batch,maxTr); fprintf('run %d projected (%d saves) (%.0f s)\n',i,size(X{i},2),toc(T0)); end
assert(max(abs(X{1}(big,:)-L.Bs{L.cfg.ranks == 200,1}(:,1:size(X{1},2))),[],'all') < 1e-8,'rank-200 coordinates differ from Code 71');
[m1,s1,p1] = stats(X(TRN)); st1 = bounds(X(TRN),m1,s1);
trL = cellfun(@(x) x(big,:),X(TRN),'UniformOutput',false); [mL,sL,pL] = stats(trL); stL = bounds(trL,mL,sL); clear trL
U = cell(2,30); Sg = cell(1,30); for i = [TRN HO], U{1,i} = (X{i}(big,:)-mL)./sL; U{2,i} = (X{i}-m1)./s1; Sg{i} = U{2,i}(small,:); end
org = cell(1,30); for i = HO, org{i} = 51:20:size(X{i},2)-H; end
i0 = min(1001,size(U{1,1},2));
EtrL = mean(cell2mat(cellfun(@(x) sum(x(big,:).^2,1),X(TRN),'UniformOutput',false))); EtrS = mean(cell2mat(cellfun(@(x) sum(x(small,:).^2,1),X(TRN),'UniformOutput',false)));
DD = cell(1,2);
DD{1} = struct('r',200,'U',{U(1,:)},'X',{cellfun(@(x) subRows(x,big),X,'UniformOutput',false)},'FE',{FE},'m',mL,'s',sL,'pre',pL,'st',stL,'TRN',TRN,'HO',HO,'org',{org});
DD{2} = struct('r',1000,'U',{U(2,:)},'X',{X},'FE',{FE},'m',m1,'s',s1,'pre',p1,'st',st1,'TRN',TRN,'HO',HO,'org',{org});
% solver and feature checks against the code of Codes 138/147
rfo = rfMake138(0.25,200,1:200,pL,3); rfn = rfMakeT("cos",0.25,200,200,pL,3); assert(isequal(rfo.W,rfn.W) && isequal(rfo.b,rfn.b),'cosine features differ from Code 138');
[Go,Ao] = rfGram138(U(1,TRN),rfo); Ko = Ao/(Go+1e-7*mean(diag(Go))*eye(size(Go))); Kn = rfFitR(U(1,TRN),rfn,200,1e-7); clear Go Ao
dK = max(abs(Kn{1}-Ko(1:200,:)),[],'all')/max(abs(Ko(1:200,:)),[],'all'); fprintf('solver check: relative difference %.2e\n',dK); assert(dK < 1e-6,'new solver differs from Code 138'); clear Ko Kn
%% 3. Random-feature models, both ranks, the same procedure
ch = struct(); logs = {};
for iR = 1:2
    D = DD{iR}; r = D.r; nm = sprintf('rank %d',r);
    % old setting (cosine, scale 0.25, N = 20000, 5 seeds): reproduction check and the old-setting score
    ko = sprintf('B|%d|cos|0.25|%d',r,old.N); vo = cached(Cm,ko,@() lamExtend(@(l) rfEval("cos",0.25,old.N,1:NS,l,D),lamR,lamRc),sf);
    qOld = vo.q(li(vo.lam,old.lam)); cr = ["138","135"]; fprintf('%s old setting: hold-out Q20 %.4f (Code %s: %.4f) (%.0f s)\n',nm,qOld,cr(iR),ref(iR),toc(T0));
    if ~DRY, assert(abs(qOld-ref(iR)) < 5e-5,'%s: old setting does not reproduce the logged hold-out Q20',nm); end
    % Step A: feature shape on seed 1 (N = Nscr), every type with its own scale grid and ridge
    bestA = inf(1,4); gA = cell(1,4); vA = zeros(1,4); lA = zeros(1,4);
    for ty = 1:4
        ext = {@(v,dr) extPow2(v,dr,scl0{ty},maxExt)};
        ev = @(v) aEval(Cm,sf,r,types(ty),v,Nscr,old.N,lamR,lamRc,D,ko);
        [gT,RA] = gridSearch({scl0{ty}},ext,ev); [bestA(ty),bv,lA(ty)] = bestCombo(gT,RA); gA{ty} = gT{1}; vA(ty) = bv; sA = RA(keyOf(bv));
        logs{end+1} = sprintf('%s step A %s: scales %s, best scale %g ridge %g, seed-1 hold-out Q20 %.4f%s%s',nm,types(ty),mat2str(gA{ty}),vA(ty),lA(ty),bestA(ty),edgeTxt(vA(ty),gA{ty},'scale'),edgeTxt(lA(ty),sA.lam,'ridge')); fprintf('%s (%.0f s)\n',logs{end},toc(T0)); %#ok<SAGROW>
    end
    [~,tyb] = min(bestA); ty = types(tyb); sc = vA(tyb);
    % Step B: N and ridge jointly, 5 seeds; the old point is reused if the old shape won
    extN = {@(v,dr) extNf(v,dr,Nst,r,memCap,Nmax)};
    ev = @(v) cached(Cm,sprintf('B|%d|%s|%.12g|%d',r,ty,sc,v),@() lamExtend(@(l) rfEval(ty,sc,v,1:NS,l,D),lamR,lamRc),sf);
    [gB,RB] = gridSearch({NB0},extN,ev); [qB,Nb,lbB] = bestCombo(gB,RB); sB = RB(keyOf(Nb)); assert(isfinite(qB),'%s: no finite setting',nm);
    ch(iR).type = ty; ch(iR).scale = sc; ch(iR).N = Nb; ch(iR).lam = lbB; ch(iR).q = qB; ch(iR).qOld = qOld; ch(iR).bestA = bestA; ch(iR).gA = gA; ch(iR).gB = gB;
    ch(iR).RBk = keys(RB); ch(iR).RBv = values(RB);
    logs{end+1} = sprintf('%s step B (%s, scale %g): N grid %s -> N = %d, ridge %g, hold-out Q20 %.4f (old setting %.4f)%s%s',nm,ty,sc,mat2str(gB{1}),Nb,ch(iR).lam,qB,qOld,edgeTxt(Nb,gB{1},'N'),edgeTxt(ch(iR).lam,sB.lam,'ridge')); fprintf('%s (%.0f s)\n',logs{end},toc(T0)); %#ok<SAGROW>
    for kk = keys(RB), sk = RB(kk{1}); fprintf('   N = %s: ridge %s, Q20 %s\n',kk{1},mat2str(sk.lam),mat2str(sk.q,4)); end
end
%% 4. Refit the chosen random-feature models (training runs only) and check they reproduce their hold-out scores
Mr = {cell(1,NS), cell(1,NS)}; tfit = zeros(2,NS); Yl = []; peak = 0;
for iR = 1:2
    D = DD{iR}; r = D.r; Yh = cell(1,30); for i = HO, Yh{i} = 0; end
    for q = 1:NS
        rf = rfMakeT(ch(iR).type,ch(iR).scale,ch(iR).N,r,D.pre,q); tic; K = rfFitR(D.U(TRN),rf,r,ch(iR).lam); tfit(iR,q) = toc; peak = max(peak,memUsed());
        Mr{iR}{q} = struct('K',K{1},'rf',rf); for i = HO, Yh{i} = Yh{i}+rfFore(K{1},rf,D.U{i}(:,org{i}),20,D.st)/NS; end; clear K
    end
    qr0 = hoQ(Yh,D.X,D.FE,D.m,D.s,HO,org,20); assert(abs(qr0-ch(iR).q) <= 1e-9*ch(iR).q,'rank %d refit does not reproduce its hold-out score',r);
    if iR == 1, Yl = Yh; end
    fprintf('rank %d refitted: hold-out Q20 %.4f (%.0f s)\n',r,qr0,toc(T0));
end
Ufr = [U{1,1}(:,i0) squeeze(rfFore(Mr{1}{1}.K,Mr{1}{1}.rf,U{1,1}(:,i0),nfr,stL))];
U1fr = [U{2,1}(:,i0) squeeze(rfFore(Mr{2}{1}.K,Mr{2}{1}.rf,U{2,1}(:,i0),nfr,st1))];
%% 5. Two-scale model: small-scale part, driven by the chosen rank-200 model
extS = {@(v,dr) extInt(v,dr,1,dCap), @(v,dr) extPow2Lim(v,dr,NsLo,NsCap), @(v,dr) extPow2(v,dr,phS0,maxExt)};
ev = @(v) cached(Cm,sprintf('S|%s|%s',keyOf(v),keyOf([ch(1).N ch(1).lam ch(1).scale])+ch(1).type),@() lamExtend(@(l) smallEval(v,l,Sg,U(1,:),Yl,Ufr,TRN,HO,org,pL,i0),lamS,lamSc),sf);
[gS,RS] = gridSearch({dS0,NsS0,phS0},extS,ev); [qS,vS,lbS] = bestCombo(gS,RS); sS = RS(keyOf(vS)); assert(isfinite(qS),'small-scale model: no finite setting');
ch(3).d = vS(1); ch(3).Ns = vS(2); ch(3).ph = vS(3); ch(3).lam = lbS; ch(3).q = qS; ch(3).g = gS;
sO = RS(keyOf([old.d old.Ns old.ph])); qSo = sO.q(li(sO.lam,old.lamS)); ch(3).qOld = qSo;
logs{end+1} = sprintf('two-scale small part: d %s, N_s %s, scale %s -> d = %d, N_s = %d, scale %g, ridge %g, hold-out error %.4f (old setting %.4f)%s%s%s%s', ...
    mat2str(gS{1}),mat2str(gS{2}),mat2str(gS{3}),vS,ch(3).lam,qS,qSo,edgeTxt(vS(1),gS{1},'d'),edgeTxt(vS(2),gS{2},'N_s'),edgeTxt(vS(3),gS{3},'scale'),edgeTxt(ch(3).lam,sS.lam,'ridge')); fprintf('%s (%.0f s)\n',logs{end},toc(T0));
phi = rfMakeT("cos",ch(3).ph,ch(3).Ns,200,pL,1); tic; [Ksm,Sig] = smallFit(Sg,U(1,:),TRN,ch(3).d,ch(3).lam,phi); tfS = toc; Ch = chol(Sig+1e-10*eye(800),'lower'); peak = max(peak,memUsed());
a1 = arFit(Sg,TRN);
%% 6. Triad-quadratic model
[~,ord] = sort(s1.^2,'descend');
extQ = {[], @(v,dr) extNDf(v,dr,NDst,NDlo,NDmax,memCap,blkOf,kxOf,ord)};
ev = @(v) cached(Cm,sprintf('Q|%s',keyOf(v)),@() lamExtend(@(l) quadEval(v,l,U(2,:),TRN,HO,org,small,s1,st1,blkOf,kxOf,ord,dtS,nsub,memCap),lamQ,lamSc),sf);
[gQ,RQ] = gridSearch({[1 2],ND0},extQ,ev); [qQ,vQ,lbQ] = bestCombo(gQ,RQ); sQ = RQ(keyOf(vQ)); assert(isfinite(qQ),'quadratic model: no finite setting');
ch(4).tg = vQ(1); ch(4).ND = vQ(2); ch(4).lam = lbQ; ch(4).q = qQ; ch(4).g = gQ;
sO = RQ(keyOf([old.tg old.ND])); qQo = sO.q(li(sO.lam,old.lamQ)); ch(4).qOld = qQo;
logs{end+1} = sprintf('triad-quadratic: target x ND %s -> %s, ND = %d, ridge %g, hold-out h=5 small-scale SSE %.6g (old setting %.6g)%s%s', ...
    mat2str(gQ{2}),tgts(vQ(1)),vQ(2),ch(4).lam,qQ,qQo,edgeTxt(vQ(2),gQ{2},'ND'),edgeTxt(ch(4).lam,sQ.lam,'ridge')); fprintf('%s (%.0f s)\n',logs{end},toc(T0));
for kk = keys(RQ), sk = RQ(kk{1}); fprintf('   target/ND %s: ridge %s, SSE %s\n',kk{1},mat2str(sk.lam),mat2str(sk.q,4)); end
St = quadStructure(blkOf,kxOf,ord(1:ch(4).ND)); tic; [Gq,Aq] = quadGram(U(2,TRN),St,ch(4).tg,dtS); MQ = quadSolve(Gq,Aq,ch(4).lam,St,ch(4).tg); tfQ = toc; peak = max(peak,memUsed()); clear Gq Aq
save(fullfile(out,'choices_150.mat'),'ch','logs','-v7'); fprintf('all choices fixed and saved (%.0f s)\n',toc(T0));
%% 7. Sealed test: read run 30 once (dry run: runs 6-7)
if ~DRY, fid = fopen(flagF,'w'); fprintf(fid,'run 30 read by Code 150 at %s\n',datestr(now)); fclose(fid); end
for i = TE
    [X{i},FE{i}] = projRun(root,i,[],bases{2},dop,batch,Inf); U{1,i} = (X{i}(big,:)-mL)./sL; U{2,i} = (X{i}-m1)./s1; Sg{i} = U{2,i}(small,:); org{i} = 51:20:size(X{i},2)-H;
    fprintf('test run %d projected (%d saves, %d origins) (%.0f s)\n',i,size(X{i},2),numel(org{i}),toc(T0));
end
Y2 = cell(1,30); Y1 = Y2; Ys = Y2; Yq = Y2; tp = zeros(20,4);
for i = TE
    Y2{i} = 0; Y1{i} = 0; for q = 1:NS, Y2{i} = Y2{i}+rfFore(Mr{1}{q}.K,Mr{1}{q}.rf,U{1,i}(:,org{i}),H,stL)/NS; Y1{i} = Y1{i}+rfFore(Mr{2}{q}.K,Mr{2}{q}.rf,U{2,i}(:,org{i}),H,st1)/NS; end
    Ys{i} = smallFore(Ksm,Sg{i},U{1,i},Y2{i},org{i},H,ch(3).d,phi); Yq{i} = quadFore(MQ,U{2,i}(:,org{i}),H,dtS,nsub,st1,St);
    if i == TE(1)
        oo = org{i}(round(linspace(1,numel(org{i}),20)));
        for j = 1:20
            tic; y2 = 0; for q = 1:NS, y2 = y2+rfFore(Mr{1}{q}.K,Mr{1}{q}.rf,U{1,i}(:,oo(j)),20,stL)/NS; end; tp(j,1) = toc;
            tic; for q = 1:NS, rfFore(Mr{2}{q}.K,Mr{2}{q}.rf,U{2,i}(:,oo(j)),20,st1); end; tp(j,2) = toc;
            tic; smallFore(Ksm,Sg{i},U{1,i},y2,oo(j),20,ch(3).d,phi); tp(j,3) = tp(j,1)+toc;
            tic; quadFore(MQ,U{2,i}(:,oo(j)),20,dtS,nsub,st1,St); tp(j,4) = toc;
        end
    end
end
fprintf('test forecasts done (%.0f s)\n',toc(T0));
%% 8. Scores
mn = ["rank 200","rank 1000","two-scale","triad-quadratic","persistence","climatology"]; R = struct();
for i = TE
    no = numel(org{i}); E = zeros(H,no,6); eb = zeros(H,no,4); nb = zeros(H,no); es = zeros(H,no,6); fe = nb;
    for j = 1:no
        o = org{i}(j); T = X{i}(:,o+(1:H)); fe(:,j) = FE{i}(o+(1:H))'; pe2 = max(fe(:,j)-sum(T.^2,1)',0); pe1 = max(fe(:,j)-sum(T(big,:).^2,1)',0);
        Fb = mL+sL.*Y2{i}(:,:,j); F1 = m1+s1.*Y1{i}(:,:,j); Fs = m1(small)+s1(small).*Ys{i}(:,:,j); Fq = m1+s1.*Yq{i}(:,:,j);
        Fp = repmat(X{i}(:,o),1,H); Fc = repmat(m1,1,H); Far = m1(small)+s1(small).*((a1.^(1:H)).*Sg{i}(:,o));
        dB = sum((Fb-T(big,:)).^2,1)'; dS = sum((Fs-T(small,:)).^2,1)';
        E(:,j,1) = dB+pe1; E(:,j,2) = sum((F1-T).^2,1)'+pe2; E(:,j,3) = dB+dS+pe2; E(:,j,4) = sum((Fq-T).^2,1)'+pe2; E(:,j,5) = sum((Fp-T).^2,1)'+pe2; E(:,j,6) = sum((Fc-T).^2,1)'+pe2;
        eb(:,j,1) = dB; eb(:,j,2) = sum((F1(big,:)-T(big,:)).^2,1)'; eb(:,j,3) = dB; eb(:,j,4) = sum((Fq(big,:)-T(big,:)).^2,1)'; nb(:,j) = sum(T(big,:).^2,1)';
        es(:,j,2) = sum((F1(small,:)-T(small,:)).^2,1)'; es(:,j,3) = dS; es(:,j,4) = sum((Fq(small,:)-T(small,:)).^2,1)';
        es(:,j,1) = sum((Far-T(small,:)).^2,1)'; es(:,j,5) = sum((Fp(small,:)-T(small,:)).^2,1)'; es(:,j,6) = sum((Fc(small,:)-T(small,:)).^2,1)';
    end
    Qh = @(Ee,hh) sqrt(sum(Ee(1:hh,:),1)./sum(fe(1:hh,:),1));
    for f = ["Q2","Q5","Q20","Q40"], hh = str2double(extractAfter(f,1)); R(i).(f) = zeros(6,no); for a = 1:6, R(i).(f)(a,:) = Qh(E(:,:,a),hh); end, end
    R(i).eb = eb; R(i).nb = nb; R(i).es = es;
end
P = @(f,a) cell2mat(arrayfun(@(i) R(i).(f)(a,:),TE,'UniformOutput',false));
ES = cell2mat(arrayfun(@(i) R(i).es,TE,'UniformOutput',false)); EB = cell2mat(arrayfun(@(i) R(i).eb,TE,'UniformOutput',false)); NB = sum(cell2mat(arrayfun(@(i) R(i).nb,TE,'UniformOutput',false)),2)';
%% 9. Decisions
g1 = bootGain(P('Q20',2),P('Q20',1)); v1 = three(g1,"rank 1000 better","rank 200 better");
g20 = bootGain(P('Q20',3),P('Q20',1)); g2 = bootGain(P('Q2',3),P('Q2',1)); p2a = g20(3) < 0.01; p2b = g2(1) < -0.01 && g2(3) < 0;
hf = nfr/2+2:nfr+1; rng(1); Sfr = smallRun(Ksm,Sg{1}(:,i0-ch(3).d+1:i0),Ufr,ch(3).d,phi,Ch);
eS = mean(sum((m1(small)+s1(small).*Sfr(:,hf)).^2,1))/EtrS; eL = mean(sum((mL+sL.*Ufr(:,hf)).^2,1))/EtrL;
acT = [acMean(Sg(TRN),1) acMean(Sg(TRN),5)]; acM = [acMean({Sfr(:,hf)},1) acMean({Sfr(:,hf)},5)]; p2c = eS >= 0.8 && eS <= 1.2 && all(abs(acM-acT) <= 0.1);
[s5,c5] = bootRatio(ES(5,:,4),ES(5,:,1)); p3a = s5 >= 0.01 && c5(1) > 0;
g3 = bootGain(P('Q20',4),P('Q20',1)); v3 = three(g3,"quadratic model better","rank-200 model better");
qBad = any(cellfun(@(y) any(~isfinite(y(:))),Yq(TE))); if qBad, p3a = false; v3 = "rank-200 model better (quadratic test forecasts diverged)"; end
fprintf('\nHold-out choices:\n'); fprintf('  %s\n',logs{:});
fprintf('Decision 1 (Q20, tuned rank 1000 vs tuned rank 200): %+.1f%% [%+.1f, %+.1f] -> %s\n',100*g1,v1);
fprintf('Decision 2a (two-scale Q20 not worse than rank 200 by more than 1%%): %+.1f%% [%+.1f, %+.1f] -> %s\n',100*g20,pf(p2a));
fprintf('Decision 2b (two-scale Q2 better than rank 200 by more than 1%%): %+.1f%% [%+.1f, %+.1f] -> %s\n',100*g2,pf(p2b));
fprintf('Decision 2c (free run: small-scale energy ratio %.3f; lag-1/lag-5 autocorrelation %.3f/%.3f vs training %.3f/%.3f) -> %s\n',eS,acM,acT,pf(p2c));
fprintf('Decision 3a (triad-quadratic small-scale skill vs AR(1) at h = 5): %.3f [%.3f, %.3f] -> %s\n',s5,c5,pf(p3a));
fprintf('Decision 3b (Q20, triad-quadratic vs tuned rank 200): %+.1f%% [%+.1f, %+.1f] -> %s\n',100*g3,v3);
fprintf('\n%-16s %7s %7s %7s %7s\n','model','Q2','Q5','Q20','Q40');
for a = 1:6, fprintf('%-16s %7.4f %7.4f %7.4f %7.4f\n',mn(a),rms(P('Q2',a)),rms(P('Q5',a)),rms(P('Q20',a)),rms(P('Q40',a))); end
hs = [1 2 5 10 20 40]; cl = sum(ES(:,:,6),2)';
for a = 1:4, fprintf('large-scale error, %-16s at h = %s: %s\n',mn(a),mat2str(hs),mat2str(sqrt(sum(EB(hs,:,a),2)'./NB(hs)),3)); end
sn = ["AR(1)","rank 1000","two-scale","triad-quadratic","persistence"];
for a = 1:5, fprintf('small-scale skill vs climatology, %-16s at h = %s: %s\n',sn(a),mat2str(hs),mat2str(1-sum(ES(hs,:,a),2)'./cl(hs),3)); end
Xf1 = m1+s1.*U1fr(:,hf); Zf = squeeze(quadFore(MQ,U{2,1}(:,i0),nfr,dtS,nsub,st1,St)); hq = nfr/2+1:nfr; Xq = m1+s1.*Zf(:,hq);
fprintf('free-run energy ratio (large/small): rank 200 %.3f/-, rank 1000 %.3f/%.3f, two-scale %.3f/%.3f, triad-quadratic %.3f/%.3f\n',eL, ...
    mean(sum(Xf1(big,:).^2,1))/EtrL,mean(sum(Xf1(small,:).^2,1))/EtrS,eL,eS,mean(sum(Xq(big,:).^2,1))/EtrL,mean(sum(Xq(small,:).^2,1))/EtrS);
fprintf('cost: rank 200 fit %.1f s/seed (%d seeds), rank 1000 fit %.1f s/seed; small part fit %.1f s; quadratic Gram+solve %.1f s; peak MATLAB memory %.1f GB\n',mean(tfit(1,:)),NS,mean(tfit(2,:)),tfS,tfQ,peak);
fprintf('cost: one 20-save forecast (whole model): rank 200 %.1f ms, rank 1000 %.1f ms, two-scale %.1f ms, triad-quadratic %.1f ms\n',1e3*median(tp));
for i = TE, fprintf('run %d: %d origins\n',i,numel(org{i})); end
if DRY, nmf = 'long_150_dry_results.mat'; else, nmf = 'long_150_results.mat'; end
save(fullfile(out,nmf),'R','ch','logs','g1','v1','g2','g20','p2a','p2b','p2c','eS','eL','acT','acM','s5','c5','p3a','g3','v3','qBad','tfit','tfS','tfQ','tp','peak','-v7');
fprintf('Code 150 finished (%.0f s).\n',toc(T0));

% ============================================================== helpers: tuning
function v = cached(Cm,key,fn,sf)
if isKey(Cm,key), v = Cm(key); return; end
v = fn(); Cm(key) = v; Cs = Cm; save(sf,'Cs','-v7');
end
function v = aEval(Cm,sf,r,ty,sc,N,Nold,lam,cap,D,ko)
fn = @(l) rfEval(ty,sc,N,1,l,D);
if ty == "cos" && abs(sc-0.25) < 1e-12 && N == Nold && isKey(Cm,ko)
    vo = Cm(ko); v0 = struct('q',vo.q1,'q1',vo.q1,'tf',vo.tf,'lam',vo.lam);
    v = cached(Cm,sprintf('A|%d|%s|%.12g|%d',r,ty,sc,N),@() lamExtend(fn,lam,cap,v0),sf); return;
end
v = cached(Cm,sprintf('A|%d|%s|%.12g|%d',r,ty,sc,N),@() lamExtend(fn,lam,cap),sf);
end
function v = rfEval(ty,sc,N,seeds,lam,D)
r = D.r; nl = numel(lam); Ys = cell(nl,1); Y1 = cell(nl,1); ok = true(1,nl); tf = zeros(1,numel(seeds));
for a = 1:nl, for i = D.HO, Ys{a}{i} = 0; end, end
for qq = 1:numel(seeds)
    rf = rfMakeT(ty,sc,N,r,D.pre,seeds(qq)); tic; K = rfFitR(D.U(D.TRN),rf,r,lam); tf(qq) = toc;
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
function v = quadEval(vv,lam,Z,TRN,HO,org,small,s,stZ,blkOf,kxOf,ord,dtS,nsub,memCap)
St = quadStructure(blkOf,kxOf,ord(1:vv(2))); q = inf(1,numel(lam));
if quadMem(St) > memCap, v = struct('q',q,'lam',lam); fprintf('   quadratic target %d ND %d: over the memory cap\n',vv(1),vv(2)); return; end
[G,A] = quadGram(Z(TRN),St,vv(1),dtS);
for a = 1:numel(lam)
    M = quadSolve(G,A,lam(a),St,vv(1)); num = 0; ok = true;
    for i = HO
        Y = quadFore(M,Z{i}(:,org{i}),5,dtS,nsub,stZ,St); if ~all(isfinite(Y(:))), ok = false; break; end
        T = Z{i}(:,org{i}+5); num = num+sum(((Y(small,5,:)-reshape(T(small,:),800,1,[])).*s(small)).^2,'all');
    end
    if ok, q(a) = num; end
end
v = struct('q',q,'lam',lam); fprintf('   quadratic target %d ND %d (median %g features per block): %s\n',vv(1),vv(2),median([St.nf]),mat2str(q,5));
end
function b = quadMem(St), b = 8*sum([St.nf].^2)+8*sum(arrayfun(@(x) numel(x.rows)*x.nf,St)); end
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
function nv = extNf(v,dr,st,r,memCap,Nmax), nv = v+dr*st; if nv < st || nv > Nmax || 2*8*(nv+r)^2 > memCap, nv = NaN; end, end
function nv = extNDf(v,dr,st,lo,hi,memCap,blkOf,kxOf,ord)
if dr < 0, nv = floor(v/2); if nv < lo, nv = NaN; end, return; end
nv = v+st; if nv > hi || nv > numel(ord) || quadMem(quadStructure(blkOf,kxOf,ord(1:nv))) > memCap, nv = NaN; end
end
function s = edgeTxt(v,g,name)
if numel(g) > 1 && v ~= g(1) && v ~= g(end), s = ''; else, s = sprintf(' [%s %g at the end of its grid]',name,v); end
end
function s = three(g,a,b), if g(1) < -0.01 && g(3) < 0, s = a; elseif g(1) > 0.01 && g(2) > 0, s = b; else, s = "no meaningful difference"; end, end
function s = pf(b), if b, s = "PASS"; else, s = "FAIL"; end, end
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
% ============================================================== helpers: random features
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
function rf = rfMake138(scale,N,sel,pre,seed), d = numel(sel); rng(seed); rf.W = scale*randn(N,d)/sqrt(d); rf.b = 2*pi*rand(N,1); rf.sel = sel; rf.pre = pre; rf.type = "cos"; end
function [G,A] = rfGram138(segs,rf)
n = size(rf.W,1)+size(segs{1},1); G = zeros(n); A = zeros(n); ch = 2000;
for q = 1:numel(segs)
    Z = segs{q}; nt = size(Z,2);
    for f = 1:ch:nt-1, c = f:min(f+ch,nt); P = [Z(:,c); rfFeat(Z(:,c),rf)]; G = G+P(:,1:end-1)*P(:,1:end-1)'; A = A+P(:,2:end)*P(:,1:end-1)'; end
end
end
% ============================================================== helpers: small-scale model (Code 147)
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
function a = arFit(Sg,TRN), num = 0; den = 0; for t = TRN, num = num+sum(Sg{t}(:,2:end).*Sg{t}(:,1:end-1),2); den = den+sum(Sg{t}(:,1:end-1).^2,2); end, a = num./den; end
function c = acMean(Ss,lag)
num = 0; den = 0;
for q = 1:numel(Ss), Z = Ss{q}-mean(Ss{q},2); num = num+sum(Z(:,1+lag:end).*Z(:,1:end-lag),2); den = den+sum(Z(:,1:end-lag).^2,2); end
c = mean(num./den);
end
% ============================================================== helpers: triad-quadratic model (Code 148)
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
    if ~all(isfinite(z(:))), Y(:) = NaN; return; end
    z = min(max(z,stZ.lo),stZ.hi); Y(:,h,:) = reshape(z,[],1,no);
end
end
% ============================================================== helpers: data, basis, statistics (Codes 138-148)
function g = memUsed(), try, [u,~] = memory; g = u.MemUsedMATLAB/2^30; catch, g = NaN; end, end
function [s,ci] = bootRatio(a,b)
s = 1-sum(a)/sum(b); no = numel(a); rng(1); nb = ceil(no/5); bt = zeros(10000,1);
for t = 1:10000, s0 = randi(no-4,nb,1); ix = reshape((s0+(0:4))',[],1); ix = ix(1:no); bt(t) = 1-sum(a(ix))/sum(b(ix)); end
ci = prctile(bt,[2.5 97.5]);
end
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
