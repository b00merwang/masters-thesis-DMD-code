% Code 155: reservoir computing (echo state network) on the rank-1000 POD state, tuned on runs 8+9 by Code 150's rule,
% tested once on sealed run 33 against Code 150's tuned rank-1000 and two-scale models (PROTOCOL_155_reservoir.md).
% Dry run (C155_DRY=1): tiny reservoirs, short training, stand-in comparators, runs 6-7 stand in for run 33.
% Sol amendment (2026-12-23): comparator reproduction checked to 1e-4 relative (cross-machine rounding).
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
DRY = strcmp(getenv('C155_DRY'),'1'); dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_155'); if DRY, out = fullfile(root,'long_155_dry'); end; if ~isfolder(out), mkdir(out); end
assert(DRY || ~isfile(fullfile(out,'long_155_results.mat')),'Code 155 has already been run.');
flagF = fullfile(out,'test_read_155.txt'); assert(DRY || ~isfile(flagF),'Run 33 has already been read by Code 155.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg'); steps = L.steps; holdout = 1000;
TRN = [1 2 10 11 12 13 14 15]; HO = [8 9]; TE = 33; NSr = 3; NS = 5; maxTr = Inf; nfr = 2000; memCap = 18e9; wu = 50;
lamR = lits(-12:-3); lamRc = [1e-15 10]; Nr1 = 5000; NrB0 = [5000 10000 20000]; NrMax = Inf;
rho0 = [0 0.5 0.8 1.1]; rhoMax = 1.5; sig0 = 10.^[-1 -0.5 0]; leak0 = [0.3 0.6 1]; maxExt = 2;
if DRY
    TE = [6 7]; NSr = 2; NS = 2; maxTr = 600; nfr = 200; Nr1 = 100; NrB0 = [100 200 400]; NrMax = 800;
    c = struct('type',{"cos","cos"},'scale',{0.25,0.25},'N',{300,300},'lam',{1e-7,1e-7},'q',{NaN,NaN}); c(3).d = 3; c(3).Ns = 200; c(3).ph = 0.25; c(3).lam = 1e-2; c(3).q = NaN;
    fprintf('DRY RUN: tiny reservoirs, short training, stand-in comparators, runs 6-7 stand in for run 33\n');
else
    S150 = load(fullfile(root,'long_150','choices_150.mat'),'ch'); c = S150.ch;
end
H = 40; k = 256; nq = k/2+1; fw = 2*ones(nq,1); fw([1 end]) = 1; batch = 50; T0 = tic; rks = [200 1000];
sf = fullfile(out,'state_155.mat'); if isfile(sf), S0 = load(sf,'Cs'); Cm = S0.Cs; fprintf('resuming: %d cached hold-out evaluations\n',Cm.Count); else, Cm = containers.Map(); end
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
%% 2. Project training and hold-out runs (run 33 is not read here)
X = cell(1,33); FE = cell(1,33);
for i = [TRN HO], [X{i},FE{i}] = projRun(root,i,steps,bases{2},dop,batch,maxTr); fprintf('run %d projected (%d saves) (%.0f s)\n',i,size(X{i},2),toc(T0)); end
assert(max(abs(X{1}(big,:)-L.Bs{L.cfg.ranks == 200,1}(:,1:size(X{1},2))),[],'all') < 1e-8,'rank-200 coordinates differ from Code 71');
[m1,s1,p1] = stats(X(TRN)); st1 = bounds(X(TRN),m1,s1);
trL = cellfun(@(x) x(big,:),X(TRN),'UniformOutput',false); [mL,sL,pL] = stats(trL); stL = bounds(trL,mL,sL); clear trL
U = cell(2,33); Sg = cell(1,33); for i = [TRN HO], U{1,i} = (X{i}(big,:)-mL)./sL; U{2,i} = (X{i}-m1)./s1; Sg{i} = U{2,i}(small,:); end
org = cell(1,33); for i = HO, org{i} = 51:20:size(X{i},2)-H; end
i0 = min(1001,size(U{1,1},2));
EtrL = mean(cell2mat(cellfun(@(x) sum(x(big,:).^2,1),X(TRN),'UniformOutput',false))); EtrS = mean(cell2mat(cellfun(@(x) sum(x(small,:).^2,1),X(TRN),'UniformOutput',false)));
Xb = cellfun(@(x) subRows(x,big),X,'UniformOutput',false);
D = struct('U',{U(2,:)},'X',{X},'FE',{FE},'m',m1,'s',s1,'pre',p1,'st',st1,'TRN',TRN,'HO',HO,'org',{org},'wu',wu);
%% 3. Step 1 (seed 1, reservoir size Nr1): spectral radius x input scale x leak x ridge
ext = {@(v,dr) extRho(v,dr,rhoMax), @(v,dr) extHalf(v,dr,sig0,maxExt), @(v,dr) extLeak(v,dr)};
ev = @(v) cached(Cm,sprintf('A|%s',keyOf(v)),@() lamExtend(@(l) esnEval([Nr1 v],1,l,D),lamR,lamRc),sf);
[g1,R1] = gridSearch({rho0,sig0,leak0},ext,ev); [q1b,v1,l1] = bestCombo(g1,R1); s1b = R1(keyOf(v1)); assert(isfinite(q1b),'step 1: no finite setting');
logs = {sprintf('step 1 (seed 1, %d nodes): rho %s x sigma %s x leak %s -> rho %g, sigma %.3g, leak %g, ridge %g, seed-1 hold-out Q20 %.4f%s%s%s%s', ...
    Nr1,mat2str(g1{1}),mat2str(g1{2},3),mat2str(g1{3},3),v1,l1,q1b,edgeTxt(v1(1),g1{1},'rho'),edgeTxt(v1(2),g1{2},'sigma'),edgeTxt(v1(3),g1{3},'leak'),edgeTxt(l1,s1b.lam,'ridge'))};
fprintf('%s (%.0f s)\n',logs{end},toc(T0));
%% 4. Step 2 (NSr seeds): reservoir size x ridge
extN = {@(v,dr) extNr(v,dr,NrMax,memCap)};
ev = @(v) cached(Cm,sprintf('B|%s|%s',keyOf(v),keyOf(v1)),@() lamExtend(@(l) esnEval([v v1],1:NSr,l,D),lamR,lamRc),sf);
[g2,R2] = gridSearch({NrB0},extN,ev); [q2,Nb,l2] = bestCombo(g2,R2); s2 = R2(keyOf(Nb)); assert(isfinite(q2),'step 2: no finite setting');
ch = struct('Nr',Nb,'rho',v1(1),'sigma',v1(2),'leak',v1(3),'lam',l2,'q',q2,'g1',{g1},'g2',{g2});
logs{end+1} = sprintf('step 2 (%d seeds): reservoir size %s -> %d, ridge %g, hold-out Q20 %.4f%s%s',NSr,mat2str(g2{1}),Nb,l2,q2,edgeTxt(Nb,g2{1},'size'),edgeTxt(l2,s2.lam,'ridge'));
fprintf('%s (%.0f s)\n',logs{end},toc(T0)); for kk = keys(R2), sk = R2(kk{1}); fprintf('   size %s: ridge %s, Q20 %s\n',kk{1},mat2str(sk.lam),mat2str(sk.q,4)); end
save(fullfile(out,'choices_155.mat'),'ch','logs','c','-v7'); fprintf('all choices fixed and saved (%.0f s)\n',toc(T0));
%% 5. Refit the reservoir and the comparators (training runs only); each must reproduce its hold-out score
Me = cell(1,NSr); tfe = zeros(1,NSr); Yh = cell(1,33); for i = HO, Yh{i} = 0; end; peak = 0;
for q = 1:NSr
    E = esnMake(ch.Nr,ch.rho,ch.sigma,ch.leak,1000,p1,q); tic; K = esnFit(E,U(2,TRN),ch.lam,wu); tfe(q) = toc; peak = max(peak,memUsed()); Me{q} = struct('K',K{1},'E',E); clear K
    for i = HO, Yh{i} = Yh{i}+esnFore(Me{q}.K,E,U{2,i},org{i},20,st1,wu)/NSr; end
end
qe = hoQ(Yh,X,FE,m1,s1,HO,org,20); assert(abs(qe-ch.q) <= 1e-9*ch.q,'reservoir refit does not reproduce its hold-out score'); fprintf('reservoir refitted: hold-out Q20 %.4f (%.0f s)\n',qe,toc(T0));
Mr = {cell(1,NS),cell(1,NS)}; tfit = zeros(2,NS); specs = {{U(1,:),pL,stL,Xb,mL,sL,200},{U(2,:),p1,st1,X,m1,s1,1000}};
for a = 1:2
    [Ua,pa,sta,Xa,ma,sa,r] = specs{a}{:}; Yh = cell(1,33); for i = HO, Yh{i} = 0; end
    for q = 1:NS
        rf = rfMakeT(c(a).type,c(a).scale,c(a).N,r,pa,q); tic; K = rfFitR(Ua(TRN),rf,r,c(a).lam); tfit(a,q) = toc; peak = max(peak,memUsed());
        Mr{a}{q} = struct('K',K{1},'rf',rf); for i = HO, Yh{i} = Yh{i}+rfFore(K{1},rf,Ua{i}(:,org{i}),20,sta)/NS; end; clear K
    end
    qa = hoQ(Yh,Xa,FE,ma,sa,HO,org,20); fprintf('rank %d refitted: hold-out Q20 %.4f (Code 150: %.4f) (%.0f s)\n',r,qa,c(a).q,toc(T0));
    if ~DRY, fprintf('   relative difference to Code 150: %.2e\n',abs(qa-c(a).q)/c(a).q); assert(abs(qa-c(a).q) <= 1e-4*c(a).q,'rank %d refit does not reproduce Code 150',r); end
end
phi = rfMakeT("cos",c(3).ph,c(3).Ns,200,pL,1); Ksm = smallFit(Sg,U(1,:),TRN,c(3).d,c(3).lam,phi);
Efr = esnFreeRun(Me{1}.K,Me{1}.E,U{2,1}(:,i0-wu:i0),nfr,st1); U1fr = squeeze(rfFore(Mr{2}{1}.K,Mr{2}{1}.rf,U{2,1}(:,i0),nfr,st1));
%% 6. Sealed test: read run 33 once (dry run: runs 6-7)
if ~DRY, fid = fopen(flagF,'w'); fprintf(fid,'run 33 read by Code 155 at %s\n',char(datetime('now'))); fclose(fid); end
Ye = cell(1,33); Y1 = Ye; Y2 = Ye; Ys = Ye; tp = zeros(20,3);
for i = TE
    [X{i},FE{i}] = projRun(root,i,[],bases{2},dop,batch,Inf); U{1,i} = (X{i}(big,:)-mL)./sL; U{2,i} = (X{i}-m1)./s1; Sg{i} = U{2,i}(small,:); org{i} = 51:20:size(X{i},2)-H;
    Ye{i} = 0; for q = 1:NSr, Ye{i} = Ye{i}+esnFore(Me{q}.K,Me{q}.E,U{2,i},org{i},H,st1,wu)/NSr; end
    Y1{i} = 0; Y2{i} = 0; for q = 1:NS, Y1{i} = Y1{i}+rfFore(Mr{2}{q}.K,Mr{2}{q}.rf,U{2,i}(:,org{i}),H,st1)/NS; Y2{i} = Y2{i}+rfFore(Mr{1}{q}.K,Mr{1}{q}.rf,U{1,i}(:,org{i}),H,stL)/NS; end
    Ys{i} = smallFore(Ksm,Sg{i},U{1,i},Y2{i},org{i},H,c(3).d,phi);
    if i == TE(1)
        oo = org{i}(round(linspace(1,numel(org{i}),20)));
        for j = 1:20
            tic; for q = 1:NSr, esnFore(Me{q}.K,Me{q}.E,U{2,i},oo(j),20,st1,wu); end; tp(j,1) = toc;
            tic; for q = 1:NS, rfFore(Mr{2}{q}.K,Mr{2}{q}.rf,U{2,i}(:,oo(j)),20,st1); end; tp(j,2) = toc;
            tic; y2 = 0; for q = 1:NS, y2 = y2+rfFore(Mr{1}{q}.K,Mr{1}{q}.rf,U{1,i}(:,oo(j)),20,stL)/NS; end; smallFore(Ksm,Sg{i},U{1,i},y2,oo(j),20,c(3).d,phi); tp(j,3) = toc;
        end
    end
    fprintf('test run %d projected and forecast (%d saves, %d origins) (%.0f s)\n',i,size(X{i},2),numel(org{i}),toc(T0));
end
%% 7. Scores and decision
mn = ["reservoir","rank 1000","two-scale (rank 200)","persistence","climatology"]; R = struct(); a1 = arFit(Sg,TRN);
for i = TE
    no = numel(org{i}); E = zeros(H,no,5); eb = zeros(H,no,3); nb = zeros(H,no); es = zeros(H,no,5); fe = nb;
    for j = 1:no
        o = org{i}(j); T = X{i}(:,o+(1:H)); fe(:,j) = FE{i}(o+(1:H))'; pe2 = max(fe(:,j)-sum(T.^2,1)',0); nb(:,j) = sum(T(big,:).^2,1)';
        Fe = m1+s1.*Ye{i}(:,:,j); F1 = m1+s1.*Y1{i}(:,:,j); Fb2 = mL+sL.*Y2{i}(:,:,j); Fs2 = m1(small)+s1(small).*Ys{i}(:,:,j);
        Fp = repmat(X{i}(:,o),1,H); Fc = repmat(m1,1,H); Far = m1(small)+s1(small).*((a1.^(1:H)).*Sg{i}(:,o));
        E(:,j,1) = sum((Fe-T).^2,1)'+pe2; E(:,j,2) = sum((F1-T).^2,1)'+pe2; E(:,j,3) = sum((Fb2-T(big,:)).^2,1)'+sum((Fs2-T(small,:)).^2,1)'+pe2;
        E(:,j,4) = sum((Fp-T).^2,1)'+pe2; E(:,j,5) = sum((Fc-T).^2,1)'+pe2;
        eb(:,j,1) = sum((Fe(big,:)-T(big,:)).^2,1)'; eb(:,j,2) = sum((F1(big,:)-T(big,:)).^2,1)'; eb(:,j,3) = sum((Fb2-T(big,:)).^2,1)';
        es(:,j,1) = sum((Fe(small,:)-T(small,:)).^2,1)'; es(:,j,2) = sum((F1(small,:)-T(small,:)).^2,1)'; es(:,j,3) = sum((Fs2-T(small,:)).^2,1)';
        es(:,j,4) = sum((Far-T(small,:)).^2,1)'; es(:,j,5) = sum((Fc(small,:)-T(small,:)).^2,1)';
    end
    for f = ["Q2","Q5","Q20","Q40"], hh = str2double(extractAfter(f,1)); for a = 1:5, R(i).(f)(a,:) = sqrt(sum(E(1:hh,:,a),1)./sum(fe(1:hh,:),1)); end, end
    R(i).eb = eb; R(i).nb = nb; R(i).es = es;
end
P = @(f,a) cell2mat(arrayfun(@(i) R(i).(f)(a,:),TE,'UniformOutput',false));
ES = cell2mat(arrayfun(@(i) R(i).es,TE,'UniformOutput',false)); EB = cell2mat(arrayfun(@(i) R(i).eb,TE,'UniformOutput',false)); NB = sum(cell2mat(arrayfun(@(i) R(i).nb,TE,'UniformOutput',false)),2)';
g = bootGain(P('Q20',1),P('Q20',2)); v = three(g,"reservoir better","rank-1000 model better");
fprintf('\nHold-out choices:\n'); fprintf('  %s\n',logs{:});
fprintf('Decision (Q20, reservoir vs tuned rank 1000): %+.1f%% [%+.1f, %+.1f] -> %s\n',100*g,v);
fprintf('\n%-22s %7s %7s %7s %7s\n','model','Q2','Q5','Q20','Q40');
for a = 1:5, fprintf('%-22s %7.4f %7.4f %7.4f %7.4f\n',mn(a),rms(P('Q2',a)),rms(P('Q5',a)),rms(P('Q20',a)),rms(P('Q40',a))); end
for f = ["Q2","Q5","Q40"], gf = bootGain(P(f,1),P(f,2)); fprintf('%s, reservoir vs rank 1000: %+.1f%% [%+.1f, %+.1f]\n',f,100*gf); end
hs = [1 2 5 10 20 40]; cl = sum(ES(:,:,5),2)';
for a = 1:3, fprintf('large-scale error, %-22s at h = %s: %s\n',mn(a),mat2str(hs),mat2str(sqrt(sum(EB(hs,:,a),2)'./NB(hs)),3)); end
sn = ["reservoir","rank 1000","two-scale (rank 200)","AR(1)"];
for a = 1:4, fprintf('small-scale skill vs climatology, %-22s at h = %s: %s\n',sn(a),mat2str(hs),mat2str(1-sum(ES(hs,:,a),2)'./cl(hs),3)); end
hf = nfr/2+1:nfr; Xe = m1+s1.*Efr(:,hf); X1 = m1+s1.*U1fr(:,hf);
fprintf('free-run energy ratio (large/small): reservoir %.3f/%.3f, rank 1000 %.3f/%.3f\n',mean(sum(Xe(big,:).^2,1))/EtrL,mean(sum(Xe(small,:).^2,1))/EtrS,mean(sum(X1(big,:).^2,1))/EtrL,mean(sum(X1(small,:).^2,1))/EtrS);
fprintf('cost: reservoir fit %.1f s/seed (%d seeds, %d nodes), rank 1000 fit %.1f s/seed; one 20-save forecast (whole model): reservoir %.1f ms (with %d-save warm-up), rank 1000 %.1f ms, two-scale %.1f ms; peak MATLAB memory %.1f GB\n', ...
    mean(tfe),NSr,ch.Nr,mean(tfit(2,:)),1e3*median(tp(:,1)),wu,1e3*median(tp(:,2)),1e3*median(tp(:,3)),peak);
for i = TE, fprintf('run %d: %d origins\n',i,numel(org{i})); end
if DRY, nmf = 'long_155_dry_results.mat'; else, nmf = 'long_155_results.mat'; end
save(fullfile(out,nmf),'R','ch','logs','g','v','tfe','tfit','tp','peak','-v7'); fprintf('Code 155 finished (%.0f s).\n',toc(T0));

% ============================================================== helpers: Code 155 (echo state network)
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
function nv = extRho(v,dr,hi), st = 0.3; nv = v+dr*st; if nv < 0 || nv > hi+1e-9, nv = NaN; end, end
function nv = extLeak(v,dr), if dr > 0, nv = NaN; else, nv = v/2; if nv < 0.05, nv = NaN; end, end, end
function nv = extHalf(v,dr,base,maxExt), nv = v*10^(dr/2); if nv < min(base)/10^(maxExt/2)*(1-1e-9) || nv > max(base)*10^(maxExt/2)*(1+1e-9), nv = NaN; end, end
function nv = extNr(v,dr,hi,memCap), nv = v*2^dr; if nv < 1000 || nv > hi || 2*8*(nv+1000)^2 > memCap, nv = NaN; end, end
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
function a = arFit(Sg,TRN), num = 0; den = 0; for t = TRN, num = num+sum(Sg{t}(:,2:end).*Sg{t}(:,1:end-1),2); den = den+sum(Sg{t}(:,1:end-1).^2,2); end, a = num./den; end
function c = acMean(Ss,lag)
num = 0; den = 0;
for q = 1:numel(Ss), Z = Ss{q}-mean(Ss{q},2); num = num+sum(Z(:,1+lag:end).*Z(:,1:end-lag),2); den = den+sum(Z(:,1:end-lag).^2,2); end
c = mean(num./den);
end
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

