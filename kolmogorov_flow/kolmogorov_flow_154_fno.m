% Code 154: Fourier neural operator (FNO) forecaster on the velocity field at 64 x 64, tuned on runs 8+9 by Code 150's
% rule, tested once on sealed run 32 against Code 150's tuned rank-1000 and two-scale models (PROTOCOL_154_fno.md).
% Dry run (C154_DRY=1): tiny networks, few iterations, short training, stand-in comparators, runs 6-7 stand in.
% GPU version (amendment 2026-12-23): networks train and forecast on the GPU when one is available, for a fixed
% 4235 iterations per network (the count the 48-hour budget gives at the PC's dry-run speed, 6.8 s per iteration).
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
DRY = strcmp(getenv('C154_DRY'),'1'); dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_154'); if DRY, out = fullfile(root,'long_154_dry'); end; if ~isfolder(out), mkdir(out); end
assert(DRY || ~isfile(fullfile(out,'long_154_results.mat')),'Code 154 has already been run.');
flagF = fullfile(out,'test_read_154.txt'); assert(DRY || ~isfile(flagF),'Run 32 has already been read by Code 154.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg'); steps = L.steps; holdout = 1000;
TRN = [1 2 10 11 12 13 14 15]; HO = [8 9]; TE = 32; NSf = 3; NS = 5; maxTr = Inf; nfr = 2000; ng = 64;
m0 = [8 12 16]; mLo = 4; mHi = 32; w0 = [16 32]; wLo = 8; wHi = 64; budget1 = 48*3600; nGuess = 6; nItFix = 4235;
cfg = struct('depth',4,'batch',16,'R',4,'lr',1e-3,'proj',128); cfg.gpu = canUseGPU();
if DRY
    TE = [6 7]; NSf = 2; NS = 2; maxTr = 600; nfr = 200; m0 = [2 4 6]; mLo = 2; mHi = 8; w0 = [4 8]; wLo = 4; wHi = 16; budget1 = 60; nItFix = []; cfg.proj = 16; cfg.batch = 8;
    c = struct('type',{"cos","cos"},'scale',{0.25,0.25},'N',{300,300},'lam',{1e-7,1e-7},'q',{NaN,NaN}); c(3).d = 3; c(3).Ns = 200; c(3).ph = 0.25; c(3).lam = 1e-2; c(3).q = NaN;
    fprintf('DRY RUN: tiny networks, few iterations, short training, stand-in comparators, runs 6-7 stand in for run 32\n');
else
    S150 = load(fullfile(root,'long_150','choices_150.mat'),'ch'); c = S150.ch;
end
H = 40; k = 256; nq = k/2+1; fw = 2*ones(nq,1); fw([1 end]) = 1; batch = 50; T0 = tic; rks = [200 1000]; sc = (k/ng)^2;
sf = fullfile(out,'state_154.mat'); if isfile(sf), S0 = load(sf,'Cs'); Cm = S0.Cs; fprintf('resuming: %d cached hold-out evaluations\n',Cm.Count); else, Cm = containers.Map(); end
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
%% 2. Project training and hold-out runs onto the POD basis and onto the 64 x 64 velocity grid (run 32 is not read here)
X = cell(1,32); FE = cell(1,32); V = cell(1,32);
for i = [TRN HO], [X{i},FE{i},V{i}] = projRun2(root,i,steps,bases{2},dop,batch,maxTr,ng); fprintf('run %d projected (%d saves) (%.0f s)\n',i,size(X{i},2),toc(T0)); end
assert(max(abs(X{1}(big,:)-L.Bs{L.cfg.ranks == 200,1}(:,1:size(X{1},2))),[],'all') < 1e-8,'rank-200 coordinates differ from Code 71');
Qc = readQ(root,1,steps{1}(5),dop); [~,~,Vc] = projRun2(root,1,{steps{1}(5)},bases{2},dop,1,1,ng);
eFine = sum(Qc.^2); eBand = sc*sum(double(Vc).^2,'all'); fprintf('band check: 64x64 band holds %.4f of the energy\n',eBand/eFine); assert(eBand <= eFine*(1+1e-9),'band energy exceeds the field energy');
[m1,s1,p1] = stats(X(TRN)); st1 = bounds(X(TRN),m1,s1);
trL = cellfun(@(x) x(big,:),X(TRN),'UniformOutput',false); [mL,sL,pL] = stats(trL); stL = bounds(trL,mL,sL); clear trL
U = cell(2,32); Sg = cell(1,32); for i = [TRN HO], U{1,i} = (X{i}(big,:)-mL)./sL; U{2,i} = (X{i}-m1)./s1; Sg{i} = U{2,i}(small,:); end
org = cell(1,32); for i = HO, org{i} = 51:20:size(X{i},2)-H; end
i0 = min(1001,size(U{1,1},2)); Xb = cellfun(@(x) subRows(x,big),X,'UniformOutput',false);
Vall = cat(4,V{TRN}); vm = mean(Vall,[1 2 4]); vs = sqrt(mean((Vall-vm).^2,[1 2 4])); clear Vall
Vn = cell(1,32); for i = [TRN HO], Vn{i} = (V{i}-vm)./vs; end
idx = []; for i = TRN, n = size(Vn{i},4); idx = [idx; repmat(i,n-cfg.R,1) (1:n-cfg.R)']; end %#ok<AGROW>
Dv = struct('Vn',{Vn},'V',{V},'FE',{FE},'vm',vm,'vs',vs,'HO',HO,'org',{org},'idx',idx,'sc',sc);
fprintf('%d training windows of %d steps (%.0f s)\n',size(idx,1),cfg.R,toc(T0));
Pc = fnoInit(4,4,cfg,7); xc = dlarray(onDev(double(Vn{TRN(1)}(:,:,:,1:2)),cfg)); y1 = gather(extractdata(fnoStep(Pc,xc,4,cfg.depth))); y2 = gather(extractdata(fnoStepFFT(Pc,xc,4,cfg.depth)));
Ph = structfun(@(x) dlarray(gather(extractdata(x))),Pc,'UniformOutput',false); y3 = extractdata(fnoStep(Ph,dlarray(double(Vn{TRN(1)}(:,:,:,1:2))),4,cfg.depth));
fprintf('device: GPU %d; GPU vs CPU forward, relative difference %.2e\n',cfg.gpu,max(abs(y1-y3),[],'all')/max(abs(y3),[],'all')); assert(max(abs(y1-y3),[],'all') <= 1e-10*max(abs(y3),[],'all'),'GPU and CPU forward maps differ'); clear Ph y3
[~,gc] = dlfeval(@fnoLoss,Pc,xc,dlarray(onDev(double(Vn{TRN(1)}(:,:,:,2:3)),cfg)),4,cfg.depth); gr = all(cellfun(@(f) isreal(gather(extractdata(gc.(f)))),fieldnames(gc)));
fprintf('spectral layer check: real-arithmetic vs fft2 forward, relative difference %.2e; gradients real: %d\n',max(abs(y1-y2),[],'all')/max(abs(y2),[],'all'),gr);
assert(max(abs(y1-y2),[],'all') <= 1e-10*max(abs(y2),[],'all') && gr,'spectral layer check failed'); clear Pc xc y1 y2 gc
%% 3. Iteration budget, fixed before any network is scored: the fixed count (dry run: one setting's share of the step-1 budget), timed on the largest base setting
ko = 'iters'; if isKey(Cm,ko), nIt = Cm(ko); else
    P = fnoInit(max(m0),max(w0),cfg,1); tic; P = fnoTrain(P,Dv,cfg,20,1,max(m0)); tIt = toc/20; if isempty(nItFix), nIt = max(20,floor(budget1/nGuess/tIt)); else, nIt = nItFix; end; Cm(ko) = nIt; Cs = Cm; save(sf,'Cs','-v7.3'); clear P
    fprintf('timing: %.2f s per iteration at modes %d, width %d -> %d iterations per network (%.1f epochs)\n',tIt,max(m0),max(w0),nIt,nIt*cfg.batch/size(idx,1));
end
%% 4. Step 1 (seed 1): Fourier modes x width
ext = {@(v,dr) extStep(v,dr,4,mLo,mHi), @(v,dr) extPow2Lim(v,dr,wLo,wHi)};
ev = @(v) cached(Cm,sprintf('A|%s',keyOf(v)),@() fnoEval(v,1,Dv,cfg,nIt),sf);
[g1,R1] = gridSearch({m0,w0},ext,ev); [q1b,v1] = bestCombo(g1,R1); assert(isfinite(q1b),'step 1: no finite setting');
logs = {sprintf('step 1 (seed 1, %d iterations): modes %s x width %s -> modes %d, width %d, seed-1 hold-out Q20 %.4f%s%s',nIt,mat2str(g1{1}),mat2str(g1{2}),v1,q1b,edgeTxt(v1(1),g1{1},'modes'),edgeTxt(v1(2),g1{2},'width'))};
fprintf('%s (%.0f s)\n',logs{end},toc(T0)); for kk = keys(R1), if startsWith(kk{1},'iters'), continue; end, sk = R1(kk{1}); fprintf('   modes/width %s: Q20 %.4f (%.0f s per network)\n',kk{1},sk.q,sk.tf); end
%% 5. Step 2: the chosen setting on NSf seeds (seed 1 reused)
s1b = R1(keyOf(v1)); v2 = cached(Cm,sprintf('B|%s',keyOf(v1)),@() fnoEval(v1,1:NSf,Dv,cfg,nIt,s1b.M),sf);
ch = struct('modes',v1(1),'width',v1(2),'iters',nIt,'q',v2.q,'g1',{g1}); Mf = v2.M;
logs{end+1} = sprintf('step 2 (%d seeds): modes %d, width %d: hold-out Q20 %.4f',NSf,v1,v2.q); fprintf('%s (%.0f s)\n',logs{end},toc(T0));
save(fullfile(out,'choices_154.mat'),'ch','logs','c','-v7'); fprintf('all choices fixed and saved (%.0f s)\n',toc(T0));
%% 6. Comparators (training runs only; each must reproduce its Code 150 hold-out score) and the FNO check
Yh = cell(1,32); for i = HO, Yh{i} = 0; for q = 1:NSf, Yh{i} = Yh{i}+fnoFore(Mf{q},Vn{i}(:,:,:,org{i}),20,cfg)/NSf; end, end
qf = fnoQ(Yh,Dv,HO,org,20); assert(abs(qf-ch.q) <= 1e-6*ch.q,'FNO models do not reproduce their hold-out score');
Mr = {cell(1,NS),cell(1,NS)}; tfit = zeros(2,NS); specs = {{U(1,:),pL,stL,Xb,mL,sL,200},{U(2,:),p1,st1,X,m1,s1,1000}}; peak = memUsed();
for a = 1:2
    [Ua,pa,sta,Xa,ma,sa,r] = specs{a}{:}; Yh = cell(1,32); for i = HO, Yh{i} = 0; end
    for q = 1:NS
        rf = rfMakeT(c(a).type,c(a).scale,c(a).N,r,pa,q); tic; K = rfFitR(Ua(TRN),rf,r,c(a).lam); tfit(a,q) = toc; peak = max(peak,memUsed());
        Mr{a}{q} = struct('K',K{1},'rf',rf); for i = HO, Yh{i} = Yh{i}+rfFore(K{1},rf,Ua{i}(:,org{i}),20,sta)/NS; end; clear K
    end
    qa = hoQ(Yh,Xa,FE,ma,sa,HO,org,20); fprintf('rank %d refitted: hold-out Q20 %.4f (Code 150: %.4f) (%.0f s)\n',r,qa,c(a).q,toc(T0));
    if ~DRY, fprintf('   relative difference to Code 150: %.2e\n',abs(qa-c(a).q)/c(a).q); assert(abs(qa-c(a).q) <= 1e-4*c(a).q,'rank %d refit does not reproduce Code 150',r); end
end
phi = rfMakeT("cos",c(3).ph,c(3).Ns,200,pL,1); Ksm = smallFit(Sg,U(1,:),TRN,c(3).d,c(3).lam,phi);
Vfr = fnoFore(Mf{1},Vn{1}(:,:,:,i0),nfr,cfg); Etr = mean(cell2mat(cellfun(@(v) squeeze(sum(v.^2,[1 2 3]))',V(TRN),'UniformOutput',false)));
%% 7. Sealed test: read run 32 once (dry run: runs 6-7)
if ~DRY, fid = fopen(flagF,'w'); fprintf(fid,'run 32 read by Code 154 at %s\n',char(datetime('now'))); fclose(fid); end
Yf = cell(1,32); Y1 = Yf; Y2 = Yf; Ys = Yf; tp = zeros(20,3);
for i = TE
    [X{i},FE{i},V{i}] = projRun2(root,i,[],bases{2},dop,batch,Inf,ng); Vn{i} = (V{i}-vm)./vs; U{1,i} = (X{i}(big,:)-mL)./sL; U{2,i} = (X{i}-m1)./s1; Sg{i} = U{2,i}(small,:); org{i} = 51:20:size(X{i},2)-H;
    Yf{i} = 0; for q = 1:NSf, Yf{i} = Yf{i}+fnoFore(Mf{q},Vn{i}(:,:,:,org{i}),H,cfg)/NSf; end
    Y1{i} = 0; Y2{i} = 0; for q = 1:NS, Y1{i} = Y1{i}+rfFore(Mr{2}{q}.K,Mr{2}{q}.rf,U{2,i}(:,org{i}),H,st1)/NS; Y2{i} = Y2{i}+rfFore(Mr{1}{q}.K,Mr{1}{q}.rf,U{1,i}(:,org{i}),H,stL)/NS; end
    Ys{i} = smallFore(Ksm,Sg{i},U{1,i},Y2{i},org{i},H,c(3).d,phi);
    if i == TE(1)
        oo = org{i}(round(linspace(1,numel(org{i}),20)));
        for j = 1:20
            tic; for q = 1:NSf, fnoFore(Mf{q},Vn{i}(:,:,:,oo(j)),20,cfg); end; tp(j,1) = toc;
            tic; for q = 1:NS, rfFore(Mr{2}{q}.K,Mr{2}{q}.rf,U{2,i}(:,oo(j)),20,st1); end; tp(j,2) = toc;
            tic; y2 = 0; for q = 1:NS, y2 = y2+rfFore(Mr{1}{q}.K,Mr{1}{q}.rf,U{1,i}(:,oo(j)),20,stL)/NS; end; smallFore(Ksm,Sg{i},U{1,i},y2,oo(j),20,c(3).d,phi); tp(j,3) = toc;
        end
        o = org{i}(1); sTe = stepsOf(root,i); Qt = readQ(root,i,sTe(o+1),dop); Fv = V{i}(:,:,:,o+1); Ffine = upsample(Fv,k);
        eDirect = sum((Ffine(:)-Qt).^2); eFormula = FE{i}(o+1)-sc*sum(double(Fv).^2,'all');
        fprintf('Parseval check: direct %.6g, formula %.6g\n',eDirect,eFormula); assert(abs(eDirect-eFormula) <= 1e-6*FE{i}(o+1),'grid error formula disagrees with the direct error');
    end
    fprintf('test run %d projected and forecast (%d saves, %d origins) (%.0f s)\n',i,size(X{i},2),numel(org{i}),toc(T0));
end
%% 8. Scores and decision
mn = ["FNO","rank 1000","two-scale (rank 200)","persistence","climatology"]; R = struct();
for i = TE
    no = numel(org{i}); E = zeros(H,no,5); eb = zeros(H,no,3); nb = zeros(H,no); fe = nb;
    for j = 1:no
        o = org{i}(j); T = X{i}(:,o+(1:H)); fe(:,j) = FE{i}(o+(1:H))'; pe2 = max(fe(:,j)-sum(T.^2,1)',0); nb(:,j) = sum(T(big,:).^2,1)';
        Fv = double(Yf{i}(:,:,:,j,:)).*double(vs)+double(vm); Tv = double(V{i}(:,:,:,o+(1:H)));
        E(:,j,1) = sc*squeeze(sum((reshape(Fv,ng,ng,2,H)-Tv).^2,[1 2 3]))+fe(:,j)-sc*squeeze(sum(Tv.^2,[1 2 3]));
        Fp = fnoProj(reshape(Fv,ng,ng,2,H),k,bases{2}); eb(:,j,1) = sum((Fp(big,:)-T(big,:)).^2,1)';
        F1 = m1+s1.*Y1{i}(:,:,j); Fb2 = mL+sL.*Y2{i}(:,:,j); Fs2 = m1(small)+s1(small).*Ys{i}(:,:,j);
        E(:,j,2) = sum((F1-T).^2,1)'+pe2; E(:,j,3) = sum((Fb2-T(big,:)).^2,1)'+sum((Fs2-T(small,:)).^2,1)'+pe2;
        E(:,j,4) = sum((repmat(X{i}(:,o),1,H)-T).^2,1)'+pe2; E(:,j,5) = sum((repmat(m1,1,H)-T).^2,1)'+pe2;
        eb(:,j,2) = sum((F1(big,:)-T(big,:)).^2,1)'; eb(:,j,3) = sum((Fb2-T(big,:)).^2,1)';
    end
    for f = ["Q2","Q5","Q20","Q40"], hh = str2double(extractAfter(f,1)); for a = 1:5, R(i).(f)(a,:) = sqrt(sum(E(1:hh,:,a),1)./sum(fe(1:hh,:),1)); end, end
    R(i).eb = eb; R(i).nb = nb;
end
P = @(f,a) cell2mat(arrayfun(@(i) R(i).(f)(a,:),TE,'UniformOutput',false));
EB = cell2mat(arrayfun(@(i) R(i).eb,TE,'UniformOutput',false)); NB = sum(cell2mat(arrayfun(@(i) R(i).nb,TE,'UniformOutput',false)),2)';
g = bootGain(P('Q20',1),P('Q20',2)); v = three(g,"FNO better","rank-1000 model better");
fprintf('\nHold-out choices:\n'); fprintf('  %s\n',logs{:});
fprintf('Decision (Q20, FNO vs tuned rank 1000): %+.1f%% [%+.1f, %+.1f] -> %s\n',100*g,v);
fprintf('\n%-22s %7s %7s %7s %7s\n','model','Q2','Q5','Q20','Q40');
for a = 1:5, fprintf('%-22s %7.4f %7.4f %7.4f %7.4f\n',mn(a),rms(P('Q2',a)),rms(P('Q5',a)),rms(P('Q20',a)),rms(P('Q40',a))); end
for f = ["Q2","Q5","Q40"], gf = bootGain(P(f,1),P(f,2)); fprintf('%s, FNO vs rank 1000: %+.1f%% [%+.1f, %+.1f]\n',f,100*gf); end
hs = [1 2 5 10 20 40]; for a = 1:3, fprintf('large-scale error, %-22s at h = %s: %s\n',mn(a),mat2str(hs),mat2str(sqrt(sum(EB(hs,:,a),2)'./NB(hs)),3)); end
hf = nfr/2+1:nfr; Ef = squeeze(sum((double(Vfr(:,:,:,1,hf)).*double(vs)+double(vm)).^2,[1 2 3]));
fprintf('free-run energy ratio (64x64 band): FNO %.3f\n',mean(Ef)/Etr);
fprintf('cost: FNO %d iterations per network, %.0f s per network (step 2); rank 1000 fit %.1f s/seed; one 20-save forecast (whole model): FNO %.1f ms, rank 1000 %.1f ms, two-scale %.1f ms; peak MATLAB memory %.1f GB\n', ...
    nIt,v2.tf,mean(tfit(2,:)),1e3*median(tp),peak);
for i = TE, fprintf('run %d: %d origins\n',i,numel(org{i})); end
if DRY, nmf = 'long_154_dry_results.mat'; else, nmf = 'long_154_results.mat'; end
save(fullfile(out,nmf),'R','ch','logs','g','v','tfit','tp','peak','-v7'); save(fullfile(out,'models_154.mat'),'Mf','vm','vs','-v7.3'); fprintf('Code 154 finished (%.0f s).\n',toc(T0));

% ============================================================== helpers: Code 154 (FNO)
function [Xc,fe,V] = projRun2(root,i,steps,bas,dop,batch,maxTr,ng)
if iscell(steps) && ~isempty(steps) && numel(steps) == 1, s = steps{1}; elseif i <= 4 && ~isempty(steps), s = steps{i}; else, s = stepsOf(root,i); end
s = s(1:min(end,maxTr)); n = numel(s); Xc = zeros(1000,n); fe = zeros(1,n); V = zeros(ng,ng,2,n,'single');
for f = 1:batch:n, c = f:min(f+batch-1,n); Q = readQ(root,i,s(c),dop); fe(c) = sum(Q.^2,1); Xc(:,c) = projectQ(Q,bas); V(:,:,:,c) = single(downsample(Q,ng)); end
end
function V = downsample(Q,ng)
k = 256; n = size(Q,2); F = fft2(reshape(Q,k,k,2,n)); h = ng/2-1; keep = [1:h+1, k-h+1:k];
G = zeros(ng,ng,2,n); kk = [1:h+1, ng-h+1:ng]; G(kk,kk,:,:) = F(keep,keep,:,:); V = real(ifft2(G))*(ng/k)^2;
end
function Q = upsample(V,k)
ng = size(V,1); n = size(V,4); F = fft2(double(V)); h = ng/2-1; kk = [1:h+1, ng-h+1:ng]; keep = [1:h+1, k-h+1:k];
G = zeros(k,k,2,n); G(keep,keep,:,:) = F(kk,kk,:,:); Q = reshape(real(ifft2(G))*(k/ng)^2,[],n);
end
function C = fnoProj(Fv,k,bas), C = projectQ(upsample(Fv,k),bas); end
function P = fnoInit(m,w,cfg,seed)
rng(seed); P = struct(); P.Wl = randn(w,2)/sqrt(2); P.bl = zeros(w,1);
for l = 1:cfg.depth
    P.(sprintf('Sr%d',l)) = randn(m,m,w,w,4)/(w*w); P.(sprintf('Si%d',l)) = randn(m,m,w,w,4)/(w*w);
    P.(sprintf('Wp%d',l)) = randn(w,w)/sqrt(w); P.(sprintf('bp%d',l)) = zeros(w,1);
end
P.W1 = randn(cfg.proj,w)/sqrt(w); P.b1 = zeros(cfg.proj,1); P.W2 = randn(2,cfg.proj)/sqrt(cfg.proj)*0.1; P.b2 = zeros(2,1);
P = structfun(@(x) dlarray(onDev(x,cfg)),P,'UniformOutput',false);
end
function Y = fnoStep(P,Xin,m,depth)
[n1,n2,~,B] = size(Xin); x = pw(P.Wl,P.bl,Xin); w = size(x,3); m2 = 2*m; [A1r,A1i,B1r,B1i] = dftMats(n1,m); [A2r,A2i,B2r,B2i] = dftMats(n2,m);
for l = 1:depth
    X2 = reshape(x,n1,[]); Tr = reshape(A1r*X2,m2,n2,[]); Ti = reshape(A1i*X2,m2,n2,[]);
    Fr = pagemtimes(Tr,A2r.')-pagemtimes(Ti,A2i.'); Fi = pagemtimes(Tr,A2i.')+pagemtimes(Ti,A2r.');
    Xr = reshape(permute(reshape(Fr,m2,m2,w,B),[4 3 1 2]),B,w,[]); Xi = reshape(permute(reshape(Fi,m2,m2,w,B),[4 3 1 2]),B,w,[]);
    Wr = blk(P.(sprintf('Sr%d',l))); Wi = blk(P.(sprintf('Si%d',l))); Wr = reshape(permute(Wr,[3 4 1 2]),w,w,[]); Wi = reshape(permute(Wi,[3 4 1 2]),w,w,[]);
    Yr = permute(reshape(pagemtimes(Xr,Wr)-pagemtimes(Xi,Wi),B,w,m2,m2),[3 4 2 1]); Yi = permute(reshape(pagemtimes(Xr,Wi)+pagemtimes(Xi,Wr),B,w,m2,m2),[3 4 2 1]);
    Y2r = reshape(Yr,m2,[]); Y2i = reshape(Yi,m2,[]); Zr = reshape(B1r*Y2r-B1i*Y2i,n1,m2,[]); Zi = reshape(B1r*Y2i+B1i*Y2r,n1,m2,[]);
    xs = reshape(pagemtimes(Zr,B2r.')-pagemtimes(Zi,B2i.'),n1,n2,w,B);
    x = xs+pw(P.(sprintf('Wp%d',l)),P.(sprintf('bp%d',l)),x); if l < depth, x = gelu(x); end
end
Y = Xin+pw(P.W2,P.b2,gelu(pw(P.W1,P.b1,x)));
end
function [Ar,Ai,Br,Bi] = dftMats(n,m)
kk = [0:m-1, n-m:n-1]; a = 0:n-1; E = exp(-2i*pi*(kk(:)*a)/n); Ar = real(E); Ai = imag(E); D = exp(2i*pi*(a(:)*kk)/n)/n; Br = real(D); Bi = imag(D);
end
function W = blk(S), W = cat(1,cat(2,S(:,:,:,:,1),S(:,:,:,:,2)),cat(2,S(:,:,:,:,3),S(:,:,:,:,4))); end
function Y = fnoStepFFT(P,Xin,m,depth)
[n1,n2,~,B] = size(Xin); x = pw(P.Wl,P.bl,Xin); w = size(x,3); rows = {1:m, n1-m+1:n1}; cols = {1:m, n2-m+1:n2};
for l = 1:depth
    Sr = P.(sprintf('Sr%d',l)); Si = P.(sprintf('Si%d',l)); Fx = fft2(x); Yc = cell(2,2); cb = 0;
    for a = 1:2, for b = 1:2
        cb = cb+1; Xc = Fx(rows{a},cols{b},:,:); Wc = complex(Sr(:,:,:,:,cb),Si(:,:,:,:,cb));
        Xp = reshape(permute(Xc,[4 3 1 2]),B,w,m*m); Wp = reshape(permute(Wc,[3 4 1 2]),w,w,m*m);
        Yc{a,b} = permute(reshape(pagemtimes(Xp,Wp),B,w,m,m),[3 4 2 1]);
    end, end
    zc = zeros(m,n2-2*m,w,B); Fy = cat(1,cat(2,Yc{1,1},zc,Yc{1,2}),zeros(n1-2*m,n2,w,B),cat(2,Yc{2,1},zc,Yc{2,2}));
    x = real(ifft2(Fy))+pw(P.(sprintf('Wp%d',l)),P.(sprintf('bp%d',l)),x); if l < depth, x = gelu(x); end
end
Y = Xin+pw(P.W2,P.b2,gelu(pw(P.W1,P.b1,x)));
end
function y = pw(W,b,x), [n1,n2,ci,B] = size(x); y = reshape(permute(reshape(W*reshape(permute(x,[3 1 2 4]),ci,[])+b,[],n1,n2,B),[2 3 1 4]),n1,n2,[],B); end
function y = gelu(x), y = 0.5*x.*(1+erf(x/sqrt(2))); end
function a = onDev(a,cfg), if cfg.gpu, a = gpuArray(a); end, end
function [loss,g] = fnoLoss(P,X0,T,m,depth)
x = X0; loss = 0; R = size(T,5);
for r = 1:R, x = fnoStep(P,x,m,depth); Tr = T(:,:,:,:,r); loss = loss+mean(sqrt(sum((x-Tr).^2,[1 2 3]))./(sqrt(sum(Tr.^2,[1 2 3]))+1e-6),'all'); end
loss = loss/R; g = dlgradient(loss,P);
end
function P = fnoTrain(P,Dv,cfg,nIt,seed,m)
rng(1000+seed); avg = []; avgsq = []; N = size(Dv.idx,1);
for it = 1:nIt
    j = Dv.idx(randi(N,cfg.batch,1),:); X0 = zeros(size(Dv.Vn{j(1,1)},1),size(Dv.Vn{j(1,1)},2),2,cfg.batch,'single'); T = zeros([size(X0) cfg.R],'single');
    for b = 1:cfg.batch, X0(:,:,:,b) = Dv.Vn{j(b,1)}(:,:,:,j(b,2)); for r = 1:cfg.R, T(:,:,:,b,r) = Dv.Vn{j(b,1)}(:,:,:,j(b,2)+r); end, end
    [loss,g] = dlfeval(@fnoLoss,P,dlarray(onDev(double(X0),cfg)),dlarray(onDev(double(T),cfg)),m,cfg.depth); [P,avg,avgsq] = adamupdate(P,g,avg,avgsq,it,oneCycle(it,nIt,cfg.lr));
    if mod(it,max(1,round(nIt/5))) == 0, fprintf('     seed %d iteration %d/%d loss %.4f\n',seed,it,nIt,double(gather(extractdata(loss)))); end
end
P = structfun(@(x) gather(extractdata(x)),P,'UniformOutput',false); P.m = m; P.depth = cfg.depth;
end
function Y = fnoFore(M,X0,H,cfg)
P = structfun(@(x) onDev(x,cfg),rmfield(M,{'m','depth'}),'UniformOutput',false); B = size(X0,4); Y = zeros(size(X0,1),size(X0,2),2,B,H,'single'); x = double(X0); ch = 64;
for f = 1:ch:B
    c = f:min(f+ch-1,B); xx = onDev(x(:,:,:,c),cfg);
    for h = 1:H, xx = fnoStep(P,xx,M.m,M.depth); Y(:,:,:,c,h) = gather(single(xx)); end
end
end
function q = fnoQ(Y,Dv,HO,org,hh)
v = [];
for i = HO
    for j = 1:numel(org{i})
        o = org{i}(j); Fv = double(squeeze(Y{i}(:,:,:,j,1:hh))).*double(Dv.vs)+double(Dv.vm); Tv = double(Dv.V{i}(:,:,:,o+(1:hh))); fe = Dv.FE{i}(o+(1:hh));
        e = Dv.sc*squeeze(sum((Fv-Tv).^2,[1 2 3]))'+fe-Dv.sc*squeeze(sum(Tv.^2,[1 2 3]))'; v(end+1) = sqrt(sum(e)/sum(fe)); %#ok<AGROW>
    end
end
q = sqrt(mean(v.^2));
end
function v = fnoEval(vv,seeds,Dv,cfg,nIt,M1)
m = vv(1); w = vv(2); M = cell(1,numel(seeds)); tf = zeros(1,numel(seeds)); Ys = cell(1,30); for i = Dv.HO, Ys{i} = 0; end
for qq = 1:numel(seeds)
    if seeds(qq) == 1 && nargin > 5 && ~isempty(M1), M{qq} = M1{1}; tf(qq) = NaN; else, tic; M{qq} = fnoTrain(fnoInit(m,w,cfg,seeds(qq)),Dv,cfg,nIt,seeds(qq),m); tf(qq) = toc; end
    for i = Dv.HO, Ys{i} = Ys{i}+fnoFore(M{qq},Dv.Vn{i}(:,:,:,Dv.org{i}),20,cfg)/numel(seeds); end
end
q = inf; if all(cellfun(@(y) all(isfinite(y(:))),Ys(Dv.HO))), q = fnoQ(Ys,Dv,Dv.HO,Dv.org,20); end
v = struct('q',q,'lam',1,'tf',mean(tf,'omitnan'),'M',{M}); fprintf('   FNO modes %d width %d seeds %s: Q20 %.4f (%.0f s per network)\n',m,w,mat2str(seeds),q,mean(tf,'omitnan'));
end
function lr = oneCycle(it,total,lmax)
w = max(1,round(0.3*total));
if it <= w, lr = lmax*(0.04+0.96*it/w); else, lr = max(lmax*0.5*(1+cos(pi*(it-w)/max(1,total-w))),1e-6); end
end
function nv = extStep(v,dr,st,lo,hi), nv = v+dr*st; if nv < lo || nv > hi, nv = NaN; end, end
function nv = extPow2Lim(v,dr,lo,hi), nv = v*2^dr; if nv < lo || nv > hi, nv = NaN; end, end
% ============================================================== helpers shared with Code 150 (copied unchanged)
function v = cached(Cm,key,fn,sf)
if isKey(Cm,key), v = Cm(key); return; end
v = fn(); Cm(key) = v; Cs = Cm; save(sf,'Cs','-v7.3');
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

