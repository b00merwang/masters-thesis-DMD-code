% Code 137: scale-by-scale, lead-by-lead calibration of rank-1000 and rank-200 random-feature EDMD forecasts,
% fitted on runs 8+9, tested once on sealed run 18 (PROTOCOL_137_spectral_calibration.md).
% Dry run (C137_DRY=1): tiny settings, short training, runs 3-4 calibrate, runs 6-7 stand in for run 18.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
DRY = strcmp(getenv('C137_DRY'),'1'); dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_137'); if DRY, out = fullfile(root,'long_137_dry'); end; if ~isfolder(out), mkdir(out); end
assert(DRY || ~isfile(fullfile(out,'long_137_results.mat')),'Code 137 has already been run.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg'); steps = L.steps; holdout = 1000;
TRN = [1 2 10 11 12 13 14 15]; CAL = [8 9]; TE = 18; NS = 5; N = 10000; maxTr = Inf;
if DRY, CAL = [3 4]; TE = [6 7]; NS = 2; N = 300; maxTr = 600; fprintf('DRY RUN: tiny settings, short training, runs 3-4 calibrate, runs 6-7 stand in for run 18\n'); end
H = 40; k = 256; nq = k/2+1; fw = 2*ones(nq,1); fw([1 end]) = 1; batch = 50; T0 = tic; lam = 1e-6; beta = 0.1; peak = 0;
%% 1. Basis (as Codes 135/136)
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
c2 = bases{1}.counts; small = []; blk = zeros(1000,1);
for t = 1:numel(bases{2}.blocks), b = bases{2}.blocks{t}; blk(b.rows) = t; extra = (c2(b.f)+1):b.m; if b.real_mode, small = [small b.rows(extra)]; else, small = [small b.rows(extra) b.rows(b.m+extra)]; end, end %#ok<AGROW>
big = bigRows(bases); assert(numel(small) == 800 && numel(big) == 200);
isSmall = false(1000,1); isSmall(small) = true; g1000 = blk+max(blk)*isSmall; [~,~,g1000] = unique(g1000); g200 = blk(big); [~,~,g200] = unique(g200);
fprintf('bases built; %d groups for rank 1000, %d for rank 200 (%.0f s)\n',max(g1000),max(g200),toc(T0));
%% 2. Project training and calibration runs (run 18 is not read here)
X = cell(1,18); FE = cell(1,18);
for i = [TRN CAL], [X{i},FE{i}] = projRun(root,i,steps,bases{2},dop,batch,maxTr); fprintf('run %d projected (%d saves) (%.0f s)\n',i,size(X{i},2),toc(T0)); end
assert(max(abs(X{1}(big,:)-L.Bs{L.cfg.ranks == 200,1}(:,1:size(X{1},2))),[],'all') < 1e-8,'rank-200 coordinates differ from Code 71');
P = struct(); trn2 = cellfun(@(x) x(big,:),X(TRN),'UniformOutput',false);
[P(1).m,P(1).s,P(1).p] = stats(trn2); P(1).st = bounds(trn2,P(1).m,P(1).s); P(1).rows = big; P(1).g = g200;
[P(2).m,P(2).s,P(2).p] = stats(X(TRN)); P(2).st = bounds(X(TRN),P(2).m,P(2).s); P(2).rows = 1:1000; P(2).g = g1000; clear trn2
org = cell(1,18); for i = CAL, org{i} = 51:20:size(X{i},2)-H; end
%% 3. Base models (Code 129 settings), 5 seeds each; forecasts on the calibration runs
Ms = cell(2,NS); Y = cell(2,18); tf = zeros(2,NS);
for a = 1:2, for i = CAL, Y{a,i} = 0; end, end
for a = 1:2
    Z = cellfun(@(x) (x(P(a).rows,:)-P(a).m)./P(a).s,X(TRN),'UniformOutput',false); r = rk(a);
    for q = 1:NS
        rf = rfMake(0.25,N,1:r,P(a).p,q); tic; [G,Am] = rfGram(Z,rf); Ms{a,q} = rfSolve(G,Am,lam,rf,r); tf(a,q) = toc; clear G Am; peak = max(peak,memUsed());
        for i = CAL, Y{a,i} = Y{a,i}+rfBatch(Ms{a,q},(X{i}(P(a).rows,org{i})-P(a).m)./P(a).s,H,beta)/NS; end
        fprintf('rank %d seed %d (%.0f s)\n',r,q,toc(T0));
    end
    clear Z
end
%% 4. Calibration A: one factor per group and lead, fitted on the calibration runs
C = cell(1,2); MPf = cell(1,2); tA = zeros(1,2);
for a = 1:2
    tic; ng = max(P(a).g); num = zeros(ng,H); den = zeros(ng,H); ncal = 0;
    for i = CAL
        for j = 1:numel(org{i})
            Fa = P(a).s.*Y{a,i}(:,:,j); Ta = X{i}(P(a).rows,org{i}(j)+(1:H))-P(a).m;
            num = num+accum(P(a).g,Fa.*Ta,ng); den = den+accum(P(a).g,Fa.^2,ng); ncal = ncal+1;
        end
    end
    C{a} = num./max(den,eps); MPf{a} = den/ncal; tA(a) = toc;
    fprintf('calibration A, rank %d: factors at h = 1, 5, 20, 40 range %s\n',rk(a),mat2str([min(C{a}(:,[1 5 20 40]));max(C{a}(:,[1 5 20 40]))],3));
end
Eg = cell(1,2); for a = 1:2, A0 = [X{TRN}]; A0 = A0(P(a).rows,:)-P(a).m; Eg{a} = accumarray(P(a).g,sum(A0.^2,2),[max(P(a).g) 1])/size(A0,2); clear A0; end
Bf = cell(1,2); for a = 1:2, Bf{a} = sqrt(Eg{a}./max(MPf{a},eps)); end
save(fullfile(out,'calibration_137.mat'),'C','Eg','Bf','-v7');
%% 5. Sealed test: read run 18 once (dry run: runs 6-7)
tp = zeros(2,NS);
for i = TE
    [X{i},FE{i}] = projRun(root,i,[],bases{2},dop,batch,Inf); org{i} = 51:20:size(X{i},2)-H;
    fprintf('test run %d projected (%d saves, %d origins) (%.0f s)\n',i,size(X{i},2),numel(org{i}),toc(T0));
    for a = 1:2
        Y{a,i} = 0;
        for q = 1:NS
            Y{a,i} = Y{a,i}+rfBatch(Ms{a,q},(X{i}(P(a).rows,org{i})-P(a).m)./P(a).s,H,beta)/NS;
            if i == TE(1), o20 = org{i}(round(linspace(1,numel(org{i}),20))); t1 = zeros(20,1); for j = 1:20, tic; rfBatch(Ms{a,q},(X{i}(P(a).rows,o20(j))-P(a).m)./P(a).s,20,beta); t1(j) = toc; end; tp(a,q) = median(t1); end
        end
    end
end
clear Ms
%% 6. Scores
R = struct(); hs = [1 2 5 10 20 40]; tApply = zeros(1,2);
for i = TE
    no = numel(org{i}); fe = zeros(H,no);
    for j = 1:no, fe(:,j) = FE{i}(org{i}(j)+(1:H))'; end
    for a = 1:2
        ng = max(P(a).g); e = zeros(H,no,3); pe = zeros(H,no); es = zeros(H,no,2); ec = zeros(H,no); am = zeros(H,no,3); en = zeros(H,no,4);
        tic;
        for j = 1:no
            o = org{i}(j); T = X{i}(P(a).rows,o+(1:H)); Ta = T-P(a).m; Fa = P(a).s.*Y{a,i}(:,:,j);
            FA = cal(Fa,C{a},P(a).g); FB = cal(Fa,Bf{a},P(a).g);
            Fs = {Fa,FA,FB}; pe(:,j) = max(fe(:,j)-sum(T.^2,1)',0);
            for v = 1:3, e(:,j,v) = sum((Fs{v}-Ta).^2,1)'; am(:,j,v) = amse(Fs{v},Ta,P(a).g,ng); end
            if a == 2, sm = isSmall; es(:,j,1) = sum((Fa(sm,:)-Ta(sm,:)).^2,1)'; es(:,j,2) = sum((FA(sm,:)-Ta(sm,:)).^2,1)'; ec(:,j) = sum(Ta(sm,:).^2,1)';
                en(:,j,1) = sum(Fa(sm,:).^2,1)'; en(:,j,2) = sum(FA(sm,:).^2,1)'; en(:,j,3) = sum(FB(sm,:).^2,1)'; en(:,j,4) = ec(:,j); end
        end
        if i == TE(1), tApply(a) = toc/no; end
        for v = 1:3
            R(i).Q2(a,v,:) = sqrt((sum(e(1:2,:,v),1)+sum(pe(1:2,:),1))./sum(fe(1:2,:),1)); R(i).Q5(a,v,:) = sqrt((sum(e(1:5,:,v),1)+sum(pe(1:5,:),1))./sum(fe(1:5,:),1));
            R(i).Q20(a,v,:) = sqrt((sum(e(1:20,:,v),1)+sum(pe(1:20,:),1))./sum(fe(1:20,:),1)); R(i).Q40(a,v,:) = sqrt((sum(e(:,:,v),1)+sum(pe,1))./sum(fe,1));
            R(i).AM(a,v,:) = sum(am(1:20,:,v),1);
        end
        if a == 2, R(i).es = es; R(i).ec = ec; R(i).en = en; end
    end
end
%% 7. Decisions and descriptions
G = @(f,a,v) cell2mat(arrayfun(@(i) squeeze(R(i).(f)(a,v,:))',TE,'UniformOutput',false));
d1 = bootGain(G('Q20',2,2),G('Q20',2,1)); d2 = bootGain(G('Q20',2,2),G('Q20',1,2));
fprintf('\nDecision 1 (calibration A improves rank 1000, Q20): %+.1f%% [%+.1f, %+.1f] -> %s\n',100*d1,pf(d1(1) < -0.01 && d1(3) < 0));
fprintf('Decision 2 (calibrated rank 1000 not worse than calibrated rank 200 by more than 1%%, Q20): %+.1f%% [%+.1f, %+.1f] -> %s\n',100*d2,pf(d2(3) < 0.01));
nm = ["uncalibrated","calibration A","calibration B"];
for a = 1:2, for v = 1:3, fprintf('rank %4d %-14s Q2 %.4f Q5 %.4f Q20 %.4f Q40 %.4f AMSE(h<=20) %.4g\n',rk(a),nm(v),rms(G('Q2',a,v)),rms(G('Q5',a,v)),rms(G('Q20',a,v)),rms(G('Q40',a,v)),mean(G('AM',a,v))); end, end
g200 = bootGain(G('Q20',1,2),G('Q20',1,1)); fprintf('calibration A on rank 200, Q20: %+.1f%% [%+.1f, %+.1f]\n',100*g200);
for v = 2:3, gB = bootGain(G('AM',2,v),G('AM',2,1)); fprintf('rank 1000, %s vs uncalibrated, AMSE: %+.1f%% [%+.1f, %+.1f]\n',nm(v),100*gB); end
ES = cell2mat(arrayfun(@(i) R(i).es,TE,'UniformOutput',false)); EC = cell2mat(arrayfun(@(i) R(i).ec,TE,'UniformOutput',false)); EN = cell2mat(arrayfun(@(i) R(i).en,TE,'UniformOutput',false));
for v = 1:2, sk = 1-sum(ES(:,:,v),2)'./sum(EC,2)'; fprintf('rank 1000 %s: small-scale skill vs climatology at h = %s: %s\n',nm(v),mat2str(hs),mat2str(sk(hs),3)); end
for v = 1:3, er = sum(EN(:,:,v),2)'./sum(EN(:,:,4),2)'; fprintf('rank 1000 %s: small-scale energy ratio at h = 5, 20, 40: %s\n',nm(v),mat2str(er([5 20 40]),3)); end
fprintf('cost: rank 200 fit %.1f s/seed, %.1f ms per 20-step forecast/seed; rank 1000 fit %.1f s/seed, %.1f ms; calibration fit %.2f / %.2f s, apply %.2f / %.2f ms per 40-step forecast; peak MATLAB memory %.1f GB\n', ...
    mean(tf(1,:)),1e3*mean(tp(1,:)),mean(tf(2,:)),1e3*mean(tp(2,:)),tA,1e3*tApply,peak);
for i = TE, fprintf('run %d: %d origins\n',i,numel(org{i})); end
if DRY, nm2 = 'long_137_dry_results.mat'; else, nm2 = 'long_137_results.mat'; end
save(fullfile(out,nm2),'R','C','d1','d2','g200','-v7'); fprintf('Code 137 finished (%.0f s).\n',toc(T0));

% ============================================================== helpers
function s = pf(b), if b, s = "PASS"; else, s = "FAIL"; end, end
function S = accum(g,V,ng), S = zeros(ng,size(V,2)); for c = 1:size(V,2), S(:,c) = accumarray(g,V(:,c),[ng 1]); end, end
function FA = cal(Fa,C,g), FA = Fa.*C(g,1:size(Fa,2)); end
function a = amse(F,T,g,ng)
pf_ = accum(g,F.^2,ng); pt = accum(g,T.^2,ng); cr = accum(g,F.*T,ng); coh = cr./max(sqrt(pf_.*pt),eps);
a = sum((sqrt(pf_)-sqrt(pt)).^2+2*max(pf_,pt).*(1-coh),1)';
end
function g = memUsed(), try, [u,~] = memory; g = u.MemUsedMATLAB/2^30; catch, g = NaN; end, end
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
function Y = rfBatch(M,U,H,beta)
r = M.r; K = M.K; rf = M.rf; no = size(U,2); Y = zeros(r,H,no); psi = [U; rfFeat(U,rf)];
for h = 1:H, p = K*psi; u = p(1:r,:); psi = (1-beta)*p+beta*[u; rfFeat(u,rf)]; Y(:,h,:) = reshape(u,r,1,no); end
end
function F = rfFeat(U,rf), F = sqrt(2/size(rf.W,1))*cos(rf.W*(rf.pre.*U(rf.sel,:))+rf.b); end
function rf = rfMake(scale,N,sel,pre,seed), d = numel(sel); rng(seed); rf.W = scale*randn(N,d)/sqrt(d); rf.b = 2*pi*rand(N,1); rf.sel = sel; rf.pre = pre; end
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
