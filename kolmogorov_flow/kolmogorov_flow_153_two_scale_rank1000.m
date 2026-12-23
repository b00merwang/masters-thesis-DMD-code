% Code 153: two-scale model on the tuned rank-1000 model: rank 1000's forecast of the 200 large-scale modes plus the
% Code 147/150 small-scale model, driven by that forecast, in place of rank 1000's own small scales. Small part re-tuned
% on runs 8+9 by Code 150's rule; tested once on sealed run 31 (PROTOCOL_153_two_scale_rank1000.md).
% Dry run (C153_DRY=1): stand-in settings, short training, runs 6-7 stand in for run 31.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
DRY = strcmp(getenv('C153_DRY'),'1'); dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_153'); if DRY, out = fullfile(root,'long_153_dry'); end; if ~isfolder(out), mkdir(out); end
assert(DRY || ~isfile(fullfile(out,'long_153_results.mat')),'Code 153 has already been run.');
flagF = fullfile(out,'test_read_153.txt'); assert(DRY || ~isfile(flagF),'Run 31 has already been read by Code 153.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg'); steps = L.steps; holdout = 1000;
TRN = [1 2 10 11 12 13 14 15]; HO = [8 9]; TE = 31; NS = 5; maxTr = Inf; nfr = 2000;
dS0 = 1:5; dCap = 8; NsS0 = [1000 2000 4000]; NsLo = 250; NsCap = 8000; phS0 = [0.125 0.25 0.5]; maxExt = 2; lamS = lits(-6:2); lamSc = [1e-9 1e5];
if DRY
    TE = [6 7]; NS = 2; maxTr = 600; nfr = 200; NsS0 = [100 200 400]; NsLo = 25; NsCap = 800;
    c = struct('type',{"cos","cos"},'scale',{0.25,0.25},'N',{300,300},'lam',{1e-7,1e-7},'q',{NaN,NaN}); c(3).d = 3; c(3).Ns = 200; c(3).ph = 0.25; c(3).lam = 1e-2; c(3).q = NaN;
    fprintf('DRY RUN: stand-in settings, short training, runs 6-7 stand in for run 31\n');
else
    S150 = load(fullfile(root,'long_150','choices_150.mat'),'ch'); c = S150.ch;
end
fprintf('rank 1000 (Code 150): %s, scale %g, N = %d, ridge %g; rank 200: %s, scale %g, N = %d, ridge %g; Code 150 small part: d = %d, N_s = %d, scale %g, ridge %g\n', ...
    c(2).type,c(2).scale,c(2).N,c(2).lam,c(1).type,c(1).scale,c(1).N,c(1).lam,c(3).d,c(3).Ns,c(3).ph,c(3).lam);
H = 40; k = 256; nq = k/2+1; fw = 2*ones(nq,1); fw([1 end]) = 1; batch = 50; T0 = tic; rks = [200 1000];
sf = fullfile(out,'state_153.mat'); if isfile(sf), S0 = load(sf,'Cs'); Cm = S0.Cs; fprintf('resuming: %d cached hold-out evaluations\n',Cm.Count); else, Cm = containers.Map(); end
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
%% 2. Project training and hold-out runs (run 31 is not read here)
X = cell(1,31); FE = cell(1,31);
for i = [TRN HO], [X{i},FE{i}] = projRun(root,i,steps,bases{2},dop,batch,maxTr); fprintf('run %d projected (%d saves) (%.0f s)\n',i,size(X{i},2),toc(T0)); end
assert(max(abs(X{1}(big,:)-L.Bs{L.cfg.ranks == 200,1}(:,1:size(X{1},2))),[],'all') < 1e-8,'rank-200 coordinates differ from Code 71');
[m1,s1,p1] = stats(X(TRN)); st1 = bounds(X(TRN),m1,s1);
trL = cellfun(@(x) x(big,:),X(TRN),'UniformOutput',false); [mL,sL,pL] = stats(trL); stL = bounds(trL,mL,sL); clear trL
U = cell(2,31); Sg = cell(1,31); for i = [TRN HO], U{1,i} = (X{i}(big,:)-mL)./sL; U{2,i} = (X{i}-m1)./s1; Sg{i} = U{2,i}(small,:); end
org = cell(1,31); for i = HO, org{i} = 51:20:size(X{i},2)-H; end
i0 = min(1001,size(U{1,1},2));
EtrL = mean(cell2mat(cellfun(@(x) sum(x(big,:).^2,1),X(TRN),'UniformOutput',false))); EtrS = mean(cell2mat(cellfun(@(x) sum(x(small,:).^2,1),X(TRN),'UniformOutput',false)));
Xb = cellfun(@(x) subRows(x,big),X,'UniformOutput',false);
to200 = @(Y) ((m1(big)+s1(big).*Y(big,:,:))-mL)./sL;
%% 3. Refit the tuned rank-1000 and rank-200 models (training runs only); both must reproduce Code 150's hold-out scores
Mr = {cell(1,NS),cell(1,NS)}; tfit = zeros(2,NS); peak = 0; Yh = {cell(1,31),cell(1,31)}; specs = {{U(1,:),pL,stL,Xb,mL,sL,200},{U(2,:),p1,st1,X,m1,s1,1000}};
for a = 1:2
    [Ua,pa,sta,Xa,ma,sa,r] = specs{a}{:}; for i = HO, Yh{a}{i} = 0; end
    for q = 1:NS
        rf = rfMakeT(c(a).type,c(a).scale,c(a).N,r,pa,q); tic; K = rfFitR(Ua(TRN),rf,r,c(a).lam); tfit(a,q) = toc; peak = max(peak,memUsed());
        Mr{a}{q} = struct('K',K{1},'rf',rf); for i = HO, Yh{a}{i} = Yh{a}{i}+rfFore(K{1},rf,Ua{i}(:,org{i}),20,sta)/NS; end; clear K
    end
    qa = hoQ(Yh{a},Xa,FE,ma,sa,HO,org,20); fprintf('rank %d refitted: hold-out Q20 %.4f (Code 150: %.4f) (%.0f s)\n',r,qa,c(a).q,toc(T0));
    if ~DRY, assert(abs(qa-c(a).q) <= 1e-9*c(a).q,'rank %d refit does not reproduce Code 150',r); end
end
Yl = cell(1,31); for i = HO, Yl{i} = to200(Yh{2}{i}); end
U1fr = [U{2,1}(:,i0) squeeze(rfFore(Mr{2}{1}.K,Mr{2}{1}.rf,U{2,1}(:,i0),nfr,st1))]; Ufr = to200(U1fr);
Ufr2 = [U{1,1}(:,i0) squeeze(rfFore(Mr{1}{1}.K,Mr{1}{1}.rf,U{1,1}(:,i0),nfr,stL))];
%% 4. Small part, driven by the rank-1000 forecast, re-tuned by Code 150's rule
extS = {@(v,dr) extInt(v,dr,1,dCap), @(v,dr) extPow2Lim(v,dr,NsLo,NsCap), @(v,dr) extPow2(v,dr,phS0,maxExt)};
ev = @(v) cached(Cm,sprintf('S|%s',keyOf(v)),@() lamExtend(@(l) smallEval(v,l,Sg,U(1,:),Yl,Ufr,TRN,HO,org,pL,i0),lamS,lamSc),sf);
[gS,RS] = gridSearch({dS0,NsS0,phS0},extS,ev); [qS,vS,lbS] = bestCombo(gS,RS); sS = RS(keyOf(vS)); assert(isfinite(qS),'small part: no finite setting');
ch = struct('d',vS(1),'Ns',vS(2),'ph',vS(3),'lam',lbS,'q',qS,'g',{gS});
logs = {sprintf('small part (driven by rank 1000): d %s, N_s %s, scale %s -> d = %d, N_s = %d, scale %g, ridge %g, hold-out error %.4f%s%s%s%s', ...
    mat2str(gS{1}),mat2str(gS{2}),mat2str(gS{3}),vS,lbS,qS,edgeTxt(vS(1),gS{1},'d'),edgeTxt(vS(2),gS{2},'N_s'),edgeTxt(vS(3),gS{3},'scale'),edgeTxt(lbS,sS.lam,'ridge'))};
fprintf('%s (%.0f s)\n',logs{end},toc(T0));
save(fullfile(out,'choices_153.mat'),'ch','logs','c','-v7'); fprintf('all choices fixed and saved (%.0f s)\n',toc(T0));
phi = rfMakeT("cos",ch.ph,ch.Ns,200,pL,1); tic; [Ksm,Sig] = smallFit(Sg,U(1,:),TRN,ch.d,ch.lam,phi); tfS = toc; Ch = chol(Sig+1e-10*eye(800),'lower');
phi2 = rfMakeT("cos",c(3).ph,c(3).Ns,200,pL,1); [Ksm2,Sig2] = smallFit(Sg,U(1,:),TRN,c(3).d,c(3).lam,phi2); Ch2 = chol(Sig2+1e-10*eye(800),'lower');
a1 = arFit(Sg,TRN); peak = max(peak,memUsed());
%% 5. Sealed test: read run 31 once (dry run: runs 6-7)
if ~DRY, fid = fopen(flagF,'w'); fprintf(fid,'run 31 read by Code 153 at %s\n',char(datetime('now'))); fclose(fid); end
Y1 = cell(1,31); Y2 = Y1; Ys = Y1; Ys2 = Y1; tp = zeros(20,3);
for i = TE
    [X{i},FE{i}] = projRun(root,i,[],bases{2},dop,batch,Inf); U{1,i} = (X{i}(big,:)-mL)./sL; U{2,i} = (X{i}-m1)./s1; Sg{i} = U{2,i}(small,:); org{i} = 51:20:size(X{i},2)-H;
    Y1{i} = 0; Y2{i} = 0; for q = 1:NS, Y1{i} = Y1{i}+rfFore(Mr{2}{q}.K,Mr{2}{q}.rf,U{2,i}(:,org{i}),H,st1)/NS; Y2{i} = Y2{i}+rfFore(Mr{1}{q}.K,Mr{1}{q}.rf,U{1,i}(:,org{i}),H,stL)/NS; end
    Ys{i} = smallFore(Ksm,Sg{i},U{1,i},to200(Y1{i}),org{i},H,ch.d,phi); Ys2{i} = smallFore(Ksm2,Sg{i},U{1,i},Y2{i},org{i},H,c(3).d,phi2);
    if i == TE(1)
        oo = org{i}(round(linspace(1,numel(org{i}),20)));
        for j = 1:20
            tic; y1 = 0; for q = 1:NS, y1 = y1+rfFore(Mr{2}{q}.K,Mr{2}{q}.rf,U{2,i}(:,oo(j)),20,st1)/NS; end; tp(j,1) = toc;
            tic; smallFore(Ksm,Sg{i},U{1,i},to200(y1),oo(j),20,ch.d,phi); tp(j,2) = tp(j,1)+toc;
            tic; y2 = 0; for q = 1:NS, y2 = y2+rfFore(Mr{1}{q}.K,Mr{1}{q}.rf,U{1,i}(:,oo(j)),20,stL)/NS; end; smallFore(Ksm2,Sg{i},U{1,i},y2,oo(j),20,c(3).d,phi2); tp(j,3) = toc;
        end
    end
    fprintf('test run %d projected and forecast (%d saves, %d origins) (%.0f s)\n',i,size(X{i},2),numel(org{i}),toc(T0));
end
%% 6. Scores and decisions
mn = ["rank 1000","two-scale on rank 1000","two-scale on rank 200","persistence","climatology"]; R = struct();
for i = TE
    no = numel(org{i}); E = zeros(H,no,5); eb = zeros(H,no,3); nb = zeros(H,no); es = zeros(H,no,5); fe = nb;
    for j = 1:no
        o = org{i}(j); T = X{i}(:,o+(1:H)); fe(:,j) = FE{i}(o+(1:H))'; pe2 = max(fe(:,j)-sum(T.^2,1)',0); nb(:,j) = sum(T(big,:).^2,1)';
        F1 = m1+s1.*Y1{i}(:,:,j); Fs = m1(small)+s1(small).*Ys{i}(:,:,j); Fb2 = mL+sL.*Y2{i}(:,:,j); Fs2 = m1(small)+s1(small).*Ys2{i}(:,:,j);
        Fp = repmat(X{i}(:,o),1,H); Fc = repmat(m1,1,H); Far = m1(small)+s1(small).*((a1.^(1:H)).*Sg{i}(:,o));
        dB1 = sum((F1(big,:)-T(big,:)).^2,1)'; dB2 = sum((Fb2-T(big,:)).^2,1)';
        dS1 = sum((F1(small,:)-T(small,:)).^2,1)'; dS = sum((Fs-T(small,:)).^2,1)'; dS2 = sum((Fs2-T(small,:)).^2,1)';
        E(:,j,1) = dB1+dS1+pe2; E(:,j,2) = dB1+dS+pe2; E(:,j,3) = dB2+dS2+pe2; E(:,j,4) = sum((Fp-T).^2,1)'+pe2; E(:,j,5) = sum((Fc-T).^2,1)'+pe2;
        eb(:,j,1) = dB1; eb(:,j,2) = dB1; eb(:,j,3) = dB2;
        es(:,j,1) = dS1; es(:,j,2) = dS; es(:,j,3) = dS2; es(:,j,4) = sum((Far-T(small,:)).^2,1)'; es(:,j,5) = sum((Fc(small,:)-T(small,:)).^2,1)';
    end
    for f = ["Q2","Q5","Q20","Q40"], hh = str2double(extractAfter(f,1)); for a = 1:5, R(i).(f)(a,:) = sqrt(sum(E(1:hh,:,a),1)./sum(fe(1:hh,:),1)); end, end
    R(i).eb = eb; R(i).nb = nb; R(i).es = es;
end
P = @(f,a) cell2mat(arrayfun(@(i) R(i).(f)(a,:),TE,'UniformOutput',false));
ES = cell2mat(arrayfun(@(i) R(i).es,TE,'UniformOutput',false)); EB = cell2mat(arrayfun(@(i) R(i).eb,TE,'UniformOutput',false)); NB = sum(cell2mat(arrayfun(@(i) R(i).nb,TE,'UniformOutput',false)),2)';
g1 = bootGain(P('Q20',2),P('Q20',1)); p1a = g1(3) < 0.01;
hf = nfr/2+2:nfr+1; rng(1); Sfr = smallRun(Ksm,Sg{1}(:,i0-ch.d+1:i0),Ufr,ch.d,phi,Ch);
eS = mean(sum((m1(small)+s1(small).*Sfr(:,hf)).^2,1))/EtrS; acT = [acMean(Sg(TRN),1) acMean(Sg(TRN),5)]; acM = [acMean({Sfr(:,hf)},1) acMean({Sfr(:,hf)},5)];
p1b = eS >= 0.8 && eS <= 1.2 && all(abs(acM-acT) <= 0.1);
g2 = bootGain(P('Q20',2),P('Q20',3)); v2 = three(g2,"two-scale on rank 1000 better","two-scale on rank 200 better");
rng(1); Sfr2 = smallRun(Ksm2,Sg{1}(:,i0-c(3).d+1:i0),Ufr2,c(3).d,phi2,Ch2); eS2 = mean(sum((m1(small)+s1(small).*Sfr2(:,hf)).^2,1))/EtrS;
fprintf('\nHold-out choices:\n'); fprintf('  %s\n',logs{:});
fprintf('Decision 1a (two-scale on rank 1000: Q20 not worse than rank 1000 by more than 1%%): %+.1f%% [%+.1f, %+.1f] -> %s\n',100*g1,pf(p1a));
fprintf('Decision 1b (free run: small-scale energy ratio %.3f; lag-1/lag-5 autocorrelation %.3f/%.3f vs training %.3f/%.3f) -> %s\n',eS,acM,acT,pf(p1b));
fprintf('Decision 2 (Q20, two-scale on rank 1000 vs two-scale on rank 200): %+.1f%% [%+.1f, %+.1f] -> %s\n',100*g2,v2);
fprintf('\n%-24s %7s %7s %7s %7s\n','model','Q2','Q5','Q20','Q40');
for a = 1:5, fprintf('%-24s %7.4f %7.4f %7.4f %7.4f\n',mn(a),rms(P('Q2',a)),rms(P('Q5',a)),rms(P('Q20',a)),rms(P('Q40',a))); end
for f = ["Q2","Q5","Q40"], gf = bootGain(P(f,2),P(f,1)); fprintf('%s, two-scale on rank 1000 vs rank 1000: %+.1f%% [%+.1f, %+.1f]\n',f,100*gf); end
hs = [1 2 5 10 20 40]; cl = sum(ES(:,:,5),2)';
for a = [1 3], fprintf('large-scale error, %-24s at h = %s: %s\n',mn(a),mat2str(hs),mat2str(sqrt(sum(EB(hs,:,a),2)'./NB(hs)),3)); end
sn = ["rank 1000","two-scale on rank 1000","two-scale on rank 200","AR(1)"];
for a = 1:4, fprintf('small-scale skill vs climatology, %-24s at h = %s: %s\n',sn(a),mat2str(hs),mat2str(1-sum(ES(hs,:,a),2)'./cl(hs),3)); end
Xf1 = m1+s1.*U1fr(:,hf);
fprintf('free-run energy ratio (large/small): rank 1000 %.3f/%.3f, two-scale on rank 1000 %.3f/%.3f, two-scale on rank 200 %.3f/%.3f\n',mean(sum(Xf1(big,:).^2,1))/EtrL,mean(sum(Xf1(small,:).^2,1))/EtrS, ...
    mean(sum(Xf1(big,:).^2,1))/EtrL,eS,mean(sum((mL+sL.*Ufr2(:,hf)).^2,1))/EtrL,eS2);
fprintf('cost: rank 1000 fit %.1f s/seed, rank 200 fit %.1f s/seed (%d seeds), small part fit %.1f s; one 20-save forecast (whole model): rank 1000 %.1f ms, two-scale on rank 1000 %.1f ms, two-scale on rank 200 %.1f ms; peak MATLAB memory %.1f GB\n', ...
    mean(tfit(2,:)),mean(tfit(1,:)),NS,tfS,1e3*median(tp),peak);
for i = TE, fprintf('run %d: %d origins\n',i,numel(org{i})); end
if DRY, nmf = 'long_153_dry_results.mat'; else, nmf = 'long_153_results.mat'; end
save(fullfile(out,nmf),'R','ch','logs','g1','p1a','p1b','eS','acM','acT','g2','v2','eS2','tfit','tfS','tp','peak','-v7'); fprintf('Code 153 finished (%.0f s).\n',toc(T0));

% ============================================================== helpers shared with Code 150 (copied unchanged)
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

