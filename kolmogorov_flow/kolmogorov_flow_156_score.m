% Code 156 scoring: the Sol diffusion model's test forecasts on sealed run 34 against Code 150's tuned rank-1000 and
% two-scale models, with the same full-field error (PROTOCOL_156_diffusion_sol.md). Needs long_156/test34/ (scores.json,
% ensemble_mean.npy from forecast.py) and long_156/kf128_test34.h5. Dry run (C156_DRY=1): stand-in comparators, runs
% 6-7 and the files in long_156_dry.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
DRY = strcmp(getenv('C156_DRY'),'1'); dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_156'); if DRY, out = fullfile(root,'long_156_dry'); end
assert(DRY || ~isfile(fullfile(out,'long_156_results.mat')),'Code 156 has already been scored.');
assert(DRY || isfile(fullfile(out,'frozen_156.txt')),'the diffusion model is not frozen yet');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg'); steps = L.steps; holdout = 1000;
TRN = [1 2 10 11 12 13 14 15]; HO = [8 9]; TE = 34; NS = 5; maxTr = Inf; ng = 128; sc = (256/ng)^2;
if DRY
    TE = 7; NS = 2; maxTr = 600;
    c = struct('type',{"cos","cos"},'scale',{0.25,0.25},'N',{300,300},'lam',{1e-7,1e-7},'q',{NaN,NaN}); c(3).d = 3; c(3).Ns = 200; c(3).ph = 0.25; c(3).lam = 1e-2; c(3).q = NaN;
else
    S150 = load(fullfile(root,'long_150','choices_150.mat'),'ch'); c = S150.ch;
end
H = 40; k = 256; nq = k/2+1; fw = 2*ones(nq,1); fw([1 end]) = 1; batch = 50; T0 = tic; rks = [200 1000];
%% 1. Basis (as Codes 135-150)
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
%% 2. Training and hold-out projections; refit the comparators (each must reproduce its Code 150 hold-out score)
X = cell(1,34); FE = cell(1,34);
for i = [TRN HO], [X{i},FE{i}] = projRun(root,i,steps,bases{2},dop,batch,maxTr); end
[m1,s1,p1] = stats(X(TRN)); st1 = bounds(X(TRN),m1,s1);
trL = cellfun(@(x) x(big,:),X(TRN),'UniformOutput',false); [mL,sL,pL] = stats(trL); stL = bounds(trL,mL,sL); clear trL
U = cell(2,34); Sg = cell(1,34); for i = [TRN HO], U{1,i} = (X{i}(big,:)-mL)./sL; U{2,i} = (X{i}-m1)./s1; Sg{i} = U{2,i}(small,:); end
org = cell(1,34); for i = HO, org{i} = 51:20:size(X{i},2)-H; end
Xb = cellfun(@(x) subRows(x,big),X,'UniformOutput',false);
Mr = {cell(1,NS),cell(1,NS)}; tfit = zeros(2,NS); specs = {{U(1,:),pL,stL,Xb,mL,sL,200},{U(2,:),p1,st1,X,m1,s1,1000}};
for a = 1:2
    [Ua,pa,sta,Xa,ma,sa,r] = specs{a}{:}; Yh = cell(1,34); for i = HO, Yh{i} = 0; end
    for q = 1:NS
        rf = rfMakeT(c(a).type,c(a).scale,c(a).N,r,pa,q); tic; K = rfFitR(Ua(TRN),rf,r,c(a).lam); tfit(a,q) = toc;
        Mr{a}{q} = struct('K',K{1},'rf',rf); for i = HO, Yh{i} = Yh{i}+rfFore(K{1},rf,Ua{i}(:,org{i}),20,sta)/NS; end; clear K
    end
    qa = hoQ(Yh,Xa,FE,ma,sa,HO,org,20); fprintf('rank %d refitted: hold-out Q20 %.4f (Code 150: %.4f) (%.0f s)\n',r,qa,c(a).q,toc(T0));
    if ~DRY, assert(abs(qa-c(a).q) <= 1e-9*c(a).q,'rank %d refit does not reproduce Code 150',r); end
end
phi = rfMakeT("cos",c(3).ph,c(3).Ns,200,pL,1); Ksm = smallFit(Sg,U(1,:),TRN,c(3).d,c(3).lam,phi);
%% 3. Test run: comparators' forecasts, the diffusion forecasts from Sol, and a check of Sol's scores
i = TE; [X{i},FE{i}] = projRun(root,i,[],bases{2},dop,batch,Inf); U{1,i} = (X{i}(big,:)-mL)./sL; U{2,i} = (X{i}-m1)./s1; Sg{i} = U{2,i}(small,:); org{i} = 51:20:size(X{i},2)-H;
Y1 = 0; Y2 = 0; for q = 1:NS, Y1 = Y1+rfFore(Mr{2}{q}.K,Mr{2}{q}.rf,U{2,i}(:,org{i}),H,st1)/NS; Y2 = Y2+rfFore(Mr{1}{q}.K,Mr{1}{q}.rf,U{1,i}(:,org{i}),H,stL)/NS; end
Ys = smallFore(Ksm,Sg{i},U{1,i},Y2,org{i},H,c(3).d,phi);
td = fullfile(out,'test34'); if DRY && ~isfile(fullfile(td,'scores.json')), dryStandIn(td,fullfile(out,sprintf('kf128_test%d.h5',TE)),TE,org{i},H,sc); end
J = jsondecode(fileread(fullfile(td,'scores.json'))); jobs = J.jobs; assert(size(jobs,1) == numel(org{i}) && all(jobs(:,2)+1 == org{i}(:)),'Sol origins differ from the MATLAB origins');
hh = min(H,size(J.energy_score,2)); Fm = readNpy(fullfile(td,'ensemble_mean.npy')); Vt = h5read(fullfile(out,sprintf('kf128_test%d.h5',TE)),sprintf('/run_%d/V',TE));
fe5 = h5read(fullfile(out,sprintf('kf128_test%d.h5',TE)),sprintf('/run_%d/FE',TE)); assert(max(abs(fe5(:)'-FE{i})) <= 1e-9*max(FE{i}),'exported energies differ from the run');
%% 4. Scores and decision
no = numel(org{i}); E = zeros(hh,no,5); eb = zeros(hh,no,3); nb = zeros(hh,no); fe = nb;
for j = 1:no
    o = org{i}(j); T = X{i}(:,o+(1:hh)); fe(:,j) = FE{i}(o+(1:hh))'; pe2 = max(fe(:,j)-sum(T.^2,1)',0); nb(:,j) = sum(T(big,:).^2,1)';
    Fv = double(Fm(:,:,:,1:hh,j)); Tv = double(Vt(:,:,:,o+(1:hh)));
    E(:,j,1) = sc*squeeze(sum((Fv-Tv).^2,[1 2 3]))+fe(:,j)-sc*squeeze(sum(Tv.^2,[1 2 3]));
    Fp = projectQ(upsample(Fv,k),bases{2}); eb(:,j,1) = sum((Fp(big,:)-T(big,:)).^2,1)';
    F1 = m1+s1.*Y1(:,1:hh,j); Fb2 = mL+sL.*Y2(:,1:hh,j); Fs2 = m1(small)+s1(small).*Ys(:,1:hh,j);
    E(:,j,2) = sum((F1-T).^2,1)'+pe2; E(:,j,3) = sum((Fb2-T(big,:)).^2,1)'+sum((Fs2-T(small,:)).^2,1)'+pe2;
    E(:,j,4) = sum((repmat(X{i}(:,o),1,hh)-T).^2,1)'+pe2; E(:,j,5) = sum((repmat(m1,1,hh)-T).^2,1)'+pe2;
    eb(:,j,2) = sum((F1(big,:)-T(big,:)).^2,1)'; eb(:,j,3) = sum((Fb2-T(big,:)).^2,1)';
end
hs = [2 5 20 40]; hs = hs(hs <= hh); Qs = struct();
for h = hs, f = sprintf('Q%d',h); for a = 1:5, Qs.(f)(a,:) = sqrt(sum(E(1:h,:,a),1)./sum(fe(1:h,:),1)); end, end
fq = sprintf('Q%d',hs(end)); qPy = J.Q.(sprintf('x%d',hs(end))); dq = max(abs(Qs.(fq)(1,:)-qPy(:)')./qPy(:)'); fprintf('Sol vs MATLAB %s per origin: largest relative difference %.2e\n',fq,dq); assert(dq < 1e-4,'Sol scores disagree with the MATLAB scores');
assert(hh >= 20,'the Sol forecasts must reach 20 saves'); g = bootGain(Qs.Q20(1,:),Qs.Q20(2,:)); v = three(g,"diffusion model better","rank-1000 model better");
mn = ["diffusion (ensemble mean)","rank 1000","two-scale (rank 200)","persistence","climatology"];
fprintf('Decision (Q20, diffusion ensemble mean vs tuned rank 1000): %+.1f%% [%+.1f, %+.1f] -> %s\n',100*g,v);
fprintf('\n%-26s','model'); fprintf(' %7s',string(fieldnames(Qs))); fprintf('\n');
for a = 1:5, fprintf('%-26s',mn(a)); for h = hs, fprintf(' %7.4f',rms(Qs.(sprintf('Q%d',h))(a,:))); end, fprintf('\n'); end
hl = [1 2 5 10 20 40]; hl = hl(hl <= hh);
for a = 1:3, fprintf('large-scale error, %-26s at h = %s: %s\n',mn(a),mat2str(hl),mat2str(sqrt(sum(eb(hl,:,a),2)'./sum(nb(hl,:),2)'),3)); end
ESv = J.energy_score; SP = J.spread; ER = J.err_mean;
fprintf('diffusion ensemble (%d members): energy score / field norm at h = %s: %s; spread/skill: %s\n',J.members,mat2str(hl),mat2str(mean(ESv(:,hl),1)./mean(sqrt(fe(hl,:)'),1),3),mat2str(sqrt(mean(SP(:,hl),1)./mean(ER(:,hl),1)),3));
fprintf('cost: Sol sampling %.0f s for %d origins (%d members, %d steps); rank 1000 fit %.1f s/seed\n',J.seconds,no,J.members,J.steps,mean(tfit(2,:)));
if DRY, nmf = 'long_156_dry_results.mat'; else, nmf = 'long_156_results.mat'; end
save(fullfile(out,nmf),'Qs','E','g','v','tfit','-v7'); fprintf('Code 156 scoring finished (%.0f s).\n',toc(T0));

% ============================================================== helpers: Code 156
function dryStandIn(td,f5,TE,org,H,sc)
% dry run only: persistence at 128 x 128 written in forecast.py's output format, to test the reading and scoring path
if ~isfolder(td), mkdir(td); end; V = h5read(f5,sprintf('/run_%d/V',TE)); fe = h5read(f5,sprintf('/run_%d/FE',TE)); no = numel(org);
A = zeros(128,128,2,H,no,'single'); Q40 = zeros(1,no);
for j = 1:no, o = org(j); A(:,:,:,:,j) = repmat(V(:,:,:,o),1,1,1,H); T = double(V(:,:,:,o+(1:H))); P = double(V(:,:,:,o));
    e = sc*squeeze(sum((P-T).^2,[1 2 3]))+fe(o+(1:H))'-sc*squeeze(sum(T.^2,[1 2 3])); Q40(j) = sqrt(sum(e)/sum(fe(o+(1:H)))); end
writeNpy(fullfile(td,'ensemble_mean.npy'),A);
J = struct('split',"test",'steps',50,'members',16,'jobs',[TE*ones(no,1) org(:)-1],'Q',struct('x40',Q40),'energy_score',zeros(no,H),'spread',ones(no,H),'err_mean',ones(no,H),'seconds',0);
txt = strrep(jsonencode(J),'"x40"','"40"'); fid = fopen(fullfile(td,'scores.json'),'w'); fprintf(fid,'%s',txt); fclose(fid);
end
function writeNpy(file,A)
shp = fliplr(size(A)); hd = sprintf('{''descr'': ''<f4'', ''fortran_order'': False, ''shape'': (%s), }',strjoin(string(shp),', '));
pad = 64-mod(10+numel(hd)+1,64); hd = [hd repmat(' ',1,pad) newline]; fid = fopen(file,'w','ieee-le');
fwrite(fid,uint8([147 double('NUMPY') 1 0]),'uint8'); fwrite(fid,numel(hd),'uint16'); fwrite(fid,uint8(hd),'uint8'); fwrite(fid,A,'single'); fclose(fid);
end
function A = readNpy(file)
fid = fopen(file,'r','ieee-le'); magic = fread(fid,6,'uint8=>char')'; assert(strcmp(magic(2:6),'NUMPY'),'not an .npy file');
ver = fread(fid,2,'uint8'); if ver(1) == 1, hl = fread(fid,1,'uint16'); else, hl = fread(fid,1,'uint32'); end
hdr = fread(fid,hl,'uint8=>char')'; assert(contains(hdr,'<f4') && contains(hdr,'False'),'expected little-endian float32 in C order');
tok = regexp(hdr,'\((.*?)\)','tokens','once'); shp = str2num(regexprep(tok{1},',\s*$','')); %#ok<ST2NM>
A = fread(fid,prod(shp),'single=>single'); fclose(fid); A = reshape(A,fliplr(shp));
end
function Q = upsample(V,k)
ng = size(V,1); n = size(V,4); F = fft2(double(V)); h = ng/2-1; kk = [1:h+1, ng-h+1:ng]; keep = [1:h+1, k-h+1:k];
G = zeros(k,k,2,n); G(keep,keep,:,:) = F(kk,kk,:,:); Q = reshape(real(ifft2(G))*(k/ng)^2,[],n);
end
% ============================================================== helpers shared with Code 150 (copied unchanged)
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

