% Code 149 (visualization only, no decision): vorticity animations of the final data-driven models, forecast from one
% start on development run 3 (not a test run). Each model is refitted exactly as scored (same data, settings, seeds).
% Outputs in userpath/animations/code149: one movie per model, each model next to the truth, and all together.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
DRY = strcmp(getenv('C149_DRY'),'1'); dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(userpath,'animations','code149'); if DRY, out = fullfile(userpath,'animations','code149_dry'); end; if ~isfolder(out), mkdir(out); end
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg'); steps = L.steps; holdout = 1000;
TRN = [1 2 10 11 12 13 14 15]; NS = 5; NL = 20000; Nsm = 2000; ND = 50; maxTr = Inf; RUN = 3; O = 2011; Hv = 100; fps = 10;
if DRY, NS = 2; NL = 600; Nsm = 200; ND = 10; maxTr = 600; Hv = 12; fprintf('DRY RUN: tiny settings, short training, 12 frames\n'); end
H = 40; k = 256; nq = k/2+1; fw = 2*ones(nq,1); fw([1 end]) = 1; batch = 50; T0 = tic; lamL = 1e-7; BETA = 1; CLIP = true; dtS = 0.2; nsub = 10; lams = [1e-6 1e-4 1e-2]; types = ["cos","relu","tanh","quad"];
%% 1. Basis (as Code 135, with Code 71's stored rank-200 vectors first in each block)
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
c2 = bases{1}.counts; small = [];
for t = 1:numel(bases{2}.blocks), b = bases{2}.blocks{t}; extra = (c2(b.f)+1):b.m; if b.real_mode, small = [small b.rows(extra)]; else, small = [small b.rows(extra) b.rows(b.m+extra)]; end, end %#ok<AGROW>
big = bigRows(bases); assert(numel(small) == 800 && numel(big) == 200); fprintf('bases built (%.0f s)\n',toc(T0));
blkOf = zeros(1000,1); kxOf = zeros(1000,1); for t = 1:numel(bases{2}.blocks), b = bases{2}.blocks{t}; blkOf(b.rows) = t; kxOf(b.rows) = b.f-1; end
%% 2. Training data and the start state
X = cell(1,15); for i = TRN, X{i} = projRun(root,i,steps,bases{2},dop,batch,maxTr); fprintf('run %d projected (%.0f s)\n',i,toc(T0)); end
s3 = steps{RUN}; x0 = projectQ(readQ(root,RUN,s3(O),dop),bases{2}); xm1 = projectQ(readQ(root,RUN,s3(O-1),dop),bases{2}); xm2 = projectQ(readQ(root,RUN,s3(O-2),dop),bases{2});
Wt = zeros(256,256,Hv+1); for h = 0:Hv, st = diablo_restart('read',fullfile(root,sprintf('long_run_%d',RUN),sprintf('diablo.saved.%07d',s3(O+h)))); Wt(:,:,h+1) = diablo_transform('inverse',st.omega,dop); end
trL = cellfun(@(x) x(big,:),X(TRN),'UniformOutput',false); trS = cellfun(@(x) x(small,:),X(TRN),'UniformOutput',false);
[mL,sL,pL] = stats(trL); stL = bounds(trL,mL,sL); [mS,sS] = stats(trS); UL = cellfun(@(x) (x-mL)./sL,trL,'UniformOutput',false); clear trL trS
names = {}; traj = {};
%% 3. Tuned rank 200 (Codes 138/139)
Y = 0; for q = 1:NS, rf = rfMakeT("cos",NL,pL,q); [G,Am] = rfGram(UL,rf); Mq = rfSolve(G,Am,lamL,rf,200); clear G Am; Y = Y+rfBatch(Mq,(x0(big)-mL)./sL,Hv,BETA,CLIP,stL)/NS; clear Mq; end
YL200 = squeeze(Y); x = zeros(1000,Hv); x(big,:) = mL+sL.*YL200; names{end+1} = 'Rank 200 (tuned)'; traj{end+1} = x; fprintf('rank 200 done (%.0f s)\n',toc(T0));
%% 4. Tuned rank 1000 (Code 135 choices)
[m1,s1,p1] = stats(X(TRN)); st1 = bounds(X(TRN),m1,s1); Z1 = cellfun(@(x) (x-m1)./s1,X(TRN),'UniformOutput',false);
Y = 0; for q = 1:NS, rf = rfMake(0.25,NL,1:1000,p1,q); [G,Am] = rfGram(Z1,rf); Mq = rfSolve(G,Am,lamL,rf,1000); clear G Am; Y = Y+rfBatch(Mq,(x0-m1)./s1,Hv,BETA,CLIP,st1)/NS; clear Mq; end
clear Z1; names{end+1} = 'Rank 1000 (tuned)'; traj{end+1} = m1+s1.*squeeze(Y); fprintf('rank 1000 done (%.0f s)\n',toc(T0));
%% 5. Two-scale final model (Code 147 choices; skipped if Code 147 has not run)
c147 = fullfile(userpath,'drive_mirror','long_147','choices_147.mat');
if isfile(c147) || DRY
    if DRY, tyb = 1; best = struct('d',1,'lam',1e-2); else, C = load(c147,'tyb','best'); tyb = C.tyb; best = C.best; end
    if tyb > 1, Y = 0; for q = 1:NS, rf = rfMakeT(types(tyb),NL,pL,q); [G,Am] = rfGram(UL,rf); Mq = rfSolve(G,Am,lamL,rf,200); clear G Am; Y = Y+rfBatch(Mq,(x0(big)-mL)./sL,Hv,BETA,CLIP,stL)/NS; clear Mq; end; YL = squeeze(Y); else, YL = YL200; end
    Sg = cellfun(@(x) (x(small,:)-mS)./sS,X(TRN),'UniformOutput',false); phi = rfMake(0.25,Nsm,1:200,pL,1);
    Ksm = smallFit(Sg,UL,1:numel(TRN),best.d,best.lam,phi); clear Sg
    S0 = ([xm2(small) xm1(small) x0(small)]-mS)./sS; Ys = smallFore(Ksm,S0,[zeros(200,2) (x0(big)-mL)./sL],reshape(YL,200,Hv,1),3,Hv,best.d,phi);
    x = zeros(1000,Hv); x(big,:) = mL+sL.*YL; x(small,:) = mS+sS.*squeeze(Ys); names{end+1} = 'Two-scale (Code 147)'; traj{end+1} = x; fprintf('two-scale done (%.0f s)\n',toc(T0));
end
%% 6. Quadratic triad model (Code 148 choices; skipped if Code 148 has not run)
c148 = fullfile(userpath,'drive_mirror','long_148','choices_148.mat');
if isfile(c148) || DRY
    [m,s] = stats(X(TRN)); stZ = bounds(X(TRN),m,s); Zq = cellfun(@(x) (x-m)./s,X(TRN),'UniformOutput',false);
    if DRY, tg = 1; il = 3; [~,ord] = sort(s.^2,'descend'); Dset = ord(1:ND); else, C = load(c148,'tg','il','Dset'); tg = C.tg; il = C.il; Dset = C.Dset; end
    St = quadStructure(blkOf,kxOf,Dset); [G,A] = quadGram(Zq,St,tg,dtS); MQ = quadSolve(G,A,lams(il),St,tg); clear G A Zq
    Yq = quadFore(MQ,(x0-m)./s,Hv,dtS,nsub,stZ,St); names{end+1} = 'Quadratic triad (Code 148)'; traj{end+1} = m+s.*squeeze(Yq); fprintf('quadratic done (%.0f s)\n',toc(T0));
end
%% 7. Vorticity and movies
Wm = cell(size(traj)); for a = 1:numel(traj), Wm{a} = zeros(256,256,Hv+1); Wm{a}(:,:,1) = Wt(:,:,1);
    for h = 1:Hv, if all(isfinite(traj{a}(:,h))), Wm{a}(:,:,h+1) = vortOf(traj{a}(:,h),bases{2},dop); else, Wm{a}(:,:,h+1) = NaN; end, end, end
cl = prctile(abs(Wt(:)),99.5); cmap = [linspace(0.15,1,128)' linspace(0.25,1,128)' ones(128,1); ones(128,1) linspace(1,0.25,128)' linspace(1,0.15,128)'];
if ~isfolder(out), mkdir(out); end
lab = @(str) labelStrip(str,512); tl = @(h) sprintf('t = %.1f (%d saves ahead)',0.2*h,h);
render = @(W,h) repelem(ind2rgb(colorIndex(W(:,:,h+1),cl),cmap),2,2,1);
slug = @(n) lower(regexprep(regexprep(n,'[()]',''),'[^A-Za-z0-9]+','_'));
movies = [{'truth'}, cellfun(slug,names,'UniformOutput',false)]; panels = [{'Truth (DIABLO)'}, names]; Wall = [{Wt}, Wm];
for a = 1:numel(Wall), writeMovie(fullfile(out,[movies{a} '.mp4']),fps,Hv,@(h) [lab(panels{a}); render(Wall{a},h); lab(tl(h))]); end
for a = 2:numel(Wall), writeMovie(fullfile(out,['truth_vs_' movies{a} '.mp4']),fps,Hv,@(h) [[lab(panels{1}) lab(panels{a})]; [render(Wall{1},h) render(Wall{a},h)]; [lab(tl(h)) lab('')]]); end
nA = numel(Wall); nc = 3; nr = ceil(nA/nc); blank = ones(512+2*40,512,3);
writeMovie(fullfile(out,'all_models.mp4'),fps,Hv,@(h) gridFrame(Wall,panels,h,render,lab,tl,nr,nc,blank));
fprintf('movies written to %s: %s\n',out,strjoin([movies, strcat('truth_vs_',movies(2:end)), {'all_models'}],', ')); fprintf('Code 149 finished (%.0f s).\n',toc(T0));

% ============================================================== movie helpers
function W = vortOf(x,bas,op)
Qr = recon(x,bas); uh = diablo_transform('forward',Qr(:,:,1),op); wh = diablo_transform('forward',Qr(:,:,2),op); W = diablo_transform('inverse',op.dx.*wh-op.dz.*uh,op);
end
function k = colorIndex(W,cl), k = round(1+255*(min(max(W,-cl),cl)+cl)/(2*cl)); k(isnan(k)) = 128; end
function L = labelStrip(str,w)
persistent cache; if isempty(cache), cache = containers.Map(); end
key = sprintf('%d|%s',w,str); if isKey(cache,key), L = cache(key); return; end
L = ones(40,w,3);
if ~isempty(str)
    f = figure('Visible','off','Units','pixels','Position',[0 0 w 40],'Color','w'); ax = axes(f,'Position',[0 0 1 1]); axis(ax,'off');
    text(ax,0.5,0.5,str,'HorizontalAlignment','center','FontSize',14,'Units','normalized'); fr = getframe(f); close(f);
    c = double(fr.cdata)/255; L = c(round(linspace(1,size(c,1),40)),round(linspace(1,size(c,2),w)),:);
end
cache(key) = L;
end
function writeMovie(path,fps,Hv,frameFn)
vw = VideoWriter(path,'MPEG-4'); vw.FrameRate = fps; vw.Quality = 90; open(vw); c = onCleanup(@() close(vw));
for h = 0:Hv, f = frameFn(h); f(isnan(f)) = 0.5; writeVideo(vw,min(max(f,0),1)); end
end
function F = gridFrame(Wall,panels,h,render,lab,tl,nr,nc,blank)
rows = cell(nr,1);
for r = 1:nr
    rr = cell(1,nc);
    for c = 1:nc, a = (r-1)*nc+c; if a <= numel(Wall), rr{c} = [lab(panels{a}); render(Wall{a},h); lab(tl(h))]; else, rr{c} = blank; end, end
    rows{r} = cat(2,rr{:});
end
F = cat(1,rows{:});
end
function Qr = recon(x,bas)
F = zeros(256,256,2);
for t = 1:numel(bas.blocks)
    b = bas.blocks{t}; xb = x(b.rows); k = size(b.U,2);
    if b.real_mode, v = b.U*xb; else, v = b.U*((xb(1:k)+1i*xb(k+1:end))/sqrt(2)); end
    F(:,b.f,:) = reshape(v,256,1,2);
end
Qr = ifft(F*sqrt(256),[],2,'symmetric');
end
% ============================================================== helpers
function g = memUsed(), try, [u,~] = memory; g = u.MemUsedMATLAB/2^30; catch, g = NaN; end, end
function [best,clog] = choose(cand,best,clog,name,Sg,U,Yl,TRN,HO,org,phi,Ufr,i0)
q = inf(1,numel(cand));
for a = 1:numel(cand)
    c = cand{a}; K = smallFit(Sg,U,TRN,c.d,c.lam,phi);
    Sf = smallRun(K,Sg{1}(:,i0-c.d+1:i0),Ufr,c.d,phi,[]); if ~all(isfinite(Sf(:))) || mean(sum(Sf(:,end-99:end).^2,1)) > 100*800, fprintf('  %s: d = %d, ridge %g excluded (free run grows)\n',name,c.d,c.lam); continue; end
    num = 0; den = 0;
    for i = HO, Y = smallFore(K,Sg{i},U{i},Yl{i}(:,1:5,:),org{i},5,c.d,phi); for h = 1:5, T = Sg{i}(:,org{i}+h); num = num+sum((squeeze(Y(:,h,:))-T).^2,'all'); den = den+sum(T.^2,'all'); end, end
    q(a) = sqrt(num/den);
end
[~,a] = min(q); best = cand{a}; clog{end+1} = sprintf('%s: %s -> d = %d, ridge %g',name,mat2str(q,4),best.d,best.lam); fprintf('%s\n',clog{end});
end
function [K,Sig] = smallFit(Sg,U,TRN,d,lam,phi)
nz = 800*d+size(phi.W,1)+1; G = zeros(nz); A = zeros(800,nz);
for t = TRN, [Z,T] = smallDesign(Sg{t},U{t},d,phi); G = G+Z*Z'; A = A+T*Z'; end
K = A/(G+lam*mean(diag(G))*eye(nz));
if nargout > 1, Sig = 0; n = 0; for t = TRN, [Z,T] = smallDesign(Sg{t},U{t},d,phi); Rr = T-K*Z; Sig = Sig+Rr*Rr'; n = n+size(Rr,2); end, Sig = Sig/n; end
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
function s = arNoise(Sg,TRN,a), v = 0; n = 0; for t = TRN, r = Sg{t}(:,2:end)-a.*Sg{t}(:,1:end-1); v = v+sum(r.^2,2); n = n+size(r,2); end, s = sqrt(v/n); end
function c = acMean(Ss,lag)
num = 0; den = 0;
for q = 1:numel(Ss), Z = Ss{q}-mean(Ss{q},2); num = num+sum(Z(:,1+lag:end).*Z(:,1:end-lag),2); den = den+sum(Z(:,1:end-lag).^2,2); end
c = mean(num./den);
end
function [s,ci] = bootRatio(a,b)
s = 1-sum(a)/sum(b); no = numel(a); rng(1); nb = ceil(no/5); bt = zeros(10000,1);
for t = 1:10000, s0 = randi(no-4,nb,1); ix = reshape((s0+(0:4))',[],1); ix = ix(1:no); bt(t) = 1-sum(a(ix))/sum(b(ix)); end
ci = prctile(bt,[2.5 97.5]);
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
function Y = rfBatch(M,U,H,beta,clip,stb,org,H2,beta2)
if nargin > 6, U = U(:,org); H = H2; beta = beta2; end
r = M.r; K = M.K; rf = M.rf; no = size(U,2); Y = zeros(r,H,no); psi = [U; rfFeat(U,rf)];
for h = 1:H
    p = K*psi; u = p(1:r,:); if clip, u = min(max(u,stb.lo),stb.hi); end
    if beta == 1, psi = [u; rfFeat(u,rf)]; elseif beta == 0, psi = p; else, psi = (1-beta)*p+beta*[u; rfFeat(u,rf)]; end
    Y(:,h,:) = reshape(u,r,1,no);
end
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
function rf = rfMakeT(type,N,pre,seed)
if type == "cos", rf = rfMake(0.25,N,1:200,pre,seed); return; end
d = 200; rng(seed); rf.W = randn(N,d)/sqrt(d); rf.sel = 1:d; rf.pre = pre; rf.type = type;
if type == "quad", rf.C = randn(N,d)/sqrt(d); rf.b = zeros(N,1); else, rf.b = 2*rand(N,1)-1; end
end
function q = hoQ20(Y,X,FE,big,mL,sL,HO,org)
v = [];
for i = HO
    for j = 1:numel(org{i})
        o = org{i}(j); Xt = X{i}(big,o+(1:20)); Fc = mL+sL.*Y{i}(:,1:20,j); e = sum((Fc-Xt).^2,1); fe = FE{i}(o+(1:20)); pe = max(fe-sum(Xt.^2,1),0);
        v(end+1) = sqrt((sum(e)+sum(pe))/sum(fe)); %#ok<AGROW>
    end
end
q = sqrt(mean(v.^2));
end
function s = pf(b), if b, s = "PASS"; else, s = "FAIL"; end, end
function rf = rfMake(scale,N,sel,pre,seed), d = numel(sel); rng(seed); rf.W = scale*randn(N,d)/sqrt(d); rf.b = 2*pi*rand(N,1); rf.sel = sel; rf.pre = pre; rf.type = "cos"; end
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
% ============================================================== quadratic-model helpers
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
    if ~all(isfinite(z(:))), Y(:) = NaN; return; end   % diverged: reported as non-finite (clipping would hide NaN)
    z = min(max(z,stZ.lo),stZ.hi); Y(:,h,:) = reshape(z,[],1,no);
end
end
