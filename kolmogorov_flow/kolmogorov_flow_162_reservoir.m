% Code 162, reservoir computer: the echo state network of Codes 155 and 157c that is also given the carried fields of the local EDMD
% (PROTOCOL_162_same_physics.md). At every save the model's last two states are turned into 128 x 128 velocities, sol_162/carried162.m
% makes the six carried fields from them, and their changes from the present save go back to the rank-1000 POD coordinates: 6000 further
% inputs of the reservoir and of its readout, scaled like the state (unit variance, times the relative size in the reservoir's input).
% The rule is that of Codes 155 and 157c: step 1 (seed 1, 5000 nodes) radius x input scale x leak x ridge; step 2 (3 seeds) nodes x ridge,
% doubled up to the 480 GB memory cap; 5 seeds of the final setting. Runs, ridge range, warm-up, clipping and score are the same.
% Stages (C162_MODE): 'run' (inputs, steps 1 and 2; every evaluation is saved, so it can be stopped at any time), 'final' (one seed, C162_SEED),
% 'finish' (average of the 5 seeds). Sizes above C162_MAXN nodes are left to a job with more memory (need_cpu.txt). No test run is read here.
% Step 1 on CPU nodes, many small jobs side by side (step1_162.sbatch): 'inputs' (the carried fields of run C162_SEED), 'one' (one setting,
% C162_V, by the same function), 'plan' (lists the settings that step 1 still needs in todo_A.txt; an empty list means that step 1 is complete).
% Step 2 on CPU nodes (step2_162.sbatch): 'part' (one size, C162_V, and one seed, C162_SEED; the forecasts are saved in parts/ and 'run' averages them).
% Dry run (C162_DRY=1): a small rank and tiny reservoirs on a given coordinate file.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(fileparts(mfilename('fullpath')),'sol_162'));
DRY = strcmp(getenv('C162_DRY'),'1'); MODE = getenv('C162_MODE'); maxN = str2double(getenv('C162_MAXN')); if isnan(maxN), maxN = Inf; end
out = fullfile(root,'long_162','reservoir'); cf = fullfile(root,'long_157a','coords_157a.mat'); r = 1000;
if DRY, out = fullfile(root,'long_162','reservoir_dry'); cf = getenv('C162_COORDS'); r = str2double(getenv('C162_RANK')); end; if ~isfolder(out), mkdir(out); end
TRN = [1 2 10 11 12 13 14 15]; HO = [8 9]; NSr = 3; NS = 5; H = 40; wu = 50; memCap = 480e9; capH = 24; T0 = tic; gpu = canUseGPU();
lamR = lits(-12:-3); lamRc = [1e-15 10]; lamAll = lits(-15:1); Nr1 = 5000; NrB0 = [5000 10000 20000]; NrLo = 1000; NrMax = Inf;
rho0 = [0 0.5 0.8 1.1]; rhoMax = 1.5; sig0 = 10.^[-1 -0.5 0]; leak0 = [0.3 0.6 1]; maxExt = 2;
if DRY, Nr1 = 60; NrB0 = [60 120 240]; NrLo = 30; NrMax = 480; rho0 = [0 0.8]; sig0 = 10.^[-0.5 0]; leak0 = 1; NSr = 2; NS = 2; wu = 5; end
D = coordinates(cf,r,TRN,HO,H,wu); D.gpu = gpu; J = jsondecode(fileread(fullfile(root,'long_162','kf128_carried.json'))); if DRY, J.passes = 1; end
if strcmp(MODE,'inputs'), i = str2double(getenv('C162_SEED')); g = fullfile(out,'inputs'); if ~isfolder(g), mkdir(g); end; D.S = struct('passes',J.passes,'dm',[0 0],'ds',[1 1]); if gpu, D.V = gpuArray(D.V); end
    v = struct('P',carriedRun(D,i),'passes',J.passes); saveAtomic(fullfile(g,sprintf('run_%d.mat',i)),v); fprintf('carried fields of run %d: %d saves (%.0f s)\n',i,size(v.P,2),toc(T0)); return; end
D = withPhysics(D,fullfile(out,'inputs_162.mat'),J.passes); fprintf('inputs ready: %d state coordinates and %d of the carried fields, GPU %d (%.0f s)\n',r,6*r,gpu,toc(T0));
sf = fullfile(out,'state_162.mat'); if isfile(sf), S0 = load(sf,'Cs'); Cm = S0.Cs; fprintf('resuming: %d saved evaluations\n',Cm.Count); else, Cm = containers.Map(); end
for d = dir(fullfile(out,'evals','A_*.mat'))', L = load(fullfile(d.folder,d.name),'v'); if ~isKey(Cm,L.v.key), Cm(L.v.key) = L.v.res; end, end
chF = fullfile(out,'choice_162.mat'); needF = fullfile(out,'need_cpu.txt');
ext = {@(v,dr) extRho(v,dr,rhoMax), @(v,dr) extHalf(v,dr,sig0,maxExt), @(v,dr) extLeak(v,dr)};
switch MODE
case 'plan'
    todo = gridNeeds({rho0,sig0,leak0},ext,Cm); f = fullfile(out,'todo_A.txt'); fid = fopen([f '.tmp'],'w'); fprintf(fid,'%.17g,%.17g,%.17g\n',todo'); fclose(fid); movefile([f '.tmp'],f,'f');
    fprintf('step 1: %d settings done, %d to do\n',Cm.Count,size(todo,1));
case 'one'
    w = str2double(strsplit(getenv('C162_V'),',')); assert(numel(w) == 3 && all(isfinite(w))); key = sprintf('A|%s',keyOf(w)); g = fullfile(out,'evals'); if ~isfolder(g), mkdir(g); end
    if isKey(Cm,key), fprintf('%s is done\n',key); return; end; n = strrep(keyOf(w),',','_'); v = struct('key',key,'res',evalOne([Nr1 w],lamAll,lamR,lamRc,D,fullfile(g,sprintf('part_%s.mat',n)))); saveAtomic(fullfile(g,sprintf('A_%s.mat',n)),v);
case 'part'
    [g1,R1] = gridSearch({rho0,sig0,leak0},ext,@(v) Cm(sprintf('A|%s',keyOf(v)))); [~,v1] = bestCombo(g1,R1); nodes = str2double(getenv('C162_V')); q = str2double(getenv('C162_SEED'));
    assert(isfinite(nodes) && nodes <= maxN && any(q == 1:NSr)); [~,ok,tf] = seedPart([nodes v1],q,lamAll,D,out); fprintf('%d nodes, seed %d: %d ridge values, fit %.0f s, all %.0f s\n',nodes,q,nnz(ok),tf,toc(T0));
case 'run'
    [g1,R1] = gridSearch({rho0,sig0,leak0},ext,@(v) cached(Cm,sprintf('A|%s',keyOf(v)),@() evalOne([Nr1 v],lamAll,lamR,lamRc,D),sf)); [q1,v1,l1] = bestCombo(g1,R1); assert(isfinite(q1),'step 1: no finite setting');
    logs = {sprintf('step 1 (seed 1, %d nodes): rho %s x sigma %s x leak %s -> rho %g, sigma %.3g, leak %g, ridge %g, hold-out Q20 %.4f',Nr1,mat2str(g1{1}),mat2str(g1{2},3),mat2str(g1{3},3),v1,l1,q1)}; fprintf('%s (%.0f s)\n',logs{end},toc(T0));
    try
        [g2,R2] = gridSearch({NrB0},{@(v,dr) extNr(v,dr,NrLo,NrMax,memCap,7*r)},@(v) cached(Cm,sprintf('B|%s|%s',keyOf(v),keyOf(v1)),@() evalAll([v v1],1:NSr,lamAll,lamR,lamRc,D,maxN,capH,out),sf));
    catch e
        if ~strcmp(e.identifier,'c162:size'), rethrow(e); end
        fid = fopen(needF,'w'); fprintf(fid,'%s\n',e.message); fclose(fid); fprintf('%s: left to a job with more memory (%.0f s)\n',e.message,toc(T0)); return
    end
    [q2,Nb,l2] = bestCombo(g2,R2); assert(isfinite(q2),'step 2: no finite setting'); ch = struct('Nr',Nb,'rho',v1(1),'sigma',v1(2),'leak',v1(3),'lam',l2,'q3',q2,'g1',{g1},'g2',{g2});
    logs{end+1} = sprintf('step 2 (%d seeds): nodes %s -> %d, ridge %g, hold-out Q20 %.4f',NSr,mat2str(g2{1}),Nb,l2,q2); fprintf('%s (%.0f s)\n',logs{end},toc(T0));
    save(chF,'ch','logs','-v7'); if isfile(needF), delete(needF); end
case 'final'
    L = load(chF,'ch'); ch = L.ch; q = str2double(getenv('C162_SEED')); if q > NS, return; end
    E = esnMake(ch.Nr,ch.rho,ch.sigma,ch.leak,7*r,D.pre,q); tic; K = esnFit(E,D.U(TRN),ch.lam,wu,r,gpu); tf = toc; K = K{1}; assert(~isempty(K) && all(isfinite(K(:))),'final fit failed');
    Y = cell(1,15); for i = HO, Y{i} = esnFore(K,E,D,i,20); end; v = struct('K',K,'Y',{Y},'tf',tf,'seed',q); saveAtomic(finalFile(out,q),v); fprintf('final seed %d: %d nodes, ridge %g, fitted in %.0f s\n',q,ch.Nr,ch.lam,tf);
case 'finish'
    L = load(chF,'ch','logs'); ch = L.ch; logs = L.logs; Y3 = cell(1,15); Y5 = Y3; for i = HO, Y3{i} = 0; Y5{i} = 0; end; tf = zeros(1,NS);
    for q = 1:NS, S = load(finalFile(out,q),'v'); tf(q) = S.v.tf; for i = HO, Y5{i} = Y5{i}+S.v.Y{i}/NS; if q <= NSr, Y3{i} = Y3{i}+S.v.Y{i}/NSr; end, end, end
    q3 = hoQ(Y3,D.X,D.FE,D.m,D.s,HO,D.org,20); fprintf('final seeds 1-%d reproduce step 2: %.6f vs %.6f\n',NSr,q3,ch.q3); assert(abs(q3-ch.q3) <= 1e-3*ch.q3,'final fits do not reproduce step 2');
    ch.q = hoQ(Y5,D.X,D.FE,D.m,D.s,HO,D.org,20); ch.tf = tf; logs{end+1} = sprintf('final (%d seeds): hold-out Q20 %.4f; fit %.0f s per seed',NS,ch.q,mean(tf)); fprintf('%s\n',logs{end}); save(fullfile(out,'final_162.mat'),'ch','logs','-v7');
otherwise, error('set C162_MODE to inputs, plan, one, part, run, final or finish');
end

% ============================================================== the carried fields in POD coordinates
function D = coordinates(cf,r,TRN,HO,H,wu)
C = load(cf); iC = find(C.rkAll == r); X = cellfun(@(x) subRows(x,C.sel{iC}),C.X,'UniformOutput',false); [m,s,p] = stats(X(TRN)); st = bounds(X(TRN),m,s); org = cell(1,numel(X)); for i = HO, org{i} = 51:20:size(X{i},2)-H; end
V = zeros(128*128*2,r,'single'); for f = 1:100:r, c = f:min(f+99,r); I = zeros(r,numel(c)); I(sub2ind(size(I),c,1:numel(c))) = 1; V(:,c) = reshape(single(downsample(reconQ(I,C.bases{iC}),128)),[],numel(c)); end
e = norm(4*double(V'*V)-eye(r),'fro')/sqrt(r); fprintf('rank-%d basis on the 128 x 128 grid: distance from orthonormal %.1e\n',r,e); assert(e < 0.05,'the basis does not fit on the grid');
D = struct('r',r,'X',{X},'FE',{C.FE},'m',m,'s',s,'pre0',p,'st',st,'TRN',TRN,'HO',HO,'org',{org},'wu',wu,'V',V);
end
function D = withPhysics(D,f,passes)
% standardized inputs of every run: state coordinates, then the 6 r coordinates of the carried changes (first save of a run: zeros)
D.S = struct('passes',passes,'dm',[0 0],'ds',[1 1]); if D.gpu, D.V = gpuArray(D.V); end
if isfile(f), L = load(f,'P','passes'); P = L.P; assert(L.passes == passes); else
    P = cell(1,numel(D.X)); g = @(i) fullfile(fileparts(f),'inputs',sprintf('run_%d.mat',i));
    for i = [D.TRN D.HO], if isfile(g(i)), L = load(g(i),'v'); assert(L.v.passes == passes && size(L.v.P,2) == size(D.X{i},2)); P{i} = L.v.P; else, P{i} = carriedRun(D,i); end, end
    tmp = [f(1:end-4) '_tmp.mat']; save(tmp,'P','passes','-v7.3','-nocompression'); movefile(tmp,f,'f');
end
n = 0; a = 0; b = 0; for i = D.TRN, q = double(P{i}(:,2:end)); n = n+size(q,2); a = a+sum(q,2); b = b+sum(q.^2,2); end; D.mp = a/n; D.sp = sqrt(max(b/n-D.mp.^2,0)); D.sp = max(D.sp,1e-6*max(D.sp));
D.pre = [D.pre0; D.sp/sqrt(mean(D.sp.^2))]; D.U = cell(1,numel(D.X)); for i = [D.TRN D.HO], q = (double(P{i})-D.mp)./D.sp; q(:,1) = 0; D.U{i} = [(D.X{i}-D.m)./D.s; q]; end
end
function P = carriedRun(D,i)
x = D.X{i}; P = zeros(6*D.r,size(x,2),'single'); for a = 2:32:size(x,2), c = a:min(a+31,size(x,2)); P(:,c) = gather(carriedCoords(x(:,c-1),x(:,c),D)); end
end
function p = carriedCoords(x0,x1,D)
B = size(x1,2); f = @(x) reshape(D.V*single(x),128,128,2,B); c = carried162(f(x0),f(x1),D.S); p = reshape(4*(D.V'*reshape(c,[],6*B)),6*D.r,B);
end
function V = downsample(Q,ng)
k = 256; n = size(Q,2); F = fft2(reshape(Q,k,k,2,n)); h = ng/2-1; keep = [1:h+1, k-h+1:k];
G = zeros(ng,ng,2,n); kk = [1:h+1, ng-h+1:ng]; G(kk,kk,:,:) = F(keep,keep,:,:); V = real(ifft2(G))*(ng/k)^2;
end
function Q = reconQ(C,bas)
% velocity fields (2*256*256 x n, as readQ) of coordinates C in basis bas: the inverse of projectQ on the basis
n = size(C,2); F = complex(zeros(512,256,n));
for t = 1:numel(bas.blocks)
    b = bas.blocks{t};
    if b.real_mode, F(:,b.f,:) = reshape(b.U*C(b.rows,:),512,1,n);
    else, m = b.m; f = b.U*((C(b.rows(1:m),:)+1i*C(b.rows(m+(1:m)),:))/sqrt(2)); F(:,b.f,:) = reshape(f,512,1,n); F(:,258-b.f,:) = reshape(conj(f),512,1,n); end
end
G = permute(reshape(F,256,2,256,n),[1 3 2 4]); Q = reshape(real(ifft(G,[],2))*sqrt(256),[],n);
end

% ============================================================== the reservoir (Codes 155 and 157c; training runs side by side, on the GPU if there is one)
function E = esnMake(Nr,rho,sigma,leak,r,pre,seed)
rng(seed); W = sprandn(Nr,Nr,0.01); if rho > 0, W = W*(rho/radius(W)); else, W = sparse(Nr,Nr); end
E = struct('W',W,'Win',sigma*randn(Nr,r)/sqrt(r),'b',2*rand(Nr,1)-1,'leak',leak,'pre',pre);
end
function ev = radius(W)
% spectral radius, as in Codes 155 and 157c; where eigs does not converge (it then returns NaN), again with a larger subspace
n = size(W,1); ev = NaN; d = {{},{'SubspaceDimension',100},{'SubspaceDimension',300},{'SubspaceDimension',800}};
for a = 1:numel(d), if n <= 1000 && a > 1, ev = max(abs(eig(full(W)))); else, ev = abs(eigs(W,1,'largestabs','StartVector',ones(n,1)/sqrt(n),'MaxIterations',1000,d{a}{:})); end, if isfinite(ev), break; end, end
assert(isfinite(ev) && ev > 0,'no spectral radius');
end
function K = esnFit(E,segs,lam,wu,r,gpu)
% ridge regression of the next state on [reservoir; inputs] for every value in lam, sums over all training runs
Nr = size(E.W,1); ni = size(segs{1},1); n = Nr+ni; ns = numel(segs); len = cellfun(@(z) size(z,2)-1,segs); W = dev(E.W,gpu); Win = dev(E.Win,gpu); b = dev(E.b,gpu); pre = dev(E.pre,gpu); a = E.leak;
G = dev(zeros(n),gpu); A = dev(zeros(r,n),gpu); R = dev(zeros(Nr,ns),gpu); ch = max(20,min(500,floor(4e9/(8*n*ns))));
for f = 1:ch:max(len)
    t = f:min(f+ch-1,max(len)); nt = numel(t); Z = zeros(ni,ns,nt); Y = zeros(r,ns,nt); ok = false(ns,nt);
    for q = 1:ns, c = t(t <= len(q)); j = 1:numel(c); Z(:,q,j) = segs{q}(:,c); Y(:,q,j) = segs{q}(1:r,c+1); ok(q,j) = c > wu; end
    Z = dev(Z,gpu); Y = dev(Y,gpu); S = dev(zeros(Nr,ns,nt),gpu); for j = 1:nt, R = (1-a)*R+a*tanh(W*R+Win*(pre.*Z(:,:,j))+b); S(:,:,j) = R; end
    ok = ok(:); S = reshape(S,Nr,[]); Z = reshape(Z,ni,[]); Y = reshape(Y,r,[]); P = [S(:,ok); Z(:,ok)]; G = G+P*P'; A = A+Y(:,ok)*P'; clear P S
end
dg = diag(G); dm = mean(dg); id = 1:n+1:n*n; K = cell(numel(lam),1); oT = struct('UT',true,'TRANSA',true); oU = struct('UT',true);
for a = 1:numel(lam)
    G(id) = dg+lam(a)*dm; [Rc,p] = chol(G); if p == 0, if gpu, K{a} = gather((Rc\(Rc'\A'))'); else, K{a} = linsolve(Rc,linsolve(Rc,A',oT),oU)'; end, end; clear Rc
end
end
function Y = esnFore(K,E,D,i,H)
% H-save forecasts from every origin of run i, warmed up on the wu true saves before it
g = D.gpu; r = D.r; org = D.org{i}; no = numel(org); Z = D.U{i}; W = dev(E.W,g); Win = dev(E.Win,g); b = dev(E.b,g); pre = dev(E.pre,g); K = dev(K,g); a = E.leak; Y = zeros(r,H,no); R = dev(zeros(size(E.W,1),no),g);
for t = -D.wu:0, z = dev(Z(:,org+t),g); R = (1-a)*R+a*tanh(W*R+Win*(pre.*z)+b); end
m = dev(D.m,g); s = dev(D.s,g); lo = dev(D.st.lo,g); hi = dev(D.st.hi,g); mp = dev(D.mp,g); sp = dev(D.sp,g); x0 = m+s.*z(1:r,:);
for h = 1:H
    u = min(max(K*[R; z],lo),hi); Y(:,h,:) = reshape(gather(u),r,1,no); if h == H, break; end
    x1 = m+s.*u; p = dev(zeros(6*r,no),g); for f = 1:32:no, c = f:min(f+31,no); p(:,c) = double(carriedCoords(x0(:,c),x1(:,c),D)); end
    z = [u; (p-mp)./sp]; x0 = x1; R = (1-a)*R+a*tanh(W*R+Win*(pre.*z)+b);
end
end
function a = dev(a,gpu), if gpu, a = gpuArray(a); end, end
function v = evalOne(vv,lamAll,lamR,lamRc,D,pf)
% step 1: one seed; one fit covers the whole ridge range, forecasts are made for the values that the ridge rule asks for
tic; E = esnMake(vv(1),vv(2),vv(3),vv(4),7*D.r,D.pre,1); K = esnFit(E,D.U(D.TRN),lamAll,D.wu,D.r,D.gpu); tf = toc;
one = @(x) scoreOf(K{li(lamAll,x)},E,D); if nargin > 5, one = @(x) partScore(pf,x,one); end   % with a file: every score is saved, a stopped job goes on
v = lamExtend(@(l) struct('q',arrayfun(one,l),'lam',l),lamR,lamRc); v.tf = tf;
fprintf('   %d nodes, rho %g, sigma %.3g, leak %g: ridge %s, Q20 %s (fit %.0f s, all %.0f s)\n',vv,mat2str(v.lam),mat2str(v.q,4),tf,toc);
end
function q = partScore(pf,x,fn)
v = zeros(0,2); if isfile(pf), L = load(pf,'v'); v = L.v; end
i = find(abs(log10(v(:,1))-log10(x)) < 1e-9,1); if ~isempty(i), q = v(i,2); return; end
q = fn(x); v(end+1,:) = [x q]; saveAtomic(pf,v); fprintf('      ridge %g: Q20 %.4f\n',x,q);
end
function q = scoreOf(K,E,D)
q = Inf; if isempty(K) || ~all(isfinite(K(:))), return; end; Y = cell(1,numel(D.X)); for i = D.HO, Y{i} = esnFore(K,E,D,i,20); end; q = hoQ(Y,D.X,D.FE,D.m,D.s,D.HO,D.org,20); if ~isfinite(q), q = Inf; end
end
function v = evalAll(vv,seeds,lamAll,lamR,lamRc,D,maxN,capH,out)
% step 2: forecasts averaged over the seeds, for the whole ridge range; then the ridge rule. Every seed is saved, a stopped job goes on
if vv(1) > maxN, error('c162:size','%d nodes',vv(1)); end
nl = numel(lamAll); Ys = cell(nl,1); ok = true(1,nl); tf = zeros(1,numel(seeds)); for a = 1:nl, for i = D.HO, Ys{a}{i} = 0; end, end
for j = 1:numel(seeds)
    [Y,o,tf(j)] = seedPart(vv,seeds(j),lamAll,D,out); ok = ok & o; for a = find(ok), for i = D.HO, Ys{a}{i} = Ys{a}{i}+Y{a}{i}/numel(seeds); end, end; clear Y
end
q = inf(1,nl); for a = find(ok), q(a) = hoQ(Ys{a},D.X,D.FE,D.m,D.s,D.HO,D.org,20); end; q(~isfinite(q)) = Inf; if max(tf) > 3600*capH, q(:) = Inf; end
v = lamExtend(@(l) struct('q',q(arrayfun(@(x) li(lamAll,x),l)),'lam',l),lamR,lamRc); v.tf = mean(tf); v.all = q;
fprintf('   %d nodes, rho %g, sigma %.3g, leak %g, %d seeds: ridge %s, Q20 %s (%.0f s per fit)\n',vv,numel(seeds),mat2str(v.lam),mat2str(v.q,4),mean(tf));
end
function [Y,ok,tf] = seedPart(vv,seed,lamAll,D,out)
% one size and one seed of step 2: hold-out forecasts for every ridge value, saved in parts/
g = fullfile(out,'parts'); if ~isfolder(g), mkdir(g); end; f = fullfile(g,sprintf('B_%s_s%d.mat',strrep(keyOf(vv),',','_'),seed));
if isfile(f), L = load(f,'v'); Y = L.v.Y; ok = L.v.ok; tf = L.v.tf; assert(isequal(L.v.vv,vv) && isequal(L.v.lam,lamAll)); return; end
E = esnMake(vv(1),vv(2),vv(3),vv(4),7*D.r,D.pre,seed); tic; K = esnFit(E,D.U(D.TRN),lamAll,D.wu,D.r,D.gpu); tf = toc; nl = numel(lamAll); ok = true(1,nl); Y = cell(nl,1);
for a = 1:nl, if isempty(K{a}) || ~all(isfinite(K{a}(:))), ok(a) = false; continue; end, for i = D.HO, Y{a}{i} = esnFore(K{a},E,D,i,20); end, end
assert(any(ok),'no ridge value gives a finite fit'); v = struct('vv',vv,'lam',lamAll,'Y',{Y},'ok',ok,'tf',tf); tmp = [f(1:end-4) '_tmp.mat']; save(tmp,'v','-v7.3','-nocompression'); movefile(tmp,f,'f');
end
function f = finalFile(out,q), f = fullfile(out,sprintf('final_seed%d.mat',q)); end
function nv = extNr(v,dr,lo,hi,memCap,ni), nv = v*2^dr; if nv < lo || nv > hi || 2*8*(nv+ni)^2 > memCap, nv = NaN; end, end
function saveAtomic(f,v), tmp = [f(1:end-4) '_tmp.mat']; save(tmp,'v','-v7.3'); movefile(tmp,f,'f'); end

% ============================================================== helpers of Codes 150, 155 and 157c (copied unchanged)
function nv = extRho(v,dr,hi), st = 0.3; nv = v+dr*st; if nv < 0 || nv > hi+1e-9, nv = NaN; end, end
function nv = extLeak(v,dr), if dr > 0, nv = NaN; else, nv = v/2; if nv < 0.05, nv = NaN; end, end, end
function nv = extHalf(v,dr,base,maxExt), nv = v*10^(dr/2); if nv < min(base)/10^(maxExt/2)*(1-1e-9) || nv > max(base)*10^(maxExt/2)*(1+1e-9), nv = NaN; end, end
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
function todo = gridNeeds(G,ext,Cm)
% the settings without a result in the first round of gridSearch that is not complete
while true
    C = allCombos(G); R = containers.Map(); miss = false(size(C,1),1); for c = 1:size(C,1), k = ['A|' keyOf(C(c,:))]; if isKey(Cm,k), R(keyOf(C(c,:))) = Cm(k); else, miss(c) = true; end, end
    if any(miss), todo = C(miss,:); return; end
    [~,bv] = bestCombo(G,R); added = false;
    for dm = 1:numel(G), v = G{dm};
        if bv(dm) == v(1), nv = ext{dm}(v(1),-1); if ~isnan(nv), G{dm} = [nv v]; added = true; end
        elseif bv(dm) == v(end), nv = ext{dm}(v(end),1); if ~isnan(nv), G{dm} = [v nv]; added = true; end
        end
    end
    if ~added, todo = zeros(0,3); return; end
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
