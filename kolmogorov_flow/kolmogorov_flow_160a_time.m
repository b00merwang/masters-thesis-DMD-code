% Code 160a: forecast time, operations and memory of the MATLAB models of Code 157 (PROTOCOL_160_efficiency_all_models.md):
% random-feature EDMD, two-scale model, reservoir, FNO-64, FNO-128, FNO-128 with two saves, and the flow solver (CPU only).
% One 20-save forecast from one start point of hold-out run 8. C160_DEV = cpu or gpu. The clock starts with the input in memory on
% the device, in the model's own form, and stops when the forecast is finished there. Runs 35 and 36 are not read.
% The timed forecasts use the same steps as Code 157e's functions, but keep the arrays on the device; before timing, each one is
% compared with Code 157e's own function. time160.py does the same for the PyTorch models.
% C160_DRY = 1: the dry-run models of Code 157 (their POD coordinates hold run 6 in place of run 8).
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
DRY = strcmp(getenv('C160_DRY'),'1'); DEV = getenv('C160_DEV'); assert(ismember(DEV,{'cpu','gpu'}),'set C160_DEV to cpu or gpu'); gpu = strcmp(DEV,'gpu');
sfx = ''; if DRY, sfx = '_dry'; end
out = fullfile(root,['long_160' sfx]); if ~isfolder(out), mkdir(out); end
dA = fullfile(root,['long_157a' sfx]); dB = fullfile(root,['long_157b' sfx]); dC = fullfile(root,['long_157c' sfx]); dF = fullfile(root,['long_157f' sfx]); dG = fullfile(root,['long_157g' sfx]);
h5 = '/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow/sol_diffusion/kf128_trainval.h5';
RUN = 8; PR = RUN; if DRY, PR = 6; end; H = 20; k = 256; B = struct('gpu',gpu,'starts',20,'budget',900); if DRY, B.budget = 60; end; T0 = tic; R = {};
if gpu, g = gpuDevice; hw = g.Name; else, [~,hw] = system('lscpu | grep "Model name" | cut -d: -f2'); hw = strtrim(hw); end
% on the CPU every timed row is saved at once, so that a job that ends early is continued by the next one on the same type of CPU
B.parts = ''; if ~gpu && ~DRY, B.parts = fullfile(out,['parts_cpu_' regexprep(hw,'[^A-Za-z0-9]+','_')]); if ~isfolder(B.parts), mkdir(B.parts); end, end
fprintf('Code 160a on %s (%s), %d CPU threads%s\n',DEV,hw,maxNumCompThreads,repmat(', DRY RUN',1,DRY));

%% ---------------------------------------------------------------- the POD models
Mc = matfile(fullfile(dA,'coords_157a.mat')); X8 = Mc.X(1,PR); X8 = X8{1}; sel = Mc.sel; rkAll = Mc.rkAll; bases = Mc.bases; bt = bases{end};
og = 51:20:size(X8,2)-40; oo = og(round(linspace(1,numel(og),B.starts)));
A = load(fullfile(dA,'models_157a.mat')); ch = A.ch; chS = A.chS; r = A.r; nA = numel(A.seeds); N = ch.N;
rfs = cell(1,nA); for q = 1:nA, rfs{q} = rfMakeT(ch.type,ch.scale,N,r,A.pre,A.seeds(q)); end
U = (X8(A.selC,:)-A.m1)./A.s1; Ub = (X8(A.selB,:)-A.mL)./A.sL; d = chS.d;
ref = rfFore(A.Ks{1},rfs{1},U(:,oo(1)),H,A.st); refS = refSmall(rfFore(A.Ks{1},rfs{1},U(:,oo(1)),H,A.st),A,U,Ub,oo(1),H,d);
[g0,m0] = memStart(gpu); K = cellfun(@(x) dev(x,gpu),A.Ks,'UniformOutput',false); F = cellfun(@(x) devRf(x,gpu),rfs,'UniformOutput',false); st = devS(A.st,gpu);
in = arrayfun(@(o) dev(U(:,o),gpu),oo,'UniformOutput',false);
rfp = numel(rfs{1}.W)+numel(rfs{1}.b); opE = H*(2*N*r+3*N+2*r*(r+N)+3*r);
one = @(j) edmdT(K(1),F(1),in{j},H,st); all = @(j) edmdT(K,F,in{j},H,st); chk = relErr(one(1),ref);
R{end+1} = timeRow("EDMD",one,all,nA,opE,nA*opE,numel(A.Ks{1}),rfp,class(A.Ks{1}),chk,B,g0,m0,[K F]);
% two-scale: the EDMD's forecast (mean over its seeds) drives one small-scale model
S.Ksm = dev(A.Ksm,gpu); S.phi = devRf(A.phi,gpu); for f = ["m1","s1","mL","sL"], S.(f) = dev(A.(f),gpu); end; S.big = A.big; S.d = d;
hs = arrayfun(@(o) dev(reshape(U(A.small,o-(0:d-1)),[],1),gpu),oo,'UniformOutput',false); ub = arrayfun(@(o) dev(Ub(:,o),gpu),oo,'UniformOutput',false);
Ns = size(A.phi.W,1); opS = H*(2*Ns*size(A.phi.W,2)+3*Ns+2*numel(A.Ksm)+4*200);
one = @(j) smallT(S,edmdT(K(1),F(1),in{j},H,st),hs{j},ub{j},H); all = @(j) smallT(S,edmdT(K,F,in{j},H,st),hs{j},ub{j},H); chk = relErr(one(1),refS);
R{end+1} = timeRow("two-scale",one,all,nA,opE+opS,nA*opE+opS,numel(A.Ks{1})+numel(A.Ksm),rfp+numel(A.phi.W)+numel(A.phi.b),class(A.Ks{1}),chk,B,g0,m0,{K,F,S});
if ~gpu, Yr = zeros(bt.r,H); y1 = gather(edmdT(K(1),F(1),in{1},H,st)); Yr(A.selC,:) = A.m1+A.s1.*y1; tf = zeros(1,10); for j = 1:10, tic; reconQ(Yr,bt); tf(j) = toc; end; tField.pod = median(tf); end
clear K F S in hs ub ref refS A rfs
% reservoir: its forecast starts with the past saves that set its state
Cr = load(fullfile(dC,'models_157c.mat')); chR = Cr.ch; s1000 = sel{rkAll == 1000}; Ur = (X8(s1000,:)-Cr.m1)./Cr.s1; nC = numel(Cr.seeds); wu = Cr.wu; Es = cell(1,nC);
for q = 1:nC, Es{q} = esnMake(chR.Nr,chR.rho,chR.sigma,chR.leak,1000,Cr.pre,Cr.seeds(q)); end; fprintf('reservoirs made (%.0f s)\n',toc(T0));
ref = esnFore(Cr.Ks{1},Es{1},Ur,oo(1),H,Cr.st,wu); [g0,m0] = memStart(gpu);
K = cellfun(@(x) dev(x,gpu),Cr.Ks,'UniformOutput',false); F = cell(1,nC); for q = 1:nC, F{q} = devS(Es{q},gpu); end; st = devS(Cr.st,gpu); in = arrayfun(@(o) dev(Ur(:,o-wu:o),gpu),oo,'UniformOutput',false);
Nr = chR.Nr; upd = 2*nnz(Es{1}.W)+2*Nr*1000+1000+6*Nr; opR = (wu+1+H-1)*upd+H*(2*1000*(Nr+1000)+2000);
one = @(j) esnT(K(1),F(1),in{j},H,st); all = @(j) esnT(K,F,in{j},H,st); chk = relErr(one(1),ref);
R{end+1} = timeRow("reservoir",one,all,nC,opR,nC*opR,numel(Cr.Ks{1}),nnz(Es{1}.W)+numel(Es{1}.Win)+Nr,class(Cr.Ks{1}),chk,B,g0,m0,{K,F});
clear K F in Cr Es ref Ur

%% ---------------------------------------------------------------- the three FNOs
n8 = size(X8,2); V = zeros(128,128,2,2,numel(oo),'single'); % the start save and the one before it
for j = 1:numel(oo), V(:,:,:,:,j) = h5read(h5,sprintf('/run_%d/V',RUN),[1 1 1 oo(j)-1],[128 128 2 2]); end; V = V(:,:,:,[2 1],:);
info = h5info(h5,sprintf('/run_%d/V',RUN)); if ~DRY, assert(info.Dataspace.Size(4) == n8,'the 128 x 128 file and the POD coordinates of run 8 differ in length'); end
cfg = struct('gpu',gpu);
for kind = ["FNO-64","FNO-128","FNO-128 two saves"]
    switch kind
        case "FNO-64", dd = dB; tg = 'b'; case "FNO-128", dd = dF; tg = 'f'; otherwise, dd = dG; tg = 'g';
    end
    cf = fullfile(dd,sprintf('choices_157%s.mat',tg)); if ~isfile(cf), fprintf('%s: no final choice yet, row left out\n',kind); continue; end
    C = load(cf,'ch'); P0 = load(fullfile(dd,sprintf('prep_157%s.mat',tg)),'vm','vs'); nF = numel(C.ch.files); M = cell(1,nF); for q = 1:nF, Sq = load(C.ch.files{q},'v'); M{q} = Sq.v.M; end; clear Sq
    x0 = cell(1,numel(oo));
    for j = 1:numel(oo)
        x = V(:,:,:,1,j); if kind == "FNO-64", x = trunc(x,64); end; x0{j} = double((single(x)-P0.vm)./P0.vs);
        if kind == "FNO-128 two saves", x0{j} = cat(3,x0{j},double((V(:,:,:,2,j)-P0.vm)./P0.vs)); end
    end
    ref = double(squeeze(fnoFore(M{1},x0{1},H,cfg))); [g0,m0] = memStart(gpu);
    P = cellfun(@(m) structfun(@(x) dev(x,gpu),rmfield(m,{'m','depth'}),'UniformOutput',false),M,'UniformOutput',false); md = [M{1}.m M{1}.depth]; in = cellfun(@(x) dev(x,gpu),x0,'UniformOutput',false);
    one = @(j) fnoT(P(1),in{j},H,md); all = @(j) fnoT(P,in{j},H,md); chk = relErr(squeeze(one(1)),ref);
    nb = size(x0{1},1); ci = size(x0{1},3); wd = size(M{1}.Wl,1); opF = H*fnoOps(nb,ci,wd,size(M{1}.W1,1),md(1),md(2)); np = sum(structfun(@numel,rmfield(M{1},{'m','depth'})));
    R{end+1} = timeRow(kind,one,all,nF,opF,nF*opF,np,0,class(M{1}.Wl),chk,B,g0,m0,P); %#ok<SAGROW>
    if ~gpu && kind ~= "FNO-128 two saves", yv = repmat(double(V(:,:,:,1,1)),1,1,1,H); if nb == 64, yv = repmat(trunc(double(V(:,:,:,1,1)),64),1,1,1,H); end; tf = zeros(1,10); for j = 1:10, tic; upsample(yv,k); tf(j) = toc; end; tField.(sprintf('grid%d',nb)) = median(tf); end
    clear P M in x0 ref
end

%% ---------------------------------------------------------------- the solver that made the data (MATLAB version, CPU only)
if ~gpu
    dc = diablo_config('case1'); op = diablo_operators(dc); s8 = stepsOf(root,RUN); nst = round(0.2/dc.dt); assert(abs(nst*dc.dt-0.2) < 1e-12); B1 = B; if DRY, nh = 1; else, nh = H; end
    in = cell(1,numel(oo)); for j = 1:numel(oo), s = diablo_restart('read',fullfile(root,sprintf('long_run_%d',RUN),sprintf('diablo.saved.%07d',s8(oo(j))))); in{j} = s.omega; end
    draws = rand(nst*H,1); [g0,m0] = memStart(false); one = @(j) solverT(in{j},op,dc,nst*nh,draws);
    s = diablo_restart('read',fullfile(root,sprintf('long_run_%d',RUN),sprintf('diablo.saved.%07d',s8(oo(1)+1)))); w1 = solverT(in{1},op,dc,nst,0.5*ones(nst,1)); chk = norm(w1(:)-s.omega(:))/norm(s.omega(:)); % one save ahead; not zero, because the forcing phases are random
    fft2op = 2.5*k^2*log2(k^2); opD = nst*H*3*(5*fft2op+40*numel(s.omega)+2*k^2);
    rw = timeRow("solver (MATLAB)",one,one,1,opD,opD,0,0,'double',chk,B1,g0,m0,{op}); if nh < H, rw.one = rw.one*H/nh; rw.all = rw.all*H/nh; rw.note = sprintf('%d save(s) timed and multiplied',nh); end
    fprintf('solver: %.2f s for %d saves (the line above is for %d); its difference is to the saved run one save later, whose forcing phases are other random numbers\n',median(rw.one),H,nh);
    R{end+1} = rw;
end
R = [R{:}]; if gpu, tField = struct(); end
info = struct('device',DEV,'hardware',hw,'threads',maxNumCompThreads,'node',strtrim(getenv('SLURMD_NODENAME')),'matlab',version,'starts',oo,'run',RUN,'saves',H,'dry',DRY,'date',char(datetime('now')));
save(fullfile(out,sprintf('time_matlab_%s.mat',DEV)),'R','info','tField'); fid = fopen(fullfile(out,sprintf('time_matlab_%s.json',DEV)),'w'); fprintf(fid,'%s',jsonencode(struct('info',info,'rows',{num2cell(R)},'field',tField),'PrettyPrint',true)); fclose(fid);
fprintf('Code 160a (%s) finished (%.0f s)\n',DEV,toc(T0));

% ============================================================== Code 160a: timing
function R = timeRow(name,one,all,ns,opOne,opAll,fitted,fixed,prec,chk,B,g0,m0,keep)
% peak_bytes: the model and everything its forecast needs (GPU: memory in use after the forecasts, which MATLAB does not give back).
% times one seed or network (one) and the whole model (all) from every start point after 3 warm-up forecasts. If the 23 forecasts would
% take longer than B.budget seconds: 1 warm-up and as many start points as fit in the budget, at least 3
R = struct('name',name,'seeds',ns,'precision',prec,'check',chk,'ops_one',opOne,'ops_all',opAll,'fitted_one',fitted,'fixed_one',fixed,'model_bytes_all',bytesOf(keep));
if B.gpu, tol = 1e-5; else, tol = 1e-6; end
if ~startsWith(name,"solver"), assert(chk < tol,'%s: the timed forecast differs from Code 157e''s function by %.2e',name,chk); end
R.note = ''; pf = ''; if ~isempty(B.parts), pf = fullfile(B.parts,[regexprep(char(name),'[^A-Za-z0-9]+','_') '.json']); end
if isfile(pf), L = jsondecode(fileread(pf)); R.one = L.one(:)'; R.all = L.all(:)'; R.note = L.note; fprintf('from an earlier job: ');
else
    R.one = clockIt(one,B); if ns > 1, R.all = clockIt(all,B); else, R.all = R.one; end
    if ~isempty(pf), fid = fopen(pf,'w'); fprintf(fid,'%s',jsonencode(struct('one',R.one,'all',R.all,'note',''))); fclose(fid); end
end
if B.gpu, g = gpuDevice; R.peak_bytes = g.TotalMemory-g.AvailableMemory-g0; else, R.peak_bytes = R.model_bytes_all+max(0,peakRss()-m0); end
fprintf('%-18s one %.4f s [%.4f, %.4f], whole model (%d) %.4f s, %d and %d start points; %.3g operations; difference from Code 157e %.1e\n',name,median(R.one),min(R.one),max(R.one),ns,median(R.all),numel(R.one),numel(R.all),opAll,chk);
end
function t = clockIt(f,B)
f(1); done(B); tic; f(1); done(B); t1 = toc; n = B.starts;
if (n+3)*t1 <= B.budget, f(1); f(1); done(B); else, n = min(n,max(3,floor(B.budget/t1))); end
t = zeros(1,n); for j = 1:n, tic; f(j); done(B); t(j) = toc; end
end
function done(B), if B.gpu, wait(gpuDevice); end, end
function [g0,m0] = memStart(gpu)
g0 = 0; m0 = 0; if gpu, reset(gpuDevice); g = gpuDevice; g0 = g.TotalMemory-g.AvailableMemory; else, fid = fopen('/proc/self/clear_refs','w'); if fid > 0, fwrite(fid,'5'); fclose(fid); end; m0 = peakRss(); end
end
function b = peakRss(), t = regexp(fileread('/proc/self/status'),'VmHWM:\s+(\d+) kB','tokens','once'); b = 1024*str2double(t{1}); end
function b = bytesOf(x)
if iscell(x), b = sum(cellfun(@bytesOf,x(:))); elseif isstruct(x), b = sum(cellfun(@bytesOf,struct2cell(x(:)))); 
elseif issparse(x), b = 16*double(gather(nnz(x)))+8*size(x,2); elseif isnumeric(x), n = 8; if isUnderlyingType(x,'single'), n = 4; end; b = n*numel(x)*(2-isreal(x)); else, b = 0; end
end
function e = relErr(a,b), a = double(gather(a)); b = double(b); e = norm(a(:)-b(:))/norm(b(:)); end
function x = dev(x,gpu), if isa(x,'dlarray'), x = extractdata(x); end, if gpu && isnumeric(x), x = gpuArray(x); end, end
function s = devS(s,gpu), for f = string(fieldnames(s))', s.(f) = dev(s.(f),gpu); end, end
function rf = devRf(rf,gpu), rf.sel = []; rf = devS(rf,gpu); end % all inputs are used (sel = 1:r)
% ============================================================== Code 160a: the forecasts, on the device
function Y = edmdT(K,F,u0,H,st)
% rfFore of Code 157e for one start point, averaged over the seeds in K
Y = 0;
for q = 1:numel(K), u = u0; y = zeros(numel(u),H,'like',u); for h = 1:H, u = K{q}*[u; feat(u,F{q})]; u = min(max(u,st.lo),st.hi); y(:,h) = u; end, Y = Y+y/numel(K); end
end
function F = feat(u,rf)
Z = rf.pre.*u; N = size(rf.W,1);
switch rf.type
    case "cos", F = sqrt(2/N)*cos(rf.W*Z+rf.b);
    case "relu", F = sqrt(2/N)*max(0,rf.W*Z+rf.b);
    case "tanh", F = sqrt(1/N)*tanh(rf.W*Z+rf.b);
    case "quad", F = sqrt(1/N)*(rf.W*Z).*(rf.C*Z);
end
end
function Y = smallT(S,Ye,hist,u,H)
% smallFore of Code 157e for one start point, driven by the EDMD's forecast Ye
Yl = ((S.m1(S.big)+S.s1(S.big).*Ye(S.big,:))-S.mL)./S.sL; Y = zeros(800,H,'like',Ye);
for h = 1:H, s = S.Ksm*[hist; feat(u,S.phi); 1]; Y(:,h) = s; hist = [s; hist(1:800*(S.d-1))]; u = Yl(:,h); end
end
function Y = refSmall(Ye,A,U,Ub,o,H,d), yl = ((A.m1(A.big)+A.s1(A.big).*Ye(A.big,:,:))-A.mL)./A.sL; Y = smallFore(A.Ksm,U(A.small,:),Ub,yl,o,H,d,A.phi); end
function Y = esnT(K,F,Z,H,st)
% esnFore of Code 157e for one start point; Z holds the saves that set the state
Y = 0;
for q = 1:numel(K)
    E = F{q}; a = E.leak; rr = zeros(size(E.b),'like',Z); for t = 1:size(Z,2), rr = (1-a)*rr+a*tanh(E.W*rr+E.Win*(E.pre.*Z(:,t))+E.b); end
    u = Z(:,end); y = zeros(numel(u),H,'like',Z);
    for h = 1:H, u = K{q}*[rr; u]; u = min(max(u,st.lo),st.hi); y(:,h) = u; if h < H, rr = (1-a)*rr+a*tanh(E.W*rr+E.Win*(E.pre.*u)+E.b); end, end
    Y = Y+y/numel(K);
end
end
function Y = fnoT(P,x0,H,md)
Y = 0;
for q = 1:numel(P)
    x = x0; y = zeros(size(x0,1),size(x0,2),2,H,'like',x0);
    for h = 1:H, z = fnoStep(P{q},x,md(1),md(2)); if size(x,3) == 4, x = cat(3,z,x(:,:,1:2)); else, x = z; end, y(:,:,:,h) = z; end
    Y = Y+y/numel(P);
end
end
function c = fnoOps(n,ci,w,wh,m,depth)
% real operations of one fnoStep (a multiplication and an addition count as two; one per function value), from the array sizes
m2 = 2*m; pwc = @(a,b) n^2*(2*a*b); fwd = 2*2*m2*n*(n*w)+4*2*m2*n*m2*w+2*m2^2*w; mix = 4*2*m2^2*w^2+2*m2^2*w; inv = 4*2*n*m2*m2*w+2*n*m2*w+2*2*n*m2*n*w+n^2*w;
c = pwc(ci,w)+depth*(fwd+mix+inv+pwc(w,w)+n^2*w)+(depth-1)*4*n^2*w+pwc(w,wh)+4*n^2*wh+pwc(wh,2)+2*n^2;
end
function w = solverT(w,op,dc,n,draws), psi = -w.*op.inverse_k2; psi(1,1) = 0; for t = 1:n, [w,psi] = code144_velocity_step(w,psi,op,dc,draws(t)); end, end
function v = trunc(x,ng)
% 128 x 128 fields on a coarser ng x ng grid (as downsample of Code 157e does from 256 x 256)
n = size(x,1); F = fft2(double(x)); h = ng/2-1; keep = [1:h+1, n-h+1:n]; G = zeros(ng,ng,2,size(x,4)); kk = [1:h+1, ng-h+1:ng]; G(kk,kk,:,:) = F(keep,keep,:,:); v = real(ifft2(G))*(ng/n)^2;
end
% ============================================================== copied unchanged from Code 157e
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
function Y = rfFore(K,rf,U0,H,st)
r = size(K,1); no = size(U0,2); Y = zeros(r,H,no); u = U0;
for h = 1:H, u = K*[u; rfFeat(u,rf)]; u = min(max(u,st.lo),st.hi); Y(:,h,:) = reshape(u,r,1,no); end
end
function Y = smallFore(K,S,U,Yl,org,H,d,phi,Ch)
no = numel(org); Y = zeros(800,H,no); hist = zeros(800*d,no); for l = 0:d-1, hist(800*l+(1:800),:) = S(:,org-l); end
u = U(:,org); noisy = nargin > 8 && ~isempty(Ch);
for h = 1:H
    s = K*[hist; rfFeat(u,phi); ones(1,no)]; if noisy, s = s+Ch*randn(800,no); end
    Y(:,h,:) = reshape(s,800,1,no); hist = [s; hist(1:800*(d-1),:)]; u = reshape(Yl(:,h,:),[],no);
end
end
function s = stepsOf(root,i)
d = dir(fullfile(root,sprintf('long_run_%d',i),'diablo.saved.*')); s = sort(cellfun(@(x) str2double(x(end-6:end)),{d.name})); s = s(251:end);
end
function Y = fnoFore(M,X0,H,cfg)
P = structfun(@(x) onDev(x,cfg),rmfield(M,{'m','depth'}),'UniformOutput',false); B = size(X0,4); Y = zeros(size(X0,1),size(X0,2),2,B,H,'single'); x = double(X0); ch = max(1,round(64*64^2/(size(X0,1)*size(X0,2)))); % 64 origins at a time at 64 x 64, 16 at 128 x 128
for f = 1:ch:B
    c = f:min(f+ch-1,B); xx = onDev(x(:,:,:,c),cfg);
    for h = 1:H, y = fnoStep(P,xx,M.m,M.depth); if size(xx,3) == 4, xx = cat(3,y,xx(:,:,1:2,:)); else, xx = y; end, Y(:,:,:,c,h) = gather(single(y)); end % 4 channels: two past saves (Code 157g)
end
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
Y = Xin(:,:,1:2,:)+pw(P.W2,P.b2,gelu(pw(P.W1,P.b1,x)));
end
function [Ar,Ai,Br,Bi] = dftMats(n,m)
kk = [0:m-1, n-m:n-1]; a = 0:n-1; E = exp(-2i*pi*(kk(:)*a)/n); Ar = real(E); Ai = imag(E); D = exp(2i*pi*(a(:)*kk)/n)/n; Br = real(D); Bi = imag(D);
end
function W = blk(S), W = cat(1,cat(2,S(:,:,:,:,1),S(:,:,:,:,2)),cat(2,S(:,:,:,:,3),S(:,:,:,:,4))); end
function y = pw(W,b,x), [n1,n2,ci,B] = size(x); y = reshape(permute(reshape(W*reshape(permute(x,[3 1 2 4]),ci,[])+b,[],n1,n2,B),[2 3 1 4]),n1,n2,[],B); end
function y = gelu(x), y = 0.5*x.*(1+erf(x/sqrt(2))); end
function a = onDev(a,cfg), if cfg.gpu, a = gpuArray(a); end, end
function E = esnMake(Nr,rho,sigma,leak,r,pre,seed)
rng(seed); W = sprandn(Nr,Nr,0.01); if rho > 0, ev = abs(eigs(W,1,'largestabs','StartVector',ones(Nr,1)/sqrt(Nr),'MaxIterations',1000)); W = W*(rho/ev); else, W = sparse(Nr,Nr); end
E = struct('W',W,'Win',sigma*randn(Nr,r)/sqrt(r),'b',2*rand(Nr,1)-1,'leak',leak,'pre',pre);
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
function Q = upsample(V,k)
ng = size(V,1); n = size(V,4); F = fft2(double(V)); h = ng/2-1; kk = [1:h+1, ng-h+1:ng]; keep = [1:h+1, k-h+1:k];
G = zeros(k,k,2,n); G(keep,keep,:,:) = F(kk,kk,:,:); Q = reshape(real(ifft2(G))*(k/ng)^2,[],n);
end
