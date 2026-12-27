% Code 160c: seconds per training step of the three FNOs of Code 157 on one GPU and on the CPU (PROTOCOL_160_efficiency_all_models.md).
% C160_DEV = cpu or gpu. Fresh networks of the chosen size take steps of Code 157's own training function on windows of training run 1:
% 3 steps to warm up, then 20 on the GPU or 3 on the CPU are timed together. The networks are thrown away. sol_160/step160.py does the
% same for the diffusion model and the U-Net. C160_DRY = 1: the sizes of Code 157's dry run.
clear; clc;
root = fullfile(userpath,'drive_mirror'); DRY = strcmp(getenv('C160_DRY'),'1'); DEV = getenv('C160_DEV'); assert(ismember(DEV,{'cpu','gpu'}),'set C160_DEV to cpu or gpu'); gpu = strcmp(DEV,'gpu');
sfx = ''; if DRY, sfx = '_dry'; end; out = fullfile(root,['long_160' sfx]); if ~isfolder(out), mkdir(out); end; h5 = '/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow/sol_diffusion/kf128_trainval.h5';
cfg = struct('depth',4,'batch',16,'R',4,'lr',1e-3,'proj',128,'gpu',gpu); if DRY, cfg.proj = 16; cfg.batch = 8; end; nT = 3; if gpu, nT = 20; end; nW = 3;
if gpu, g = gpuDevice; hw = g.Name; else, [~,hw] = system('lscpu | grep "Model name" | cut -d: -f2'); hw = strtrim(hw); end
V = h5read(h5,'/run_1/V',[1 1 1 1],[128 128 2 200]); R = struct('name',{},'modes',{},'width',{},'grid',{},'seconds_per_step',{},'steps',{},'hours',{},'loss_finite',{});
for kind = ["FNO-64" "FNO-128" "FNO-128 two saves"; "b" "f" "g"]
    d = fullfile(root,"long_157"+kind(2)+sfx); cf = fullfile(d,"choices_157"+kind(2)+".mat"); if ~isfile(cf), fprintf('%s: no final choice yet, left out\n',kind(1)); continue; end
    C = load(cf,'ch'); ch = C.ch; P0 = load(fullfile(d,"prep_157"+kind(2)+".mat"),'vm','vs'); X = V; if kind(2) == "b", X = trunc(V,64); end; Dv = struct('Vn',{{(single(X)-P0.vm)./P0.vs}},'idx',[ones(190,1) (2:191)']);
    if kind(2) == "g", tr = @fnoTrain157G; ini = @fnoInitG; else, tr = @fnoTrain157; ini = @fnoInit; end
    P = tr(ini(ch.modes,ch.width,cfg,1),Dv,cfg,nW,1,ch.modes,'',Inf); ok = all(isfinite(P.W1(:))); P = ini(ch.modes,ch.width,cfg,1); if gpu, wait(gpuDevice); end
    t = tic; P = tr(P,Dv,cfg,nT,1,ch.modes,'',Inf); if gpu, wait(gpuDevice); end; s = toc(t)/nT; clear P
    R(end+1) = struct('name',kind(1),'modes',ch.modes,'width',ch.width,'grid',size(X,1),'seconds_per_step',s,'steps',ch.iters,'hours',s*ch.iters/3600,'loss_finite',ok); %#ok<SAGROW>
    fprintf('%-18s modes %d width %d on %s (%s): %.3f s per step, %d steps -> %.1f hours\n',kind(1),ch.modes,ch.width,DEV,hw,s,ch.iters,s*ch.iters/3600);
end
info = struct('device',DEV,'hardware',hw,'threads',maxNumCompThreads,'node',strtrim(getenv('SLURMD_NODENAME')),'timed_steps',nT,'dry',DRY,'date',char(datetime('now'))); save(fullfile(out,"step_matlab_"+DEV+".mat"),'R','info');
fid = fopen(fullfile(out,"step_matlab_"+DEV+".json"),'w'); fprintf(fid,'%s',jsonencode(struct('info',info,'rows',{num2cell(R)}),'PrettyPrint',true)); fclose(fid); fprintf('Code 160c (%s) finished\n',DEV);

function v = trunc(x,ng)
% 128 x 128 fields on a coarser ng x ng grid
n = size(x,1); F = fft2(double(x)); h = ng/2-1; keep = [1:h+1, n-h+1:n]; G = zeros(ng,ng,2,size(x,4)); kk = [1:h+1, ng-h+1:ng]; G(kk,kk,:,:) = F(keep,keep,:,:); v = real(ifft2(G))*(ng/n)^2;
end
% ============================================================== copied unchanged from Codes 157b and 157f
function [P,el] = fnoTrain157(P,Dv,cfg,nIt,seed,m,ck,ckMin,stopAt)
% Code 154's fnoTrain with a checkpoint (parameters, Adam state, iteration and random-number state) every ckMin
% minutes, resumed if present, so a stopped job continues exactly where it was. stopAt (dry-run test only) saves a
% checkpoint at that iteration and returns, as if the job had been stopped. el: training seconds, all segments.
if nargin < 9, stopAt = Inf; end
rng(1000+seed); avg = []; avgsq = []; N = size(Dv.idx,1); it0 = 1; tck = tic; tseg = tic; el0 = 0;
if ~isempty(ck) && isfile(ck)
    S = load(ck); P = structfun(@(x) dlarray(onDev(x,cfg)),S.P,'UniformOutput',false); avg = structfun(@(x) dlarray(onDev(x,cfg)),S.avg,'UniformOutput',false);
    avgsq = structfun(@(x) dlarray(onDev(x,cfg)),S.avgsq,'UniformOutput',false); it0 = S.it+1; rng(S.rs); el0 = S.el; fprintf('     resumed at iteration %d (%.0f s of training before)\n',it0,el0);
end
for it = it0:nIt
    j = Dv.idx(randi(N,cfg.batch,1),:); X0 = zeros(size(Dv.Vn{j(1,1)},1),size(Dv.Vn{j(1,1)},2),2,cfg.batch,'single'); T = zeros([size(X0) cfg.R],'single');
    for b = 1:cfg.batch, X0(:,:,:,b) = Dv.Vn{j(b,1)}(:,:,:,j(b,2)); for r = 1:cfg.R, T(:,:,:,b,r) = Dv.Vn{j(b,1)}(:,:,:,j(b,2)+r); end, end
    [loss,g] = dlfeval(@fnoLoss,P,dlarray(onDev(double(X0),cfg)),dlarray(onDev(double(T),cfg)),m,cfg.depth); [P,avg,avgsq] = adamupdate(P,g,avg,avgsq,it,oneCycle(it,nIt,cfg.lr));
    if mod(it,max(1,round(nIt/5))) == 0, fprintf('     seed %d iteration %d/%d loss %.4f\n',seed,it,nIt,double(gather(extractdata(loss)))); end
    if ~isempty(ck) && (toc(tck) > 60*ckMin || it == stopAt) && it < nIt
        gx = @(s) structfun(@(x) gather(extractdata(x)),s,'UniformOutput',false); Sv = struct('P',gx(P),'avg',gx(avg),'avgsq',gx(avgsq),'it',it,'rs',rng,'el',el0+toc(tseg));
        tmp = [ck(1:end-4) '_tmp.mat']; save(tmp,'-struct','Sv','-v7.3','-nocompression'); movefile(tmp,ck,'f'); tck = tic;
        if it == stopAt, P = []; el = el0+toc(tseg); return; end
    end
end
P = structfun(@(x) gather(extractdata(x)),P,'UniformOutput',false); P.m = m; P.depth = cfg.depth; el = el0+toc(tseg);
end
function P = fnoInit(m,w,cfg,seed)
rng(seed); P = struct(); P.Wl = randn(w,2)/sqrt(2); P.bl = zeros(w,1);
for l = 1:cfg.depth
    P.(sprintf('Sr%d',l)) = randn(m,m,w,w,4)/(w*w); P.(sprintf('Si%d',l)) = randn(m,m,w,w,4)/(w*w);
    P.(sprintf('Wp%d',l)) = randn(w,w)/sqrt(w); P.(sprintf('bp%d',l)) = zeros(w,1);
end
P.W1 = randn(cfg.proj,w)/sqrt(w); P.b1 = zeros(cfg.proj,1); P.W2 = randn(2,cfg.proj)/sqrt(cfg.proj)*0.1; P.b2 = zeros(2,1);
P = structfun(@(x) dlarray(onDev(x,cfg)),P,'UniformOutput',false);
end
function [loss,g] = fnoLoss(P,X0,T,m,depth)
x = X0; loss = 0; R = size(T,5);
for r = 1:R, x = fnoStep(P,x,m,depth); Tr = T(:,:,:,:,r); loss = loss+mean(sqrt(sum((x-Tr).^2,[1 2 3]))./(sqrt(sum(Tr.^2,[1 2 3]))+1e-6),'all'); end
loss = loss/R; g = dlgradient(loss,P);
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
function y = pw(W,b,x), [n1,n2,ci,B] = size(x); y = reshape(permute(reshape(W*reshape(permute(x,[3 1 2 4]),ci,[])+b,[],n1,n2,B),[2 3 1 4]),n1,n2,[],B); end
function y = gelu(x), y = 0.5*x.*(1+erf(x/sqrt(2))); end
function a = onDev(a,cfg), if cfg.gpu, a = gpuArray(a); end, end
function lr = oneCycle(it,total,lmax)
w = max(1,round(0.3*total));
if it <= w, lr = lmax*(0.04+0.96*it/w); else, lr = max(lmax*0.5*(1+cos(pi*(it-w)/max(1,total-w))),1e-6); end
end
% ============================================================== copied from Code 157g (two past saves), names with a G added
function [P,el] = fnoTrain157G(P,Dv,cfg,nIt,seed,m,ck,ckMin,stopAt)
% Code 154's fnoTrain with a checkpoint (parameters, Adam state, iteration and random-number state) every ckMin
% minutes, resumed if present, so a stopped job continues exactly where it was. stopAt (dry-run test only) saves a
% checkpoint at that iteration and returns, as if the job had been stopped. el: training seconds, all segments.
if nargin < 9, stopAt = Inf; end
rng(1000+seed); avg = []; avgsq = []; N = size(Dv.idx,1); it0 = 1; tck = tic; tseg = tic; el0 = 0;
if ~isempty(ck) && isfile(ck)
    S = load(ck); P = structfun(@(x) dlarray(onDev(x,cfg)),S.P,'UniformOutput',false); avg = structfun(@(x) dlarray(onDev(x,cfg)),S.avg,'UniformOutput',false);
    avgsq = structfun(@(x) dlarray(onDev(x,cfg)),S.avgsq,'UniformOutput',false); it0 = S.it+1; rng(S.rs); el0 = S.el; fprintf('     resumed at iteration %d (%.0f s of training before)\n',it0,el0);
end
for it = it0:nIt
    j = Dv.idx(randi(N,cfg.batch,1),:); n = size(Dv.Vn{j(1,1)},1); X0 = zeros(n,n,4,cfg.batch,'single'); T = zeros(n,n,2,cfg.batch,cfg.R,'single');
    for b = 1:cfg.batch, X0(:,:,:,b) = twoSaves(Dv.Vn{j(b,1)},j(b,2)); for r = 1:cfg.R, T(:,:,:,b,r) = Dv.Vn{j(b,1)}(:,:,:,j(b,2)+r); end, end
    [loss,g] = dlfeval(@fnoLossG,P,dlarray(onDev(double(X0),cfg)),dlarray(onDev(double(T),cfg)),m,cfg.depth); [P,avg,avgsq] = adamupdate(P,g,avg,avgsq,it,oneCycle(it,nIt,cfg.lr));
    if mod(it,max(1,round(nIt/5))) == 0, fprintf('     seed %d iteration %d/%d loss %.4f\n',seed,it,nIt,double(gather(extractdata(loss)))); end
    if ~isempty(ck) && (toc(tck) > 60*ckMin || it == stopAt) && it < nIt
        gx = @(s) structfun(@(x) gather(extractdata(x)),s,'UniformOutput',false); Sv = struct('P',gx(P),'avg',gx(avg),'avgsq',gx(avgsq),'it',it,'rs',rng,'el',el0+toc(tseg));
        tmp = [ck(1:end-4) '_tmp.mat']; save(tmp,'-struct','Sv','-v7.3','-nocompression'); movefile(tmp,ck,'f'); tck = tic;
        if it == stopAt, P = []; el = el0+toc(tseg); return; end
    end
end
P = structfun(@(x) gather(extractdata(x)),P,'UniformOutput',false); P.m = m; P.depth = cfg.depth; el = el0+toc(tseg);
end
function P = fnoInitG(m,w,cfg,seed)
rng(seed); P = struct(); P.Wl = randn(w,4)/sqrt(4); P.bl = zeros(w,1);
for l = 1:cfg.depth
    P.(sprintf('Sr%d',l)) = randn(m,m,w,w,4)/(w*w); P.(sprintf('Si%d',l)) = randn(m,m,w,w,4)/(w*w);
    P.(sprintf('Wp%d',l)) = randn(w,w)/sqrt(w); P.(sprintf('bp%d',l)) = zeros(w,1);
end
P.W1 = randn(cfg.proj,w)/sqrt(w); P.b1 = zeros(cfg.proj,1); P.W2 = randn(2,cfg.proj)/sqrt(cfg.proj)*0.1; P.b2 = zeros(2,1);
P = structfun(@(x) dlarray(onDev(x,cfg)),P,'UniformOutput',false);
end
function [loss,g] = fnoLossG(P,X0,T,m,depth)
x = X0; loss = 0; R = size(T,5);
for r = 1:R, y = fnoStepG(P,x,m,depth); x = cat(3,y,x(:,:,1:2,:)); Tr = T(:,:,:,:,r); loss = loss+mean(sqrt(sum((y-Tr).^2,[1 2 3]))./(sqrt(sum(Tr.^2,[1 2 3]))+1e-6),'all'); end
loss = loss/R; g = dlgradient(loss,P);
end
function Y = fnoStepG(P,Xin,m,depth)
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
function X = twoSaves(V,org), X = cat(3,V(:,:,:,org),V(:,:,:,org-1)); end % the current save and the one before it, 4 channels
