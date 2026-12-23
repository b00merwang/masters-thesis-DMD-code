% GPU check for Code 154's network functions (copied verbatim from kolmogorov_flow_154_fno.m) on random data, no
% thesis data: GPU vs CPU forward map, real-arithmetic vs fft2 spectral layer, real gradients, a short forecast, and the
% time per training iteration at the largest base setting (modes 16, width 32) and the largest extension (32, 64).
rng(0); cfg = struct('depth',4,'batch',16,'R',4,'lr',1e-3,'proj',128); cfg.gpu = canUseGPU(); ng = 64; fprintf('GPU %d\n',cfg.gpu);
if cfg.gpu, g = gpuDevice; fprintf('%s, %.0f GB\n',g.Name,g.TotalMemory/2^30); end
Vn = {randn(ng,ng,2,300,'single')}; Dv = struct('Vn',{Vn},'idx',[ones(290,1) (1:290)']);
P = fnoInit(4,4,cfg,7); x = dlarray(onDev(randn(ng,ng,2,2),cfg)); y1 = gather(extractdata(fnoStep(P,x,4,4))); y2 = gather(extractdata(fnoStepFFT(P,x,4,4)));
Ph = structfun(@(z) dlarray(gather(extractdata(z))),P,'UniformOutput',false); y3 = extractdata(fnoStep(Ph,dlarray(gather(extractdata(x))),4,4));
[~,gc] = dlfeval(@fnoLoss,P,x,dlarray(onDev(randn(ng,ng,2,2,4),cfg)),4,4); gr = all(cellfun(@(f) isreal(gather(extractdata(gc.(f)))),fieldnames(gc)));
fprintf('real-arithmetic vs fft2 %.2e, GPU vs CPU %.2e, gradients real %d\n',max(abs(y1-y2),[],'all')/max(abs(y2),[],'all'),max(abs(y1-y3),[],'all')/max(abs(y3),[],'all'),gr);
assert(max(abs(y1-y2),[],'all') <= 1e-10*max(abs(y2),[],'all') && max(abs(y1-y3),[],'all') <= 1e-10*max(abs(y3),[],'all') && gr,'check failed');
for mw = [16 32; 32 64]'
    M = fnoTrain(fnoInit(mw(1),mw(2),cfg,1),Dv,cfg,3,1,mw(1)); tic; M = fnoTrain(fnoInit(mw(1),mw(2),cfg,1),Dv,cfg,20,1,mw(1)); t = toc/20;
    Y = fnoFore(M,Vn{1}(:,:,:,1:100),20,cfg); assert(all(isfinite(Y(:))),'forecast not finite');
    fprintf('modes %d, width %d: %.3f s per iteration -> 4235 iterations %.2f h; 20-step forecast of 100 origins %s\n',mw,t,4235*t/3600,mat2str(size(Y)));
end
fprintf('GPU-CHECK-OK\n');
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
function lr = oneCycle(it,total,lmax)
w = max(1,round(0.3*total));
if it <= w, lr = lmax*(0.04+0.96*it/w); else, lr = max(lmax*0.5*(1+cos(pi*(it-w)/max(1,total-w))),1e-6); end
end
