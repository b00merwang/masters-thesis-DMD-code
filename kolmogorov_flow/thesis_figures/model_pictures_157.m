% One step of the EDMD, two-scale, reservoir and FNO models of Code 157 on the snapshot of the local EDMD picture (hold-out run 8), with what happens
% inside each model. Input of model_pictures.py. Environment: PIC_IN = file of model_pictures_nets.py (index0, V), PIC_OUT = file to write.
% The final models are only read. Helpers below are copied unchanged from kolmogorov_flow_157e_test.m; fnoLayers is fnoStep with its layers kept.
clear; clc; root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab')); dc = diablo_config('case1'); dop = diablo_operators(dc);
dA = fullfile(root,'long_157a'); dC = fullfile(root,'long_157c'); dG = fullfile(root,'long_157g'); fi = getenv('PIC_IN'); fo = getenv('PIC_OUT'); if isfile(fo), delete(fo); end, k = 256; T0 = tic;
o = double(h5read(fi,'/index0'))+1; V = h5read(fi,'/V'); wr = @(n,A) put(fo,n,A); s = stepsOf(root,8); Q = readQ(root,8,s(o-1:o+1),dop);
d = downsample(Q,128); fprintf('save %d of run 8, difference from the picture''s snapshots %.1e\n',o,max(abs(d(:)-double(V(:))))); assert(max(abs(d(:)-double(V(:)))) < 1e-3);
en = sum(Q(:,3).^2); er = @(P) sqrt(sum((P-Q(:,3)).^2)/en); fprintf('unchanged: error %.4f\n',er(Q(:,2)));
M = matfile(fullfile(dA,'coords_157a.mat')); bases = M.bases; bt = bases{end}; sel = M.sel; rkAll = M.rkAll; s1000 = sel{rkAll == 1000}; X = projectQ(Q,bt);
vg = @(P) vort128(P); C0 = @(rows,c) reconQ(full(sparse(rows(:),1,c(:),bt.r,1)),bt);
%% EDMD with random features and the two-scale model
A = load(fullfile(dA,'models_157a.mat')); ch = A.ch; r = A.r; nA = numel(A.seeds); U = (X(A.selC,:)-A.m1)./A.s1; Ub = (X(A.selB,:)-A.mL)./A.sL; Y = 0; Y1 = [];
for q = 1:nA
    rf = rfMakeT(ch.type,ch.scale,ch.N,r,A.pre,A.seeds(q)); y = rfFore(A.Ks{q},rf,U(:,2),1,A.st); Y = Y+y/nA;
    if q == 1
        P = zeros(128,128,3); for j = 1:3, P(:,:,j) = vg(C0(A.selC,rf.W(j,:)'.*A.pre./A.s1)); end, wr('/edmd/patterns',P); f = rfFeat(U(:,2),rf)*sqrt(ch.N); wr('/edmd/features',f(1:1600)); wr('/edmd/K',A.Ks{1}(1:200,[1:200 r+(1:200)]));
    end
end
[P1,P2] = bothScales(Y,A,U,Ub,2,1,A.chS.d); F1 = C0(A.selC,P1); F2 = C0(A.selC,P2); wr('/edmd/forecast',vg(F1)); wr('/twoscale/forecast',vg(F2)); fprintf('EDMD: error %.4f; two-scale model: error %.4f (%.0f s)\n',er(F1),er(F2),toc(T0));
[~,oe] = sort(A.s1,'descend'); P = zeros(128,128,3); jj = oe([1 9 60]); for j = 1:3, P(:,:,j) = vg(C0(A.selC(jj(j)),1)); end, wr('/edmd/modes',P); wr('/edmd/coordinates',U(oe(1:60),2));
nowL = C0(A.selC(A.big),X(A.selC(A.big),2)); nowS = C0(A.selC(A.small),X(A.selC(A.small),2)); befS = C0(A.selC(A.small),X(A.selC(A.small),1)); wr('/twoscale/nowL',vg(nowL)); wr('/twoscale/nowS',vg(nowS)); wr('/twoscale/beforeS',vg(befS));
wr('/twoscale/nextL',vg(C0(A.selC(A.big),P1(A.big)))); wr('/twoscale/nextS',vg(C0(A.selC(A.small),P2(A.small)))); fprintf('small scales: %.4f of the energy\n',sum(nowS.^2)/sum(Q(:,2).^2)); clear A rf y
%% reservoir computer (the warm-up on past saves is kept, although the chosen spectral radius 0 and leak rate 1 leave no memory)
Cr = load(fullfile(dC,'models_157c.mat')); c = Cr.ch; Xw = projectQ(readQ(root,8,s(o-Cr.wu:o),dop),bt); Ur = (Xw(s1000,:)-Cr.m1)./Cr.s1; Y = 0;
for q = 1:numel(Cr.seeds)
    E = esnMake(c.Nr,c.rho,c.sigma,c.leak,1000,Cr.pre,Cr.seeds(q)); Y = Y+esnFore(Cr.Ks{q},E,Ur,size(Ur,2),1,Cr.st,Cr.wu)/numel(Cr.seeds);
    if q == 1, a = tanh(E.Win*(E.pre.*Ur(:,end))+E.b); wr('/reservoir/nodes',a(1:1600)); wr('/reservoir/K',Cr.Ks{1}(1:200,[c.Nr+(1:200) 1:200])); fprintf('nonzero weights between nodes: %d\n',nnz(E.W)); end
end
F = C0(s1000,Cr.m1+Cr.s1.*Y); wr('/reservoir/forecast',vg(F)); fprintf('reservoir (%d nodes, rho %g, leak %g): error %.4f (%.0f s)\n',c.Nr,c.rho,c.leak,er(F),toc(T0)); clear Cr E
%% FNO on the 128 x 128 grid with two past saves
B = load(fullfile(dG,'choices_157g.mat'),'ch'); Ph = load(fullfile(dG,'prep_157g.mat'),'vm','vs'); Vn = (V-Ph.vm)./Ph.vs; xin = cat(3,Vn(:,:,:,2),Vn(:,:,:,1)); Y = 0; cfg = struct('gpu',false); nH = numel(B.ch.files);
for q = 1:nH
    S = load(B.ch.files{q},'v'); y = fnoFore(S.v.M,xin,1,cfg); Y = Y+double(y)/nH;
    if q == 1
        [yy,h,low] = fnoLayers(structfun(@double,rmfield(S.v.M,{'m','depth'}),'UniformOutput',false),double(xin),S.v.M.m,S.v.M.depth); fprintf('layers kept: difference from the forecast %.1e; m = %d, depth %d, width %d\n',max(abs(yy(:)-double(y(:)))),S.v.M.m,S.v.M.depth,size(h{1},3));
        for l = 1:numel(h), sd = squeeze(std(h{l},0,[1 2])); [~,j] = sort(sd,'descend'); wr(sprintf('/fno/layer%d',l-1),h{l}(:,:,j(1:4))); end
        for l = 1:numel(low), sd = squeeze(std(low{l},0,[1 2])); [~,j] = sort(sd,'descend'); wr(sprintf('/fno/spectral%d',l),low{l}(:,:,j(1:4))); end
        dy = (double(y)-double(Vn(:,:,:,2))).*double(Ph.vs); wr('/fno/change',vort(dy)); 
    end
end
Fv = Y.*double(Ph.vs)+double(Ph.vm); wr('/fno/forecast',vort(Fv)); fprintf('FNO: error %.4f (%.0f s)\n',er(upsample(Fv,k)),toc(T0)); wr('/truth',vg(Q(:,3))); wr('/now',vg(Q(:,2))); wr('/before',vg(Q(:,1))); wr('/done',1);

function put(f,n,A), h5create(f,n,size(A)); h5write(f,n,double(A)); end
function W = vort(V), n = size(V,1); kx = [0:n/2-1, 0, -n/2+1:-1]'; W = real(ifft2(1i*kx.*fft2(double(V(:,:,2)))-1i*kx'.*fft2(double(V(:,:,1))))); end
function W = vort128(Q), W = vort(downsample(Q,128)); end
function [Y,H,L] = fnoLayers(P,Xin,m,depth)
% fnoStep, also returning the channels after the lift and after every layer (H) and the part of every layer that comes from the lowest modes (L)
[n1,n2,~,B] = size(Xin); x = pw(P.Wl,P.bl,Xin); H = {x}; L = {}; w = size(x,3); m2 = 2*m; [A1r,A1i,B1r,B1i] = dftMats(n1,m); [A2r,A2i,B2r,B2i] = dftMats(n2,m);
for l = 1:depth
    X2 = reshape(x,n1,[]); Tr = reshape(A1r*X2,m2,n2,[]); Ti = reshape(A1i*X2,m2,n2,[]);
    Fr = pagemtimes(Tr,A2r.')-pagemtimes(Ti,A2i.'); Fi = pagemtimes(Tr,A2i.')+pagemtimes(Ti,A2r.');
    Xr = reshape(permute(reshape(Fr,m2,m2,w,B),[4 3 1 2]),B,w,[]); Xi = reshape(permute(reshape(Fi,m2,m2,w,B),[4 3 1 2]),B,w,[]);
    Wr = blk(P.(sprintf('Sr%d',l))); Wi = blk(P.(sprintf('Si%d',l))); Wr = reshape(permute(Wr,[3 4 1 2]),w,w,[]); Wi = reshape(permute(Wi,[3 4 1 2]),w,w,[]);
    Yr = permute(reshape(pagemtimes(Xr,Wr)-pagemtimes(Xi,Wi),B,w,m2,m2),[3 4 2 1]); Yi = permute(reshape(pagemtimes(Xr,Wi)+pagemtimes(Xi,Wr),B,w,m2,m2),[3 4 2 1]);
    Y2r = reshape(Yr,m2,[]); Y2i = reshape(Yi,m2,[]); Zr = reshape(B1r*Y2r-B1i*Y2i,n1,m2,[]); Zi = reshape(B1r*Y2i+B1i*Y2r,n1,m2,[]);
    xs = reshape(pagemtimes(Zr,B2r.')-pagemtimes(Zi,B2i.'),n1,n2,w,B); L{l} = xs; %#ok<AGROW>
    x = xs+pw(P.(sprintf('Wp%d',l)),P.(sprintf('bp%d',l)),x); if l < depth, x = gelu(x); end, H{l+1} = x; %#ok<AGROW>
end
Y = Xin(:,:,1:2,:)+pw(P.W2,P.b2,gelu(pw(P.W1,P.b1,x)));
end
function [P1,P2] = bothScales(Y,A,U,Ub,org,H,d)
% EDMD and two-scale forecasts in physical coordinates from the EDMD's standardized forecast Y: in the two-scale model the
% small-scale model, driven by the EDMD's large scales, replaces modes 201-1000
P1 = A.m1+A.s1.*Y; P2 = P1; P2(A.small,:,:) = A.m1(A.small)+A.s1(A.small).*smallFore(A.Ksm,U(A.small,:),Ub,(P1(A.big,:,:)-A.mL)./A.sL,org,H,d,A.phi);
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
function s = stepsOf(root,i)
d = dir(fullfile(root,sprintf('long_run_%d',i),'diablo.saved.*')); s = sort(cellfun(@(x) str2double(x(end-6:end)),{d.name})); s = s(251:end);
end
function V = downsample(Q,ng)
k = 256; n = size(Q,2); F = fft2(reshape(Q,k,k,2,n)); h = ng/2-1; keep = [1:h+1, k-h+1:k];
G = zeros(ng,ng,2,n); kk = [1:h+1, ng-h+1:ng]; G(kk,kk,:,:) = F(keep,keep,:,:); V = real(ifft2(G))*(ng/k)^2;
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
