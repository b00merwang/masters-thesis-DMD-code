% One step of the older models on the snapshot of the local EDMD picture (hold-out run 8), with what happens inside each model: window operators (Codes 71, 75),
% network for snapshots with refit (Code 77, d = 5), learned dictionary (Code 152) and stochastic forecaster (Codes 121, 124). Input of model_pictures.py.
% Environment: PIC_IN = index file of model_pictures_nets.py (index0, V), PIC_OUT = file to write, PIC_BIG = drive_mirror with long_157a and long_152.
clear; clc; root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab')); dc = diablo_config('case1'); dop = diablo_operators(dc); big = getenv('PIC_BIG');
fi = getenv('PIC_IN'); fo = getenv('PIC_OUT'); if isfile(fo), delete(fo); end, T0 = tic; wr = @(n,A) put(fo,n,A); o = double(h5read(fi,'/index0'))+1; V = h5read(fi,'/V'); w = 50; r = 200; H = 20;
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','cfg'); ri = find(L.cfg.ranks == r); bas = L.bases{ri}; C = makeC(bas); s = stepsOf(root,8); Q = readQ(root,8,s(o-w:o+H),dop);
d = downsample(Q(:,w+(0:2)),128); fprintf('save %d of run 8, difference from the picture''s snapshots %.1e\n',o,max(abs(d(:)-double(V(:))))); assert(max(abs(d(:)-double(V(:)))) < 1e-3);
B = projectQ(Q,bas); b = B(:,w+1); fe = sum(Q.^2,1); er = @(x,h) sqrt((sum((x-B(:,w+1+h)).^2)+fe(w+1+h)-sum(B(:,w+1+h).^2))/fe(w+1+h)); vb = @(x) vort128(reconQ(x,bas)); fprintf('unchanged: error %.4f; best possible with %d modes %.4f\n',sqrt(sum((Q(:,w+2)-Q(:,w+1)).^2)/fe(w+2)),r,er(B(:,w+2),1));
%% window operators; the network for operators (five nets, five past operators) keeps the last operator, since training made it worse
Bf = [projectQ(readQ(root,8,s(o-w-4:o-w-1),dop),bas) B(:,1:w+1)]; P = zeros(C.q,5); for i = 1:5, P(:,i) = fitWindow(C,Bf(:,i:i+w)); end
M = load(fullfile(root,'long_75','long_75_models.mat')); Z = (P-M.s.mu)./M.s.sigma; x = [Z(:,end); reshape(fliplr(diff(Z,1,2))./M.s.delta,[],1)]; dz = ensembleOut(M.nets,x); fprintf('network for operators: largest predicted change %.1e, selected iterations %s\n',max(abs(dz)),mat2str(M.sel(:,1)'));
A = zeros(r,r,5); for i = 1:5, A(:,:,i) = decode(C,P(:,i)); end, wr('/window/A',A); f = A(:,:,5)*b; wr('/window/forecast',vb(f)); fprintf('last window operator: error %.4f; blocks: %d\n',er(f,1),numel(C.blocks));
S = zeros(128,128,5); for i = 1:5, S(:,:,i) = vort128(Q(:,w-4+i)); end, wr('/window/snapshots',S); S = zeros(128,128,5); for i = 1:5, S(:,:,i) = vb(B(:,w-4+i)); end, wr('/window/snapshots200',S);
%% network for snapshots, then refit
M = load(fullfile(root,'long_77','long_77_models.mat'),'final','cfg','m0','bs'); nets = M.final{M.cfg.ds == 5}; Uw = (B(:,w-3:w+1)-M.m0)./M.bs; u = Uw(:,end)+ensembleOut(nets,reshape(fliplr(Uw),[],1)); xh = M.m0+M.bs.*u;
An = decode(C,fitWindow(C,[B(:,2:w+1) xh])); f = An*b; wr('/snapshot/next',vb(xh)); wr('/snapshot/A',An); wr('/snapshot/forecast',vb(f)); fprintf('network for snapshots: error %.4f, after the refit %.4f\n',er(xh,1),er(f,1));
%% learned dictionary: 100 features, powers of K, five networks averaged. Check: the hold-out score of Code 152
X = matfile(fullfile(big,'long_157a','coords_157a.mat')); sel = X.sel; rk = X.rkAll; A2 = matfile(fullfile(big,'long_157a','models_157a.mat')); mL = A2.mL; sL = A2.sL; D = load(fullfile(big,'long_152','models_152.mat')); D = D.Mn; ch = load(fullfile(big,'long_152','choices_152.mat'),'ch'); ch = ch.ch; assert(ch.rule == 1);
v = []; FEa = X.FE; for i = [8 9], x = X.X(1,i); x = x{1}; x = x(sel{rk == 200},:); org = 51:20:size(x,2)-40; Y = 0; for q = 1:5, Y = Y+nnFore(D{q},(x(:,org)-mL)./sL,20)/5; end
    for j = 1:numel(org), T = x(:,org(j)+(1:20)); fe2 = FEa{i}(org(j)+(1:20)); v(end+1) = sqrt((sum((mL+sL.*Y(:,:,j)-T).^2,'all')+sum(max(fe2-sum(T.^2,1),0)))/sum(fe2)); end, end %#ok<SAGROW>
fprintf('learned dictionary: hold-out Q20 %.6f, Code 152 %.6f\n',sqrt(mean(v.^2)),ch.q); assert(abs(sqrt(mean(v.^2))-ch.q) < 1e-4*ch.q);
u = (b-mL)./sL; Y = 0; for q = 1:5, Y = Y+nnFore(D{q},u,1)/5; end, f = mL+sL.*Y; wr('/learned/forecast',vb(f)); fprintf('learned dictionary: error %.4f; K is %s\n',er(f,1),mat2str(size(D{1}.K)));
G = zeros(ch.nfeat,r); for j = 1:r, e = zeros(r,1); e(j) = 1e-4; G(:,j) = (nnFeat(D{1}.net,u+e)-nnFeat(D{1}.net,u-e))/2e-4; end, [~,j] = sort(vecnorm(G,2,2),'descend'); p = zeros(128,128,3); for i = 1:3, p(:,:,i) = vb(G(j(i),:)'./sL); end
wr('/learned/patterns',p); wr('/learned/K',D{1}.K); wr('/learned/features',nnFeat(D{1}.net,u)); [~,oe] = sort(sL,'descend'); p = zeros(128,128,3); jj = oe([1 9 60]); for i = 1:3, e = zeros(r,1); e(jj(i)) = 1; p(:,:,i) = vb(e); end, wr('/learned/modes',p);
%% stochastic forecaster: Code 124's choice, noise times 1.5; fits and residuals of Code 121
B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2}; m0 = mean([B1 B2],2); bs = std([B1 B2],0,2); pre = bs/sqrt(mean(bs.^2)); U = {(B1-m0)./bs,(B2-m0)./bs}; Ms = cell(1,5); E = Ms; n = 5000;
for q = 1:5
    rf = rfMake(0.25,n,1:r,pre,q); [Gm,Am] = rfGram(U,rf); Ms{q} = rfSolve(Gm,Am,1e-6,rf,r); clear Gm Am
    res = []; for c = 1:2, F = [U{c}; rfFeat(U{c},rf)]; res = [res, U{c}(:,2:end)-Ms{q}.K(1:r,:)*F(:,1:end-1)]; end, E{q} = res; %#ok<AGROW>
end
fprintf('stochastic forecaster: residual rms %.3f (Code 121: 0.26) (%.0f s)\n',sqrt(mean(E{1}.^2,'all')),toc(T0)); u0 = (b-m0)./bs; rng(8); X20 = zeros(r,H,20); Nz = zeros(r,20); D1 = Nz;
for m = 1:20
    q = 1+mod(m-1,5); u = u0; for h = 1:H, p = Ms{q}.K(1:r,:)*[u; rfFeat(u,Ms{q}.rf)]; e = 1.5*E{q}(:,randi(size(E{q},2))); u = p+e; X20(:,h,m) = m0+bs.*u; if h == 1, Nz(:,m) = bs.*e; D1(:,m) = m0+bs.*p; end, end
end
p = zeros(128,128,4); g = p; for m = 1:4, p(:,:,m) = vb(Nz(:,m)); g(:,:,m) = vb(X20(:,1,m)); end, wr('/stochastic/noise',p); wr('/stochastic/members1',g); wr('/stochastic/plain',vb(D1(:,1))); wr('/stochastic/K',Ms{1}.K(1:r,1:400));
for m = 1:4, p(:,:,m) = vb(X20(:,H,m)); end, wr('/stochastic/members20',p); wr('/stochastic/mean20',vb(mean(X20(:,H,:),3))); wr('/stochastic/truth20',vort128(Q(:,w+1+H))); wr('/stochastic/mean1',vb(mean(X20(:,1,:),3)));
p = zeros(128,128,3); for j = 1:3, p(:,:,j) = vb(Ms{1}.rf.W(j,:)'.*pre./bs); end, wr('/stochastic/patterns',p); fprintf('stochastic: error of the mean after 1 save %.4f, after 20 %.4f; one member %.4f (%.0f s)\n',er(mean(X20(:,1,:),3),1),er(mean(X20(:,H,:),3),H),er(X20(:,1,1),1),toc(T0));
wr('/now',vort128(Q(:,w+1))); wr('/truth',vort128(Q(:,w+2))); wr('/done',1);

function put(f,n,A), h5create(f,n,size(A)); h5write(f,n,double(A)); end
function W = vort128(Q), V = downsample(Q,128); n = 128; kx = [0:n/2-1, 0, -n/2+1:-1]'; W = real(ifft2(1i*kx.*fft2(V(:,:,2))-1i*kx'.*fft2(V(:,:,1)))); end
function F = nnFeat(net,Xs), F = double(extractdata(forward(net,dlarray(Xs,"CB")))); end
function Y = nnFore(M,U0,H), r = size(U0,1); Y = zeros(r,H,size(U0,2)); Z = [U0; nnFeat(M.net,U0)]; for h = 1:H, Z = M.K*Z; Y(:,h,:) = reshape(Z(1:r,:),r,1,[]); end, end
function C = makeC(bas)
C.r = bas.r; C.blocks = bas.blocks; next = 1;
for j = 1:numel(C.blocks)
    b = C.blocks{j}; n = (2-b.real_mode)*b.m^2;
    C.blocks{j}.indices = next:next+n-1; next = next+n;
end
C.q = next-1;
end
function p = fitWindow(C,Bw)
X = Bw(:,1:end-1); Y = Bw(:,2:end); p = zeros(C.q,1);
for j = 1:numel(C.blocks)
    b = C.blocks{j}; m = b.m;
    if b.real_mode, x = X(b.rows,:); y = Y(b.rows,:);
    else
        x = (X(b.rows(1:m),:)+1i*X(b.rows(m+1:end),:))/sqrt(2);
        y = (Y(b.rows(1:m),:)+1i*Y(b.rows(m+1:end),:))/sqrt(2);
    end
    [Uu,D,Vv] = svd(x,'econ'); sd = diag(D); keep = sd > max(size(x))*eps(max(sd));
    A = ((y*Vv(:,keep))./sd(keep)')*Uu(:,keep)';
    if b.real_mode, p(b.indices) = real(A(:)); else, p(b.indices) = [real(A(:));imag(A(:))]; end
end
end
function A = decode(C,p)
A = zeros(C.r);
for j = 1:numel(C.blocks)
    b = C.blocks{j}; m = b.m; v = p(b.indices); re = reshape(v(1:m*m),m,m);
    if b.real_mode, A(b.rows,b.rows) = re;
    else, im = reshape(v(m*m+1:end),m,m); A(b.rows,b.rows) = [re,-im;im,re]; end
end
end
function v = ensembleOut(nets,x)
v = 0; dx = dlarray(x,"CB");
for s = 1:numel(nets), v = v+double(extractdata(forward(nets{s},dx))); end
v = v/numel(nets);
end
function F = rfFeat(U,rf), F = sqrt(2/size(rf.W,1))*cos(rf.W*(rf.pre.*U(rf.sel,:))+rf.b); end
function rf = rfMake(scale,N,sel,pre,seed), d = numel(sel); rng(seed); rf.W = scale*randn(N,d)/sqrt(d); rf.b = 2*pi*rand(N,1); rf.sel = sel; rf.pre = pre; end
function [G,A] = rfGram(segs,rf)
n = size(rf.W,1)+size(segs{1},1); G = zeros(n); A = zeros(n);
for q = 1:numel(segs), P = [segs{q}; rfFeat(segs{q},rf)]; X = P(:,1:end-1); Y = P(:,2:end); G = G+X*X'; A = A+Y*X'; end
end
function M = rfSolve(G,A,lam,rf,r), M.rf = rf; M.r = r; M.K = A/(G+lam*mean(diag(G))*eye(size(G))); end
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
