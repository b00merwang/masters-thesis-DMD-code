% Code 107 (part A): close the remaining weaknesses of the data-assimilation result, runs 3 and 4
% (PROTOCOL_107_da_close_gaps.md). Adds one-step models, ETKF, heavy-tailed noise; selects the best Koopman and best NN
% filter on run 3. No training.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_107'); if ~isfolder(out), mkdir(out); end
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
M98 = load(fullfile(root,'long_98','long_98_models.mat'),'models','R'); M90 = load(fullfile(root,'long_90','long_90_models.mat'),'models');
M103 = load(fullfile(root,'long_103','long_103_models.mat'),'nets');
M77 = load(fullfile(root,'long_77','long_77_models.mat'),'final','cfg','m0','bs'); M87 = load(fullfile(root,'long_87','long_87_models.mat'),'Ag');
cfg.alphas = [0.5 1 2 4]; cfg.infls = [1.0 1.05 1.1]; cfg.N = 100; cfg.spin = 250; cfg.tuneEnd = 2000; cfg.ntrain = 250; cfg.every = 25;
ri = find(L.cfg.ranks == 200); bas = L.bases{ri}; r = bas.r; B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2};
xbar = mean([B1 B2],2); Xcov = cov([B1 B2]'); m0 = M77.m0; bs = M77.bs; Ag = M87.Ag; R = M98.R;
wR = functions(R.enc).workspace{1};
base = struct('models',{{}},'R',R,'mR',[],'sR',[],'nu',R.nu,'Qpsi',{{}},'psiMean',{{}},'psiCov',{{}},'Ptr',{{}}, ...
    'Ag',Ag,'Qx',[],'xbar',xbar,'Xcov',Xcov,'nn',{{}},'Qu',[],'Wtr',{{(B1-m0)./bs,(B2-m0)./bs}},'m0',m0,'bs',bs,'cfg',cfg,'Nover',[],'etkf',false);
Dg = [B1(:,2:end)-Ag*B1(:,1:end-1), B2(:,2:end)-Ag*B2(:,1:end-1)]; base.Qx = cov(Dg');
cx.ms = modelCtx(base,M98.models,wR.m,wR.s,toMat(M103.nets),B1,B2);                     % multi-step Koopman (Code 98) + multi-step NN (Code 103)
cx.os = modelCtx(base,M90.models,m0,bs,toMat(M77.final{M77.cfg.ds == 5}),B1,B2);        % one-step Koopman (Code 90) + one-step NN (Code 77)
vnames = ["Koopman KF (20-step model)","NN EnKF (20-step NN)","Koopman EnKF (20-step)","Global DMD KF","Static (held)","Static (decaying)", ...
    "NN EnKF (20-step NN, N = 200)","Koopman KF (one-step model)","NN EnKF (one-step NN)","NN ETKF (20-step NN)","NN ETKF (one-step NN)"]; nv = numel(vnames);
koopPool = [1 8]; nnPool = [2 7 9 10 11];
%% Sensor layouts: 4x4 grid, 8x8 grid, 16 random points (rng(3))
rng(3); pr = randperm(256*256,16); [Ir,Jr] = ind2sub([256 256],pr);
lay = {ndgridIdx(32:64:256), ndgridIdx(16:32:256), [sub2ind([256 256 2],Ir,Jr,ones(1,16)), sub2ind([256 256 2],Ir,Jr,2*ones(1,16))]'};
nl = numel(lay); C = cell(nl,1); for k = 1:nl, C{k} = zeros(numel(lay{k}),r); end
for i = 1:r
    e = zeros(r,1); e(i) = 1; Qr = recon(e,bas);
    for k = 1:nl, C{k}(:,i) = Qr(lay{k}); end
end
%% Configurations; 'tune' = index of the configuration whose run-3 tuning is reused (itself for 1-4)
cf = struct('name',{'grid16_every25','grid64_every25','grid16_every10','grid64_every10','random16_every25','grid16_every25_noise20','grid16_every25_heavytail'}, ...
    'lay',{1,2,1,2,3,1,1},'every',{25,25,10,10,25,25,25},'noise',{0.1,0.1,0.1,0.1,0.1,0.2,0.1},'kind',{'g','g','g','g','g','g','t3'},'tune',{1,2,3,4,1,1,1});
ncf = numel(cf);
it1 = round(linspace(1,size(B1,2),cfg.ntrain)); it2 = round(linspace(1,size(B2,2),cfg.ntrain));
Qt = [readQ(root,1,L.steps{1}(it1),dop), readQ(root,2,L.steps{2}(it2),dop)]; Xt = [B1(:,it1) B2(:,it2)];
vrms = sqrt(mean(Qt.^2,'all')); tvar = cell(nl,1); for k = 1:nl, tvar{k} = mean((Qt(lay{k},:)-C{k}*Xt).^2,2); end; clear Qt;
Rof = @(j) (cf(j).noise*vrms)^2*eye(numel(lay{cf(j).lay}))+diag(tvar{cf(j).lay});
assert(~isfile(fullfile(out,'setup_107.mat')),'Code 107 part A has already been run.');
B3 = L.Bs{ri,3}; [X3,Y3r] = readRun(root,3,L.steps{3},bas,dop,lay); assert(max(abs(X3-B3),[],'all') == 0);
[X4,Y4r] = readRun(root,4,L.steps{4},bas,dop,lay);
tune = cfg.spin+1:cfg.tuneEnd; ev4 = cfg.spin+1:size(X4,2);
par = nan(ncf,nv,2); rho = cell(ncf,1); tuneE = nan(ncf,nv);
for j = 1:4     % tune every variant for the four base configurations on run 3
    k = cf(j).lay; Y3 = addNoise(Y3r{k},cf(j).noise*vrms,cf(j).kind); Ro = Rof(j);
    for v = [1:5 7:nv]
        if v == 5, grid = [1 1]; elseif any(v == [2 3 7 9 10 11]), [ga,gi] = ndgrid(cfg.alphas,cfg.infls); grid = [ga(:) gi(:)]; else, grid = [cfg.alphas(:) ones(4,1)]; end
        if v == 7 && j ~= 1, continue; end
        e = zeros(size(grid,1),1);
        for a = 1:size(grid,1), e(a) = score(runVariant(v,grid(a,1),grid(a,2),Y3,C{k},Ro,cx,xbar,[],cf(j).every),X3,xbar,tune); end
        [tuneE(j,v),ia] = min(e); par(j,v,:) = grid(ia,:);
    end
    Xs = runVariant(5,1,1,Y3,C{k},Ro,cx,xbar,[],cf(j).every); rho{j} = fitRho(Xs,X3,xbar,tune,cf(j).every);
    tuneE(j,6) = score(xbar+rho{j}(mod((1:size(X3,2))-1,cf(j).every)+1).*(Xs-xbar),X3,xbar,tune); par(j,6,:) = [1 1];
    fprintf('\n%s tuning (run 3): %s\n',cf(j).name,strjoin(compose('%s %.3f',vnames(~isnan(tuneE(j,:)))',tuneE(j,~isnan(tuneE(j,:)))'),'; '));
end
for j = 5:ncf   % reuse settings; rho refitted for its own noise and layout
    par(j,:,:) = par(cf(j).tune,:,:); k = cf(j).lay; Y3 = addNoise(Y3r{k},cf(j).noise*vrms,cf(j).kind);
    rho{j} = fitRho(runVariant(5,1,1,Y3,C{k},Rof(j),cx,xbar,[],cf(j).every),X3,xbar,tune,cf(j).every);
end
% pre-registered selection on run 3 (configuration 1's tuning errors): best Koopman filter and best NN filter
[~,a] = min(tuneE(1,koopPool)); kStar = koopPool(a); [~,a] = min(tuneE(1,nnPool)); nStar = nnPool(a);
fprintf('\nSelected on run 3: Koopman side = %s; NN side = %s\n',vnames(kStar),vnames(nStar));
save(fullfile(out,'setup_107.mat'),'par','rho','kStar','nStar','cf','vnames','tuneE','-v7');
RES = cell(ncf,1);
for j = 1:ncf
    k = cf(j).lay; Y4 = addNoise(Y4r{k},cf(j).noise*vrms,cf(j).kind); Ro = Rof(j); E = nan(1,nv); ERR = cell(1,nv);
    for v = 1:nv
        if v == 7 && j ~= 1, continue; end
        Xh = runVariant(v,par(j,v,1),par(j,v,2),Y4,C{k},Ro,cx,xbar,rho{j},cf(j).every); ERR{v} = sum((Xh-X4).^2,1); E(v) = score(Xh,X4,xbar,ev4);
    end
    gS = gainCI(ERR{kStar}(ev4),ERR{6}(ev4),10000); gN = gainCI(ERR{kStar}(ev4),ERR{nStar}(ev4),10000);
    bestNN = min(E(nnPool)); RES{j} = struct('E',E,'gS',gS,'gN',gN);
    fprintf('\n%s (run 4): %s\n',cf(j).name,strjoin(compose('%s %.3f',vnames(~isnan(E))',E(~isnan(E))'),'; '));
    fprintf('  selected Koopman vs decaying static: %.1f%% [%.1f%%, %.1f%%]; vs selected NN: %.1f%% [%.1f%%, %.1f%%]; best NN variant on run 4: %.3f\n',100*gS,100*gN,bestNN);
end
save(fullfile(out,'partA_results.mat'),'RES','-v7');
fprintf('Code 107 part A finished.\n');

% =============================================================== helpers
function Xh = runFilter(f,alpha,infl,Y,C,Robs,c)
switch f
    case 1, Xh = 0;
        for q = 1:numel(c.models)
            H = [C*diag(c.sR), zeros(size(C,1),size(c.models{q}.K,1)-c.nu)];
            Z = kf(c.models{q}.K,alpha*c.Qpsi{q},H,C*c.mR,Robs,Y,c.psiMean{q},c.psiCov{q},c.cfg.every);
            Xh = Xh+(c.mR+c.sR.*Z(1:c.nu,:))/numel(c.models);
        end
    case 2
        Xh = enkfNN(alpha,infl,Y,C,Robs,c);
    case 3, Xh = 0;
        for q = 1:numel(c.models)
            H = [C*diag(c.sR), zeros(size(C,1),size(c.models{q}.K,1)-c.nu)];
            Xh = Xh+enkfLin(c.models{q}.K,alpha*c.Qpsi{q},H,C*c.mR,Robs,Y,c.Ptr{q},c,q,c.mR,c.sR,infl)/numel(c.models);
        end
    case 4
        Z = kf(c.Ag,alpha*c.Qx,C,zeros(size(C,1),1),Robs,Y,c.xbar,c.Xcov,c.cfg.every); Xh = Z;
    case 5
        T = size(Y,2); Xh = zeros(numel(c.xbar),T); G = c.Xcov*C'/(C*c.Xcov*C'+Robs); x = c.xbar;
        for t = 1:T
            if mod(t-1,c.cfg.every) == 0, x = c.xbar+G*(Y(:,t)-C*c.xbar); end
            Xh(:,t) = x;
        end
end
end

function Z = kf(A,Qm,H,y0,Robs,Y,z0,P0,every)
T = size(Y,2); n = numel(z0); Z = zeros(n,T); z = z0; P = P0; I = eye(n);
for t = 1:T
    if t > 1, z = A*z; P = A*P*A'+Qm; end
    if mod(t-1,every) == 0
        Sm = H*P*H'+Robs; Kg = (P*H')/Sm; z = z+Kg*(Y(:,t)-H*z-y0); P = (I-Kg*H)*P; P = (P+P')/2;
    end
    Z(:,t) = z;
end
end

function Xh = enkfLin(A,Qm,H,y0,Robs,Y,Ptr,c,q,mR,sR,infl)
T = size(Y,2); N = c.cfg.N; rng(11+q); Z = Ptr(:,randi(size(Ptr,2),1,N)); Lq = sqrtPSD(Qm); Lr = chol(Robs,'lower');
Xh = zeros(c.nu,T);
for t = 1:T
    if t > 1, Z = A*Z+Lq*randn(size(Z)); end
    if mod(t-1,c.cfg.every) == 0, Z = enkfUpdate(Z,H,y0,Y(:,t),Robs,Lr,infl,c.etkf); end
    Xh(:,t) = mR+sR.*mean(Z(1:c.nu,:),2);
end
end

function Xh = enkfNN(alpha,infl,Y,C,Robs,c)
T = size(Y,2); N = c.cfg.N; if isfield(c,'Nover') && ~isempty(c.Nover), N = c.Nover; end; r = numel(c.m0); rng(21); Z = zeros(5*r,N);
for i = 1:N
    w = c.Wtr{randi(2)}; t0 = randi([5 size(w,2)]); Z(:,i) = reshape(fliplr(w(:,t0-4:t0)),[],1);
end
H = [C*diag(c.bs), zeros(size(C,1),4*r)]; y0 = C*c.m0; Lq = sqrtPSD(alpha*c.Qu); Lr = chol(Robs,'lower'); Xh = zeros(r,T);
for t = 1:T
    if t > 1, u = Z(1:r,:)+nnStep(c.nn,Z)+Lq*randn(r,N); Z = [u; Z(1:4*r,:)]; end
    if mod(t-1,c.cfg.every) == 0, Z = enkfUpdate(Z,H,y0,Y(:,t),Robs,Lr,infl,c.etkf); end
    Xh(:,t) = c.m0+c.bs.*mean(Z(1:r,:),2);
end
end

function Z = enkfUpdate(Z,H,y0,y,Robs,Lr,infl,etkf)
N = size(Z,2); zm = mean(Z,2); A = infl*(Z-zm); HA = H*A;
if nargin > 7 && etkf
    % deterministic ensemble transform Kalman filter (symmetric square root)
    S = HA/sqrt(N-1); Ri = diag(1./diag(Robs)); Cm = S'*Ri*S; [V,D] = eig((Cm+Cm')/2); d = max(diag(D),0);
    w = V*diag(1./(1+d))*V'*(S'*Ri*(y-H*zm-y0)); T = V*diag(1./sqrt(1+d))*V';
    Z = zm+A*w/sqrt(N-1)+A*T;
else
    Z = zm+A; Sm = HA*HA'/(N-1)+Robs; Kg = (A*HA'/(N-1))/Sm; Yp = y+Lr*randn(numel(y),N);
    Z = Z+Kg*(Yp-H*Z-y0);
end
end

function Ls = sqrtPSD(Q), [V,D] = eig((Q+Q')/2); Ls = V*diag(sqrt(max(diag(D),0))); end
function E = score(Xh,X,xbar,ix), E = sqrt(sum((Xh(:,ix)-X(:,ix)).^2,'all')/sum((X(:,ix)-xbar).^2,'all')); end

function nn = toMat(nets)
nn = cell(numel(nets),1);
for s = 1:numel(nets)
    Lr = nets{s}.Learnables; v = @(l,p) double(extractdata(Lr.Value{strcmp(Lr.Layer,l) & strcmp(Lr.Parameter,p)}));
    ly = unique(Lr.Layer,'stable'); nn{s} = struct('W1',v(ly{1},'Weights'),'b1',v(ly{1},'Bias'),'W2',v(ly{2},'Weights'),'b2',v(ly{2},'Bias'));
end
end
function d = nnStep(nn,Z)
d = 0; for s = 1:numel(nn), d = d+(nn{s}.W2*tanh(nn{s}.W1*Z+nn{s}.b1)+nn{s}.b2)/numel(nn); end
end
function P = lift(net,X), P = [X; double(extractdata(forward(net,dlarray(X,"CB"))))]; end

function Qr = recon(x,bas)
F = zeros(256,256,2);
for t = 1:numel(bas.blocks)
    b = bas.blocks{t}; xb = x(b.rows); k = size(b.U,2);
    if b.real_mode, v = b.U*xb; else, v = b.U*((xb(1:k)+1i*xb(k+1:end))/sqrt(2)); end
    F(:,b.f,:) = reshape(v,256,1,2);
end
Qr = ifft(F*sqrt(256),[],2,'symmetric');
end

function [Xr,Ys] = readRun(root,i,s,bas,dop,idx)
Xr = zeros(bas.r,numel(s)); Ys = cell(numel(idx),1); for k = 1:numel(idx), Ys{k} = zeros(numel(idx{k}),numel(s)); end
for first = 1:50:numel(s)
    cols = first:min(first+49,numel(s)); Q = readQ(root,i,s(cols),dop);
    for k = 1:numel(idx), Ys{k}(:,cols) = Q(idx{k},:); end
    F = fft(reshape(Q,256,256,2,[]),[],2)/sqrt(256);
    for t = 1:numel(bas.blocks)
        b = bas.blocks{t}; fb = reshape(F(:,b.f,:,:),512,[]);
        if b.real_mode, Xr(b.rows,cols) = b.U'*real(fb);
        else, cc = b.U'*fb; Xr(b.rows,cols) = sqrt(2)*[real(cc);imag(cc)]; end
    end
    if mod(first-1,1000) == 0, fprintf('  run %d: read %d of %d\n',i,cols(end),numel(s)); end
end
end

function Q = readQ(root,i,ts,op)
Q = zeros(2*256*256,numel(ts));
for j = 1:numel(ts)
    s = diablo_restart('read',fullfile(root,sprintf('long_run_%d',i),sprintf('diablo.saved.%07d',ts(j))));
    Q(:,j) = [reshape(diablo_transform('inverse',s.u_hat,op),[],1); reshape(diablo_transform('inverse',s.w_hat,op),[],1)];
end
end

function c2 = modelCtx(c,models,mR,sR,nnSet,B1,B2)
% context for one Koopman model set (encoding mR, sR) and one NN set; residual covariances on runs 1-2
c2 = c; c2.models = models; c2.mR = mR; c2.sR = sR; nq = numel(models); r = numel(mR);
for q = 1:nq
    P1 = lift(models{q}.net,(B1-mR)./sR); P2 = lift(models{q}.net,(B2-mR)./sR); K = models{q}.K;
    D = [P1(:,2:end)-K*P1(:,1:end-1), P2(:,2:end)-K*P2(:,1:end-1)];
    c2.Qpsi{q} = cov(D'); c2.psiMean{q} = mean([P1 P2],2); c2.psiCov{q} = cov([P1 P2]'); c2.Ptr{q} = [P1 P2];
end
c2.nn = nnSet; Du = [];
for U = {(B1-c.m0)./c.bs,(B2-c.m0)./c.bs}
    Uq = U{1}; n = size(Uq,2); Z = zeros(5*r,n-5);
    for kk = 0:4, Z(kk*r+(1:r),:) = Uq(:,(5:n-1)-kk); end
    Du = [Du, Uq(:,6:n)-(Z(1:r,:)+nnStep(nnSet,Z))]; %#ok<AGROW>
end
c2.Qu = cov(Du');
end

function Xh = runVariant(v,alpha,infl,Y,C,Robs,cx,xbar,rho,every)
% v: 1 Koopman KF multi-step | 2 NN EnKF multi-step | 3 Koopman EnKF | 4 global DMD KF | 5 static held | 6 static decaying
%    7 NN EnKF multi-step N=200 | 8 Koopman KF one-step | 9 NN EnKF one-step | 10 NN ETKF multi-step | 11 NN ETKF one-step
c = cx.ms; c.cfg.every = every; c.etkf = false; c.Nover = [];
switch v
    case {1,3,4,5}, Xh = runFilter(v,alpha,infl,Y,C,Robs,c);
    case 2, Xh = runFilter(2,alpha,infl,Y,C,Robs,c);
    case 6, Xh = runFilter(5,1,1,Y,C,Robs,c); tau = mod((1:size(Y,2))-1,every); Xh = xbar+rho(tau+1).*(Xh-xbar);
    case 7, c.Nover = 200; Xh = runFilter(2,alpha,infl,Y,C,Robs,c);
    case 8, c = cx.os; c.cfg.every = every; c.etkf = false; c.Nover = []; Xh = runFilter(1,alpha,infl,Y,C,Robs,c);
    case 9, c = cx.os; c.cfg.every = every; c.etkf = false; c.Nover = []; Xh = runFilter(2,alpha,infl,Y,C,Robs,c);
    case 10, c.etkf = true; Xh = runFilter(2,alpha,infl,Y,C,Robs,c);
    case 11, c = cx.os; c.cfg.every = every; c.etkf = true; c.Nover = []; Xh = runFilter(2,alpha,infl,Y,C,Robs,c);
end
end

function rho = fitRho(Xs,X,xbar,ix,every)
tau = mod((1:size(X,2))-1,every); rho = zeros(1,every);
for p = 0:every-1
    j = ix(tau(ix) == p); a = Xs(:,j)-xbar; b = X(:,j)-xbar; rho(p+1) = min(max(sum(a.*b,'all')/sum(a.^2,'all'),0),1);
end
end

function g = gainCI(eK,eO,nboot)
rng(1); n = numel(eK); nb = floor(n/100); bt = zeros(nboot,1);
for b = 1:nboot, s0 = randi(n-99,nb,1); ix = reshape((s0+(0:99))',[],1); bt(b) = 1-sqrt(sum(eK(ix))/sum(eO(ix))); end
g = [1-sqrt(sum(eK)/sum(eO)), prctile(bt,[2.5 97.5])];
end

function Y = addNoise(Y,sd,kind)
rng(7);
if strcmp(kind,'t3'), z = randn(size(Y)); ch = sum(randn([size(Y) 3]).^2,3); Y = Y+sd/sqrt(3)*z./sqrt(ch/3);
else, Y = Y+sd*randn(size(Y)); end
end

function ix = ndgridIdx(g)
[I,J,F] = ndgrid(g,g,1:2); ix = sub2ind([256 256 2],I(:),J(:),F(:));
end
