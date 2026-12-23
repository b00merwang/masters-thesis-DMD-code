% Code 106 (part 1): robustness checks for the Koopman Kalman filter result, runs 3 and 4 (PROTOCOL_106_da_robustness.md).
% Adds a decaying static baseline, a random sensor layout, 20% noise and a 200-member NN EnKF. No training, no retuning.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_106'); if ~isfolder(out), mkdir(out); end
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
M98 = load(fullfile(root,'long_98','long_98_models.mat'),'models','R');
M103 = load(fullfile(root,'long_103','long_103_models.mat'),'nets');
M77 = load(fullfile(root,'long_77','long_77_models.mat'),'m0','bs'); M87 = load(fullfile(root,'long_87','long_87_models.mat'),'Ag');
P105 = load(fullfile(root,'long_105','long_105_results.mat'),'best','bestI','cfg');
cfg.alphas = [0.5 1 2 4]; cfg.N = 100; cfg.spin = 250; cfg.tuneEnd = 2000; cfg.ntrain = 250; cfg.every = 25;
ri = find(L.cfg.ranks == 200); bas = L.bases{ri}; r = bas.r; B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2};
xbar = mean([B1 B2],2); Xcov = cov([B1 B2]'); m0 = M77.m0; bs = M77.bs; Ag = M87.Ag; R = M98.R;
wR = functions(R.enc).workspace{1}; mR = wR.m; sR = wR.s; nu = R.nu;
models = M98.models; nq = numel(models); nn = toMat(M103.nets);

%% Sensor layouts: 4x4 grid, 8x8 grid, 16 random points (rng(3))
rng(3); pr = randperm(256*256,16); [Ir,Jr] = ind2sub([256 256],pr);
lay = {ndgridIdx(32:64:256), ndgridIdx(16:32:256), [sub2ind([256 256 2],Ir,Jr,ones(1,16)), sub2ind([256 256 2],Ir,Jr,2*ones(1,16))]'};
nl = numel(lay); C = cell(nl,1); for k = 1:nl, C{k} = zeros(numel(lay{k}),r); end
for i = 1:r
    e = zeros(r,1); e(i) = 1; Qr = recon(e,bas);
    for k = 1:nl, C{k}(:,i) = Qr(lay{k}); end
end
%% Configurations (layout, reading interval, noise fraction, tuned alpha/inflation index into Code 105: [interval, sensor count])
% 1 primary: 4x4 grid, every 25, 10%;  2: 8x8, every 25;  3: 4x4, every 10;  4: 8x8, every 10;
% 5: 16 random points, every 25 (settings of 1);  6: 4x4, every 25, 20% noise (settings of 1)
cf = struct('name',{'grid16_every25','grid64_every25','grid16_every10','grid64_every10','random16_every25','grid16_every25_noise20'}, ...
    'lay',{1,2,1,2,3,1},'every',{25,25,10,10,25,25},'noise',{0.1,0.1,0.1,0.1,0.1,0.2},'p105',{[2 1],[2 2],[1 1],[1 2],[2 1],[2 1]});
ncf = numel(cf);

%% Training statistics: noise level and truncation error at the sensors (runs 1-2)
it1 = round(linspace(1,size(B1,2),cfg.ntrain)); it2 = round(linspace(1,size(B2,2),cfg.ntrain));
Qt = [readQ(root,1,L.steps{1}(it1),dop), readQ(root,2,L.steps{2}(it2),dop)]; Xt = [B1(:,it1) B2(:,it2)];
vrms = sqrt(mean(Qt.^2,'all')); tvar = cell(nl,1); for k = 1:nl, tvar{k} = mean((Qt(lay{k},:)-C{k}*Xt).^2,2); end; clear Qt;

%% Model-noise covariances (runs 1-2)
Qpsi = cell(nq,1); psiMean = Qpsi; psiCov = Qpsi; Ptr = cell(nq,1);
for q = 1:nq
    P1 = lift(models{q}.net,R.enc(B1)); P2 = lift(models{q}.net,R.enc(B2)); K = models{q}.K;
    D = [P1(:,2:end)-K*P1(:,1:end-1), P2(:,2:end)-K*P2(:,1:end-1)];
    Qpsi{q} = cov(D'); psiMean{q} = mean([P1 P2],2); psiCov{q} = cov([P1 P2]'); Ptr{q} = [P1 P2];
end
Dg = [B1(:,2:end)-Ag*B1(:,1:end-1), B2(:,2:end)-Ag*B2(:,1:end-1)]; Qx = cov(Dg');
U1 = (B1-m0)./bs; U2 = (B2-m0)./bs; Du = [];
for U = {U1,U2}
    Uq = U{1}; n = size(Uq,2); Z = zeros(5*r,n-5);
    for kk = 0:4, Z(kk*r+(1:r),:) = Uq(:,(5:n-1)-kk); end
    Du = [Du, Uq(:,6:n)-(Z(1:r,:)+nnStep(nn,Z))]; %#ok<AGROW>
end
Qu = cov(Du'); Wtr = {U1,U2};
ctx = struct('models',{models},'R',R,'mR',mR,'sR',sR,'nu',nu,'Qpsi',{Qpsi},'psiMean',{psiMean},'psiCov',{psiCov},'Ptr',{Ptr}, ...
    'Ag',Ag,'Qx',Qx,'xbar',xbar,'Xcov',Xcov,'nn',{nn},'Qu',Qu,'Wtr',{Wtr},'m0',m0,'bs',bs,'cfg',cfg,'Nover',[]);
fnames = ["Koopman KF","NN EnKF","Koopman EnKF","Global DMD KF","Static (held)","Static (decaying)","NN EnKF, N = 200"]; nf = numel(fnames);
assert(~isfile(fullfile(out,'part1_results.mat')),'Code 106 part 1 has already been run.');
%% Runs 3 and 4
B3 = L.Bs{ri,3}; [X3,Y3] = readRun(root,3,L.steps{3},bas,dop,lay); assert(max(abs(X3-B3),[],'all') == 0);
[X4,Y4] = readRun(root,4,L.steps{4},bas,dop,lay);
tune = cfg.spin+1:cfg.tuneEnd; ev4 = cfg.spin+1:size(X4,2); rho = cell(ncf,1); RES = cell(ncf,1);
for j = 1:ncf
    k = cf(j).lay; rng(7); Y3n = Y3{k}+cf(j).noise*vrms*randn(size(Y3{k})); rng(7); Y4n = Y4{k}+cf(j).noise*vrms*randn(size(Y4{k}));
    rho{j} = fitRho(cf(j),ctx,X3,Y3n,C{k},tvar{k},vrms,xbar,tune);
    [E,ERR] = evalAll(cf(j),ctx,X4,Y4n,C{k},tvar{k},vrms,xbar,rho{j},P105,ev4,j == 1);
    gS = gainCI(ERR{1}(ev4),ERR{6}(ev4),10000); gN = gainCI(ERR{1}(ev4),ERR{2}(ev4),10000);
    RES{j} = struct('E',E,'gS',gS,'gN',gN);
    fprintf('\n%s (run 4): %s\n',cf(j).name,strjoin(compose('%s %.3f',fnames(~isnan(E))',E(~isnan(E))'),'; '));
    fprintf('  Koopman KF vs decaying static: %.1f%% [%.1f%%, %.1f%%]; vs NN EnKF: %.1f%% [%.1f%%, %.1f%%]; rho(end) = %.2f\n',100*gS,100*gN,rho{j}(end));
end
save(fullfile(out,'setup_106.mat'),'rho','cf','lay','tvar','vrms','-v7');
save(fullfile(out,'part1_results.mat'),'RES','rho','cf','fnames','-v7');
fprintf('Code 106 part 1 finished.\n');

% =============================================================== helpers
function [E,ERR] = evalAll(cf,c,X,Ys,C,tvar,vrms,xbar,rho,P105,ev,doN200)
% runs every filter for one configuration on one run; returns scores over saves ev and per-save squared errors
nf = 7; E = nan(1,nf); ERR = cell(1,nf); c.cfg.every = cf.every;
Robs = (cf.noise*vrms)^2*eye(size(C,1))+diag(tvar);
ie = cf.p105(1); k = cf.p105(2);
for f = 1:nf
    if f == 7 && ~doN200, continue; end
    fo = f; c.Nover = []; if f == 7, fo = 2; c.Nover = 200; end
    if fo == 6
        Xh = runFilter(5,1,1,Ys,C,Robs,c); tau = mod((1:size(X,2))-1,cf.every); Xh = xbar+rho(tau+1).*(Xh-xbar);
    else
        Xh = runFilter(fo,P105.best(ie,k,fo),P105.bestI(ie,k,fo),Ys,C,Robs,c);
    end
    ERR{f} = sum((Xh-X).^2,1); E(f) = score(Xh,X,xbar,ev);
end
end

function rho = fitRho(cf,c,X,Ys,C,tvar,vrms,xbar,ix)
% best decay of the held static estimate toward the mean, one factor per time since reading, least squares on ix
c.cfg.every = cf.every; Robs = (cf.noise*vrms)^2*eye(size(C,1))+diag(tvar);
Xs = runFilter(5,1,1,Ys,C,Robs,c); tau = mod((1:size(X,2))-1,cf.every); rho = zeros(1,cf.every);
for p = 0:cf.every-1
    j = ix(tau(ix) == p); a = Xs(:,j)-xbar; b = X(:,j)-xbar; rho(p+1) = min(max(sum(a.*b,'all')/sum(a.^2,'all'),0),1);
end
end

function g = gainCI(eK,eO,nboot)
rng(1); n = numel(eK); nb = floor(n/100); bt = zeros(nboot,1);
for b = 1:nboot, s0 = randi(n-99,nb,1); ix = reshape((s0+(0:99))',[],1); bt(b) = 1-sqrt(sum(eK(ix))/sum(eO(ix))); end
g = [1-sqrt(sum(eK)/sum(eO)), prctile(bt,[2.5 97.5])];
end

function ix = ndgridIdx(g)
[I,J,F] = ndgrid(g,g,1:2); ix = sub2ind([256 256 2],I(:),J(:),F(:));
end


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
    if mod(t-1,c.cfg.every) == 0, Z = enkfUpdate(Z,H,y0,Y(:,t),Robs,Lr,infl); end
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
    if mod(t-1,c.cfg.every) == 0, Z = enkfUpdate(Z,H,y0,Y(:,t),Robs,Lr,infl); end
    Xh(:,t) = c.m0+c.bs.*mean(Z(1:r,:),2);
end
end

function Z = enkfUpdate(Z,H,y0,y,Robs,Lr,infl)
N = size(Z,2); zm = mean(Z,2); A = infl*(Z-zm); Z = zm+A; HA = H*A;
Sm = HA*HA'/(N-1)+Robs; Kg = (A*HA'/(N-1))/Sm; Yp = y+Lr*randn(numel(y),N);
Z = Z+Kg*(Yp-H*Z-y0);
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
