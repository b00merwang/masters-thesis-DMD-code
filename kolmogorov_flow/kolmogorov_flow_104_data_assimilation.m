% Code 104: tracking Kolmogorov flow from sparse sensors (PROTOCOL_104_data_assimilation.md).
% Exact Koopman Kalman filter vs NN ensemble Kalman filter; tuning on run 3, decision on run 4. No training.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_104'); if ~isfolder(out), mkdir(out); end
assert(~isfile(fullfile(out,'long_104_results.mat')),'Code 104 has already been run.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
M98 = load(fullfile(root,'long_98','long_98_models.mat'),'models','R');
M103 = load(fullfile(root,'long_103','long_103_models.mat'),'nets');
M77 = load(fullfile(root,'long_77','long_77_models.mat'),'m0','bs'); M87 = load(fullfile(root,'long_87','long_87_models.mat'),'Ag');
cfg.S = [16 64]; cfg.grid = {32:64:256, 16:32:256}; cfg.every = 5; cfg.alphas = [0.5 1 2 4]; cfg.N = 100; cfg.infls = [1.0 1.05 1.1];
cfg.spin = 250; cfg.tuneEnd = 2000; cfg.noiseFrac = 0.1; cfg.ntrain = 250;
ri = find(L.cfg.ranks == 200); bas = L.bases{ri}; r = bas.r; B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2};
xbar = mean([B1 B2],2); Xcov = cov([B1 B2]'); m0 = M77.m0; bs = M77.bs; Ag = M87.Ag; R = M98.R;
wR = functions(R.enc).workspace{1}; mR = wR.m; sR = wR.s; nu = R.nu;
models = M98.models; nq = numel(models); nn = toMat(M103.nets);

%% 1. Sensors and observation operators C (sensor values = C x for the POD part of the field)
ns = numel(cfg.S); idx = cell(ns,1); C = cell(ns,1);
for k = 1:ns
    [I,J,F] = ndgrid(cfg.grid{k},cfg.grid{k},1:2); idx{k} = sub2ind([256 256 2],I(:),J(:),F(:)); C{k} = zeros(numel(idx{k}),r);
end
for i = 1:r
    e = zeros(r,1); e(i) = 1; Qr = recon(e,bas);
    for k = 1:ns, C{k}(:,i) = Qr(idx{k}); end
end

%% 2. Sensor noise and truncation error from training snapshots of runs 1-2
it1 = round(linspace(1,size(B1,2),cfg.ntrain)); it2 = round(linspace(1,size(B2,2),cfg.ntrain));
Q1 = readQ(root,1,L.steps{1}(it1),dop); Q2 = readQ(root,2,L.steps{2}(it2),dop); Qt = [Q1 Q2]; Xt = [B1(:,it1) B2(:,it2)]; clear Q1 Q2;
vrms = sqrt(mean(Qt.^2,'all')); sigma = cfg.noiseFrac*vrms;
q1 = Qt(:,1); par = [sum((q1-reshape(recon(Xt(:,1),bas),[],1)).^2), sum(q1.^2)-sum(Xt(:,1).^2)];
fprintf('rms velocity %.4f, sensor noise sigma %.4f; reconstruction check %.4g vs %.4g\n',vrms,sigma,par);
Robs = cell(ns,1); tvar = cell(ns,1);
for k = 1:ns, res = Qt(idx{k},:)-C{k}*Xt; tvar{k} = mean(res.^2,2); Robs{k} = sigma^2*eye(numel(idx{k}))+diag(tvar{k}); end
clear Qt;

%% 3. Model-noise covariances from one-step residuals on runs 1-2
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
fprintf('one-step residual variance: Koopman psi %.3g, global DMD %.3g, NN %.3g\n',trace(Qpsi{1}),trace(Qx),trace(Qu));

%% 4. Run data: truth and noisy sensors
B3 = L.Bs{ri,3};
[X3,Y3] = readRun(root,3,L.steps{3},bas,dop,idx);
fprintf('run 3 re-projection matches Code 71: max diff %.2e\n',max(abs(X3-B3),[],'all'));
[X4,Y4] = readRun(root,4,L.steps{4},bas,dop,idx);
for k = 1:ns
    rng(7); Y3{k} = Y3{k}+sigma*randn(size(Y3{k})); rng(7); Y4{k} = Y4{k}+sigma*randn(size(Y4{k}));
end
fnames = ["Koopman KF","NN EnKF","Koopman EnKF","Global DMD KF","Static estimate"]; nf = numel(fnames);
ctx = struct('models',{models},'R',R,'mR',mR,'sR',sR,'nu',nu,'Qpsi',{Qpsi},'psiMean',{psiMean},'psiCov',{psiCov},'Ptr',{Ptr}, ...
    'Ag',Ag,'Qx',Qx,'xbar',xbar,'Xcov',Xcov,'nn',{nn},'Qu',Qu,'Wtr',{Wtr},'m0',m0,'bs',bs,'cfg',cfg);

%% 5. Tuning on run 3 (saves 251-2000) and development check (2001-end)
T3 = size(X3,2); tune = cfg.spin+1:cfg.tuneEnd; dev = cfg.tuneEnd+1:T3; best = ones(ns,nf); bestI = ones(ns,nf); E3 = cell(ns,nf); D3 = nan(ns,nf);
for k = 1:ns
    for f = 1:nf
        if f == nf, grid = [1 1]; elseif any(f == [2 3]), [ga,gi] = ndgrid(cfg.alphas,cfg.infls); grid = [ga(:) gi(:)]; else, grid = [cfg.alphas(:) ones(numel(cfg.alphas),1)]; end
        e = zeros(size(grid,1),1); t0 = tic;
        for a = 1:size(grid,1), Xh = runFilter(f,grid(a,1),grid(a,2),Y3{k},C{k},Robs{k},ctx); e(a) = score(Xh,X3,xbar,tune); end
        [~,ia] = min(e); best(k,f) = grid(ia,1); bestI(k,f) = grid(ia,2); E3{k,f} = [grid e];
        Xh = runFilter(f,best(k,f),bestI(k,f),Y3{k},C{k},Robs{k},ctx); D3(k,f) = score(Xh,X3,xbar,dev);
        fprintf('run 3, S = %d, %-15s alpha %.1f inflation %.2f: tuning %.3f, development %.3f (%.0f s)\n',cfg.S(k),fnames(f),best(k,f),bestI(k,f),e(ia),D3(k,f),toc(t0));
    end
end

%% 6. Decision run: run 4
T4 = size(X4,2); ev = cfg.spin+1:T4; E4 = nan(ns,nf); Eo = E4; Eb = E4; ERR = cell(ns,nf);
isObs = mod((1:T4)-1,cfg.every) == 0;
for k = 1:ns
    for f = 1:nf
        Xh = runFilter(f,best(k,f),bestI(k,f),Y4{k},C{k},Robs{k},ctx); ERR{k,f} = sum((Xh-X4).^2,1);
        E4(k,f) = score(Xh,X4,xbar,ev); Eo(k,f) = score(Xh,X4,xbar,ev(isObs(ev))); Eb(k,f) = score(Xh,X4,xbar,ev(~isObs(ev)));
    end
    tbl = table(fnames',best(k,:)',bestI(k,:)',E4(k,:)',Eo(k,:)',Eb(k,:)','VariableNames',{'filter','alpha','inflation','E_all','E_at_obs','E_between'});
    fprintf('\nRun 4, S = %d sensors (%d observations every %d saves)\n',cfg.S(k),numel(idx{k}),cfg.every); disp(tbl);
    writetable(tbl,fullfile(out,sprintf('run4_S%d.csv',cfg.S(k))));
end
den = sum((X4(:,ev)-xbar).^2,1); nb = floor(numel(ev)/100); G = zeros(ns,1); CI = zeros(ns,2);
for k = 1:ns
    eK = ERR{k,1}(ev); eN = ERR{k,2}(ev); rng(1); bt = zeros(10000,1);
    for b = 1:10000, s = randi(numel(ev)-99,nb,1); ix = reshape((s+(0:99))',[],1); bt(b) = 1-sqrt(sum(eK(ix))/sum(eN(ix))); end
    G(k) = 1-E4(k,1)/E4(k,2); CI(k,:) = prctile(bt,[2.5 97.5]);
    fprintf('S = %d: Koopman KF vs NN EnKF gain %.1f%%, 95%% interval [%.1f%%, %.1f%%]\n',cfg.S(k),100*G(k),100*CI(k,:));
    fprintf('S = %d: same filter (EnKF), Koopman vs NN model: gain %.1f%%; Koopman KF vs static estimate: gain %.1f%%\n',cfg.S(k),100*(1-E4(k,3)/E4(k,2)),100*(1-E4(k,1)/E4(k,5)));
end
if G(1) > 0.01 && CI(1,1) > 0, verdict = "linear advantage holds on turbulence";
elseif G(1) < -0.01 && CI(1,2) < 0, verdict = "NN EnKF better";
else, verdict = "tie"; end
fprintf('\nPrimary decision (run 4, S = 16): %s\n',verdict);

%% 7. Figure: error over time on run 4, S = 16
cols = [0.80 0.33 0.10; 0.30 0.60 0.25; 0.95 0.60 0.30; 0.15 0.40 0.70; 0.45 0.45 0.45]; sty = {'-','-','--','-',':'};
f = figure('Color','w','Position',[100 100 1200 450]); try, f.Theme = 'light'; catch, end
ax = axes(f); hold(ax,'on'); t = (1:T4)*0.2; den4 = sum((X4(:,ev)-xbar).^2,1); mv = @(v) sqrt(movmean(v,100)./movmean(den4,100));
for ff = 1:nf, plot(ax,t(ev),mv(ERR{1,ff}(ev)),sty{ff},'Color',cols(ff,:),'LineWidth',2); end
set(ax,'Color','w','XColor','k','YColor','k','FontSize',13); xlabel(ax,'time'); ylabel(ax,'relative tracking error (moving average)');
legend(ax,fnames,'Location','northeast','Color','w','TextColor','k'); title(ax,'Run 4, 16 sensors','FontWeight','normal','Color','k');
exportgraphics(f,fullfile(out,'tracking_error_run4.png'),'Resolution',200,'BackgroundColor','white');
exportgraphics(f,fullfile(out,'tracking_error_run4.pdf'),'BackgroundColor','white','ContentType','vector');
save(fullfile(out,'long_104_results.mat'),'cfg','best','bestI','E3','D3','E4','Eo','Eb','G','CI','verdict','sigma','vrms','tvar','-v7');
fprintf('Code 104 finished. Results in %s\n',out);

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
    if mod(t-1,c.cfg.every) == 0, Z = enkfUpdate(Z,H,y0,Y(:,t),Robs,Lr,infl); end
    Xh(:,t) = mR+sR.*mean(Z(1:c.nu,:),2);
end
end

function Xh = enkfNN(alpha,infl,Y,C,Robs,c)
T = size(Y,2); N = c.cfg.N; r = numel(c.m0); rng(21); Z = zeros(5*r,N);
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
