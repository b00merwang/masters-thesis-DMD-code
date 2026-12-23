% diag75_blowup: Code 75 setup, one seed trained 100 iterations; per-horizon holdout error
% and spectral radius of the predicted operators at checkpoints. Fitting data only (run 2 holdout).
% Follows PROTOCOL_75_history_nn_control.md (committed before the run).
% Run 3 and run 4 are not read.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_75');   % diag75_blowup writes blowup_*.csv here if ~isfolder(out), mkdir(out); end
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
cfg.w = 50; cfg.hz = [1 5 10 20]; cfg.origin_every = 20; cfg.holdout = 1000; cfg.width = 32;
cfg.seeds = 1:5; cfg.l2 = 1e-6; cfg.max_iterations = 600; cfg.check_every = 10; cfg.patience = 100;
cfg.stride = 2; H = max(cfg.hz);
ri = find(L.cfg.ranks == 200); bas = L.bases{ri}; C = makeC(bas); r = C.r; q = C.q;
B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2}; B3 = L.Bs{ri,3}; n2 = size(B2,2)-cfg.holdout;
wts = zeros(q,1); for t = 1:numel(C.blocks), wts(C.blocks{t}.indices) = 2-C.blocks{t}.real_mode; end

%% Operators for every window in runs 1-2
fprintf('Fitting operators...\n'); P1 = allFits(C,B1,cfg.w); P2 = allFits(C,B2,cfg.w);
e1 = cfg.w+6:size(B1,2); e2 = cfg.w+6:n2;              % training targets (window ends)
e1 = e1(1:cfg.stride:end); e2 = e2(1:cfg.stride:end);
trainP = [P1(:,[e1-1 e1]) P2(:,[e2-1 e2])];
s.mu = mean(trainP,2); s.sigma = max(std(trainP,0,2),1e-6);
Z1 = (P1-s.mu)./s.sigma; Z2 = (P2-s.mu)./s.sigma;
dz = [diff(Z1(:,cfg.w+1:end),1,2) diff(Z2(:,cfg.w+1:n2),1,2)];
s.delta = max(std(dz,0,2),1e-3); clear dz trainP
[X,Yz,B0,BY] = buildSet(Z1,B1,e1,s); [X2,Yz2,B02,BY2] = buildSet(Z2,B2,e2,s);
X = [X X2]; Yz = [Yz Yz2]; B0 = [B0 B02]; BY = [BY BY2]; clear X2 Yz2 B02 BY2
N = size(X,2); fprintf('%d training targets, %d inputs\n',N,size(X,1));
frozen_op = mean(wts.*((X(1:q,:)-Yz)./s.delta).^2,'all');
frozen_flow = mean((applyOps(C,s.mu+s.sigma.*X(1:q,:),B0)-BY).^2,'all');
field_scale = frozen_flow/frozen_op;

%% Holdout (last 1000 saves of run 2)
ho = n2+5:25:size(B2,2)-H; Zh0 = cell(numel(ho),1);
for j = 1:numel(ho), Zh0{j} = Z2(:,ho(j)-4:ho(j)); end
hscore = @(models) holdRatio(models,Zh0,B2,ho,C,s,H);
frozen_hold = hscore({}); fprintf('Holdout frozen-DMD ratio %.4f\n',frozen_hold);

%% Blowup diagnostic: one seed, fixed checkpoints, per-horizon holdout errors
checks = [10 25 50 100]; rng(1); net = zeroNet(size(X,1),cfg.width,q); st = lbfgsState(HistorySize=20);
dlX = dlarray(X,"CB"); dlY = dlarray(Yz,"CB");
lossf = @(m) dlfeval(@opLoss,m,dlX,dlY,B0,BY,C,s,wts,field_scale,cfg.l2);
curves = zeros(numel(checks)+1,H); rad = zeros(numel(checks)+1,H); lossv = zeros(numel(checks)+1,1);
[curves(1,:),rad(1,:)] = horizonCurve({},Zh0,B2,ho,C,s,H); lossv(1) = NaN; k = 1;
for it = 1:max(checks)
    [net,st] = lbfgsupdate(net,lossf,st,LineSearchMethod="strong-wolfe",MaxNumLineSearchIterations=40,NumLossFunctionOutputs=2);
    if ismember(it,checks)
        k = k+1; lossv(k) = double(extractdata(st.Loss)); [curves(k,:),rad(k,:)] = horizonCurve({net},Zh0,B2,ho,C,s,H);
        fprintf('it %d: loss %.4g, ratio at 1/5/10/20 steps %s, max radius %.3f\n',it,lossv(k),mat2str(curves(k,[1 5 10 20]),3),max(rad(k,:)));
    end
end
iters = [0 checks]';
T = array2table([iters lossv curves],'VariableNames',[{'iteration','loss'} cellstr("ratio_h"+(1:H))]);
Rt = array2table([iters rad],'VariableNames',[{'iteration'} cellstr("max_radius_h"+(1:H))]);
writetable(T,fullfile(out,'blowup_curves.csv')); writetable(Rt,fullfile(out,'blowup_radius.csv'));
disp(T(:,[1 2 3 7 12 22]));

% =============================================================== helpers
function [v,rad] = horizonCurve(models,Zh0,B,origins,C,s,H)
num = zeros(1,H); den = zeros(1,H); rad = zeros(1,H);
for j = 1:numel(origins)
    o = origins(j); P = rollHist(models,Zh0{j},C,s,H); b = B(:,o);
    for h = 1:H
        if any(~isfinite(P(:,h))), num(h:end) = Inf; break; end
        A = decode(C,P(:,h)); rad(h) = max(rad(h),max(abs(eig(A))));
        b = A*b; num(h) = num(h)+sum((b-B(:,o+h)).^2); den(h) = den(h)+sum((B(:,o)-B(:,o+h)).^2);
    end
end
v = sqrt(cumsum(num)./cumsum(den));
end

function P = allFits(C,B,w)
P = NaN(C.q,size(B,2));
for e = w+1:size(B,2), P(:,e) = fitWindow(C,B(:,e-w:e)); end
end

function [X,Yz,B0,BY] = buildSet(Z,B,ends,s)
q = size(Z,1); X = zeros(5*q,numel(ends)); Yz = zeros(q,numel(ends));
for n = 1:numel(ends)
    e = ends(n); X(:,n) = historyInput(Z(:,e-5:e-1),s.delta); Yz(:,n) = Z(:,e);
end
B0 = B(:,ends-1); BY = B(:,ends);
end

function x = historyInput(Zh,delta), x = [Zh(:,end); reshape(fliplr(diff(Zh,1,2))./delta,[],1)]; end

function net = zeroNet(nin,width,nout)
layers = [featureInputLayer(nin,Normalization="none"); fullyConnectedLayer(width); tanhLayer
    fullyConnectedLayer(nout,WeightsInitializer="zeros",BiasInitializer="zeros")];
net = dlupdate(@double,dlnetwork(layers));
end

function z = ensembleStep(models,x,s)
q = numel(s.mu); if isempty(models), z = x(1:q,:); return; end
v = zeros(q,size(x,2)); dx = dlarray(x,"CB");
for j = 1:numel(models), v = v+double(extractdata(forward(models{j},dx))); end
z = x(1:q,:)+s.delta.*v/numel(models);
end

function P = rollHist(models,Zh,C,s,H)
P = NaN(C.q,H);
for h = 1:H
    z = ensembleStep(models,historyInput(Zh,s.delta),s);
    if any(~isfinite(z)), break; end
    P(:,h) = s.mu+s.sigma.*z; Zh = [Zh(:,2:end) z];
end
end

function v = holdRatio(models,Zh0,B,origins,C,s,H)
num = 0; den = 0;
for j = 1:numel(origins)
    o = origins(j); P = rollHist(models,Zh0{j},C,s,H); b = B(:,o);
    for h = 1:H
        if any(~isfinite(P(:,h))), v = Inf; return; end
        b = decode(C,P(:,h))*b; num = num+sum((b-B(:,o+h)).^2); den = den+sum((B(:,o)-B(:,o+h)).^2);
    end
end
v = sqrt(num/den); if ~isfinite(v), v = Inf; end
end

function y = applyOps(C,p,b0)
M = size(p,2); parts = cell(numel(C.blocks),1);
for j = 1:numel(C.blocks)
    bk = C.blocks{j}; m = bk.m; v = p(bk.indices,:);
    if bk.real_mode
        parts{j} = reshape(pagemtimes(reshape(v,m,m,M),reshape(b0(bk.rows,:),m,1,M)),m,M);
    else
        re = reshape(v(1:m*m,:),m,m,M); im = reshape(v(m*m+1:end,:),m,m,M);
        xr = reshape(b0(bk.rows(1:m),:),m,1,M); xi = reshape(b0(bk.rows(m+1:end),:),m,1,M);
        parts{j} = [reshape(pagemtimes(re,xr)-pagemtimes(im,xi),m,M); reshape(pagemtimes(im,xr)+pagemtimes(re,xi),m,M)];
    end
end
y = cat(1,parts{:});
end

function [loss,gradients] = opLoss(net,X,Y,B0,BY,C,s,wts,field_scale,l2)
q = numel(s.mu); Xu = stripdims(X);
z = Xu(1:q,:)+s.delta.*stripdims(forward(net,X));
op = mean(wts.*((z-stripdims(Y))./s.delta).^2,'all');
b = applyOps(C,s.mu+s.sigma.*z,B0);
loss = op+mean((b-BY).^2,'all')/field_scale;
for k = 1:height(net.Learnables)
    if strcmp(net.Learnables.Parameter{k},'Weights'), loss = loss+0.5*l2*sum(net.Learnables.Value{k}.^2,'all'); end
end
gradients = dlgradient(loss,net.Learnables);
end

function C = makeC(bas)
C.r = bas.r; C.blocks = bas.blocks; next = 1;
for j = 1:numel(C.blocks)
    b = C.blocks{j}; n = (2-b.real_mode)*b.m^2; C.blocks{j}.indices = next:next+n-1; next = next+n;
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

function Q = readQ(root,i,ts,op)
Q = zeros(2*256*256,numel(ts));
for j = 1:numel(ts)
    s = diablo_restart('read',fullfile(root,sprintf('long_run_%d',i),sprintf('diablo.saved.%07d',ts(j))));
    Q(:,j) = [reshape(diablo_transform('inverse',s.u_hat,op),[],1); reshape(diablo_transform('inverse',s.w_hat,op),[],1)];
end
end
