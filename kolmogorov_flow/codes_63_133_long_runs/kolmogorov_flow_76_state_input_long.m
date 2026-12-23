% Code 76: state-input operator NN at rank 200 on the long runs.
% Follows PROTOCOL_76_state_input_long.md (committed before the run).
% Same data, targets, loss and scoring as Code 75; input = [z_k; 6 latest states].
% Validation on run 3 only; run 4 is not read.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_76'); if ~isfolder(out), mkdir(out); end
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
cfg.w = 50; cfg.hz = [1 5 10 20]; cfg.origin_every = 20; cfg.holdout = 1000; cfg.width = 32;
cfg.seeds = 1:5; cfg.l2 = 1e-6; cfg.max_iterations = 600; cfg.check_every = 10; cfg.patience = 100;
cfg.stride = 2; cfg.n_states = 6; H = max(cfg.hz);
ri = find(L.cfg.ranks == 200); bas = L.bases{ri}; C = makeC(bas); r = C.r; q = C.q;
B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2}; B3 = L.Bs{ri,3}; n2 = size(B2,2)-cfg.holdout;
wts = zeros(q,1); for t = 1:numel(C.blocks), wts(C.blocks{t}.indices) = 2-C.blocks{t}.real_mode; end

%% Operators for every window in runs 1-2
fprintf('Fitting operators...\n'); P1 = allFits(C,B1,cfg.w); P2 = allFits(C,B2,cfg.w);
e1 = cfg.w+6:size(B1,2); e2 = cfg.w+6:n2;              % training targets (window ends)
e1 = e1(1:cfg.stride:end); e2 = e2(1:cfg.stride:end);
trainP = [P1(:,[e1-1 e1]) P2(:,[e2-1 e2])];
s.mu = mean(trainP,2); s.sigma = max(std(trainP,0,2),1e-6);
b_scale = std([B1 B2(:,1:n2)],0,2); s.b_scale = b_scale;    % training saves only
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
for j = 1:numel(ho), Zh0{j} = stateInput(Z2(:,ho(j)),B2(:,ho(j)-cfg.n_states+1:ho(j)),b_scale); end
hscore = @(models) holdRatio(models,Zh0,B2,ho,C,s,H);
frozen_hold = hscore({}); fprintf('Holdout frozen-DMD ratio %.4f\n',frozen_hold);

%% Training
dlX = dlarray(X,"CB"); dlY = dlarray(Yz,"CB"); nets = cell(5,1); sel = zeros(5,2);
for k = 1:5
    rng(cfg.seeds(k)); net = zeroNet(size(X,1),cfg.width,q); best = net; best_sc = frozen_hold; best_it = 0;
    st = lbfgsState(HistorySize=20); lossf = @(m) dlfeval(@opLoss,m,dlX,dlY,B0,BY,C,s,wts,field_scale,cfg.l2);
    fprintf('State-input NN seed %d...\n',cfg.seeds(k)); tic
    for it = 1:cfg.max_iterations
        [net,st] = lbfgsupdate(net,lossf,st,LineSearchMethod="strong-wolfe",MaxNumLineSearchIterations=40,NumLossFunctionOutputs=2);
        loss = double(extractdata(st.Loss)); stop = string(st.LineSearchStatus) == "failed" || ~isfinite(loss);
        if mod(it,cfg.check_every) == 0 || stop
            hq = hscore({net}); if hq < best_sc, best = net; best_sc = hq; best_it = it; end
            if mod(it,50) == 0, fprintf('  it %d: loss %.4g, holdout %.4f (best %.4f at %d)\n',it,loss,hq,best_sc,best_it); end
        end
        if stop || it-best_it >= cfg.patience, break; end
    end
    nets{k} = best; sel(k,:) = [best_it best_sc]; fprintf('  selected %d, holdout %.4f (%.0f s)\n',best_it,best_sc,toc);
    save(fullfile(out,'long_76_models.mat'),'nets','sel','s','cfg');
end
ens_hold = hscore(nets); fprintf('Ensemble holdout ratio %.4f (frozen %.4f)\n',ens_hold,frozen_hold);

%% Validation on run 3 (same origins and scoring as Code 73)
s3 = L.steps{3}; origins = cfg.w+1:cfg.origin_every:size(B3,2)-H; no = numel(origins);   % all 235 Code 73 origins
names = ["State-input NN (operator + states in, operator out)";"Frozen DMD";"Measured future operators"];
err = zeros(3,H,no); FE = zeros(H,no); PE = FE; PERS = FE;
for j = 1:no
    o = origins(j); Q = readQ(root,3,s3(o:o+H),dop); en = sum(Q.^2,1); t = o+(1:H);
    FE(:,j) = en(2:end); PE(:,j) = max(en(2:end)-sum(B3(:,t).^2,1),0); PERS(:,j) = sum((Q(:,2:end)-Q(:,1)).^2,1);
    x0 = stateInput((fitWindow(C,B3(:,o-cfg.w:o))-s.mu)./s.sigma,B3(:,o-cfg.n_states+1:o),b_scale);
    P = cell(3,1); P{1} = rollState(nets,x0,B3(:,o),C,s,H);
    P{2} = repmat(fitWindow(C,B3(:,o-cfg.w:o)),1,H);
    P{3} = zeros(q,H); for h = 1:H, P{3}(:,h) = fitWindow(C,B3(:,o+h-cfg.w:o+h)); end
    for k = 1:3
        b = B3(:,o);
        for h = 1:H
            if any(~isfinite(P{k}(:,h))), err(k,h:end,j) = Inf; break; end
            b = decode(C,P{k}(:,h))*b; err(k,h,j) = sum((b-B3(:,o+h)).^2);
            if ~isfinite(err(k,h,j)), err(k,h:end,j) = Inf; break; end
        end
    end
    if mod(j,25) == 0, fprintf('  origin %d of %d\n',j,no); end
end
rows = zeros(5,numel(cfg.hz));
for i = 1:numel(cfg.hz)
    h = 1:cfg.hz(i); den = sum(FE(h,:),'all');
    for k = 1:3, rows(k,i) = sqrt((sum(err(k,h,:),'all')+sum(PE(h,:),'all'))/den); end
    rows(4,i) = sqrt(sum(PERS(h,:),'all')/den); rows(5,i) = sqrt(sum(PE(h,:),'all')/den);
end
oq = zeros(3,no); po = zeros(1,no);
for j = 1:no
    for k = 1:3, oq(k,j) = sqrt((sum(err(k,:,j))+sum(PE(:,j)))/sum(FE(:,j))); end
    po(j) = sqrt(sum(PERS(:,j))/sum(FE(:,j)));
end
T73 = readtable(fullfile(root,'long_73','summary_table.csv')); T75 = readtable(fullfile(root,'long_75','summary_table.csv'));
summary_table = array2table(rows,'VariableNames',"standard_Q_"+cfg.hz);
summary_table = addvars(summary_table,[names;"Persistence";"Projection floor"],'Before',1,'NewVariableNames','method');
summary_table.origins_beating_persistence = [sum(oq < po,2);NaN;NaN];
summary_table = [summary_table; [{"NN snapshot model + refit (Code 73)"} num2cell(T73{1,2:6})]; [{"History NN (Code 75, 234 origins)"} num2cell(T75{1,2:6})]];
disp(sel); disp(summary_table);
save(fullfile(out,'long_76_results.mat'),'cfg','sel','ens_hold','frozen_hold','summary_table','oq','po','origins','-v7');
writetable(summary_table,fullfile(out,'summary_table.csv'));
fprintf('Code 76 finished (run-3 validation only). Results in %s\n',out);

% =============================================================== helpers
function P = allFits(C,B,w)
P = NaN(C.q,size(B,2));
for e = w+1:size(B,2), P(:,e) = fitWindow(C,B(:,e-w:e)); end
end

function [X,Yz,B0,BY] = buildSet(Z,B,ends,s)
q = size(Z,1); X = zeros(q+6*size(B,1),numel(ends)); Yz = zeros(q,numel(ends));
for n = 1:numel(ends)
    e = ends(n); X(:,n) = stateInput(Z(:,e-1),B(:,e-6:e-1),s.b_scale); Yz(:,n) = Z(:,e);
end
B0 = B(:,ends-1); BY = B(:,ends);
end

function x = stateInput(z,Bw,b_scale), x = [z; reshape(Bw./b_scale,[],1)]; end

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

function P = rollState(models,x,b,C,s,H)
% Predicted operator advances the state; the new state enters the next input (Code 67 rollOp).
P = NaN(C.q,H); nb = (numel(x)-C.q)/C.r;
for h = 1:H
    z = ensembleStep(models,x,s);
    if any(~isfinite(z)), break; end
    p = s.mu+s.sigma.*z; P(:,h) = p; b = decode(C,p)*b;
    Bw = reshape(x(C.q+1:end),C.r,nb).*s.b_scale;
    x = stateInput(z,[Bw(:,2:end) b],s.b_scale);
end
end

function v = holdRatio(models,Zh0,B,origins,C,s,H)
num = 0; den = 0;
for j = 1:numel(origins)
    o = origins(j); P = rollState(models,Zh0{j},B(:,o),C,s,H); b = B(:,o);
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
