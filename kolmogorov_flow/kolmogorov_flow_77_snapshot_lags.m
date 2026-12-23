% Code 77: number of input snapshots d in {1,2,3,5}, and NN alone versus NN + refit.
% Follows PROTOCOL_77_snapshot_lags.md (committed before the run). Run 4 is not read.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_77'); if ~isfolder(out), mkdir(out); end
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
M73 = load(fullfile(root,'long_73','long_73_model.mat'),'nets','m0','bs');
cfg.w = 50; cfg.hz = [1 5 10 20]; cfg.origin_every = 20; cfg.holdout = 1000;
cfg.ds = [1 2 3 5]; cfg.width = 256; cfg.iterations = 50; cfg.seeds = 1:5; cfg.l2 = 1e-6; H = max(cfg.hz);
ri = find(L.cfg.ranks == 200); bas = L.bases{ri}; r = bas.r; C = makeC(bas);
B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2}; B3 = L.Bs{ri,3}; n2 = size(B2,2)-cfg.holdout;

%% 1. Selection on the Code 71 holdout (train on runs 1-2 without the holdout)
m0s = mean([B1 B2(:,1:n2)],2); bss = std([B1 B2(:,1:n2)],0,2);
U1 = (B1-m0s)./bss; U2 = (B2-m0s)./bss; Uh = U2(:,n2+1:end);
ho_origins = max(cfg.ds):25:size(Uh,2)-H;
sel = zeros(numel(cfg.ds),numel(cfg.hz));
for di = 1:numel(cfg.ds)
    d = cfg.ds(di); [X,Y,Xlast] = lagPairs({U1,U2(:,1:n2)},d);
    nets = trainNets(X,Y-Xlast,r,d,cfg); step = @(Uw) Uw(:,end)+ensembleOut(nets,lagVec(Uw));
    sel(di,:) = freeRun(step,Uh,bss,ho_origins,cfg.hz,d);
    fprintf('d = %d: holdout ratio %s\n',d,mat2str(sel(di,:),4));
end
selection_table = array2table([cfg.ds(:) sel],'VariableNames',["d","holdout_ratio_"+cfg.hz]);
best = min(sel(:,end)); cand = find(sel(:,end) <= 1.01*best); dstar = cfg.ds(cand(1));
fprintf('Chosen on the holdout: d = %d\n',dstar); disp(selection_table);
writetable(selection_table,fullfile(out,'selection_table.csv'));

%% 2. Final models on all of runs 1-2 (as Code 73); d = 2 reuses the Code 73 networks
m0 = mean([B1 B2],2); bs = std([B1 B2],0,2);
assert(max(abs(m0-M73.m0)) < 1e-10 && max(abs(bs-M73.bs)) < 1e-10,'Code 73 scaling not reproduced.');
V1 = (B1-m0)./bs; V2 = (B2-m0)./bs; final = cell(numel(cfg.ds),1);
for di = 1:numel(cfg.ds)
    d = cfg.ds(di);
    if d == 2, final{di} = M73.nets; fprintf('d = 2: Code 73 networks reused\n'); continue; end
    [X,Y,Xlast] = lagPairs({V1,V2},d); final{di} = trainNets(X,Y-Xlast,r,d,cfg);
end
save(fullfile(out,'long_77_models.mat'),'final','cfg','dstar','m0','bs','-v7');

%% 3. Run-3 validation: NN + refit and NN alone for every d
s3 = L.steps{3}; origins = cfg.w+1:cfg.origin_every:size(B3,2)-H; no = numel(origins);
nd = numel(cfg.ds); errR = zeros(nd,H,no); errA = errR; FE = zeros(H,no); PE = FE; PERS = FE;
for j = 1:no
    o = origins(j); Q = readQ(root,3,s3(o:o+H),dop); e = sum(Q.^2,1);
    t = o+(1:H); FE(:,j) = e(2:end); PE(:,j) = max(e(2:end)-sum(B3(:,t).^2,1),0);
    PERS(:,j) = sum((Q(:,2:end)-Q(:,1)).^2,1);
    for di = 1:nd
        d = cfg.ds(di); nets = final{di};
        Uw = (B3(:,o-d+1:o)-m0)./bs; wk = B3(:,o-cfg.w:o); b = B3(:,o);
        for h = 1:H
            u = Uw(:,end)+ensembleOut(nets,lagVec(Uw)); Uw = [Uw(:,2:end) u];
            xhat = m0+bs.*u; errA(di,h,j) = sum((xhat-B3(:,o+h)).^2);            % NN alone
            wk = [wk(:,2:end) xhat]; b = decode(C,fitWindow(C,wk))*b;           % NN + refit
            errR(di,h,j) = sum((b-B3(:,o+h)).^2);
        end
    end
    if mod(j,25) == 0, fprintf('  origin %d of %d\n',j,no); end
end
Qof = @(err,h) sqrt((sum(err(:,h,:),[2 3])+sum(PE(h,:),'all'))./sum(FE(h,:),'all'));
rowsR = zeros(nd,numel(cfg.hz)); rowsA = rowsR; pers = zeros(1,numel(cfg.hz));
for i = 1:numel(cfg.hz)
    h = 1:cfg.hz(i); rowsR(:,i) = Qof(errR,h); rowsA(:,i) = Qof(errA,h);
    pers(i) = sqrt(sum(PERS(h,:),'all')/sum(FE(h,:),'all'));
end
po = sqrt(sum(PERS,1)./sum(FE,1)); wR = zeros(nd,1); wA = wR; wRA = wR;
for di = 1:nd
    qR = sqrt((squeeze(sum(errR(di,:,:),2))'+sum(PE,1))./sum(FE,1));
    qA = sqrt((squeeze(sum(errA(di,:,:),2))'+sum(PE,1))./sum(FE,1));
    wR(di) = sum(qR < po); wA(di) = sum(qA < po); wRA(di) = sum(qR < qA);
end
labels = [("NN + refit, d = "+cfg.ds(:)); ("NN alone, d = "+cfg.ds(:)); "Persistence"];
validation_table = array2table([rowsR; rowsA; pers],'VariableNames',"standard_Q_"+cfg.hz);
validation_table = addvars(validation_table,labels,'Before',1,'NewVariableNames','method');
validation_table.origins_beating_persistence = [wR; wA; NaN];
pair_table = table(cfg.ds(:),wRA,repmat(no,nd,1),'VariableNames',{'d','origins_refit_below_alone','n_origins'});
fprintf('Chosen d = %d. %d run-3 origins.\n',dstar,no); disp(validation_table); disp(pair_table);
save(fullfile(out,'long_77_results.mat'),'cfg','dstar','selection_table','validation_table','pair_table','origins','-v7');
writetable(validation_table,fullfile(out,'validation_table.csv')); writetable(pair_table,fullfile(out,'pair_table.csv'));
fprintf('Code 77 finished (run-3 validation only). Results in %s\n',out);

% =============================================================== helpers
function [X,Y,Xlast] = lagPairs(segs,d)
% Inputs [u_t; u_{t-1}; ...; u_{t-d+1}], targets u_{t+1}.
X = []; Y = []; Xlast = [];
for s = 1:numel(segs)
    U = segs{s}; n = size(U,2); t = d:n-1; Xs = zeros(d*size(U,1),numel(t));
    for k = 0:d-1, Xs(k*size(U,1)+(1:size(U,1)),:) = U(:,t-k); end
    X = [X Xs]; Y = [Y U(:,t+1)]; Xlast = [Xlast U(:,t)]; %#ok<AGROW>
end
end

function v = lagVec(Uw), v = reshape(fliplr(Uw),[],1); end   % [u_t; u_{t-1}; ...]

function nets = trainNets(X,D,r,d,cfg)
nets = cell(numel(cfg.seeds),1); dX = dlarray(X,"CB"); dY = dlarray(D,"CB");
for s = 1:numel(cfg.seeds)
    rng(cfg.seeds(s));
    layers = [featureInputLayer(d*r,Normalization="none"); fullyConnectedLayer(cfg.width); tanhLayer
        fullyConnectedLayer(r,WeightsInitializer="zeros",BiasInitializer="zeros")];
    net = dlupdate(@double,dlnetwork(layers)); st = lbfgsState(HistorySize=20);
    lossf = @(model) dlfeval(@stepLoss,model,dX,dY,cfg.l2);
    for it = 1:cfg.iterations
        [net,st] = lbfgsupdate(net,lossf,st,LineSearchMethod="strong-wolfe",MaxNumLineSearchIterations=40,NumLossFunctionOutputs=2);
        if string(st.LineSearchStatus) == "failed", break; end
    end
    nets{s} = net; fprintf('  d = %d seed %d trained (%d iterations)\n',d,cfg.seeds(s),it);
end
end

function v = freeRun(step,U,bs,origins,hz,d)
num = zeros(1,numel(hz)); den = num; H = max(hz);
for o = origins
    Uw = U(:,o-d+1:o);
    for h = 1:H
        u = step(Uw); Uw = [Uw(:,2:end) u]; i = find(hz == h);
        if ~isempty(i)
            num(i) = num(i)+sum(((u-U(:,o+h)).*bs).^2); den(i) = den(i)+sum(((U(:,o)-U(:,o+h)).*bs).^2);
        end
    end
end
v = sqrt(num./den); v(~isfinite(v)) = Inf;
end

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

function Q = readQ(root,i,ts,op)
Q = zeros(2*256*256,numel(ts));
for j = 1:numel(ts)
    s = diablo_restart('read',fullfile(root,sprintf('long_run_%d',i),sprintf('diablo.saved.%07d',ts(j))));
    Q(:,j) = [reshape(diablo_transform('inverse',s.u_hat,op),[],1); reshape(diablo_transform('inverse',s.w_hat,op),[],1)];
end
end

function [loss,gradients] = stepLoss(net,X,Y,l2)
loss = mean((forward(net,X)-Y).^2,'all');
for k = 1:height(net.Learnables)
    if strcmp(net.Learnables.Parameter{k},'Weights'), loss = loss+0.5*l2*sum(net.Learnables.Value{k}.^2,'all'); end
end
gradients = dlgradient(loss,net.Learnables);
end
