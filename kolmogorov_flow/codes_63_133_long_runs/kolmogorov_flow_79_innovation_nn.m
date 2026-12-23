% Code 79: innovation NN. Each step = DMD linear prediction A_t x_t + NN-learned innovation.
% Follows PROTOCOL_79_innovation_nn.md (committed before the run). Same NN, data and scaling as
% Code 77 (d = 5); only the residual baseline changes. Run 4 is not read.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_79'); if ~isfolder(out), mkdir(out); end
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
M77 = load(fullfile(root,'long_77','long_77_models.mat'),'final','cfg','m0','bs');
cfg.w = 50; cfg.hz = [1 5 10 20]; cfg.origin_every = 20; cfg.d = 5;
cfg.width = 256; cfg.iterations = 50; cfg.seeds = 1:5; cfg.l2 = 1e-6; H = max(cfg.hz); d = cfg.d;
ri = find(L.cfg.ranks == 200); C = makeC(L.bases{ri}); r = C.r;
B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2}; B3 = L.Bs{ri,3};
m0 = mean([B1 B2],2); bs = std([B1 B2],0,2);
assert(max(abs(m0-M77.m0)) < 1e-10 && max(abs(bs-M77.bs)) < 1e-10,'Code 77 scaling not reproduced.');

%% Training set: inputs [u_t; ...; u_{t-4}], target u_{t+1} - scaled(A_t x_t)
X = []; D = [];
for B = {B1, B2}
    Bm = B{1}; n = size(Bm,2); t = max(cfg.w+1,d):n-1; U = (Bm-m0)./bs;
    Xs = zeros(d*r,numel(t)); Ud = zeros(r,numel(t));
    for k = 0:d-1, Xs(k*r+(1:r),:) = U(:,t-k); end
    for i = 1:numel(t)
        A = decode(C,fitWindow(C,Bm(:,t(i)-cfg.w:t(i)))); Ud(:,i) = (A*Bm(:,t(i))-m0)./bs;
    end
    X = [X Xs]; D = [D U(:,t+1)-Ud]; %#ok<AGROW>
    fprintf('Training targets from one run: %d\n',numel(t));
end
fprintf('%d training targets, %d inputs\n',size(X,2),size(X,1));
nets = trainNets(X,D,r,d,cfg);
save(fullfile(out,'long_79_models.mat'),'nets','cfg','m0','bs','-v7');

%% Run 3
s3 = L.steps{3}; origins = cfg.w+1:cfg.origin_every:size(B3,2)-H; no = numel(origins);
errI = zeros(H,no); errIR = errI; errA = errI; FE = errI; PE = errI; PERS = errI;
nets77 = M77.final{M77.cfg.ds == d};
for j = 1:no
    o = origins(j); Q = readQ(root,3,s3(o:o+H),dop); e = sum(Q.^2,1);
    t = o+(1:H); FE(:,j) = e(2:end); PE(:,j) = max(e(2:end)-sum(B3(:,t).^2,1),0);
    PERS(:,j) = sum((Q(:,2:end)-Q(:,1)).^2,1);
    % Innovation NN (feedback DMD with a learned innovation)
    Uw = (B3(:,o-d+1:o)-m0)./bs; wk = B3(:,o-cfg.w:o); A = decode(C,fitWindow(C,wk)); xprev = B3(:,o); b = B3(:,o);
    for h = 1:H
        u = (A*xprev-m0)./bs+ensembleOut(nets,lagVec(Uw)); xhat = m0+bs.*u;
        errI(h,j) = sum((xhat-B3(:,o+h)).^2);
        Uw = [Uw(:,2:end) u]; wk = [wk(:,2:end) xhat]; A = decode(C,fitWindow(C,wk));
        b = A*b; errIR(h,j) = sum((b-B3(:,o+h)).^2); xprev = xhat;
        if ~isfinite(sum(xhat)), errI(h:end,j) = Inf; errIR(h:end,j) = Inf; break; end
    end
    % Code 77 NN alone, d = 5 (same networks, recomputed for the per-origin comparison)
    Uw = (B3(:,o-d+1:o)-m0)./bs;
    for h = 1:H
        u = Uw(:,end)+ensembleOut(nets77,lagVec(Uw)); Uw = [Uw(:,2:end) u];
        errA(h,j) = sum((m0+bs.*u-B3(:,o+h)).^2);
    end
    if mod(j,25) == 0, fprintf('  origin %d of %d\n',j,no); end
end
Qof = @(err,h) sqrt((sum(err(h,:),'all')+sum(PE(h,:),'all'))/sum(FE(h,:),'all'));
rows = zeros(4,numel(cfg.hz));
for i = 1:numel(cfg.hz)
    h = 1:cfg.hz(i); rows(1,i) = Qof(errI,h); rows(2,i) = Qof(errIR,h); rows(3,i) = Qof(errA,h);
    rows(4,i) = sqrt(sum(PERS(h,:),'all')/sum(FE(h,:),'all'));
end
oq = @(err) sqrt((sum(err,1)+sum(PE,1))./sum(FE,1)); po = sqrt(sum(PERS,1)./sum(FE,1));
qI = oq(errI); qIR = oq(errIR); qA = oq(errA);
names = ["Innovation NN (DMD prediction + learned innovation)";"Innovation NN, refit-advanced state"; ...
    "NN alone, d = 5 (Code 77)";"Persistence"];
summary_table = array2table(rows,'VariableNames',"standard_Q_"+cfg.hz);
summary_table = addvars(summary_table,names,'Before',1,'NewVariableNames','method');
summary_table.origins_beating_persistence = [sum(qI < po); sum(qIR < po); sum(qA < po); NaN];
fprintf('Innovation NN below Code 77 NN alone at %d of %d origins (20-step Q).\n',sum(qI < qA),no);
disp(summary_table);
save(fullfile(out,'long_79_results.mat'),'cfg','summary_table','qI','qIR','qA','po','origins','-v7');
writetable(summary_table,fullfile(out,'summary_table.csv'));
fprintf('Code 79 finished (run-3 validation only). Results in %s\n',out);

% =============================================================== helpers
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
    nets{s} = net; fprintf('  seed %d trained (%d iterations)\n',cfg.seeds(s),it);
end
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
