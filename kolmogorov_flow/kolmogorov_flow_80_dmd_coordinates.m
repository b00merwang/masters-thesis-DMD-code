% Code 80: snapshot NN (Code 77, d = 5) in fixed DMD coordinates z = W^{-1} x.
% Follows PROTOCOL_80_dmd_coordinates.md (committed before the run). Run 4 is not read.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_80'); if ~isfolder(out), mkdir(out); end
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
M77 = load(fullfile(root,'long_77','long_77_models.mat'),'final','cfg','m0','bs');
cfg.w = 50; cfg.hz = [1 5 10 20]; cfg.origin_every = 20; cfg.d = 5;
cfg.width = 256; cfg.iterations = 50; cfg.seeds = 1:5; cfg.l2 = 1e-6; H = max(cfg.hz); d = cfg.d;
ri = find(L.cfg.ranks == 200); C = makeC(L.bases{ri}); r = C.r;
B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2}; B3 = L.Bs{ri,3};

%% Global piDMD operator and real DMD basis
X = [B1(:,1:end-1) B2(:,1:end-1)]; Y = [B1(:,2:end) B2(:,2:end)];
A = decode(C,fitPairs(C,X,Y)); [V,Lam] = eig(A); ev = diag(Lam);
W = []; evk = [];
for i = 1:numel(ev)
    if abs(imag(ev(i))) < 1e-12, W = [W real(V(:,i))]; evk = [evk ev(i)]; %#ok<AGROW>
    elseif imag(ev(i)) > 0, W = [W real(V(:,i)) imag(V(:,i))]; evk = [evk ev(i) conj(ev(i))]; %#ok<AGROW>
    end
end
assert(size(W,2) == r,'Real DMD basis has %d columns, expected %d.',size(W,2),r);
fprintf('Global piDMD: |eig| in [%.4f, %.4f], cond(W) = %.3g\n',min(abs(ev)),max(abs(ev)),cond(W));
Z1 = W\B1; Z2 = W\B2; Z3 = W\B3;
mz = mean([Z1 Z2],2); sz = std([Z1 Z2],0,2);
save(fullfile(out,'long_80_basis.mat'),'W','ev','evk','mz','sz','-v7');

%% Train the Code 77 d = 5 NN in DMD coordinates
Xt = []; Yt = []; Xl = [];
for Z = {Z1, Z2}
    U = (Z{1}-mz)./sz; n = size(U,2); t = d:n-1; Xs = zeros(d*r,numel(t));
    for k = 0:d-1, Xs(k*r+(1:r),:) = U(:,t-k); end
    Xt = [Xt Xs]; Yt = [Yt U(:,t+1)]; Xl = [Xl U(:,t)]; %#ok<AGROW>
end
fprintf('%d training targets, %d inputs\n',size(Xt,2),size(Xt,1));
nets = trainNets(Xt,Yt-Xl,r,d,cfg);
save(fullfile(out,'long_80_models.mat'),'nets','cfg','-v7');

%% Run 3: NN alone in DMD coordinates vs Code 77 NN alone in POD coordinates
m0 = M77.m0; bs = M77.bs; nets77 = M77.final{M77.cfg.ds == d};
s3 = L.steps{3}; origins = cfg.w+1:cfg.origin_every:size(B3,2)-H; no = numel(origins);
errZ = zeros(H,no); errA = errZ; FE = errZ; PE = errZ; PERS = errZ;
for j = 1:no
    o = origins(j); Q = readQ(root,3,s3(o:o+H),dop); e = sum(Q.^2,1);
    t = o+(1:H); FE(:,j) = e(2:end); PE(:,j) = max(e(2:end)-sum(B3(:,t).^2,1),0);
    PERS(:,j) = sum((Q(:,2:end)-Q(:,1)).^2,1);
    Uw = (Z3(:,o-d+1:o)-mz)./sz;
    for h = 1:H
        u = Uw(:,end)+ensembleOut(nets,lagVec(Uw)); Uw = [Uw(:,2:end) u];
        errZ(h,j) = sum((W*(mz+sz.*u)-B3(:,o+h)).^2);
        if ~isfinite(errZ(h,j)), errZ(h:end,j) = Inf; break; end
    end
    Uw = (B3(:,o-d+1:o)-m0)./bs;
    for h = 1:H
        u = Uw(:,end)+ensembleOut(nets77,lagVec(Uw)); Uw = [Uw(:,2:end) u];
        errA(h,j) = sum((m0+bs.*u-B3(:,o+h)).^2);
    end
    if mod(j,25) == 0, fprintf('  origin %d of %d\n',j,no); end
end
Qof = @(err,h) sqrt((sum(err(h,:),'all')+sum(PE(h,:),'all'))/sum(FE(h,:),'all'));
rows = zeros(3,numel(cfg.hz));
for i = 1:numel(cfg.hz)
    h = 1:cfg.hz(i); rows(1,i) = Qof(errZ,h); rows(2,i) = Qof(errA,h);
    rows(3,i) = sqrt(sum(PERS(h,:),'all')/sum(FE(h,:),'all'));
end
oq = @(err) sqrt((sum(err,1)+sum(PE,1))./sum(FE,1)); po = sqrt(sum(PERS,1)./sum(FE,1));
qZ = oq(errZ); qA = oq(errA);
names = ["NN alone in fixed DMD coordinates, d = 5";"NN alone in POD coordinates, d = 5 (Code 77)";"Persistence"];
summary_table = array2table(rows,'VariableNames',"standard_Q_"+cfg.hz);
summary_table = addvars(summary_table,names,'Before',1,'NewVariableNames','method');
summary_table.origins_beating_persistence = [sum(qZ < po); sum(qA < po); NaN];
fprintf('cond(W) = %.3g. DMD coordinates below POD coordinates at %d of %d origins.\n',cond(W),sum(qZ < qA),no);
disp(summary_table);
save(fullfile(out,'long_80_results.mat'),'cfg','summary_table','qZ','qA','po','origins','-v7');
writetable(summary_table,fullfile(out,'summary_table.csv'));
fprintf('Code 80 finished (run-3 validation only). Results in %s\n',out);

% =============================================================== helpers
function v = lagVec(Uw), v = reshape(fliplr(Uw),[],1); end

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

function p = fitPairs(C,X,Y)
p = zeros(C.q,1);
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
