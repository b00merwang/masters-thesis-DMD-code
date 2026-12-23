% Code 90: EDMD with dictionary learning, projected (Constante-Amores et al. 2024) and unprojected.
% Follows PROTOCOL_90_edmd_dl.md (committed before the run). Run 4 is not read.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(tempdir,'smoke_90'); if ~isfolder(out), mkdir(out); end
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
M77 = load(fullfile(root,'long_77','long_77_models.mat'),'final','cfg','m0','bs');
cfg.hz = [1 5 10 20]; cfg.origin_every = 20; cfg.w = 50; H = max(cfg.hz);
cfg.nfeat = 200; cfg.hidden = [200 200 200 200]; cfg.lambda = 1; cfg.wd = 1e-6; cfg.lr_max = 1e-3;
cfg.batch = 5000; cfg.epochs = 2; cfg.seeds = 1:2; cfg.long_steps = 1000; cfg.long_origins = 10;
ri = find(L.cfg.ranks == 200); r = L.bases{ri}.r;
B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2}; B3 = L.Bs{ri,3}; m0 = M77.m0; bs = M77.bs; nets5 = M77.final{M77.cfg.ds == 5}; nets1 = M77.final{M77.cfg.ds == 1};
U1 = (B1-m0)./bs; U2 = (B2-m0)./bs;
Xp = [U1(:,1:end-1) U2(:,1:end-1)]; Yp = [U1(:,2:end) U2(:,2:end)];
fprintf('%d training pairs, state dimension %d, dictionary size %d\n',size(Xp,2),r,r+cfg.nfeat);

%% Can MATLAB differentiate through the least-squares solve for K?
try
    Xt = dlarray(randn(4,12)); Yt = randn(4,12);
    [~,gt] = dlfeval(@(X) deal(0,dlgradient(sum((Yt-(Yt*pinv(X))*X).^2,'all'),X)),Xt);
    cfg.endToEnd = all(isfinite(extractdata(gt)),'all');
catch
    cfg.endToEnd = false;
end
cfg.act = "gelu"; if ~exist('geluLayer','file'), cfg.act = "elu"; end
fprintf('K inside the loss: %s; activation: %s\n',string(repmat('end-to-end',1,cfg.endToEnd))+string(repmat('alternating (K held fixed per step)',1,~cfg.endToEnd)),cfg.act);

%% Train five seeds
models = cell(numel(cfg.seeds),1); curves = cell(numel(cfg.seeds),1);
for s = 1:numel(cfg.seeds), [models{s},curves{s}] = trainEDMDDL(Xp,Yp,r,cfg,cfg.seeds(s)); end
K0 = Yp*pinv(Xp);                                          % C: plain DMD on the state
lam = eig(models{1}.K); fprintf('Seed-1 K: max |lambda| = %.4f; %d of %d with |lambda| > 0.99\n',max(abs(lam)),sum(abs(lam) > 0.99),numel(lam));
save(fullfile(out,'long_90_models.mat'),'models','curves','K0','cfg','lam','-v7');

u0 = (B3(:,100)-m0)./bs; disp(size(projected(models,u0,3))); disp(size(unprojected(models,u0,3))); disp(norm(projected(models,u0,1)-(B3(:,101)-m0)./bs)/norm((B3(:,101)-m0)./bs)); return
%% Run 3, 235 origins
s3 = L.steps{3}; origins = cfg.w+1:cfg.origin_every:size(B3,2)-H; no = numel(origins);
names = ["A: projected EDMD-DL (KDL_so)";"B: unprojected EDMD-DL (linear K)";"C: plain DMD on the state";"Snapshot NN alone, d = 5";"Snapshot NN alone, d = 1 (same input as A)"];
K = numel(names); err = zeros(K,H,no); FE = zeros(H,no); PE = FE; PERS = FE;
for j = 1:no
    o = origins(j); Q = readQ(root,3,s3(o:o+H),dop); e = sum(Q.^2,1);
    t = o+(1:H); FE(:,j) = e(2:end); PE(:,j) = max(e(2:end)-sum(B3(:,t).^2,1),0);
    PERS(:,j) = sum((Q(:,2:end)-Q(:,1)).^2,1); u0 = (B3(:,o)-m0)./bs;
    Uh = {projected(models,u0,H), unprojected(models,u0,H), linearRun(K0,u0,H)};
    Uw = (B3(:,o-4:o)-m0)./bs; Un = zeros(r,H);
    for h = 1:H, u = Uw(:,end)+ensembleOut(nets5,lagVec(Uw)); Uw = [Uw(:,2:end) u]; Un(:,h) = u; end
    Uh{4} = Un; u = u0; Un = zeros(r,H);
    for h = 1:H, u = u+ensembleOut(nets1,u); Un(:,h) = u; end
    Uh{5} = Un;
    for k = 1:K, err(k,:,j) = sum((m0+bs.*Uh{k}-B3(:,t)).^2,1); end
    if mod(j,25) == 0, fprintf('  origin %d of %d\n',j,no); end
end
err(~isfinite(err)) = Inf; rows = zeros(K+1,numel(cfg.hz));
for i = 1:numel(cfg.hz)
    h = 1:cfg.hz(i); den = sum(FE(h,:),'all');
    for k = 1:K, rows(k,i) = sqrt((sum(err(k,h,:),'all')+sum(PE(h,:),'all'))/den); end
    rows(K+1,i) = sqrt(sum(PERS(h,:),'all')/den);
end
po = sqrt(sum(PERS,1)./sum(FE,1)); qk = @(k) sqrt((squeeze(sum(err(k,:,:),2))'+sum(PE,1))./sum(FE,1));
summary_table = addvars(array2table(rows,'VariableNames',"standard_Q_"+cfg.hz),[names;"Persistence"],'Before',1,'NewVariableNames','model');
summary_table.origins_beating_persistence = [arrayfun(@(k) sum(qk(k) < po),(1:K)'); NaN];
disp(summary_table); fprintf('A below snapshot NN at %d of %d origins. References: global piDMD 0.4692 (Code 87).\n',sum(qk(1) < qk(4)),no);

%% Long-run statistics (10 origins, 1000 steps)
lo = origins(round(linspace(1,no,cfg.long_origins))); Ed = sum(B3.^2,1); vd = var(B3,0,2);
EA = []; EN = []; XA = []; XN = []; finA = 0; finN = 0;
for o = lo
    UA = projected(models,(B3(:,o)-m0)./bs,cfg.long_steps); XAo = m0+bs.*UA(:,101:end);
    if all(isfinite(XAo),'all'), finA = finA+1; EA = [EA sum(XAo.^2,1)]; XA = [XA XAo]; end %#ok<AGROW>
    Uw = (B3(:,o-4:o)-m0)./bs; UN = zeros(r,cfg.long_steps);
    for h = 1:cfg.long_steps, u = Uw(:,end)+ensembleOut(nets5,lagVec(Uw)); Uw = [Uw(:,2:end) u]; UN(:,h) = u; end
    XNo = m0+bs.*UN(:,101:end);
    if all(isfinite(XNo),'all'), finN = finN+1; EN = [EN sum(XNo.^2,1)]; XN = [XN XNo]; end %#ok<AGROW>
end
st = @(E,X) [mean(E) std(E) median(var(X,0,2)./vd)];
long_table = array2table([[mean(Ed) std(Ed) 1]; st(EA,XA); st(EN,XN)],'VariableNames',{'mean_energy','std_energy','median_variance_ratio'});
long_table = addvars(long_table,["Run 3 data";"A: projected EDMD-DL";"Snapshot NN alone"],[NaN;finA;finN],'Before',1,'NewVariableNames',{'source','runs_finite_of_10'});
disp(long_table);
save(fullfile(out,'long_90_results.mat'),'cfg','summary_table','long_table','origins','lam','-v7');
writetable(summary_table,fullfile(out,'summary_table.csv')); writetable(long_table,fullfile(out,'long_table.csv'));
fprintf('Code 90 finished (run-3 validation only). Results in %s\n',out);

% =============================================================== EDMD-DL
function [M,curve] = trainEDMDDL(Xp,Yp,r,cfg,seed)
rng(seed); layers = featureInputLayer(r,Normalization="none");
for w = cfg.hidden
    if cfg.act == "gelu", a = geluLayer; else, a = eluLayer; end
    layers = [layers; fullyConnectedLayer(w); a]; %#ok<AGROW>
end
layers = [layers; fullyConnectedLayer(cfg.nfeat)];
net = dlupdate(@double,dlnetwork(layers)); N = size(Xp,2); nb = floor(N/cfg.batch);
total = cfg.epochs*nb; it = 0; avg = []; avgsq = []; curve = zeros(cfg.epochs,1);
for ep = 1:cfg.epochs
    perm = randperm(N); el = 0;
    for b = 1:nb
        it = it+1; idx = perm((b-1)*cfg.batch+(1:cfg.batch)); lr = oneCycle(it,total,cfg.lr_max);
        [loss,g] = dlfeval(@edmdLoss,net,dlarray(Xp(:,idx),"CB"),dlarray(Yp(:,idx),"CB"),r,cfg);
        [net,avg,avgsq] = adamupdate(net,g,avg,avgsq,it,lr); el = el+double(extractdata(loss));
    end
    curve(ep) = el/nb;
    if mod(ep,20) == 0, fprintf('  seed %d epoch %d loss %.4f\n',seed,ep,curve(ep)); end
end
PX = lift(net,Xp); PY = lift(net,Yp);
M.net = net; M.K = PY*pinv(PX); M.r = r;                          % EDMD: K = Psi_Y Psi_X^+
end

function [loss,g] = edmdLoss(net,X,Y,r,cfg)
FX = stripdims(forward(net,X)); FY = stripdims(forward(net,Y)); X = stripdims(X); Y = stripdims(Y);
PX = [X; FX]; PY = [Y; FY];
if cfg.endToEnd, K = PY*pinv(PX); else, K = dlarray(extractdata(PY)*pinv(extractdata(PX))); end   % K = Psi_Y Psi_X^+ (Constante-Amores et al. eq. 2.7)
P = K*PX;
e1 = sqrt(sum((Y-P(1:r,:)).^2,1))./(sqrt(sum(Y.^2,1))+1e-6);
e2 = sqrt(sum((FY-P(r+1:end,:)).^2,1))./(sqrt(sum(FY.^2,1))+1e-6);
loss = mean(e1)+cfg.lambda*mean(e2);
for q = 1:height(net.Learnables)
    if strcmp(net.Learnables.Parameter{q},'Weights'), loss = loss+0.5*cfg.wd*sum(net.Learnables.Value{q}.^2,'all'); end
end
g = dlgradient(loss,net.Learnables);
end

function lr = oneCycle(it,total,lmax)
w = round(0.3*total);
if it <= w, lr = lmax*(0.04+0.96*it/w); else, lr = lmax*0.5*(1+cos(pi*(it-w)/(total-w))); lr = max(lr,1e-6); end
end

function P = lift(net,X), P = [X; double(extractdata(forward(net,dlarray(X,"CB"))))]; end

function U = projected(models,u,H)
U = zeros(numel(u),H);
for h = 1:H
    v = 0; for s = 1:numel(models), z = models{s}.K*lift(models{s}.net,u); v = v+z(1:models{s}.r); end
    u = v/numel(models); U(:,h) = u;
    if ~all(isfinite(u)), U(:,h:end) = Inf; return; end
end
end

function U = unprojected(models,u,H)
U = zeros(numel(u),H); ps = cellfun(@(m) lift(m.net,u),models,'UniformOutput',false);
for h = 1:H
    v = 0; for s = 1:numel(models), ps{s} = models{s}.K*ps{s}; v = v+ps{s}(1:models{s}.r); end
    U(:,h) = v/numel(models);
end
end

function U = linearRun(K0,u,H), U = zeros(numel(u),H); for h = 1:H, u = K0*u; U(:,h) = u; end, end

% =============================================================== shared helpers (Code 86)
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

function v = lagVec(Uw), v = reshape(fliplr(Uw),[],1); end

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
