% Code 84: search for the number of input snapshots, d in {1,2,3,5,7,10}, chosen on the run-2 holdout.
% Follows PROTOCOL_84_snapshot_search.md (committed before the run). Run 3 is scored once, for the chosen d.
% Run 4 is not read.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_84'); if ~isfolder(out), mkdir(out); end
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
M77 = load(fullfile(root,'long_77','long_77_models.mat'),'final','cfg','m0','bs');
cfg.w = 50; cfg.hz = [1 5 10 20]; cfg.origin_every = 20; cfg.holdout = 1000;
cfg.ds = [1 2 3 5 7 10]; cfg.width = 256; cfg.iterations = 50; cfg.seeds = 1:5; cfg.l2 = 1e-6; H = max(cfg.hz);
ri = find(L.cfg.ranks == 200); bas = L.bases{ri}; r = bas.r; C = makeC(bas);
B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2}; B3 = L.Bs{ri,3}; n2 = size(B2,2)-cfg.holdout;

%% 1. Search on the holdout (runs 1-2 without the holdout)
m0s = mean([B1 B2(:,1:n2)],2); bss = std([B1 B2(:,1:n2)],0,2);
U1 = (B1-m0s)./bss; U2 = (B2-m0s)./bss; Uh = U2(:,n2+1:end);
ho_origins = max(cfg.ds):25:size(Uh,2)-H;
sel = zeros(numel(cfg.ds),numel(cfg.hz));
for di = 1:numel(cfg.ds)
    d = cfg.ds(di); [X,Y,Xlast] = lagPairs({U1,U2(:,1:n2)},d);
    nets = trainNets(X,Y-Xlast,r,d,cfg); step = @(Uw) Uw(:,end)+ensembleOut(nets,lagVec(Uw));
    sel(di,:) = freeRun(step,Uh,bss,ho_origins,cfg.hz,d);
    fprintf('d = %d: holdout ratio %s\n',d,mat2str(sel(di,:),4)); clear nets X Y Xlast
end
search_table = array2table([cfg.ds(:) sel],'VariableNames',["d","holdout_ratio_"+cfg.hz]);
best = min(sel(:,end)); cand = find(sel(:,end) <= 1.01*best); dstar = cfg.ds(cand(1));
at_edge = dstar == max(cfg.ds);
fprintf('Chosen on the holdout: d = %d%s\n',dstar,string(repmat(' (edge of the grid)',1,at_edge)));
disp(search_table); writetable(search_table,fullfile(out,'search_table.csv'));

%% 2. Final model for the chosen d on all of runs 1-2
m0 = M77.m0; bs = M77.bs; V1 = (B1-m0)./bs; V2 = (B2-m0)./bs;
k77 = find(M77.cfg.ds == dstar);
if ~isempty(k77), nets = M77.final{k77}; fprintf('Chosen d = %d: Code 77 networks reused\n',dstar);
else, [X,Y,Xlast] = lagPairs({V1,V2},dstar); nets = trainNets(X,Y-Xlast,r,dstar,cfg); end
save(fullfile(out,'long_84_models.mat'),'nets','cfg','dstar','-v7');
nets5 = M77.final{M77.cfg.ds == 5};

%% 3. Run 3, chosen d only (with Code 77 d = 5 recomputed for the per-origin comparison)
s3 = L.steps{3}; origins = cfg.w+1:cfg.origin_every:size(B3,2)-H; no = numel(origins);
errA = zeros(H,no); errR = errA; err5 = errA; FE = errA; PE = errA; PERS = errA;
for j = 1:no
    o = origins(j); Q = readQ(root,3,s3(o:o+H),dop); e = sum(Q.^2,1);
    t = o+(1:H); FE(:,j) = e(2:end); PE(:,j) = max(e(2:end)-sum(B3(:,t).^2,1),0);
    PERS(:,j) = sum((Q(:,2:end)-Q(:,1)).^2,1);
    Uw = (B3(:,o-dstar+1:o)-m0)./bs; wk = B3(:,o-cfg.w:o); b = B3(:,o);
    for h = 1:H
        u = Uw(:,end)+ensembleOut(nets,lagVec(Uw)); Uw = [Uw(:,2:end) u]; xh = m0+bs.*u;
        errA(h,j) = sum((xh-B3(:,o+h)).^2); wk = [wk(:,2:end) xh];
        b = decode(C,fitWindow(C,wk))*b; errR(h,j) = sum((b-B3(:,o+h)).^2);
    end
    Uw = (B3(:,o-4:o)-m0)./bs;
    for h = 1:H
        u = Uw(:,end)+ensembleOut(nets5,lagVec(Uw)); Uw = [Uw(:,2:end) u]; err5(h,j) = sum((m0+bs.*u-B3(:,o+h)).^2);
    end
    if mod(j,25) == 0, fprintf('  origin %d of %d\n',j,no); end
end
Qof = @(err,h) sqrt((sum(err(h,:),'all')+sum(PE(h,:),'all'))/sum(FE(h,:),'all'));
rows = zeros(4,numel(cfg.hz));
for i = 1:numel(cfg.hz)
    h = 1:cfg.hz(i); rows(1,i) = Qof(errA,h); rows(2,i) = Qof(errR,h); rows(3,i) = Qof(err5,h);
    rows(4,i) = sqrt(sum(PERS(h,:),'all')/sum(FE(h,:),'all'));
end
oq = @(err) sqrt((sum(err,1)+sum(PE,1))./sum(FE,1)); po = sqrt(sum(PERS,1)./sum(FE,1));
names = ["NN alone, chosen d = "+dstar;"NN + refit, chosen d = "+dstar;"NN alone, d = 5 (Code 77)";"Persistence"];
summary_table = addvars(array2table(rows,'VariableNames',"standard_Q_"+cfg.hz),names,'Before',1,'NewVariableNames','method');
summary_table.origins_beating_persistence = [sum(oq(errA) < po); sum(oq(errR) < po); sum(oq(err5) < po); NaN];
fprintf('Chosen d below d = 5 (NN alone, 20-step Q) at %d of %d origins.\n',sum(oq(errA) < oq(err5)),no);
disp(summary_table);
save(fullfile(out,'long_84_results.mat'),'cfg','dstar','at_edge','search_table','summary_table','origins','-v7');
writetable(summary_table,fullfile(out,'summary_table.csv'));
fprintf('Code 84 finished (run-3 validation only). Results in %s\n',out);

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
