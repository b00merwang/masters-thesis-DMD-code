% Code 87: global DMD backbone + NN correction, x_{t+1} = A_g x_t + NN(x_t..x_{t-4}).
% Follows PROTOCOL_87_global_dmd_backbone.md (committed before the run). Run 4 is not read.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_87'); if ~isfolder(out), mkdir(out); end
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
M77 = load(fullfile(root,'long_77','long_77_models.mat'),'final','cfg','m0','bs');
cfg.w = 50; cfg.hz = [1 5 10 20]; cfg.origin_every = 20; cfg.holdout = 1000; cfg.d = 5;
cfg.width = 256; cfg.iterations = 50; cfg.seeds = 1:5; cfg.l2 = 1e-6; H = max(cfg.hz); d = cfg.d;
ri = find(L.cfg.ranks == 200); C = makeC(L.bases{ri}); r = C.r;
B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2}; B3 = L.Bs{ri,3}; n2 = size(B2,2)-cfg.holdout;

%% 1. Selection (runs 1-2 without the holdout)
m0s = mean([B1 B2(:,1:n2)],2); bss = std([B1 B2(:,1:n2)],0,2);
Ag = decode(C,fitPairs(C,[B1(:,1:end-1) B2(:,1:n2-1)],[B1(:,2:end) B2(:,2:n2)]));
fprintf('Selection A_g: max |eig| = %.4f\n',max(abs(eig(Ag))));
[X,D] = backboneSet({B1,B2(:,1:n2)},Ag,m0s,bss,d);
nets = trainNets(X,D,r,d,cfg);
Bh = B2(:,n2+1:end); ho = 10:25:size(Bh,2)-H; num = zeros(1,numel(cfg.hz)); den = num;
for o = ho
    Xh = rollout(nets,Ag,Bh(:,o-d+1:o),H,m0s,bss);
    for i = 1:numel(cfg.hz)
        h = cfg.hz(i); num(i) = num(i)+sum((Xh(:,h)-Bh(:,o+h)).^2); den(i) = den(i)+sum((Bh(:,o)-Bh(:,o+h)).^2);
    end
end
sel = sqrt(num./den); passes = sel(end) < 0.99*0.8660;
fprintf('Backbone holdout ratio %s (Code 84 d = 5: 0.8660); passes rule: %d\n',mat2str(sel,4),passes);
selection_table = array2table(sel,'VariableNames',"holdout_ratio_"+cfg.hz);
writetable(selection_table,fullfile(out,'selection_table.csv'));

%% 2. Final model on all of runs 1-2
m0 = M77.m0; bs = M77.bs;
Ag = decode(C,fitPairs(C,[B1(:,1:end-1) B2(:,1:end-1)],[B1(:,2:end) B2(:,2:end)]));
fprintf('Final A_g: max |eig| = %.4f\n',max(abs(eig(Ag))));
[X,D] = backboneSet({B1,B2},Ag,m0,bs,d); nets = trainNets(X,D,r,d,cfg); clear X D
save(fullfile(out,'long_87_models.mat'),'nets','Ag','cfg','-v7');
nets5 = M77.final{M77.cfg.ds == 5};

%% 3. Run 3
s3 = L.steps{3}; origins = cfg.w+1:cfg.origin_every:size(B3,2)-H; no = numel(origins);
err = zeros(3,H,no); FE = zeros(H,no); PE = FE; PERS = FE;
for j = 1:no
    o = origins(j); Q = readQ(root,3,s3(o:o+H),dop); e = sum(Q.^2,1);
    t = o+(1:H); FE(:,j) = e(2:end); PE(:,j) = max(e(2:end)-sum(B3(:,t).^2,1),0);
    PERS(:,j) = sum((Q(:,2:end)-Q(:,1)).^2,1);
    err(1,:,j) = sum((rollout(nets,Ag,B3(:,o-d+1:o),H,m0,bs)-B3(:,t)).^2,1);
    Uw = (B3(:,o-d+1:o)-m0)./bs;
    for h = 1:H
        u = Uw(:,end)+ensembleOut(nets5,lagVec(Uw)); Uw = [Uw(:,2:end) u]; err(2,h,j) = sum((m0+bs.*u-B3(:,o+h)).^2);
    end
    x = B3(:,o); for h = 1:H, x = Ag*x; err(3,h,j) = sum((x-B3(:,o+h)).^2); end
    if mod(j,25) == 0, fprintf('  origin %d of %d\n',j,no); end
end
err(~isfinite(err)) = Inf; rows = zeros(4,numel(cfg.hz));
for i = 1:numel(cfg.hz)
    h = 1:cfg.hz(i); den = sum(FE(h,:),'all');
    for k = 1:3, rows(k,i) = sqrt((sum(err(k,h,:),'all')+sum(PE(h,:),'all'))/den); end
    rows(4,i) = sqrt(sum(PERS(h,:),'all')/den);
end
po = sqrt(sum(PERS,1)./sum(FE,1)); qk = @(k) sqrt((squeeze(sum(err(k,:,:),2))'+sum(PE,1))./sum(FE,1));
names = ["Global DMD backbone + NN";"NN alone, d = 5 (Code 84)";"Global DMD alone";"Persistence"];
summary_table = addvars(array2table(rows,'VariableNames',"standard_Q_"+cfg.hz),names,'Before',1,'NewVariableNames','model');
summary_table.origins_beating_persistence = [sum(qk(1) < po); sum(qk(2) < po); sum(qk(3) < po); NaN];
fprintf('Backbone below NN alone at %d of %d origins (20-step Q).\n',sum(qk(1) < qk(2)),no); disp(summary_table);
save(fullfile(out,'long_87_results.mat'),'cfg','sel','passes','summary_table','origins','-v7');
writetable(summary_table,fullfile(out,'summary_table.csv'));
fprintf('Code 87 finished (run-3 validation only). Results in %s\n',out);

% =============================================================== helpers
function [X,D] = backboneSet(segs,Ag,m0,bs,d)
X = []; D = [];
for s = 1:numel(segs)
    Bm = segs{s}; U = (Bm-m0)./bs; n = size(Bm,2); t = d:n-1; r = size(Bm,1); Xs = zeros(d*r,numel(t));
    for k = 0:d-1, Xs(k*r+(1:r),:) = U(:,t-k); end
    X = [X Xs]; D = [D U(:,t+1)-(Ag*Bm(:,t)-m0)./bs]; %#ok<AGROW>
end
end

function Xh = rollout(nets,Ag,Bw,H,m0,bs)
Xh = zeros(size(Bw,1),H); Uw = (Bw-m0)./bs;
for h = 1:H
    x = m0+bs.*Uw(:,end); u = (Ag*x-m0)./bs+ensembleOut(nets,lagVec(Uw));
    Uw = [Uw(:,2:end) u]; Xh(:,h) = m0+bs.*u;
    if ~isfinite(sum(u)), Xh(:,h:end) = Inf; break; end
end
end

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
