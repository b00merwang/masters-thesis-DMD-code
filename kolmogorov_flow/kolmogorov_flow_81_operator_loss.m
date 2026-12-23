% Code 81: snapshot NN trained with the refit-operator loss (weighted state loss from the update identity).
% Follows PROTOCOL_81_operator_loss.md (committed before the run). Run 4 is not read.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_81'); if ~isfolder(out), mkdir(out); end
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
M77 = load(fullfile(root,'long_77','long_77_models.mat'),'final','cfg','m0','bs');
cfg.w = 50; cfg.hz = [1 5 10 20]; cfg.origin_every = 20; cfg.d = 5;
cfg.width = 256; cfg.iterations = 50; cfg.seeds = 1:5; cfg.l2 = 1e-6; H = max(cfg.hz); d = cfg.d;
ri = find(L.cfg.ranks == 200); C = makeC(L.bases{ri}); r = C.r;
B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2}; B3 = L.Bs{ri,3}; m0 = M77.m0; bs = M77.bs;

%% Training set with per-row weights ||c_kappa||^2 (one refit of the window x_{t-49..t} -> x_{t+1})
X = []; Y = []; Xl = []; Wt = [];
for B = {B1, B2}
    Bm = B{1}; U = (Bm-m0)./bs; n = size(Bm,2); t = cfg.w:n-1;
    Xs = zeros(d*r,numel(t)); Ws = zeros(r,numel(t));
    for k = 0:d-1, Xs(k*r+(1:r),:) = U(:,t-k); end
    for i = 1:numel(t), Ws(:,i) = rowWeights(C,Bm(:,t(i)-cfg.w+1:t(i))); end
    X = [X Xs]; Y = [Y U(:,t+1)]; Xl = [Xl U(:,t)]; Wt = [Wt Ws]; %#ok<AGROW>
end
Wt = Wt.*(bs.^2); Wt = Wt/mean(Wt,'all');      % loss in unscaled state units, normalized
fprintf('%d training targets, %d inputs; weight range [%.3g, %.3g]\n',size(X,2),size(X,1),min(Wt(:)),max(Wt(:)));
nets = trainNets(X,Y-Xl,Wt,r,d,cfg);
save(fullfile(out,'long_81_models.mat'),'nets','cfg','-v7');

%% Run 3: operator error and field error, this model vs Code 77 d = 5
nets77 = M77.final{M77.cfg.ds == d}; models = {nets, nets77};
s3 = L.steps{3}; origins = cfg.w+1:cfg.origin_every:size(B3,2)-H; no = numel(origins);
opE = zeros(3,H,no); opN = zeros(H,no); errR = zeros(2,H,no); errA = errR; FE = zeros(H,no); PE = FE; PERS = FE;
for j = 1:no
    o = origins(j); Q = readQ(root,3,s3(o:o+H),dop); e = sum(Q.^2,1);
    t = o+(1:H); FE(:,j) = e(2:end); PE(:,j) = max(e(2:end)-sum(B3(:,t).^2,1),0);
    PERS(:,j) = sum((Q(:,2:end)-Q(:,1)).^2,1);
    pmeas = zeros(C.q,H); for h = 1:H, pmeas(:,h) = fitWindow(C,B3(:,o+h-cfg.w:o+h)); end
    opN(:,j) = sum(pmeas.^2,1)'; pfro = fitWindow(C,B3(:,o-cfg.w:o)); opE(3,:,j) = sum((pmeas-pfro).^2,1);
    for mi = 1:2
        Uw = (B3(:,o-d+1:o)-m0)./bs; wk = B3(:,o-cfg.w:o); b = B3(:,o);
        for h = 1:H
            u = Uw(:,end)+ensembleOut(models{mi},lagVec(Uw)); Uw = [Uw(:,2:end) u]; xh = m0+bs.*u;
            errA(mi,h,j) = sum((xh-B3(:,o+h)).^2);
            wk = [wk(:,2:end) xh]; p = fitWindow(C,wk); opE(mi,h,j) = sum((p-pmeas(:,h)).^2);
            b = decode(C,p)*b; errR(mi,h,j) = sum((b-B3(:,o+h)).^2);
        end
    end
    if mod(j,25) == 0, fprintf('  origin %d of %d\n',j,no); end
end
nh = numel(cfg.hz); Eop = zeros(3,nh); QR = zeros(2,nh); QA = QR; pers = zeros(1,nh);
for i = 1:nh
    h = 1:cfg.hz(i); den = sum(FE(h,:),'all');
    for k = 1:3, Eop(k,i) = sqrt(sum(opE(k,h,:),'all')/sum(opN(h,:),'all')); end
    for k = 1:2
        QR(k,i) = sqrt((sum(errR(k,h,:),'all')+sum(PE(h,:),'all'))/den);
        QA(k,i) = sqrt((sum(errA(k,h,:),'all')+sum(PE(h,:),'all'))/den);
    end
    pers(i) = sqrt(sum(PERS(h,:),'all')/den);
end
op_table = addvars(array2table(Eop,'VariableNames',"operator_error_"+cfg.hz), ...
    ["Operator-loss NN + refit (Code 81)";"State-loss NN + refit (Code 77, d = 5)";"Frozen DMD"],'Before',1,'NewVariableNames','method');
field_table = addvars(array2table([QR; QA; pers],'VariableNames',"standard_Q_"+cfg.hz), ...
    ["Operator-loss NN + refit";"State-loss NN + refit (Code 77)";"Operator-loss NN alone";"State-loss NN alone (Code 77)";"Persistence"], ...
    'Before',1,'NewVariableNames','method');
oo = sqrt(squeeze(sum(opE(1:2,:,:),2))./sum(opN,1));   % fixed after the run (the original line broadcast to the wrong shape and printed 2820 of 235)
fprintf('Operator-loss NN has lower 20-step operator error at %d of %d origins.\n',sum(oo(1,:) < oo(2,:)),no);
disp(op_table); disp(field_table);
save(fullfile(out,'long_81_results.mat'),'cfg','op_table','field_table','origins','-v7');
writetable(op_table,fullfile(out,'operator_table.csv')); writetable(field_table,fullfile(out,'field_table.csv'));
fprintf('Code 81 finished (run-3 validation only). Results in %s\n',out);

% =============================================================== helpers
function w = rowWeights(C,Xw)
% Per state row: ||c_kappa||^2 for its block, c = M^{-1} x_t over the window inputs Xw (x_t = last column).
w = zeros(C.r,1);
for j = 1:numel(C.blocks)
    b = C.blocks{j}; m = b.m;
    if b.real_mode, x = Xw(b.rows,:); f = 1;
    else, x = (Xw(b.rows(1:m),:)+1i*Xw(b.rows(m+1:end),:))/sqrt(2); f = 0.5; end
    c = pinv(x*x')*x(:,end); w(b.rows) = f*real(c'*c);
end
end

function v = lagVec(Uw), v = reshape(fliplr(Uw),[],1); end

function nets = trainNets(X,D,Wt,r,d,cfg)
nets = cell(numel(cfg.seeds),1); dX = dlarray(X,"CB"); dY = dlarray(D,"CB"); dW = dlarray(Wt,"CB");
for s = 1:numel(cfg.seeds)
    rng(cfg.seeds(s));
    layers = [featureInputLayer(d*r,Normalization="none"); fullyConnectedLayer(cfg.width); tanhLayer
        fullyConnectedLayer(r,WeightsInitializer="zeros",BiasInitializer="zeros")];
    net = dlupdate(@double,dlnetwork(layers)); st = lbfgsState(HistorySize=20);
    lossf = @(model) dlfeval(@wLoss,model,dX,dY,dW,cfg.l2);
    for it = 1:cfg.iterations
        [net,st] = lbfgsupdate(net,lossf,st,LineSearchMethod="strong-wolfe",MaxNumLineSearchIterations=40,NumLossFunctionOutputs=2);
        if string(st.LineSearchStatus) == "failed", break; end
    end
    nets{s} = net; fprintf('  seed %d trained (%d iterations)\n',cfg.seeds(s),it);
end
end

function [loss,gradients] = wLoss(net,X,Y,W,l2)
loss = mean(W.*(forward(net,X)-Y).^2,'all');
for k = 1:height(net.Learnables)
    if strcmp(net.Learnables.Parameter{k},'Weights'), loss = loss+0.5*l2*sum(net.Learnables.Value{k}.^2,'all'); end
end
gradients = dlgradient(loss,net.Learnables);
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
