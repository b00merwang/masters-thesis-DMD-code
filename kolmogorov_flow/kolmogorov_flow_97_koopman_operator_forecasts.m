% Code 97: window-operator forecasts from the linear Koopman model (PROTOCOL_97_koopman_operator_forecasts.md).
% No training. Run 3 only; run 4 is not read.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_97'); if ~isfolder(out), mkdir(out); end
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
M77 = load(fullfile(root,'long_77','long_77_models.mat'),'final','cfg','m0','bs'); M90 = load(fullfile(root,'long_90','long_90_models.mat'),'models');
cfg.w = 50; cfg.hz = [1 5 10 20]; cfg.origin_every = 20; H = 20; d = 5;
ri = find(L.cfg.ranks == 200); C = makeC(L.bases{ri}); B3 = L.Bs{ri,3}; s3 = L.steps{3};
m0 = M77.m0; bs = M77.bs; nets5 = M77.final{M77.cfg.ds == 5}; models = M90.models;
origins = cfg.w+1:cfg.origin_every:size(B3,2)-H; no = numel(origins);
names = ["Koopman B + refit";"Snapshot NN + refit, d = 5";"Feedback DMD (Oakley)";"Frozen DMD"];
opE = zeros(4,H,no); opN = zeros(H,no); err = zeros(6,H,no); FE = zeros(H,no); PE = FE; PERS = FE;
for j = 1:no
    o = origins(j); Q = readQ(root,3,s3(o:o+H),dop); e = sum(Q.^2,1); t = o+(1:H); X = B3(:,t);
    FE(:,j) = e(2:end); PE(:,j) = max(e(2:end)-sum(X.^2,1),0); PERS(:,j) = sum((Q(:,2:end)-Q(:,1)).^2,1);
    pmeas = zeros(C.q,H); for h = 1:H, pmeas(:,h) = fitPairs(C,B3(:,o+h-cfg.w:o+h-1),B3(:,o+h-cfg.w+1:o+h)); end
    opN(:,j) = sum(pmeas.^2,1)';
    % predicted states
    XK = m0+bs.*unprojected(models,(B3(:,o)-m0)./bs,H);
    Uw = (B3(:,o-d+1:o)-m0)./bs; XN = zeros(size(X));
    for h = 1:H, u = Uw(:,end)+ensembleOut(nets5,lagVec(Uw)); Uw = [Uw(:,2:end) u]; XN(:,h) = m0+bs.*u; end
    Xs = {XK,XN};
    for k = 1:2                                                       % refit on forecast states
        wk = B3(:,o-cfg.w:o); b = B3(:,o);
        for h = 1:H
            wk = [wk(:,2:end) Xs{k}(:,h)]; p = fitPairs(C,wk(:,1:end-1),wk(:,2:end)); b = decode(C,p)*b;
            opE(k,h,j) = sum((p-pmeas(:,h)).^2); err(2+k,h,j) = sum((b-X(:,h)).^2);
        end
        err(k,:,j) = sum((Xs{k}-X).^2,1);
    end
    wk = B3(:,o-cfg.w:o); p0 = fitPairs(C,wk(:,1:end-1),wk(:,2:end)); A0 = decode(C,p0); Af = A0; x = B3(:,o); x0 = x;
    for h = 1:H                                                       % feedback and frozen DMD
        x = Af*x; err(5,h,j) = sum((x-X(:,h)).^2); wk = [wk(:,2:end) x]; p = fitPairs(C,wk(:,1:end-1),wk(:,2:end)); Af = decode(C,p);
        opE(3,h,j) = sum((p-pmeas(:,h)).^2); x0 = A0*x0; err(6,h,j) = sum((x0-X(:,h)).^2); opE(4,h,j) = sum((p0-pmeas(:,h)).^2);
    end
    if mod(j,25) == 0, fprintf('  origin %d of %d\n',j,no); end
end
Eop = zeros(4,numel(cfg.hz)); Q7 = zeros(7,numel(cfg.hz));
for i = 1:numel(cfg.hz)
    h = 1:cfg.hz(i); den = sum(FE(h,:),'all');
    for k = 1:4, Eop(k,i) = sqrt(sum(opE(k,h,:),'all')/sum(opN(h,:),'all')); end
    for k = 1:6, Q7(k,i) = sqrt((sum(err(k,h,:),'all')+sum(PE(h,:),'all'))/den); end
    Q7(7,i) = sqrt(sum(PERS(h,:),'all')/den);
end
op_table = addvars(array2table(Eop,'VariableNames',"operator_error_"+cfg.hz),names,'Before',1,'NewVariableNames','method');
field_table = addvars(array2table(Q7,'VariableNames',"standard_Q_"+cfg.hz),["Koopman B, direct";"Snapshot NN, direct";"Koopman B, advanced by refit operators";"Snapshot NN, advanced by refit operators";"Feedback DMD";"Frozen DMD";"Persistence"],'Before',1,'NewVariableNames','forecast');
disp(op_table); disp(field_table);
save(fullfile(out,'long_97_results.mat'),'cfg','op_table','field_table','-v7'); writetable(op_table,fullfile(out,'op_table.csv')); writetable(field_table,fullfile(out,'field_table.csv'));
fprintf('Code 97 finished (run-3 validation only). Results in %s\n',out);

% =============================================================== helpers
function P = lift(net,X), P = [X; double(extractdata(forward(net,dlarray(X,"CB"))))]; end

function U = unprojected(models,u,H)
U = zeros(numel(u),H); ps = cellfun(@(m) lift(m.net,u),models,'UniformOutput',false);
for h = 1:H
    v = 0; for s = 1:numel(models), ps{s} = models{s}.K*ps{s}; v = v+ps{s}(1:models{s}.r); end
    U(:,h) = v/numel(models);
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

function X = scatterRows(Y,S,n), X = zeros(n,size(Y,2)); X(S,:) = Y; end

function [X,Y,Xlast] = lagPairs(segs,d)
X = []; Y = []; Xlast = [];
for s = 1:numel(segs)
    U = segs{s}; n = size(U,2); t = d:n-1; r = size(U,1); Xs = zeros(d*r,numel(t));
    for k = 0:d-1, Xs(k*r+(1:r),:) = U(:,t-k); end
    X = [X Xs]; Y = [Y U(:,t+1)]; Xlast = [Xlast U(:,t)]; %#ok<AGROW>
end
end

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

function [loss,gradients] = stepLoss(net,X,Y,l2)
loss = mean((forward(net,X)-Y).^2,'all');
for k = 1:height(net.Learnables)
    if strcmp(net.Learnables.Parameter{k},'Weights'), loss = loss+0.5*l2*sum(net.Learnables.Value{k}.^2,'all'); end
end
gradients = dlgradient(loss,net.Learnables);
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
