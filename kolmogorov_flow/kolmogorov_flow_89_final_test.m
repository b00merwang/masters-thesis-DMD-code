% Code 89: final look at run 4 for the fixed models of Codes 77-88 (PROTOCOL_89_final_test.md,
% committed before the run). Run once. Second look at run 4 (first: Code 74). No training on run 4.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_89'); if ~isfolder(out), mkdir(out); end
assert(~isfile(fullfile(out,'long_89_results.mat')),'Code 89 has already been run.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
M77 = load(fullfile(root,'long_77','long_77_models.mat'),'final','cfg','m0','bs');
M87 = load(fullfile(root,'long_87','long_87_models.mat'),'Ag');
cfg.w = 50; cfg.hz = [1 5 10 20]; cfg.origin_every = 20; cfg.holdout = 1000; cfg.d = 5;
cfg.width = 256; cfg.iterations = 50; cfg.seeds = 1:5; cfg.l2 = 1e-6; H = max(cfg.hz); d = cfg.d;
ri = find(L.cfg.ranks == 200); bas = L.bases{ri}; C = makeC(bas); r = C.r;
B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2}; B3 = L.Bs{ri,3}; n2 = size(B2,2)-cfg.holdout;
nets5 = M77.final{M77.cfg.ds == 5}; m0 = M77.m0; bs = M77.bs; Ag = M87.Ag;

%% DMD-100 model (Code 86 construction, training-only W; retrained on runs 1-2)
A = decode(C,fitPairs(C,[B1(:,1:end-1) B2(:,1:n2-1)],[B1(:,2:end) B2(:,2:n2)])); [V,Lm] = eig(A); ev = diag(Lm);
W = []; lam = [];
for i = 1:numel(ev)
    if abs(imag(ev(i))) < 1e-12, W = [W real(V(:,i))]; lam = [lam; ev(i)]; %#ok<AGROW>
    elseif imag(ev(i)) > 0, W = [W real(V(:,i)) imag(V(:,i))]; lam = [lam; ev(i); conj(ev(i))]; %#ok<AGROW>
    end
end
Winv = inv(W); Lam = Winv*A*W; Z = Winv*[B1 B2(:,1:n2)]; score = mean(Z.^2,2).*abs(lam).^40; units = {}; i = 1;
while i <= numel(lam)
    if abs(imag(lam(i))) > 1e-12, units{end+1} = [i i+1]; i = i+2; else, units{end+1} = i; i = i+1; end %#ok<AGROW>
end
us = cellfun(@(u) sum(score(u)),units); [~,io] = sort(us,'descend'); S = [];
for u = io, if numel(S)+numel(units{u}) <= 100, S = [S units{u}]; end, end %#ok<AGROW>
S = sort(S); Md = subspaceModel(S,W,Winv,Lam,0,{B1,B2},cfg);
fprintf('cond(W) = %.3g; DMD-100 has %d modes\n',cond(W),numel(S));

%% Check on run 3: DMD-100 must reproduce Code 86 (0.4328)
s3 = L.steps{3}; o3 = cfg.w+1:cfg.origin_every:size(B3,2)-H; num = 0; pe = 0; fe = 0;
for o = o3
    Q = readQ(root,3,s3(o:o+H),dop); e = sum(Q(:,2:end).^2,1); t = o+(1:H);
    num = num+sum((forecast(Md,B3(:,o-d+1:o),H)-B3(:,t)).^2,'all'); pe = pe+sum(max(e-sum(B3(:,t).^2,1),0)); fe = fe+sum(e);
end
fprintf('Run-3 check, DMD-100 20-step Q = %.4f (Code 86: 0.4328)\n',sqrt((num+pe)/fe));

%% Project run 4 (as Code 74)
s4 = L.steps{4}; B4 = zeros(r,numel(s4));
for first = 1:50:numel(s4)
    cols = first:min(first+49,numel(s4)); Q = readQ(root,4,s4(cols),dop);
    F = fft(reshape(Q,256,256,2,[]),[],2)/sqrt(256);
    for t = 1:numel(bas.blocks)
        b = bas.blocks{t}; f = reshape(F(:,b.f,:,:),512,[]);
        if b.real_mode, B4(b.rows,cols) = b.U'*real(f);
        else, c = b.U'*f; B4(b.rows,cols) = sqrt(2)*[real(c);imag(c)]; end
    end
end
fprintf('Run 4 projected: %d saves\n',numel(s4));

%% Forecasts on run 4
origins = cfg.w+1:cfg.origin_every:size(B4,2)-H; no = numel(origins);
names = ["Snapshot NN alone, d = 5 (primary)";"Snapshot NN + refit, d = 5";"NN alone, DMD-100 subspace"; ...
    "Global DMD alone";"Feedback DMD (Oakley)";"Frozen DMD";"Measured future operators"];
K = numel(names); err = zeros(K,H,no); opE = zeros(3,H,no); opN = zeros(H,no); FE = zeros(H,no); PE = FE; PERS = FE;
for j = 1:no
    o = origins(j); Q = readQ(root,4,s4(o:o+H),dop); e = sum(Q.^2,1);
    t = o+(1:H); FE(:,j) = e(2:end); PE(:,j) = max(e(2:end)-sum(B4(:,t).^2,1),0);
    PERS(:,j) = sum((Q(:,2:end)-Q(:,1)).^2,1);
    pmeas = zeros(C.q,H); for h = 1:H, pmeas(:,h) = fitPairs(C,B4(:,o+h-cfg.w:o+h-1),B4(:,o+h-cfg.w+1:o+h)); end
    opN(:,j) = sum(pmeas.^2,1)';
    % 1-2: snapshot NN alone and + refit
    Uw = (B4(:,o-d+1:o)-m0)./bs; wk = B4(:,o-cfg.w:o); b = B4(:,o);
    for h = 1:H
        u = Uw(:,end)+ensembleOut(nets5,lagVec(Uw)); Uw = [Uw(:,2:end) u]; xhat = m0+bs.*u;
        err(1,h,j) = sum((xhat-B4(:,o+h)).^2);
        wk = [wk(:,2:end) xhat]; p = fitPairs(C,wk(:,1:end-1),wk(:,2:end)); b = decode(C,p)*b;
        err(2,h,j) = sum((b-B4(:,o+h)).^2); opE(1,h,j) = sum((p-pmeas(:,h)).^2);
    end
    % 3: DMD-100
    err(3,:,j) = sum((forecast(Md,B4(:,o-d+1:o),H)-B4(:,t)).^2,1);
    % 4: global DMD alone
    x = B4(:,o); for h = 1:H, x = Ag*x; err(4,h,j) = sum((x-B4(:,o+h)).^2); end
    % 5-6: feedback and frozen DMD
    wk = B4(:,o-cfg.w:o); p0 = fitPairs(C,wk(:,1:end-1),wk(:,2:end)); A0 = decode(C,p0); Af = A0; x = B4(:,o); x0 = x;
    for h = 1:H
        x = Af*x; err(5,h,j) = sum((x-B4(:,o+h)).^2);
        wk = [wk(:,2:end) x]; p = fitPairs(C,wk(:,1:end-1),wk(:,2:end)); Af = decode(C,p); opE(2,h,j) = sum((p-pmeas(:,h)).^2);
        x0 = A0*x0; err(6,h,j) = sum((x0-B4(:,o+h)).^2); opE(3,h,j) = sum((p0-pmeas(:,h)).^2);
        if ~isfinite(sum(x)), err(5,h:end,j) = Inf; opE(2,h:end,j) = Inf; break; end
    end
    % 7: measured future operators
    x = B4(:,o); for h = 1:H, x = decode(C,pmeas(:,h))*x; err(7,h,j) = sum((x-B4(:,o+h)).^2); end
    if mod(j,25) == 0, fprintf('  origin %d of %d\n',j,no); end
end

%% Scores
err(~isfinite(err)) = Inf; nh = numel(cfg.hz); rows = zeros(K+2,nh); Eop = zeros(3,nh);
for i = 1:nh
    h = 1:cfg.hz(i); den = sum(FE(h,:),'all');
    for k = 1:K, rows(k,i) = sqrt((sum(err(k,h,:),'all')+sum(PE(h,:),'all'))/den); end
    rows(K+1,i) = sqrt(sum(PERS(h,:),'all')/den); rows(K+2,i) = sqrt(sum(PE(h,:),'all')/den);
    for k = 1:3, Eop(k,i) = sqrt(sum(opE(k,h,:),'all')/sum(opN(h,:),'all')); end
end
po = sqrt(sum(PERS,1)./sum(FE,1)); oq = zeros(K,no);
for k = 1:K, oq(k,:) = sqrt((squeeze(sum(err(k,:,:),2))'+sum(PE,1))./sum(FE,1)); end
wins = sum(oq < po,2); confirmed = (rows(1:K,end) < rows(K+1,end)) & (wins > no/2);
test_table = addvars(array2table(rows,'VariableNames',"standard_Q_"+cfg.hz),[names;"Persistence";"Projection floor"],'Before',1,'NewVariableNames','method');
test_table.origins_beating_persistence = [wins;NaN;NaN]; test_table.confirmed = [confirmed;false;false];
op_table = addvars(array2table(Eop,'VariableNames',"operator_error_"+cfg.hz),["Snapshot NN + refit, d = 5";"Feedback DMD (Oakley)";"Frozen DMD"],'Before',1,'NewVariableNames','method');
disp(test_table); disp(op_table);
fprintf('%d run-4 origins. DMD-100 below NN alone at %d origins; global DMD below persistence at %d.\n',no,sum(oq(3,:) < oq(1,:)),wins(4));
fprintf('Code 74 references (run 4, 20 steps): d = 2 NN + refit 0.5275; linear + refit 0.5489.\n');
origin_table = array2table([s4(origins)' oq' po'],'VariableNames',{'origin_save_step','nn_alone','nn_refit','dmd100','global_dmd','feedback','frozen','measured','persistence'});
save(fullfile(out,'long_89_results.mat'),'cfg','test_table','op_table','origin_table','origins','-v7');
writetable(test_table,fullfile(out,'test_table.csv')); writetable(op_table,fullfile(out,'op_table.csv')); writetable(origin_table,fullfile(out,'origin_table.csv'));
fprintf('Code 89 finished. Results in %s\n',out);

% =============================================================== helpers
function M = subspaceModel(Ssel,W,Winv,Lam,backbone,segs,cfg)
% NN in the DMD-selected coordinates z_S = (W^{-1} x)_S, optional backbone Lam_S.
M.enc = @(X) Winv(Ssel,:)*X; M.dec = @(Y) W(:,Ssel)*Y; M.LS = Lam(Ssel,Ssel); M.backbone = backbone; M.d = cfg.d;
Ys = cellfun(M.enc,segs,'UniformOutput',false); Yall = [Ys{:}]; M.my = mean(Yall,2); M.sy = std(Yall,0,2);
Us = cellfun(@(Y) (Y-M.my)./M.sy,Ys,'UniformOutput',false); [X,Yt,Xl] = lagPairs(Us,cfg.d);
if backbone, base = (M.LS*(M.my+M.sy.*Xl)-M.my)./M.sy; else, base = Xl; end
M.nets = trainNets(X,Yt-base,numel(Ssel),cfg.d,cfg);
end

function Xh = forecast(M,Bw,H)
Uw = (M.enc(Bw)-M.my)./M.sy; Xh = zeros(size(Bw,1),H);
for h = 1:H
    if M.backbone, base = (M.LS*(M.my+M.sy.*Uw(:,end))-M.my)./M.sy; else, base = Uw(:,end); end
    u = base+ensembleOut(M.nets,lagVec(Uw)); Uw = [Uw(:,2:end) u]; Xh(:,h) = M.dec(M.my+M.sy.*u);
    if ~isfinite(sum(u)), Xh(:,h:end) = Inf; break; end
end
end

function K = blockMask(Lam,lam)
% 1 on the real 1x1 / 2x2 diagonal blocks of the real Jordan form, 0 elsewhere.
K = zeros(size(Lam)); i = 1;
while i <= numel(lam)
    if abs(imag(lam(i))) > 1e-12, K(i:i+1,i:i+1) = 1; i = i+2; else, K(i,i) = 1; i = i+1; end
end
end

% =============================================================== helpers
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
