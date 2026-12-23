% Code 73: the NN snapshot model (Code 71 rule restricted to NN rows), validated on run 3.
% Follows PROTOCOL_73_long_nn_validation.md (committed before the run); otherwise identical to Code 72 (before any
% long-run save was read). Run 4 (untouched test) is not read.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_73'); if ~isfolder(out), mkdir(out); end
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
T = readtable(fullfile(root,'long_71','learning_curve.csv'));
cfg.protocol_commit = 'see PROTOCOL_73'; cfg.w = 50; cfg.hz = [1 5 10 20]; cfg.origin_every = 20;
cfg.seeds = 1:5; cfg.test_evaluated = false; H = max(cfg.hz);

%% Model choice: Code 71 rule
big = T(T.span_time_units == max(T.span_time_units) & string(T.model) == "NN",:);
[~,i] = min(big.holdout_ratio_20); ch = big(i,:); disp('Chosen by the Code 71 rule (NN rows):'); disp(ch);
ri = find(L.cfg.ranks == ch.rank); bas = L.bases{ri}; r = bas.r;
C = makeC(bas);
B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2}; B3 = L.Bs{ri,3};
m0 = mean([B1 B2],2); bs = std([B1 B2],0,2); U1 = (B1-m0)./bs; U2 = (B2-m0)./bs;
X0 = [U1(:,1:end-2) U2(:,1:end-2)]; X1 = [U1(:,2:end-1) U2(:,2:end-1)]; Y = [U1(:,3:end) U2(:,3:end)];
if string(ch.model) == "linear"
    F = [ones(1,size(X1,2)); X1]; R = ch.lambda*eye(size(F,1)); R(1,1) = 0;
    W = ((Y-X1)*F')/(F*F'+R); step = @(u1,u0) u1+W*[ones(1,size(u1,2));u1];
    model_name = "Linear residual ridge, lambda = "+ch.lambda;
else
    nets = cell(numel(cfg.seeds),1); dX = dlarray([X1;X0],"CB"); dY = dlarray(Y-X1,"CB");
    for s = 1:numel(cfg.seeds)
        rng(cfg.seeds(s));
        layers = [featureInputLayer(2*r,Normalization="none"); fullyConnectedLayer(ch.width); tanhLayer
            fullyConnectedLayer(r,WeightsInitializer="zeros",BiasInitializer="zeros")];
        net = dlupdate(@double,dlnetwork(layers)); st = lbfgsState(HistorySize=20);
        lossf = @(model) dlfeval(@stepLoss,model,dX,dY,1e-6);
        for it = 1:ch.iteration
            [net,st] = lbfgsupdate(net,lossf,st,LineSearchMethod="strong-wolfe",MaxNumLineSearchIterations=40,NumLossFunctionOutputs=2);
            if string(st.LineSearchStatus) == "failed", break; end
        end
        nets{s} = net; fprintf('Seed %d trained (%d iterations)\n',cfg.seeds(s),it);
    end
    step = @(u1,u0) u1+ensembleOut(nets,[u1;u0]);
    model_name = "NN residual, width "+ch.width+", "+ch.iteration+" iterations, ensemble of 5";
end
save(fullfile(out,'long_73_model.mat'),'ch','m0','bs','model_name','-v7');
if exist('nets','var'), save(fullfile(out,'long_73_model.mat'),'nets','-append'); else, save(fullfile(out,'long_73_model.mat'),'W','-append'); end

%% Validation on run 3
s3 = L.steps{3}; origins = cfg.w+1:cfg.origin_every:size(B3,2)-H; no = numel(origins);
names = ["Snapshot model + refit (chosen)";"Repeat last + refit (untrained)";"Frozen DMD";"Measured future operators"];
err = zeros(4,H,no); FE = zeros(H,no); PE = FE; PERS = FE;
for j = 1:no
    o = origins(j); Q = readQ(root,3,s3(o:o+H),dop); e = sum(Q.^2,1);
    t = o+(1:H); FE(:,j) = e(2:end); PE(:,j) = max(e(2:end)-sum(B3(:,t).^2,1),0);
    PERS(:,j) = sum((Q(:,2:end)-Q(:,1)).^2,1);
    % Operators for each method.
    P = cell(4,1); win = B3(:,o-cfg.w:o);
    P{3} = repmat(fitWindow(C,win),1,H);
    P{4} = zeros(C.q,H); for h = 1:H, P{4}(:,h) = fitWindow(C,B3(:,o+h-cfg.w:o+h)); end
    for k = 1:2
        wk = win; u1 = (B3(:,o)-m0)./bs; u0 = (B3(:,o-1)-m0)./bs; P{k} = zeros(C.q,H);
        for h = 1:H
            if k == 1, u2 = step(u1,u0); else, u2 = u1; end
            u0 = u1; u1 = u2; wk = [wk(:,2:end) m0+bs.*u1]; P{k}(:,h) = fitWindow(C,wk);
        end
    end
    for k = 1:4
        b = B3(:,o);
        for h = 1:H
            b = decode(C,P{k}(:,h))*b; err(k,h,j) = sum((b-B3(:,o+h)).^2);
            if ~isfinite(err(k,h,j)), err(k,h:end,j) = Inf; break; end
        end
    end
    if mod(j,25) == 0, fprintf('  origin %d of %d\n',j,no); end
end
rows = zeros(6,numel(cfg.hz));
for i = 1:numel(cfg.hz)
    h = 1:cfg.hz(i); den = sum(FE(h,:),'all');
    for k = 1:4, rows(k,i) = sqrt((sum(err(k,h,:),'all')+sum(PE(h,:),'all'))/den); end
    rows(5,i) = sqrt(sum(PERS(h,:),'all')/den); rows(6,i) = sqrt(sum(PE(h,:),'all')/den);
end
oq = zeros(4,no); po = zeros(1,no);
for j = 1:no
    for k = 1:4, oq(k,j) = sqrt((sum(err(k,:,j))+sum(PE(:,j)))/sum(FE(:,j))); end
    po(j) = sqrt(sum(PERS(:,j))/sum(FE(:,j)));
end
summary_table = array2table(rows,'VariableNames',"standard_Q_"+cfg.hz);
summary_table = addvars(summary_table,[names;"Persistence";"Projection floor"],'Before',1,'NewVariableNames','method');
summary_table.origins_beating_persistence = [sum(oq < po,2);NaN;NaN];
gate_passed = rows(1,end) < rows(5,end) && rows(1,end) < rows(2,end);
fprintf('Model: %s (rank %d). %d run-3 origins.\n',model_name,r,no);
disp(summary_table);
fprintf('Gate (20-step Q below persistence %.4f and repeat-last %.4f): %s\n',rows(5,end),rows(2,end),string(gate_passed));
save(fullfile(out,'long_73_results.mat'),'cfg','ch','model_name','summary_table','gate_passed','oq','po','origins','-v7');
writetable(summary_table,fullfile(out,'summary_table.csv'));
fprintf('Code 73 finished (run-3 validation only). Results in %s\n',out);

% =============================================================== helpers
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
