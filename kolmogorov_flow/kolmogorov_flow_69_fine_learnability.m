% Code 69: rank-200 basis and forward-in-time learnability on the fine record.
% Follows PROTOCOL_69_fine_learnability.md (committed 3d578bd before this run).
% Reads fine saves j <= 6000 only (fitting). Diagnostic; nothing is tuned here.
clear; clc;
root = fullfile(userpath,'drive_mirror'); run = fullfile(root,'fine_run');
addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'fine_69'); if ~isfolder(out), mkdir(out); end
nfit = 6000; ntr = 5000; r = 200; k = 256; nq = k/2+1; batch = 50;
fw = 2*ones(nq,1); fw([1 end]) = 1;
reader = @(j) readSave(run,j,dop);
assert(isfile(fullfile(run,sprintf('diablo.saved.%07d',10*nfit))),'Fitting saves not complete.');

basis_file = fullfile(out,'fine_69_basis.mat');
if isfile(basis_file)
    load(basis_file,'B','energy','blocks','counts'); disp('Reloaded the Code 69 basis.');
else
%% Basis from j <= 6000
Cov = cell(nq,1); for j = 1:nq, Cov{j} = complex(zeros(2*k)); end
energy = zeros(1,nfit);
for first = 1:batch:nfit
    last = min(first+batch-1,nfit); Q = zeros(2*k*k,last-first+1);
    for j = first:last, Q(:,j-first+1) = reader(j); end
    energy(first:last) = sum(Q.^2,1);
    F = fft(reshape(Q,k,k,2,[]),[],2)/sqrt(k);
    for j = 1:nq
        f = reshape(F(:,j,:,:),2*k,[]); if fw(j) == 1, f = real(f); end
        Cov{j} = Cov{j}+f*f';
    end
    if mod(last,1000) == 0, fprintf('  covariance through save %d\n',last); end
end
sv = cell(nq,1); vec = cell(nq,1);
for j = 1:nq
    [Ev,D] = eig((Cov{j}+Cov{j}')/2,'vector'); [D,o] = sort(real(D),'descend');
    keep = 1:min(r,numel(D)); sv{j} = sqrt(max(D(keep),0)); vec{j} = Ev(:,o(keep));
end
clear Cov
counts = allocateRanks(sv,fw,r); blocks = {}; next = 1;
for j = find(counts)'
    m = counts(j); wgt = 2-(fw(j) == 1); rows = next:next+wgt*m-1; next = rows(end)+1;
    blocks{end+1} = struct('f',j,'rows',rows,'m',m,'real_mode',fw(j) == 1,'U',vec{j}(:,1:m)); %#ok<SAGROW>
end
B = zeros(r,nfit);
for first = 1:batch:nfit
    last = min(first+batch-1,nfit); Q = zeros(2*k*k,last-first+1);
    for j = first:last, Q(:,j-first+1) = reader(j); end
    F = fft(reshape(Q,k,k,2,[]),[],2)/sqrt(k);
    for t = 1:numel(blocks)
        b = blocks{t}; f = reshape(F(:,b.f,:,:),2*k,[]);
        if b.real_mode, B(b.rows,first:last) = b.U'*real(f);
        else, c = b.U'*f; B(b.rows,first:last) = sqrt(2)*[real(c);imag(c)]; end
    end
end
discarded = sqrt(1-sum(B.^2,'all')/sum(energy));
step_change = norm(B(:,2:end)-B(:,1:end-1),'fro')/norm(B(:,2:end),'fro');
fprintf('Rank %d: %d blocks, discarded %.4f of the fitting field; mean one-step change %.4f\n',r,numel(blocks),discarded,step_change);
save(fullfile(out,'fine_69_basis.mat'),'B','energy','blocks','counts','-v7.3');

end
%% Learnability, forward in time
m0 = mean(B(:,1:ntr),2); bs = std(B(:,1:ntr),0,2); U = (B-m0)./bs;
hz = [1 10 50 200]; oh = 5001:25:nfit-200; ot = 1001:125:ntr-200;
rows = zeros(0,7); names = strings(0,1);
tr = 3:ntr-1;
for d = [1 2]
    for lam = [1e-4 1e-2 1 100]
        F = feat(U,tr,d); R = lam*eye(size(F,1)); R(1,1) = 0;
        W = ((U(:,tr+1)-U(:,tr))*F')/(F*F'+R);
        step = @(u1,u0) u1+W*featv(u1,u0,d);
        rows(end+1,:) = [lam d freeRun(step,U,bs,ot,10) freeRun(step,U,bs,oh,hz)]; %#ok<SAGROW>
        names(end+1) = "Linear residual ridge"; %#ok<SAGROW>
        fprintf('linear d=%d lambda=%g: train(10) %.3f | holdout %s\n',d,lam,rows(end,3),mat2str(rows(end,4:end),3));
    end
end
X = dlarray([U(:,tr);U(:,tr-1)],"CB"); Y = dlarray(U(:,tr+1)-U(:,tr),"CB");
for width = [32 256]
    rng(1); layers = [featureInputLayer(2*r,Normalization="none"); fullyConnectedLayer(width); tanhLayer
        fullyConnectedLayer(r,WeightsInitializer="zeros",BiasInitializer="zeros")];
    net = dlupdate(@double,dlnetwork(layers)); st = lbfgsState(HistorySize=20);
    lossf = @(model) dlfeval(@stepLoss,model,X,Y,1e-6);
    for it = 1:1000
        [net,st] = lbfgsupdate(net,lossf,st,LineSearchMethod="strong-wolfe",MaxNumLineSearchIterations=40,NumLossFunctionOutputs=2);
        if ismember(it,[50 200 1000])
            f = @(x) double(extractdata(forward(net,dlarray(x,"CB")))); step = @(u1,u0) u1+f([u1;u0]);
            rows(end+1,:) = [it width freeRun(step,U,bs,ot,10) freeRun(step,U,bs,oh,hz)]; %#ok<SAGROW>
            names(end+1) = "NN residual"; %#ok<SAGROW>
            fprintf('NN width %d it %d: train(10) %.3f | holdout %s\n',width,it,rows(end,3),mat2str(rows(end,4:end),3));
        end
        if string(st.LineSearchStatus) == "failed", break; end
    end
end
T = array2table(rows,'VariableNames',{'lambda_or_iteration','d_or_width','train_ratio_10', ...
    'holdout_ratio_1','holdout_ratio_10','holdout_ratio_50','holdout_ratio_200'});
T = addvars(T,names(:),'Before',1,'NewVariableNames','model');
disp(T); writetable(T,fullfile(out,'learnability.csv'));
fprintf('Ratios are forecast error / error of repeating the origin state (below 1 = better).\n');

% =============================================================== helpers
function q = readSave(run,j,op)
s = diablo_restart('read',fullfile(run,sprintf('diablo.saved.%07d',10*j)));
q = [reshape(diablo_transform('inverse',s.u_hat,op),[],1); reshape(diablo_transform('inverse',s.w_hat,op),[],1)];
end

function F = feat(U,n,d)
F = [ones(1,numel(n)); U(:,n)]; if d == 2, F = [F; U(:,n-1)]; end
end

function f = featv(u1,u0,d)
f = [1; u1]; if d == 2, f = [f; u0]; end
end

function v = freeRun(step,U,bs,origins,hz)
v = zeros(1,numel(hz)); num = zeros(1,numel(hz)); den = num; H = max(hz);
for o = origins
    u1 = U(:,o); u0 = U(:,o-1);
    for h = 1:H
        u2 = step(u1,u0); u0 = u1; u1 = u2;
        i = find(hz == h);
        if ~isempty(i)
            num(i) = num(i)+sum(((u1-U(:,o+h)).*bs).^2); den(i) = den(i)+sum(((U(:,o)-U(:,o+h)).*bs).^2);
        end
    end
end
v = sqrt(num./den); v(~isfinite(v)) = Inf;
end

function [loss,gradients] = stepLoss(net,X,Y,l2)
loss = mean((forward(net,X)-Y).^2,'all');
for k = 1:height(net.Learnables)
    if strcmp(net.Learnables.Parameter{k},'Weights'), loss = loss+0.5*l2*sum(net.Learnables.Value{k}.^2,'all'); end
end
gradients = dlgradient(loss,net.Learnables);
end

function counts = allocateRanks(s,weights,budget)
singles = zeros(0,2); pairs = zeros(0,2);
for j = 1:numel(s)
    keep = min(numel(s{j}),floor(budget/weights(j)));
    values = [s{j}(1:keep).^2,repmat(j,keep,1)];
    if weights(j) == 1, singles = [singles;values]; else, pairs = [pairs;values]; end %#ok<AGROW>
end
[~,order] = sort(singles(:,1),'descend'); singles = singles(order,:);
[~,order] = sort(pairs(:,1),'descend'); pairs = pairs(order,:);
e1 = [0;cumsum(singles(:,1))]; e2 = [0;2*cumsum(pairs(:,1))]; best = -Inf; chosen = [];
for n1 = 0:min(budget,size(singles,1))
    n2 = (budget-n1)/2;
    if n2 ~= floor(n2) || n2 > size(pairs,1), continue; end
    if e1(n1+1)+e2(n2+1) > best, best = e1(n1+1)+e2(n2+1); chosen = [singles(1:n1,2);pairs(1:n2,2)]; end
end
counts = accumarray(chosen,1,[numel(s),1]); assert(sum(weights.*counts) == budget);
end

