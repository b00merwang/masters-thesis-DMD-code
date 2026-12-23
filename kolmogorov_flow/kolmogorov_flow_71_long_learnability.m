% Code 71: basis and learning curve on the long runs (PROTOCOL_71_long_learnability.md,
% committed 9d85038 before any long-run save was read). Stop the Code 70 runs first.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_71'); if ~isfolder(out), mkdir(out); end
cfg.protocol_commit = '9d85038'; cfg.discard = 250; cfg.holdout = 1000; cfg.ranks = [100 200];
cfg.spans = [1250 2500 5000 Inf -1];   % Inf = all of run 2 before the holdout; -1 = runs 1 + 2
cfg.lambdas = [1 100 1e4]; cfg.widths = [32 256]; cfg.checks = [50 200 1000]; cfg.hz = [1 5 10 20];
k = 256; nq = k/2+1; fw = 2*ones(nq,1); fw([1 end]) = 1; batch = 50;
assert(isempty(getRunning()),'Stop the Code 70 runs first (pkill diablo_randphase).');

%% Save lists; run 4 checked for count, size and finiteness only
steps = cell(4,1);
for i = 1:4
    d = dir(fullfile(root,sprintf('long_run_%d',i),'diablo.saved.*'));
    s = sort(cellfun(@(x) str2double(x(end-6:end)),{d.name})); steps{i} = s(2+cfg.discard:end-1);   % last save dropped: may be cut by the stop
    sizes = unique([d.bytes]); fprintf('Run %d: %d saves after discard (sizes %s)\n',i,numel(steps{i}),mat2str(sizes));
end
ok4 = 0;
for t = steps{4}, s = diablo_restart('read',runFile(root,4,t)); ok4 = ok4+all(isfinite(s.omega(:))); end
fprintf('Run 4: %d of %d saves finite (nothing else read)\n',ok4,numel(steps{4}));
run_info = table((1:4)',cellfun(@numel,steps),'VariableNames',{'run','saves_after_discard'});

%% Basis from the training pool (run 1, run 2 except its last 1000 saves)
pool = {steps{1}, steps{2}(1:end-cfg.holdout)};
Cov = cell(nq,1); for j = 1:nq, Cov{j} = complex(zeros(2*k)); end; Etot = 0;
for i = 1:2
    for first = 1:batch:numel(pool{i})
        idx = pool{i}(first:min(first+batch-1,end)); Q = readQ(root,i,idx,dop); Etot = Etot+sum(Q(:).^2);
        F = fft(reshape(Q,k,k,2,[]),[],2)/sqrt(k);
        for j = 1:nq
            f = reshape(F(:,j,:,:),2*k,[]); if fw(j) == 1, f = real(f); end
            Cov{j} = Cov{j}+f*f';
        end
    end
    fprintf('  covariance: run %d done\n',i);
end
sv = cell(nq,1); vec = cell(nq,1);
for j = 1:nq
    [Ev,D] = eig((Cov{j}+Cov{j}')/2,'vector'); [D,o] = sort(real(D),'descend');
    keep = 1:min(max(cfg.ranks),numel(D)); sv{j} = sqrt(max(D(keep),0)); vec{j} = Ev(:,o(keep));
end
clear Cov
bases = cell(2,1);
for ri = 1:2
    counts = allocateRanks(sv,fw,cfg.ranks(ri)); bl = {}; next = 1;
    for j = find(counts)'
        m = counts(j); wgt = 2-(fw(j) == 1); rows = next:next+wgt*m-1; next = rows(end)+1;
        bl{end+1} = struct('f',j,'rows',rows,'m',m,'real_mode',fw(j) == 1,'U',vec{j}(:,1:m)); %#ok<SAGROW>
    end
    bases{ri} = struct('r',cfg.ranks(ri),'counts',counts,'blocks',{bl});
end

%% Project runs 1-3 (run 3 stored for Code 72, not scored here)
Bs = cell(2,3); disc = zeros(2,1); kept = zeros(2,1);
for i = 1:3
    for ri = 1:2, Bs{ri,i} = zeros(cfg.ranks(ri),numel(steps{i})); end
    for first = 1:batch:numel(steps{i})
        cols = first:min(first+batch-1,numel(steps{i})); Q = readQ(root,i,steps{i}(cols),dop);
        F = fft(reshape(Q,k,k,2,[]),[],2)/sqrt(k);
        for ri = 1:2
            for t = 1:numel(bases{ri}.blocks)
                b = bases{ri}.blocks{t}; f = reshape(F(:,b.f,:,:),2*k,[]);
                if b.real_mode, Bs{ri,i}(b.rows,cols) = b.U'*real(f);
                else, c = b.U'*f; Bs{ri,i}(b.rows,cols) = sqrt(2)*[real(c);imag(c)]; end
            end
            if i == 2 && cols(end) > numel(steps{2})-cfg.holdout
                h = cols(cols > numel(steps{2})-cfg.holdout); hc = ismember(cols,h);
                disc(ri) = disc(ri)+sum(Q(:,hc).^2,'all'); kept(ri) = kept(ri)+sum(Bs{ri,2}(:,h).^2,'all');
            end
        end
    end
    fprintf('  projected run %d\n',i);
end
basis_table = table(cfg.ranks(:),cellfun(@(b) numel(b.blocks),bases),cellfun(@(b) max(b.counts),bases), ...
    sqrt(1-kept./disc),'VariableNames',{'rank','blocks','largest_block','holdout_discarded'});
disp(basis_table);
save(fullfile(out,'long_71_bases.mat'),'bases','Bs','steps','cfg','basis_table','-v7.3');

%% Learning curve
rows = zeros(0,10); names = strings(0,1);
for ri = 1:2
    B1 = Bs{ri,1}; B2 = Bs{ri,2}; n2 = size(B2,2)-cfg.holdout;
    m0 = mean([B1 B2(:,1:n2)],2); bs = std([B1 B2(:,1:n2)],0,2);
    U1 = (B1-m0)./bs; U2 = (B2-m0)./bs; Uh = U2(:,n2+1:end);
    origins = 2:25:size(Uh,2)-max(cfg.hz);
    for si = 1:numel(cfg.spans)
        S = cfg.spans(si);
        if S == -1, segs = {U1, U2(:,1:n2)}; span_tu = 0.2*(size(U1,2)+n2);
        else, L = min(S,n2); segs = {U2(:,n2-L+1:n2)}; span_tu = 0.2*L; end
        [X0,X1,Y] = pairs(segs);                    % u_{n-1}, u_n, u_{n+1}
        for lam = cfg.lambdas
            F = [ones(1,size(X1,2)); X1]; R = lam*eye(size(F,1)); R(1,1) = 0;
            W = ((Y-X1)*F')/(F*F'+R); step = @(u1,u0) u1+W*[ones(1,size(u1,2));u1];
            tr = ratio1(step,X0,X1,Y,bs); ho = freeRun(step,Uh,bs,origins,cfg.hz);
            rows(end+1,:) = [cfg.ranks(ri) span_tu 0 lam NaN tr ho]; names(end+1) = "linear"; %#ok<SAGROW>
            fprintf('r=%d span %.0f linear lam=%g: train %.3f holdout %s\n',cfg.ranks(ri),span_tu,lam,tr,mat2str(ho,3));
        end
        for width = cfg.widths
            r = size(X1,1); rng(1);
            layers = [featureInputLayer(2*r,Normalization="none"); fullyConnectedLayer(width); tanhLayer
                fullyConnectedLayer(r,WeightsInitializer="zeros",BiasInitializer="zeros")];
            net = dlupdate(@double,dlnetwork(layers)); st = lbfgsState(HistorySize=20);
            dX = dlarray([X1;X0],"CB"); dY = dlarray(Y-X1,"CB");
            lossf = @(model) dlfeval(@stepLoss,model,dX,dY,1e-6);
            for it = 1:max(cfg.checks)
                [net,st] = lbfgsupdate(net,lossf,st,LineSearchMethod="strong-wolfe",MaxNumLineSearchIterations=40,NumLossFunctionOutputs=2);
                failed = string(st.LineSearchStatus) == "failed";
                if ismember(it,cfg.checks) || failed
                    f = @(x) double(extractdata(forward(net,dlarray(x,"CB")))); step = @(u1,u0) u1+f([u1;u0]);
                    tr = ratio1(step,X0,X1,Y,bs); ho = freeRun(step,Uh,bs,origins,cfg.hz);
                    rows(end+1,:) = [cfg.ranks(ri) span_tu width NaN it tr ho]; names(end+1) = "NN"; %#ok<SAGROW>
                    fprintf('r=%d span %.0f NN w=%d it=%d: train %.3f holdout %s\n',cfg.ranks(ri),span_tu,width,it,tr,mat2str(ho,3));
                end
                if failed, break; end
            end
        end
        T = array2table(rows,'VariableNames',{'rank','span_time_units','width','lambda','iteration', ...
            'train_one_step_ratio','holdout_ratio_1','holdout_ratio_5','holdout_ratio_10','holdout_ratio_20'});
        T = addvars(T,names(:),'Before',1,'NewVariableNames','model'); writetable(T,fullfile(out,'learning_curve.csv'));
    end
end
disp(run_info); disp(basis_table); disp(T);
fprintf('Ratios: forecast error / error of repeating the origin state (below 1 = better).\n');

% =============================================================== helpers
function p = runFile(root,i,t), p = fullfile(root,sprintf('long_run_%d',i),sprintf('diablo.saved.%07d',t)); end

function Q = readQ(root,i,ts,op)
Q = zeros(2*256*256,numel(ts));
for j = 1:numel(ts)
    s = diablo_restart('read',runFile(root,i,ts(j)));
    Q(:,j) = [reshape(diablo_transform('inverse',s.u_hat,op),[],1); reshape(diablo_transform('inverse',s.w_hat,op),[],1)];
end
end

function r = getRunning()
[~,r] = system('pgrep -f diablo_randphase'); r = strtrim(r);
end

function [X0,X1,Y] = pairs(segs)
X0 = []; X1 = []; Y = [];
for s = 1:numel(segs)
    U = segs{s}; X0 = [X0 U(:,1:end-2)]; X1 = [X1 U(:,2:end-1)]; Y = [Y U(:,3:end)]; %#ok<AGROW>
end
end

function v = ratio1(step,X0,X1,Y,bs)
P = step(X1,X0);
v = norm((P-Y).*bs,'fro')/norm((X1-Y).*bs,'fro');
end

function v = freeRun(step,U,bs,origins,hz)
num = zeros(1,numel(hz)); den = num; H = max(hz);
for o = origins
    u1 = U(:,o); u0 = U(:,o-1);
    for h = 1:H
        u2 = step(u1,u0); u0 = u1; u1 = u2; i = find(hz == h);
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

