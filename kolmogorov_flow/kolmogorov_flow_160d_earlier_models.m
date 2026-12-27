% Code 160d: eight earlier models on the common test runs 35 and 36, and their cost (PROTOCOL_160_efficiency_all_models.md, table B).
% 1 window DMD, 2 global DMD (87), 3 shift-equivariant window DMD (83), 4 state network with the 20-step loss (103), 5 learned
% dictionary (152), 6 random features at rank 200 and 7 at rank 1000 (150), 8 shift-equivariant random features (114).
% C160_MODE = fit    loads the saved models, repeats the saved fits, and checks every model against the score its own code saved:
%                    run 3 (models 2, 3, 4, 8) or hold-out runs 8+9 (models 5, 6, 7), relative difference below 1e-4
%           = score  forecasts and errors on runs 35 and 36, start points and full-field error of Code 157e. C160_DRY = 1: hold-out runs 8 and 9
%           = time   time, operations and memory of one 20-save forecast, as Code 160a (C160_DEV = cpu or gpu); on the CPU also one fit of each
% Model 1 has no saved score on these runs: its fit is checked against pinv. No model is trained or tuned here.
clear; clc;
root = fullfile(userpath,'drive_mirror'); MODE = getenv('C160_MODE'); DRY = strcmp(getenv('C160_DRY'),'1'); out = fullfile(root,'long_160'); old = fullfile(out,'earlier');
sfx = ''; if DRY, sfx = '_dry'; end; fM = fullfile(out,'models_160d.mat'); T0 = tic; TRN = [1 2 10 11 12 13 14 15]; HO = [8 9]; w = 50;
name = ["window DMD","global DMD","shift-equivariant window DMD","state network, 20-step loss","learned dictionary","random features, rank 200","random features, rank 1000","shift-equivariant random features"];
runsOf = [0 2 0 2 8 8 8 2]; code = ["63, 71","87","83","103","152","150","150","114"]; nm = numel(name); % training runs; a window model is fitted on the 50 pairs before each start
switch MODE
%% ---------------------------------------------------------------- fit and check
case 'fit'
    checkFiles(out); L = load(fullfile(old,'long_71','long_71_bases.mat'),'bases','Bs','cfg'); ri = find(L.cfg.ranks == 200); bas = L.bases{ri}; B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2}; B3 = L.Bs{ri,3};
    Mc = matfile(fullfile(root,'long_157a','coords_157a.mat')); X4 = Mc.X; FE = Mc.FE; sel = Mc.sel; rkAll = Mc.rkAll; s200 = sel{rkAll == 200}; s1000 = sel{rkAll == 1000};
    dc = max(abs(X4{1}(s200,:)-B1),[],'all'); assert(dc < 1e-8,'the rank-200 coordinates of Codes 71 and 157a differ by %.1e',dc);
    X2 = cellfun(@(x) subRows(x,s200),X4,'UniformOutput',false); X1 = cellfun(@(x) subRows(x,s1000),X4,'UniformOutput',false); clear X4
    M = struct('bas',bas,'C',makeC(bas),'s200',s200,'s1000',s1000,'w',w,'tfit',nan(1,nm)); fprintf('coordinates loaded (%.0f s)\n',toc(T0));
    % 2, 4, 5: saved
    S = load(fullfile(old,'long_87','long_87_models.mat'),'Ag'); M.Ag = S.Ag;
    S = load(fullfile(old,'long_103','long_103_models.mat'),'nets'); S7 = load(fullfile(old,'long_77','long_77_models.mat'),'m0','bs'); M.nn = struct('P',{cellfun(@netParts,S.nets,'UniformOutput',false)},'m0',S7.m0,'bs',S7.bs);
    S = load(fullfile(root,'long_152','models_152.mat'),'Mn'); c152 = load(fullfile(root,'long_152','choices_152.mat'),'ch'); [m,s] = stats(X2(TRN)); st = bounds(X2(TRN),m,s);
    M.ld = struct('P',{cellfun(@(x) netParts(x.net),S.Mn,'UniformOutput',false)},'K',{cellfun(@(x) x.K,S.Mn,'UniformOutput',false)},'rule',c152.ch.rule,'m',m,'s',s,'st',st);
    % 6, 7: the fits of Code 150, five seeds
    S = load(fullfile(root,'long_150','choices_150.mat'),'ch');
    for a = 1:2
        c = S.ch(a); if a == 1, X = X2; else, X = X1; end; r = size(X{1},1); [m,s,p] = stats(X(TRN)); U = cellfun(@(x) (x-m)./s,X(TRN),'UniformOutput',false); K = cell(1,5); rf = K; t = zeros(1,5);
        for q = 1:5, rf{q} = rfMakeT(c.type,c.scale,c.N,r,p,q); tic; Kq = rfFitR(U,rf{q},r,c.lam); t(q) = toc; K{q} = Kq{1}; end
        M.rf(a) = struct('K',{K},'rf',{rf},'m',m,'s',s,'st',bounds(X(TRN),m,s),'c',c); M.tfit(5+a) = mean(t); fprintf('rank %d fitted, %.0f s per seed (%.0f s)\n',r,mean(t),toc(T0));
    end
    % 8: the fits of Code 114 at its primary size
    S = load(fullfile(old,'long_114','selection_114.mat'),'sel','cfg'); c = S.sel{S.cfg.sizes == S.cfg.primaryN}; St = eqStats({B1,B2},bas); F = cell(1,5); t = zeros(1,5);
    for q = 1:5, tic; E = eqMake(c{1},c{2},c{3},S.cfg.primaryN,St,q); [G,A] = eqGram({B1,B2},E,St,bas); F{q} = eqSolve(G,A,c{4},E); t(q) = toc; end
    M.eq = struct('F',{F},'S',rmfield(St,'B')); M.tfit(8) = mean(t); fprintf('shift-equivariant random features fitted (%.0f s)\n',toc(T0));
    % checks: pooled Q20 on run 3 as in the codes, or the hold-out Q20 of Codes 150 and 152
    fe3 = h5read(fullfile(root,'kf128_runs3and4.h5'),'/run_3/FE'); fe3 = fe3(:)'; assert(numel(fe3) == size(B3,2)); o3 = 51:20:size(B3,2)-20; chk = nan(nm,2);
    T = load(fullfile(old,'long_83','long_83_results.mat'),'field_table'); chk(3,2) = T.field_table.standard_Q_20(2);
    T = load(fullfile(old,'long_87','long_87_results.mat'),'summary_table'); chk(2,2) = T.summary_table.standard_Q_20(3);
    T = load(fullfile(old,'long_103','long_103_results.mat'),'res'); chk(4,2) = T.res(1).table.standard_Q_20(2);
    T = load(fullfile(old,'long_114','long_114_results.mat'),'res','names'); chk(8,2) = T.res(1).table.standard_Q_20(contains(T.names,"block-diagonal K, N = 5000"));
    chk([5 6 7],2) = [c152.ch.q; M.rf(1).c.q; M.rf(2).c.q];
    for a = [2 3 4 8], Y = forecast(a,M,B3,[],o3,20,0); [e,f] = errs(Y,B3,fe3,o3); chk(a,1) = sqrt(sum(e,'all')/sum(f,'all')); end
    for a = [5 6 7]
        v = []; for i = HO, oo = 51:20:size(X2{i},2)-40; Y = forecast(a,M,X2{i},X1{i},oo,20,0); X = X2{i}; if a == 7, X = X1{i}; end; [e,f] = errs(Y,X,FE{i}(:)',oo); v = [v sqrt(sum(e,1)./sum(f,1))]; end %#ok<AGROW>
        chk(a,1) = sqrt(mean(v.^2));
    end
    W = B3(:,1:w+1); A = windowFit(W); chk(1,:) = norm(A*W(:,end)-W(:,2:end)*pinv(W(:,1:end-1))*W(:,end))/norm(W(:,end)); chk(1,2) = 0;
    rel = abs(chk(:,1)-chk(:,2))./chk(:,2); rel(1) = chk(1,1); ok = rel < 1e-4;
    for a = 1:nm, fprintf('%-36s here %.6f, saved %.6f, relative difference %.1e %s\n',name(a),chk(a,:),rel(a),string(ok(a))); end
    save(fM,'M','chk','ok','name','runsOf','code','-v7.3'); assert(all(ok),'not every model is reproduced'); fprintf('Code 160d fit finished (%.0f s)\n',toc(T0));
%% ---------------------------------------------------------------- score
case 'score'
    S = load(fM,'M','ok'); M = S.M; ok = S.ok; H = 40; hs = [2 5 20 40];
    if DRY, TE = HO; Mc = matfile(fullfile(root,'long_157a','coords_157a.mat')); X4 = Mc.X; FE = Mc.FE; else, TE = [35 36]; D = load(fullfile(root,'long_157','test_157.mat'),'X','FE'); X4 = D.X; FE = D.FE; clear D; end
    E = cell(1,nm+1); E1 = cell(1,nm); fe = []; runOf = [];
    for i = TE
        X2 = X4{i}(M.s200,:); X1 = X4{i}(M.s1000,:); f0 = FE{i}(:)'; oo = 51:20:size(X2,2)-H; runOf = [runOf i*ones(1,numel(oo))]; %#ok<AGROW>
        for a = 1:nm
            X = X2; if a == 7, X = X1; end; [e,f] = errs(forecast(a,M,X2,X1,oo,H,0),X,f0,oo); E{a} = [E{a} e]; ns = seedsOf(a); e1 = 0;
            for q = 1:ns, if ns == 1, e1 = e; else, e1 = e1+errs(forecast(a,M,X2,X1,oo,H,q),X,f0,oo)/ns; end, end; E1{a} = [E1{a} e1];
        end
        e = zeros(H,numel(oo)); for j = 1:numel(oo), T = X4{i}(:,oo(j)+(1:H)); e(:,j) = sum((X4{i}(:,oo(j))-T).^2,1)'+max(f0(oo(j)+(1:H))-sum(T.^2,1),0)'; end; E{nm+1} = [E{nm+1} e]; fe = [fe f]; fprintf('run %d scored (%d origins) (%.0f s)\n',i,numel(oo),toc(T0)); %#ok<AGROW>
    end
    nam = [name "persistence"]; tab = struct(); tab1 = tab; Q = tab;
    for v = 1:2
        if v == 1, G = E; fprintf('\nruns %s: Q_h, root mean square over %d origins [95%% block-bootstrap interval]; models as they were used\n',mat2str(TE),numel(runOf)); else, G = E1; fprintf('\none seed or network at a time\n'); end
        for a = 1:numel(G)
            fprintf('%-36s',nam(a));
            for h = hs
                q = sqrt(sum(G{a}(1:h,:),1)./sum(fe(1:h,:),1)); q(~isfinite(q)) = Inf; [m,ci] = bootRmsRuns(q,runOf); key = sprintf('Q%d',h);
                if v == 1, tab.(key)(a,:) = [m ci]; Q.(key)(a,:) = q; else, tab1.(key)(a,:) = [m ci]; end; fprintf('  %.4g [%.4g, %.4g]',m,ci);
            end
            if a <= nm && ~ok(a), fprintf('  NOT REPRODUCED'); end; fprintf('\n');
        end
    end
    if ~DRY % the same start points and the same error as Code 157e: persistence must agree
        R = load(fullfile(root,'long_157','results_157.mat'),'Q','mn','runOf'); d = max(abs(R.Q.Q20(R.mn == "persistence",:)-Q.Q20(end,:))./Q.Q20(end,:)); fprintf('persistence against Code 157e: largest relative difference %.1e\n',d); assert(isequal(R.runOf,runOf) && d < 1e-9);
    end
    save(fullfile(out,['results_160d' sfx '.mat']),'tab','tab1','Q','nam','runOf','TE','ok','runsOf','code','-v7'); fprintf('Code 160d score finished (%.0f s)\n',toc(T0));
%% ---------------------------------------------------------------- time
case 'time'
    DEV = getenv('C160_DEV'); gpu = strcmp(DEV,'gpu'); assert(gpu || strcmp(DEV,'cpu')); S = load(fM,'M'); M = S.M; clear S; Mc = matfile(fullfile(root,'long_157a','coords_157a.mat')); X8 = Mc.X(1,8); X8 = X8{1}; X2 = X8(M.s200,:); X1 = X8(M.s1000,:);
    B = struct('gpu',gpu,'starts',20,'budget',900); H = 20; og = 51:20:size(X2,2)-40; oo = og(round(linspace(1,numel(og),B.starts))); R = cell(1,nm);
    if gpu, g = gpuDevice; hw = g.Name; else, [~,hw] = system('lscpu | grep "Model name" | cut -d: -f2'); hw = strtrim(hw); end; fprintf('Code 160d on %s (%s), %d CPU threads\n',DEV,hw,maxNumCompThreads);
    for a = 1:nm
        [g0,m0] = memStart(gpu); P = part(M,a); P = devAll(P,gpu); X = X2; if a == 7, X = X1; end; lag = 0; if ismember(a,[1 3]), lag = w; elseif a == 4, lag = 4; end
        in = arrayfun(@(o) dev(X(:,o-lag:o),gpu),oo,'UniformOutput',false); ns = seedsOf(a);
        fc = @(j,q) forecast(a,P,in{j},in{j},lag+1,H,q); one = @(j) fc(j,min(1,ns-1)); whole = @(j) fc(j,0); % one seed; the whole model (0)
        ref = forecast(a,M,X2,X1,oo(1),H,0); chk = relErr(whole(1),ref); [op1,opA,fitted,fixed] = counts(a,M,H,ns);
        R{a} = timeRow(name(a),one,whole,ns,op1,opA,fitted,fixed,'double',chk,B,g0,m0,P); clear P in one whole fc
    end
    R = [R{:}]; tfit = nan(1,nm);
    if ~gpu   % one fit of every model that is fitted by least squares, on the same cores
        X4 = Mc.X; L = load(fullfile(old,'long_71','long_71_bases.mat'),'bases','Bs','cfg'); ri = find(L.cfg.ranks == 200); B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2}; f = @() windowFit(X2(:,1:w+1)); tfit(1) = timeit(f); f = @() decode(M.C,fitPairs(M.C,X2(:,1:w),X2(:,2:w+1))); tfit(3) = timeit(f);
        tic; A = decode(M.C,fitPairs(M.C,[B1(:,1:end-1) B2(:,1:end-1)],[B1(:,2:end) B2(:,2:end)])); tfit(2) = toc; assert(relErr(A,M.Ag) < 1e-6,'the global DMD is not reproduced');
        for a = 1:2, rows = M.s200; if a == 2, rows = M.s1000; end; z = M.rf(a); U = cellfun(@(x) (x(rows,:)-z.m)./z.s,X4(TRN),'UniformOutput',false); tic; rf = rfMakeT(z.c.type,z.c.scale,z.c.N,numel(rows),z.rf{1}.pre,1); rfFitR(U,rf,numel(rows),z.c.lam); tfit(5+a) = toc; end; clear U X4
        S = load(fullfile(old,'long_114','selection_114.mat'),'sel','cfg'); c = S.sel{S.cfg.sizes == S.cfg.primaryN}; St = eqStats({B1,B2},M.bas); tic; E = eqMake(c{1},c{2},c{3},S.cfg.primaryN,St,1); [G,A] = eqGram({B1,B2},E,St,M.bas); eqSolve(G,A,c{4},E); tfit(8) = toc;
        for a = 1:nm, fprintf('one fit, %-36s %.4g s\n',name(a),tfit(a)); end   % the two networks (4, 5) are not fitted again
    end
    info = struct('device',DEV,'hardware',hw,'threads',maxNumCompThreads,'node',strtrim(getenv('SLURMD_NODENAME')),'matlab',version,'starts',oo,'run',8,'saves',H,'date',char(datetime('now')));
    save(fullfile(out,sprintf('time_160d_%s.mat',DEV)),'R','tfit','info'); fid = fopen(fullfile(out,sprintf('time_160d_%s.json',DEV)),'w'); fprintf(fid,'%s',jsonencode(struct('info',info,'rows',{num2cell(R)},'fit_seconds',tfit),'PrettyPrint',true)); fclose(fid); fprintf('Code 160d time (%s) finished (%.0f s)\n',DEV,toc(T0));
otherwise
    error('set C160_MODE to fit, score or time');
end

% ============================================================== Code 160d: the forecasts
function n = seedsOf(a), n = 1; if a >= 4, n = 5; end, end
function Y = forecast(a,M,X2,X1,org,H,q)
% forecasts (rank x H x origins, physical POD coordinates) of model a from the saves org of X2 (rank 200) or X1 (rank 1000);
% q = 0: the model as it was used (seed average or ensemble), q > 0: seed q alone
no = numel(org); if a == 7, r = size(X1,1); else, r = size(X2,1); end; Y = zeros(r,H,no,'like',X2); Q = q; if q == 0, Q = 1:seedsOf(a); end; nq = numel(Q);
switch a
    case {1,3}
        for j = 1:no, W = X2(:,org(j)-M.w:org(j)); if a == 1, A = windowFit(W); else, A = decode(M.C,fitPairs(M.C,W(:,1:end-1),W(:,2:end))); end, x = W(:,end); for h = 1:H, x = A*x; Y(:,h,j) = x; end, end
    case 2
        x = X2(:,org); for h = 1:H, x = M.Ag*x; Y(:,h,:) = reshape(x,r,1,no); end
    case 4 % the networks' outputs are averaged at every step
        z = M.nn; S = zeros(5*r,no,'like',X2); for k = 0:4, S(k*r+(1:r),:) = (X2(:,org-k)-z.m0)./z.bs; end
        for h = 1:H, d = 0; for p = Q, P = z.P{p}; d = d+(P.W{2}*tanh(P.W{1}*S+P.b{1})+P.b{2})/nq; end, u = S(1:r,:)+d; S = [u; S(1:4*r,:)]; Y(:,h,:) = reshape(z.m0+z.bs.*u,r,1,no); end
    case 5
        z = M.ld; U = (X2(:,org)-z.m)./z.s;
        for p = Q
            u = U; Z = [u; geluNet(z.P{p},u)];
            for h = 1:H, if z.rule == 1, Z = z.K{p}*Z; u = Z(1:r,:); else, Zz = z.K{p}*[u; geluNet(z.P{p},u)]; u = min(max(Zz(1:r,:),z.st.lo),z.st.hi); end, Y(:,h,:) = Y(:,h,:)+reshape(z.m+z.s.*u,r,1,no)/nq; end
        end
    case {6,7}
        z = M.rf(min(a-5,numel(M.rf))); X = X2; if a == 7, X = X1; end; U = (X(:,org)-z.m)./z.s;
        for p = Q, u = U; for h = 1:H, u = z.K{p}*[u; rfFeat(u,z.rf{p})]; u = min(max(u,z.st.lo),z.st.hi); Y(:,h,:) = Y(:,h,:)+reshape(z.m+z.s.*u,r,1,no)/nq; end, end
    case 8
        S = M.eq.S; bas = M.bas; m = cellfun(@(b) b.m,bas.blocks);
        for p = Q
            F = M.eq.F{p}; Z = eqLift(X2(:,org),F.E,S,bas);
            for h = 1:H, c = cell(1,9); for k = 1:9, Z{k} = F.K{k}*Z{k}; c{k} = Z{k}(1:m(k),:); end, c{1} = c{1}.*S.sd0+S.mu0; for k = 1:8, c{k+1} = c{k+1}.*S.rms{k}; end, Y(:,h,:) = Y(:,h,:)+reshape(fromComplex(c,bas,no),r,1,no)/nq; end
        end
end
end
function A = windowFit(W)
% least squares with the smallest norm on the pairs of the window (same rank rule as fitPairs)
X = W(:,1:end-1); [U,D,V] = svd(X,'econ'); s = diag(D); k = s > max(size(X))*eps(max(s)); A = ((W(:,2:end)*V(:,k))./s(k)')*U(:,k)';
end
function [e,f] = errs(Y,X,fe,org)
% squared error on the full field (leads x origins): inside the model's coordinates X, plus the energy of the field outside them
H = size(Y,2); no = numel(org); e = zeros(H,no); f = e; for j = 1:no, T = X(:,org(j)+(1:H)); f(:,j) = fe(org(j)+(1:H))'; e(:,j) = sum((Y(:,:,j)-T).^2,1)'+max(f(:,j)-sum(T.^2,1)',0); end; e(~isfinite(e)) = Inf;
end
function P = netParts(net)
T = net.Learnables; v = cellfun(@(x) double(extractdata(x)),T.Value,'UniformOutput',false); P = struct('W',{v(T.Parameter == "Weights")'},'b',{v(T.Parameter == "Bias")'});
end
function y = geluNet(P,x), n = numel(P.W); for l = 1:n, x = P.W{l}*x+P.b{l}; if l < n, x = 0.5*x.*(1+erf(x/sqrt(2))); end, end; y = x; end
function y = subRows(x,r), if isempty(x), y = []; else, y = x(r,:); end, end
function checkFiles(out)
% the earlier models' files used here must be the frozen ones (long_160/frozen_160.txt)
L = splitlines(string(fileread(fullfile(out,'frozen_160.txt')))); root = fileparts(out); n = 0;
for d = ["long_71/","long_77/long_77_models","long_83/","long_87/","long_103/","long_114/","long_150/choices","long_152/choices","long_152/models"]
    for s = L(contains(L,"  "+d))'
        p = split(strip(s)); f = fullfile(out,'earlier',p(2)); if startsWith(d,["long_150","long_152"]), f = fullfile(root,p(2)); end
        [st,o] = system(sprintf('sha256sum "%s"',f)); assert(st == 0 && startsWith(strtrim(o),p(1)),'%s is not the frozen file',f); n = n+1;
    end
end
assert(n >= 11,'only %d files checked',n); fprintf('%d files of the earlier models match frozen_160.txt\n',n);
end
% ============================================================== Code 160d: timing
function P = part(M,a)
switch a
    case 1, P = struct('w',M.w); case 2, P = struct('Ag',M.Ag); case 3, P = struct('w',M.w,'C',M.C); for j = 1:numel(P.C.blocks), P.C.blocks{j} = rmfield(P.C.blocks{j},'U'); end
    case 4, P = struct('nn',M.nn); case 5, P = struct('ld',M.ld); case {6,7}, P = struct('rf',rmfield(M.rf(a-5),'c')); case 8, P = struct('eq',M.eq,'bas',M.bas); for j = 1:numel(P.bas.blocks), P.bas.blocks{j} = rmfield(P.bas.blocks{j},'U'); end
end
end
function x = devAll(x,gpu)
% every numeric array with more than one element on the device; sizes, indices and settings stay in ordinary memory
if ~gpu, return; end
if isstruct(x), for i = 1:numel(x), for f = string(fieldnames(x))', if ~ismember(f,["rows","indices","sel","f","m_","real_mode","nf"]), x(i).(f) = devAll(x(i).(f),gpu); end, end, end
elseif iscell(x), x = cellfun(@(y) devAll(y,gpu),x,'UniformOutput',false); elseif isfloat(x) && ~isscalar(x), x = gpuArray(x); end
end
function [op1,opA,fitted,fixed] = counts(a,M,H,ns)
% real operations of one 20-save forecast, from the array sizes; an economy SVD of m x n (m > n) counts 6 m n^2 + 20 n^3 (R-SVD), complex arrays four times
r = 200; w = M.w; svdc = @(m,n) 6*max(m,n)*min(m,n)^2+20*min(m,n)^3; fixed = 0; b = cellfun(@(x) x.m,M.bas.blocks); cx = 4*ones(1,numel(b)); cx(cellfun(@(x) x.real_mode,M.bas.blocks)) = 1;
fw = @(p,c) c*(svdc(p,w)+2*p*w*min(p,w)+2*p^2*min(p,w));
switch a
    case 1, op1 = fw(r,1)+2*H*r^2; opA = op1; fitted = r^2;
    case 2, op1 = 2*H*r^2; opA = op1; fitted = sum(b.^2.*(1+(cx > 1)));
    case 3, op1 = sum(arrayfun(fw,b,cx))+2*H*r^2; opA = op1; fitted = sum(b.^2.*(1+(cx > 1)));
    case 4, P = M.nn.P{1}; fitted = sum(cellfun(@numel,[P.W P.b])); op1 = H*(2*sum(cellfun(@numel,P.W))+numel(P.b{1})+3*r); opA = ns*op1;
    case 5, P = M.ld.P{1}; nf = numel(P.b{end}); fitted = sum(cellfun(@numel,[P.W P.b]))+numel(M.ld.K{1}); lift = 2*sum(cellfun(@numel,P.W))+5*sum(cellfun(@numel,P.b(1:end-1))); if M.ld.rule == 1, op1 = lift+H*2*(r+nf)^2; else, op1 = H*(lift+2*r*(r+nf)); end; op1 = op1+2*H*r; opA = ns*op1;
    case {6,7}, z = M.rf(a-5); [N,r] = size(z.rf{1}.W); fitted = numel(z.K{1}); fixed = numel(z.rf{1}.W)+N; op1 = H*(2*N*r+3*N+2*r*(r+N)+3*r); opA = ns*op1;
    case 8, F = M.eq.F{1}; n = cellfun(@(K) size(K,1),F.K); c = [2 8*ones(1,8)]; fitted = sum(n.^2.*[1 2*ones(1,8)]); fixed = sum(cellfun(@numel,F.E.W))+sum(cellfun(@numel,F.E.b)); op1 = 2*fixed+H*sum(c.*n.^2)+2*H*r; opA = ns*op1;
end
end
% ============================================================== copied unchanged from Code 160a
function R = timeRow(name,one,all,ns,opOne,opAll,fitted,fixed,prec,chk,B,g0,m0,keep)
% peak_bytes: the model and everything its forecast needs (GPU: memory in use after the forecasts, which MATLAB does not give back).
% times one seed or network (one) and the whole model (all) from every start point after 3 warm-up forecasts. If the 23 forecasts would
% take longer than B.budget seconds: 1 warm-up and as many start points as fit in the budget, at least 3
R = struct('name',name,'seeds',ns,'precision',prec,'check',chk,'ops_one',opOne,'ops_all',opAll,'fitted_one',fitted,'fixed_one',fixed,'model_bytes_all',bytesOf(keep));
if B.gpu, tol = 1e-5; else, tol = 1e-6; end
if ~startsWith(name,"solver"), assert(chk < tol,'%s: the timed forecast differs from Code 157e''s function by %.2e',name,chk); end
R.one = clockIt(one,B); if ns > 1, R.all = clockIt(all,B); else, R.all = R.one; end
if B.gpu, g = gpuDevice; R.peak_bytes = g.TotalMemory-g.AvailableMemory-g0; else, R.peak_bytes = R.model_bytes_all+max(0,peakRss()-m0); end; R.note = '';
fprintf('%-18s one %.4f s [%.4f, %.4f], whole model (%d) %.4f s, %d and %d start points; %.3g operations; difference from Code 157e %.1e\n',name,median(R.one),min(R.one),max(R.one),ns,median(R.all),numel(R.one),numel(R.all),opAll,chk);
end
function t = clockIt(f,B)
f(1); done(B); tic; f(1); done(B); t1 = toc; n = B.starts;
if (n+3)*t1 <= B.budget, f(1); f(1); done(B); else, n = min(n,max(3,floor(B.budget/t1))); end
t = zeros(1,n); for j = 1:n, tic; f(j); done(B); t(j) = toc; end
end
function done(B), if B.gpu, wait(gpuDevice); end, end
function [g0,m0] = memStart(gpu)
g0 = 0; m0 = 0; if gpu, reset(gpuDevice); g = gpuDevice; g0 = g.TotalMemory-g.AvailableMemory; else, fid = fopen('/proc/self/clear_refs','w'); if fid > 0, fwrite(fid,'5'); fclose(fid); end; m0 = peakRss(); end
end
function b = peakRss(), t = regexp(fileread('/proc/self/status'),'VmHWM:\s+(\d+) kB','tokens','once'); b = 1024*str2double(t{1}); end
function b = bytesOf(x)
if iscell(x), b = sum(cellfun(@bytesOf,x(:))); elseif isstruct(x), b = sum(cellfun(@bytesOf,struct2cell(x(:)))); 
elseif issparse(x), b = 16*double(gather(nnz(x)))+8*size(x,2); elseif isnumeric(x), n = 8; if isUnderlyingType(x,'single'), n = 4; end; b = n*numel(x)*(2-isreal(x)); else, b = 0; end
end
function e = relErr(a,b), a = double(gather(a)); b = double(b); e = norm(a(:)-b(:))/norm(b(:)); end
function x = dev(x,gpu), if isa(x,'dlarray'), x = extractdata(x); end, if gpu && isnumeric(x), x = gpuArray(x); end, end
% ============================================================== copied unchanged from Codes 157e, 156, 87 and 114
function [v,ci] = bootRmsRuns(a,runOf)
[ix0,nb] = runBlocks(runOf); rng(1); bt = zeros(10000,1);
for t = 1:10000, bt(t) = rms(a(drawBlocks(ix0,nb))); end
v = rms(a); ci = prctile(bt,[2.5 97.5]);
end
function [ix0,nb] = runBlocks(runOf), u = unique(runOf,'stable'); ix0 = arrayfun(@(x) find(runOf == x),u,'UniformOutput',false); nb = cellfun(@(x) ceil(numel(x)/5),ix0); end
function ix = drawBlocks(ix0,nb)
ix = cell(1,numel(ix0));
for u = 1:numel(ix0), n = numel(ix0{u}); s0 = randi(n-4,nb(u),1); w = reshape((s0+(0:4))',[],1); ix{u} = ix0{u}(w(1:n)); end
ix = [ix{:}];
end
function rf = rfMakeT(ty,sc,N,r,pre,seed)
rng(seed); rf.W = sc*randn(N,r)/sqrt(r); rf.sel = 1:r; rf.pre = pre; rf.type = ty;
if ty == "cos", rf.b = 2*pi*rand(N,1); elseif ty == "quad", rf.C = randn(N,r)/sqrt(r); rf.b = zeros(N,1); else, rf.b = 2*rand(N,1)-1; end
end
function F = rfFeat(U,rf)
Z = rf.pre.*U(rf.sel,:); N = size(rf.W,1);
switch rf.type
    case "cos", F = sqrt(2/N)*cos(rf.W*Z+rf.b);
    case "relu", F = sqrt(2/N)*max(0,rf.W*Z+rf.b);
    case "tanh", F = sqrt(1/N)*tanh(rf.W*Z+rf.b);
    case "quad", F = sqrt(1/N)*(rf.W*Z).*(rf.C*Z);
end
end
function K = rfFitR(segs,rf,r,lam)
n = size(rf.W,1)+r; G = zeros(n); A = zeros(r,n); ch = 2000;
for q = 1:numel(segs)
    Zs = segs{q}; nt = size(Zs,2);
    for f = 1:ch:nt-1, c = f:min(f+ch,nt); P = [Zs(:,c); rfFeat(Zs(:,c),rf)]; G = G+P(:,1:end-1)*P(:,1:end-1)'; A = A+Zs(:,c(2:end))*P(:,1:end-1)'; end
end
dg = diag(G); dm = mean(dg); id = 1:n+1:n*n; K = cell(numel(lam),1);
oT = struct('UT',true,'TRANSA',true); oU = struct('UT',true);
for a = 1:numel(lam), G(id) = dg+lam(a)*dm; [Rc,p] = chol(G); if p == 0, K{a} = linsolve(Rc,linsolve(Rc,A',oT),oU)'; end; clear Rc; end
end
function [m,s,p] = stats(segs), X = [segs{:}]; m = mean(X,2); s = std(X,0,2); p = s/sqrt(mean(s.^2)); end
function b = bounds(segs,m,s), U = ([segs{:}]-m)./s; b.lo = min(U,[],2); b.hi = max(U,[],2); end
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
function S = eqStats(segs,bas)
% Shift-invariant normalisation: mean/std of the k = 0 block; rms per complex coefficient for k >= 1;
% the reference is the leading k = 1 coefficient; aligned-state mean/std are computed in eqMake per eps.
B = [segs{:}]; S.blocks = bas.blocks; c = toComplex(B,bas);
S.mu0 = mean(c{1},2); S.sd0 = std(c{1},0,2);
for k = 1:8, S.rms{k} = sqrt(mean(abs(c{k+1}).^2,2)); end
S.refAbs = abs(c{2}(1,:))/S.rms{1}(1); S.B = B;
end
function c = toComplex(B,bas)
% c{k+1}: z-wavenumber k (k = 0 real, k >= 1 complex, a = (re + i im)/sqrt(2) as in fitPairs)
c = cell(1,9);
for j = 1:numel(bas.blocks)
    b = bas.blocks{j}; k = b.f-1; m = b.m;
    if b.real_mode, c{k+1} = B(b.rows,:); else, c{k+1} = (B(b.rows(1:m),:)+1i*B(b.rows(m+1:end),:))/sqrt(2); end
end
end
function B = fromComplex(c,bas,T)
B = zeros(bas.r,T);
for j = 1:numel(bas.blocks)
    b = bas.blocks{j}; k = b.f-1;
    if b.real_mode, B(b.rows,:) = real(c{k+1}); else, B(b.rows,:) = sqrt(2)*[real(c{k+1}); imag(c{k+1})]; end
end
end
function [hat,p,u] = invariants(B,S,bas,ep)
% scaled coordinates hat{k+1}, phase factor p = r/sqrt(|r|^2+eps^2) (charge 1), aligned state u (invariant)
c = toComplex(B,bas); hat = cell(1,9); hat{1} = (c{1}-S.mu0)./S.sd0;
for k = 1:8, hat{k+1} = c{k+1}./S.rms{k}; end
rr = hat{2}(1,:); p = rr./sqrt(abs(rr).^2+ep^2); u = hat{1};
for k = 1:8, al = hat{k+1}.*conj(p).^k; u = [u; real(al); imag(al)]; end %#ok<AGROW>
end
function E = eqMake(type,scale,ep,N,S,seed)
% Feature budget N real dimensions: charge 0 gets N*14/200 real features; charge k >= 1 gets N*rows_k/400 complex features
rng(seed); E.type = type; E.ep = ep; E.N = N; [~,~,u] = invariants(S.B,S,struct('blocks',{S.blocks},'r',200),ep);
E.umu = mean(u,2); E.usd = std(u,0,2); E.usd(E.usd < 1e-12) = 1;   % Im of the aligned reference is ~0: unit scale
rows = zeros(1,9); for j = 1:numel(S.blocks), rows(S.blocks{j}.f) = numel(S.blocks{j}.rows); end
nf = [round(N*rows(1)/200), round(N*rows(2:9)/400)]; E.nf = nf; nu = numel(E.umu);
for k = 0:8
    E.W{k+1} = scale*randn(nf(k+1),nu)/sqrt(nu);
    if strcmp(type,'tanh'), E.b{k+1} = scale*randn(nf(k+1),1); else, E.b{k+1} = 2*pi*rand(nf(k+1),1); end
end
end
function [z,hat] = eqLift(B,E,S,bas)
% lifted coordinates per charge: z{1} = [hat0; g] (real), z{k+1} = [hat_k; p^k .* sigma_k] (complex)
[hat,p,u] = invariants(B,S,bas,E.ep); u = (u-E.umu)./E.usd; z = cell(1,9);
for k = 0:8
    Zs = E.W{k+1}*u+E.b{k+1};
    if strcmp(E.type,'tanh'), sg = tanh(Zs); else, sg = sqrt(2/E.N)*cos(Zs); end
    if k == 0, z{1} = [hat{1}; sg]; else, z{k+1} = [hat{k+1}; (p.^k).*sg]; end
end
end
function [G,A] = eqGram(segs,E,S,bas)
G = cell(1,9); A = cell(1,9);
for q = 1:numel(segs)
    B = segs{q}; T = size(B,2);
    for c0 = 1:2000:T-1
        idx = c0:min(c0+2000,T); z = eqLift(B(:,idx),E,S,bas);
        for k = 1:9
            X = z{k}(:,1:end-1); Y = z{k}(:,2:end);
            if isempty(G{k}), G{k} = X*X'; A{k} = Y*X'; else, G{k} = G{k}+X*X'; A{k} = A{k}+Y*X'; end
        end
    end
end
end
function M = eqSolve(G,A,lam,E)
M.E = E; M.K = cell(1,9);
for k = 1:9, n = size(G{k},1); M.K{k} = A{k}/(G{k}+lam*mean(real(diag(G{k})))*eye(n)); end
end
