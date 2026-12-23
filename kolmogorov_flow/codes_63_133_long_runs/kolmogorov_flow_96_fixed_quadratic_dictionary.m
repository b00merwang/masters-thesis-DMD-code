% Code 96: fixed quadratic EDMD dictionary vs the learned Koopman model (PROTOCOL_96_fixed_quadratic_dictionary.md).
% No network training. Run 3 only; run 4 is not read.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_96'); if ~isfolder(out), mkdir(out); end
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
M77 = load(fullfile(root,'long_77','long_77_models.mat'),'final','cfg','m0','bs');
M87 = load(fullfile(root,'long_87','long_87_models.mat'),'Ag'); M90 = load(fullfile(root,'long_90','long_90_models.mat'),'models');
cfg.hz = [1 5 10 20]; cfg.origin_every = 20; cfg.w = 50; H = 20; cfg.nq = 19;
ri = find(L.cfg.ranks == 200); r = L.bases{ri}.r;
B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2}; B3 = L.Bs{ri,3}; m0 = M77.m0; bs = M77.bs; nets5 = M77.final{M77.cfg.ds == 5}; models = M90.models; Ag = M87.Ag;

%% Fixed quadratic dictionary and its K
[~,top] = sort(bs,'descend'); top = top(1:cfg.nq); [I,J] = find(triu(ones(cfg.nq)));
U1 = (B1-m0)./bs; U2 = (B2-m0)./bs; Uall = [U1 U2];
qraw = @(U) U(top(I),:).*U(top(J),:); qm = mean(qraw(Uall),2);
D.f = @(U) [U; ones(1,size(U,2)); qraw(U)-qm]; D.r = r;
PX = [D.f(U1(:,1:end-1)) D.f(U2(:,1:end-1))]; PY = [D.f(U1(:,2:end)) D.f(U2(:,2:end))];
D.K = PY*pinv(PX); fprintf('Fixed dictionary size %d (state %d + constant + %d quadratics); max|eig(K)| = %.4f\n',size(PX,1),r,numel(I),max(abs(eig(D.K))));

%% Closure residuals on run-3 pairs
U3 = (B3-m0)./bs; X3 = U3(:,1:end-1); Y3 = U3(:,2:end);
clos = @(PX,PY,K) [norm(PY-K*PX,'fro')/norm(PY,'fro'), norm(PY(1:r,:)-K(1:r,:)*PX,'fro')/norm(PY(1:r,:),'fro'), norm(PY(r+1:end,:)-K(r+1:end,:)*PX,'fro')/norm(PY(r+1:end,:),'fro')];
CR = clos(D.f(X3),D.f(Y3),D.K); cn = "Fixed quadratic";
for s = 1:numel(models), CR = [CR; clos(lift(models{s}.net,X3),lift(models{s}.net,Y3),models{s}.K)]; cn(end+1) = sprintf("Learned, seed %d",s); end %#ok<AGROW,SAGROW>
closure_table = addvars(array2table(CR,'VariableNames',{'overall','state_rows','nonlinear_rows'}),cn','Before',1,'NewVariableNames','dictionary');
disp(closure_table);

%% Forecasts on run 3
s3 = L.steps{3}; origins = cfg.w+1:cfg.origin_every:size(B3,2)-H; no = numel(origins);
names = ["F: fixed quadratic EDMD, matrix power";"F-r: fixed quadratic EDMD, reprojected";"B: learned, ensemble";"B: learned, seed 1";"Global DMD";"Snapshot NN alone, d = 5";"Persistence"];
K = numel(names); err = zeros(K,H,no); dot_ = err; nf = err; nt = zeros(H,no); FE = zeros(H,no); PE = FE; PERS = FE; mbar = mean([B1 B2],2);
for j = 1:no
    o = origins(j); Q = readQ(root,3,s3(o:o+H),dop); e = sum(Q.^2,1);
    t = o+(1:H); X = B3(:,t); FE(:,j) = e(2:end); PE(:,j) = max(e(2:end)-sum(X.^2,1),0); PERS(:,j) = sum((Q(:,2:end)-Q(:,1)).^2,1);
    u0 = (B3(:,o)-m0)./bs; x0 = B3(:,o);
    p = D.f(u0); Uf = zeros(r,H); for h = 1:H, p = D.K*p; Uf(:,h) = p(1:r); end
    u = u0; Ur = zeros(r,H); for h = 1:H, z = D.K*D.f(u); u = z(1:r); Ur(:,h) = u; if ~all(isfinite(u)), Ur(:,h:end) = Inf; break; end, end
    Uw = (B3(:,o-4:o)-m0)./bs; Un = zeros(r,H);
    for h = 1:H, uu = Uw(:,end)+ensembleOut(nets5,lagVec(Uw)); Uw = [Uw(:,2:end) uu]; Un(:,h) = uu; end
    Xg = zeros(r,H); x = x0; for h = 1:H, x = Ag*x; Xg(:,h) = x; end
    Fc = {m0+bs.*Uf, m0+bs.*Ur, m0+bs.*unprojected(models,u0,H), m0+bs.*unprojected(models(1),u0,H), Xg, m0+bs.*Un, repmat(x0,1,H)};
    for k = 1:K, err(k,:,j) = sum((Fc{k}-X).^2,1); dot_(k,:,j) = sum((Fc{k}-mbar).*(X-mbar),1); nf(k,:,j) = sum((Fc{k}-mbar).^2,1); end
    nt(:,j) = sum((X-mbar).^2,1);
    if mod(j,25) == 0, fprintf('  origin %d of %d\n',j,no); end
end
err(~isfinite(err)) = Inf; rows = zeros(K,numel(cfg.hz));
for i = 1:numel(cfg.hz)
    h = 1:cfg.hz(i); den = sum(FE(h,:),'all');
    for k = 1:K-1, rows(k,i) = sqrt((sum(err(k,h,:),'all')+sum(PE(h,:),'all'))/den); end
    rows(K,i) = sqrt(sum(PERS(h,:),'all')/den);
end
po = sqrt(sum(PERS,1)./sum(FE,1)); wins = NaN(K,1);
for k = 1:K-1, wins(k) = sum(sqrt((squeeze(sum(err(k,:,:),2))'+sum(PE,1))./sum(FE,1)) < po); end
A20 = arrayfun(@(k) sum(dot_(k,20,:))/sqrt(sum(nf(k,20,:))*sum(nt(20,:))),(1:K)'); M20 = arrayfun(@(k) sqrt(sum(nf(k,20,:))/sum(nt(20,:))),(1:K)');
summary_table = addvars(array2table([rows wins A20 M20],'VariableNames',["standard_Q_"+cfg.hz,"origins_beating_persistence","ACC_20","amplitude_20"]),names,'Before',1,'NewVariableNames','forecast');
disp(summary_table);
save(fullfile(out,'long_96_results.mat'),'cfg','summary_table','closure_table','-v7');
writetable(summary_table,fullfile(out,'summary_table.csv')); writetable(closure_table,fullfile(out,'closure_table.csv'));
fprintf('Code 96 finished (run-3 validation only). Results in %s\n',out);

% =============================================================== helpers (Code 90)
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

function v = lagVec(Uw), v = reshape(fliplr(Uw),[],1); end
