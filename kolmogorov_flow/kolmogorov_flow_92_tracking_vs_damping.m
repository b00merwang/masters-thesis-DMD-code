% Code 92: tracking vs damping for the Code 90 linear Koopman forecast (PROTOCOL_92_tracking_vs_damping.md).
% No training. Run 3 only; run 4 is not read.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_92'); if ~isfolder(out), mkdir(out); end
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
M77 = load(fullfile(root,'long_77','long_77_models.mat'),'final','cfg','m0','bs');
M90 = load(fullfile(root,'long_90','long_90_models.mat'),'models');
cfg.hz = [1 5 10 20]; cfg.origin_every = 20; cfg.w = 50; H = 20; cfg.long_steps = 1000; cfg.long_origins = 10;
ri = find(L.cfg.ranks == 200); r = L.bases{ri}.r;
B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2}; B3 = L.Bs{ri,3}; m0 = M77.m0; bs = M77.bs; nets5 = M77.final{M77.cfg.ds == 5}; models = M90.models;
mbar = mean([B1 B2],2); Xa = [B1(:,1:end-1) B2(:,1:end-1)]-mbar; Ya = [B1(:,2:end) B2(:,2:end)]-mbar;
gam = sum(Xa.*Ya,'all')/sum(Xa.^2,'all'); fprintf('Damped persistence factor gamma = %.5f (gamma^20 = %.3f)\n',gam,gam^20);

%% Forecasts on run 3
s3 = L.steps{3}; origins = cfg.w+1:cfg.origin_every:size(B3,2)-H; no = numel(origins); ns = numel(models);
names = ["B: linear K, ensemble";"A: projected, ensemble";"Snapshot NN alone, d = 5";"Damped persistence";"Climatology";"Persistence"];
K = numel(names); err = zeros(K,H,no); dot_ = err; nf = err; nt = zeros(H,no); errS = zeros(ns,H,no);
FE = zeros(H,no); PE = FE; PERS = FE;
for j = 1:no
    o = origins(j); Q = readQ(root,3,s3(o:o+H),dop); e = sum(Q.^2,1);
    t = o+(1:H); X = B3(:,t); FE(:,j) = e(2:end); PE(:,j) = max(e(2:end)-sum(X.^2,1),0); PERS(:,j) = sum((Q(:,2:end)-Q(:,1)).^2,1);
    u0 = (B3(:,o)-m0)./bs; x0 = B3(:,o);
    Uw = (B3(:,o-4:o)-m0)./bs; Un = zeros(r,H);
    for h = 1:H, u = Uw(:,end)+ensembleOut(nets5,lagVec(Uw)); Uw = [Uw(:,2:end) u]; Un(:,h) = u; end
    F = {m0+bs.*unprojected(models,u0,H), m0+bs.*projected(models,u0,H), m0+bs.*Un, ...
        mbar+(gam.^(1:H)).*(x0-mbar), repmat(mbar,1,H), repmat(x0,1,H)};
    for k = 1:K
        err(k,:,j) = sum((F{k}-X).^2,1); dot_(k,:,j) = sum((F{k}-mbar).*(X-mbar),1); nf(k,:,j) = sum((F{k}-mbar).^2,1);
    end
    nt(:,j) = sum((X-mbar).^2,1);
    for s = 1:ns, errS(s,:,j) = sum((m0+bs.*unprojected(models(s),u0,H)-X).^2,1); end
    if mod(j,25) == 0, fprintf('  origin %d of %d\n',j,no); end
end
%% Scores
pooled = zeros(K,numel(cfg.hz)); perstep = zeros(K,H); acc = zeros(K,H); amp = zeros(K,H);
for k = 1:K
    for i = 1:numel(cfg.hz)
        h = 1:cfg.hz(i);
        if k == K, pooled(k,i) = sqrt(sum(PERS(h,:),'all')/sum(FE(h,:),'all'));
        else, pooled(k,i) = sqrt((sum(err(k,h,:),'all')+sum(PE(h,:),'all'))/sum(FE(h,:),'all')); end
    end
    for h = 1:H
        if k == K, perstep(k,h) = sqrt(sum(PERS(h,:))/sum(FE(h,:)));
        else, perstep(k,h) = sqrt((sum(err(k,h,:))+sum(PE(h,:)))/sum(FE(h,:))); end
        acc(k,h) = sum(dot_(k,h,:))/sqrt(sum(nf(k,h,:))*sum(nt(h,:))); amp(k,h) = sqrt(sum(nf(k,h,:))/sum(nt(h,:)));
    end
end
seedQ20 = arrayfun(@(s) sqrt((sum(errS(s,:,:),'all')+sum(PE,'all'))/sum(FE,'all')),1:ns);
pooled_table = addvars(array2table(pooled,'VariableNames',"standard_Q_"+cfg.hz),names,'Before',1,'NewVariableNames','forecast');
hs = [1 5 10 15 20];
step_table = addvars(array2table([perstep(:,hs) acc(:,hs) amp(:,hs)],'VariableNames',[ "step_err_"+hs, "ACC_"+hs, "amplitude_"+hs]),names,'Before',1,'NewVariableNames','forecast');
disp(pooled_table); disp(step_table);
fprintf('Single-seed B, 20-step pooled Q: %s (mean %.4f; ensemble %.4f)\n',mat2str(seedQ20,4),mean(seedQ20),pooled(1,end));

%% Long run for B (ensemble and seed 1)
lo = origins(round(linspace(1,no,cfg.long_origins))); Ed = sum(B3.^2,1); vd = var(B3,0,2);
stt = @(E,X) [mean(E) std(E) median(var(X,0,2)./vd)]; LR = [mean(Ed) std(Ed) 1]; sets = {models, models(1)};
for k = 1:2
    E = []; Xall = [];
    for o = lo
        Xo = m0+bs.*unprojected(sets{k},(B3(:,o)-m0)./bs,cfg.long_steps); Xo = Xo(:,101:end);
        E = [E sum(Xo.^2,1)]; Xall = [Xall Xo]; %#ok<AGROW>
    end
    LR = [LR; stt(E,Xall)]; %#ok<AGROW>
end
long_table = addvars(array2table(LR,'VariableNames',{'mean_energy','std_energy','median_variance_ratio'}),["Run 3 data";"B ensemble";"B seed 1"],'Before',1,'NewVariableNames','source');
disp(long_table); fprintf('Mean-state energy ||mbar||^2 = %.4g\n',sum(mbar.^2));
save(fullfile(out,'long_92_results.mat'),'cfg','gam','pooled_table','step_table','perstep','acc','amp','seedQ20','long_table','-v7');
writetable(pooled_table,fullfile(out,'pooled_table.csv')); writetable(step_table,fullfile(out,'step_table.csv')); writetable(long_table,fullfile(out,'long_table.csv'));
fprintf('Code 92 finished (run-3 validation only). Results in %s\n',out);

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
