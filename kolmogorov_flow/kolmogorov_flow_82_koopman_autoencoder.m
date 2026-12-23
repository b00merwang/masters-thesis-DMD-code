% Code 82: Koopman autoencoder; DMD in a learned 50-dimensional latent space.
% Follows PROTOCOL_82_koopman_autoencoder.md (committed before the run). Run 4 is not read.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_82'); if ~isfolder(out), mkdir(out); end
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
M77 = load(fullfile(root,'long_77','long_77_models.mat'),'m0','bs');
cfg.w = 50; cfg.hz = [1 5 10 20]; cfg.origin_every = 20; cfg.p = 50; cfg.width = 256;
cfg.iterations = 200; cfg.seeds = 1:3; cfg.l2 = 1e-6; H = max(cfg.hz);
ri = find(L.cfg.ranks == 200); r = L.bases{ri}.r;
B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2}; B3 = L.Bs{ri,3}; m0 = M77.m0; bs = M77.bs;
U1 = (B1-m0)./bs; U2 = (B2-m0)./bs;
X0 = dlarray([U1(:,1:end-1) U2(:,1:end-1)]); X1 = dlarray([U1(:,2:end) U2(:,2:end)]);
fprintf('%d training pairs\n',size(X0,2));
models = cell(numel(cfg.seeds),1);
for s = 1:numel(cfg.seeds)
    P = initParams(r,cfg.p,cfg.width,cfg.seeds(s)); st = lbfgsState(HistorySize=20);
    lossf = @(Pm) dlfeval(@kaeLoss,Pm,X0,X1,cfg.l2);
    for it = 1:cfg.iterations
        [P,st] = lbfgsupdate(P,lossf,st,LineSearchMethod="strong-wolfe",MaxNumLineSearchIterations=40,NumLossFunctionOutputs=2);
        if string(st.LineSearchStatus) == "failed", break; end
        if mod(it,50) == 0, fprintf('  seed %d it %d loss %.4g\n',cfg.seeds(s),it,double(extractdata(st.Loss))); end
    end
    models{s} = structfun(@(v) double(extractdata(v)),P,'UniformOutput',false);
    fprintf('Seed %d trained (%d iterations)\n',cfg.seeds(s),it);
end
save(fullfile(out,'long_82_models.mat'),'models','cfg','-v7');

%% Run 3
s3 = L.steps{3}; origins = cfg.w+1:cfg.origin_every:size(B3,2)-H; no = numel(origins);
errG = zeros(H,no); errW = errG; errRec = errG; FE = errG; PE = errG; PERS = errG;
for j = 1:no
    o = origins(j); Q = readQ(root,3,s3(o:o+H),dop); e = sum(Q.^2,1);
    t = o+(1:H); FE(:,j) = e(2:end); PE(:,j) = max(e(2:end)-sum(B3(:,t).^2,1),0);
    PERS(:,j) = sum((Q(:,2:end)-Q(:,1)).^2,1);
    UG = 0; UW = 0; UR = 0; Uwin = (B3(:,o-cfg.w:o)-m0)./bs;
    for s = 1:numel(models)
        M = models{s}; z = enc(M,Uwin(:,end)); Zw = enc(M,Uwin);
        Kw = Zw(:,2:end)*pinv(Zw(:,1:end-1));
        zg = z; zw = z; G = zeros(r,H); Wf = G;
        for h = 1:H, zg = M.K*zg; zw = Kw*zw; G(:,h) = dec(M,zg); Wf(:,h) = dec(M,zw); end
        UG = UG+G/numel(models); UW = UW+Wf/numel(models);
        UR = UR+dec(M,enc(M,(B3(:,t)-m0)./bs))/numel(models);
    end
    errG(:,j) = sum((m0+bs.*UG-B3(:,t)).^2,1)'; errW(:,j) = sum((m0+bs.*UW-B3(:,t)).^2,1)';
    errRec(:,j) = sum((m0+bs.*UR-B3(:,t)).^2,1)';
    if mod(j,25) == 0, fprintf('  origin %d of %d\n',j,no); end
end
errG(~isfinite(errG)) = Inf; errW(~isfinite(errW)) = Inf;
Qof = @(err,h) sqrt((sum(err(h,:),'all')+sum(PE(h,:),'all'))/sum(FE(h,:),'all'));
rows = zeros(4,numel(cfg.hz));
for i = 1:numel(cfg.hz)
    h = 1:cfg.hz(i); rows(1,i) = Qof(errG,h); rows(2,i) = Qof(errW,h); rows(3,i) = Qof(errRec,h);
    rows(4,i) = sqrt(sum(PERS(h,:),'all')/sum(FE(h,:),'all'));
end
po = sqrt(sum(PERS,1)./sum(FE,1)); oq = @(err) sqrt((sum(err,1)+sum(PE,1))./sum(FE,1));
names = ["Koopman AE, global latent K";"Koopman AE, sliding-window latent DMD";"Autoencoder reconstruction only (floor)";"Persistence"];
summary_table = addvars(array2table(rows,'VariableNames',"standard_Q_"+cfg.hz),names,'Before',1,'NewVariableNames','method');
summary_table.origins_beating_persistence = [sum(oq(errG) < po); sum(oq(errW) < po); NaN; NaN];
fprintf('Reference: Code 77 NN alone, d = 5: 0.4405 at 20 steps.\n'); disp(summary_table);
save(fullfile(out,'long_82_results.mat'),'cfg','summary_table','origins','-v7');
writetable(summary_table,fullfile(out,'summary_table.csv'));
fprintf('Code 82 finished (run-3 validation only). Results in %s\n',out);

% =============================================================== helpers
function P = initParams(r,p,w,seed)
rng(seed); g = @(a,b) dlarray(randn(a,b)*sqrt(2/(a+b)));
P.We1 = g(w,r); P.be1 = dlarray(zeros(w,1)); P.We2 = g(p,w); P.be2 = dlarray(zeros(p,1));
P.Wd1 = g(w,p); P.bd1 = dlarray(zeros(w,1)); P.Wd2 = g(r,w); P.bd2 = dlarray(zeros(r,1));
P.K = dlarray(eye(p));
end

function z = enc(P,u), z = P.We2*tanh(P.We1*u+P.be1)+P.be2; end
function u = dec(P,z), u = P.Wd2*tanh(P.Wd1*z+P.bd1)+P.bd2; end

function [loss,grad] = kaeLoss(P,X0,X1,l2)
Z0 = enc(P,X0); Z1 = enc(P,X1); KZ = P.K*Z0;
loss = mean(sum((dec(P,Z0)-X0).^2,1))+mean(sum((dec(P,KZ)-X1).^2,1))+mean(sum((KZ-Z1).^2,1)) ...
    +0.5*l2*(sum(P.We1.^2,'all')+sum(P.We2.^2,'all')+sum(P.Wd1.^2,'all')+sum(P.Wd2.^2,'all'));
grad = dlgradient(loss,P);
end

function Q = readQ(root,i,ts,op)
Q = zeros(2*256*256,numel(ts));
for j = 1:numel(ts)
    s = diablo_restart('read',fullfile(root,sprintf('long_run_%d',i),sprintf('diablo.saved.%07d',ts(j))));
    Q(:,j) = [reshape(diablo_transform('inverse',s.u_hat,op),[],1); reshape(diablo_transform('inverse',s.w_hat,op),[],1)];
end
end
