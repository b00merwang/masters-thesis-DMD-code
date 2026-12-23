% Code 91: DMD with state-dependent eigenvalues on fixed global DMD modes (Lusch et al. 2018 auxiliary-network idea).
% Follows PROTOCOL_91_state_dependent_eigenvalues.md (committed before the run). Run 4 is not read.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(tempdir,'smoke_91'); if ~isfolder(out), mkdir(out); end
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
M77 = load(fullfile(root,'long_77','long_77_models.mat'),'final','cfg','m0','bs'); M87 = load(fullfile(root,'long_87','long_87_models.mat'),'Ag');
cfg.hz = [1 5 10 20]; cfg.origin_every = 20; cfg.w = 50; H = max(cfg.hz);
cfg.width = 256; cfg.iterations = 2; cfg.seeds = 1:2; cfg.l2 = 1e-6; cfg.long_steps = 1000; cfg.long_origins = 10;
ri = find(L.cfg.ranks == 200); r = L.bases{ri}.r;
B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2}; B3 = L.Bs{ri,3}; m0 = M77.m0; bs = M77.bs; nets5 = M77.final{M77.cfg.ds == 5}; nets1 = M77.final{M77.cfg.ds == 1}; Ag = M87.Ag;

%% Real Jordan basis of the global operator
[V,Lm] = eig(Ag); ev = diag(Lm); W = []; lam = [];
for i = 1:numel(ev)
    if abs(imag(ev(i))) < 1e-12, W = [W real(V(:,i))]; lam = [lam; ev(i)]; %#ok<AGROW>
    elseif imag(ev(i)) > 0, W = [W real(V(:,i)) imag(V(:,i))]; lam = [lam; ev(i); conj(ev(i))]; %#ok<AGROW>
    end
end
Winv = inv(W); Lam = Winv*Ag*W;
S = struct('p1',[],'p2',[],'q',[]); i = 1;
while i <= numel(lam)
    if abs(imag(lam(i))) > 1e-12, S.p1(end+1) = i; S.p2(end+1) = i+1; i = i+2; else, S.q(end+1) = i; i = i+1; end
end
S.alpha = Lam(sub2ind(size(Lam),S.p1,S.p1))'; S.beta = Lam(sub2ind(size(Lam),S.p1,S.p2))';
assert(max(abs(Lam(sub2ind(size(Lam),S.p2,S.p1))'+S.beta)) < 1e-8*max(abs(S.beta)),'Unexpected 2x2 block form.');
S.rho = hypot(S.alpha,S.beta); S.theta = atan2(S.beta,S.alpha); S.lamq = Lam(sub2ind(size(Lam),S.q,S.q))';
S.np = numel(S.p1); S.nq = numel(S.q); S.nout = 2*S.np+S.nq;
fprintf('cond(W) = %.3g; %d mode pairs, %d real modes; network outputs %d eigenvalue corrections\n',cond(W),S.np,S.nq,S.nout);

%% Training data (all pairs of runs 1-2) and zero-correction check
Z = Winv*[B1(:,1:end-1) B2(:,1:end-1)]; Yx = [B1(:,2:end) B2(:,2:end)];
arms = ["radii","state"];   % network input: (1) pair squared radii + real-mode values (Lusch et al.); (2) full state z
F = feat(Z,S,"radii"); S.mf_radii = mean(F,2); S.sf_radii = std(F,0,2); S.mf_state = mean(Z,2); S.sf_state = std(Z,0,2);
x0 = B1(:,100); z1 = blockStep(Winv*x0,zeros(S.nout,1),S); chk = norm(W*z1-Ag*x0)/norm(Ag*x0);
fprintf('Zero-correction step equals global DMD: relative difference %.2e\n',chk); assert(chk < 1e-8);
NETS = cell(2,1);
for arm = 1:2
S.input = arms(arm); dX = dlarray(featN(Z,S),"CB"); nets = cell(numel(cfg.seeds),1);
for s = 1:numel(cfg.seeds)
    rng(cfg.seeds(s));
    layers = [featureInputLayer(size(dX,1),Normalization="none"); fullyConnectedLayer(cfg.width); tanhLayer
        fullyConnectedLayer(S.nout,WeightsInitializer="zeros",BiasInitializer="zeros")];
    net = dlupdate(@double,dlnetwork(layers)); st = lbfgsState(HistorySize=20);
    lossf = @(model) dlfeval(@eigLoss,model,dX,Z,Yx,W,S,bs,cfg.l2);
    for it = 1:cfg.iterations
        [net,st] = lbfgsupdate(net,lossf,st,LineSearchMethod="strong-wolfe",MaxNumLineSearchIterations=40,NumLossFunctionOutputs=2);
        if string(st.LineSearchStatus) == "failed", break; end
    end
    nets{s} = net; fprintf('  %s input: seed %d trained (%d iterations)\n',arms(arm),cfg.seeds(s),it);
end
NETS{arm} = nets;
end
Sr = S; Sr.input = "radii"; Ss = S; Ss.input = "state";
save(fullfile(out,'long_91_models.mat'),'NETS','W','S','arms','cfg','-v7');

x = B3(:,100); disp(norm(eigRun(NETS{1},x,1,W,Winv,Sr)-B3(:,101))/norm(B3(:,101))); disp(norm(eigRun(NETS{2},x,1,W,Winv,Ss)-B3(:,101))/norm(B3(:,101))); disp(norm(Ag*x-B3(:,101))/norm(B3(:,101))); return
%% Run 3, 235 origins
s3 = L.steps{3}; origins = cfg.w+1:cfg.origin_every:size(B3,2)-H; no = numel(origins);
names = ["Eigenvalue DMD, radii input (Lusch)";"Eigenvalue DMD, full-state input";"Global DMD (fixed eigenvalues)";"Snapshot NN alone, d = 5";"Snapshot NN alone, d = 1"];
K = numel(names); err = zeros(K,H,no); FE = zeros(H,no); PE = FE; PERS = FE;
for j = 1:no
    o = origins(j); Q = readQ(root,3,s3(o:o+H),dop); e = sum(Q.^2,1);
    t = o+(1:H); FE(:,j) = e(2:end); PE(:,j) = max(e(2:end)-sum(B3(:,t).^2,1),0);
    PERS(:,j) = sum((Q(:,2:end)-Q(:,1)).^2,1);
    X1 = eigRun(NETS{1},B3(:,o),H,W,Winv,Sr); X1b = eigRun(NETS{2},B3(:,o),H,W,Winv,Ss);
    X2 = zeros(r,H); x = B3(:,o); for h = 1:H, x = Ag*x; X2(:,h) = x; end
    Uw = (B3(:,o-4:o)-m0)./bs; X3 = zeros(r,H);
    for h = 1:H, u = Uw(:,end)+ensembleOut(nets5,lagVec(Uw)); Uw = [Uw(:,2:end) u]; X3(:,h) = m0+bs.*u; end
    u = (B3(:,o)-m0)./bs; X4 = zeros(r,H); for h = 1:H, u = u+ensembleOut(nets1,u); X4(:,h) = m0+bs.*u; end
    Xs = {X1,X1b,X2,X3,X4}; for k = 1:K, err(k,:,j) = sum((Xs{k}-B3(:,t)).^2,1); end
    if mod(j,25) == 0, fprintf('  origin %d of %d\n',j,no); end
end
err(~isfinite(err)) = Inf; rows = zeros(K+1,numel(cfg.hz));
for i = 1:numel(cfg.hz)
    h = 1:cfg.hz(i); den = sum(FE(h,:),'all');
    for k = 1:K, rows(k,i) = sqrt((sum(err(k,h,:),'all')+sum(PE(h,:),'all'))/den); end
    rows(K+1,i) = sqrt(sum(PERS(h,:),'all')/den);
end
po = sqrt(sum(PERS,1)./sum(FE,1)); qk = @(k) sqrt((squeeze(sum(err(k,:,:),2))'+sum(PE,1))./sum(FE,1));
summary_table = addvars(array2table(rows,'VariableNames',"standard_Q_"+cfg.hz),[names;"Persistence"],'Before',1,'NewVariableNames','model');
summary_table.origins_beating_persistence = [arrayfun(@(k) sum(qk(k) < po),(1:K)'); NaN];
disp(summary_table); for k = 1:2, fprintf('%s: below global DMD at %d, below snapshot NN (d = 5) at %d of %d origins.\n',names(k),sum(qk(k) < qk(3)),sum(qk(k) < qk(4)),no); end

%% Long-run statistics (10 origins, 1000 steps), as Code 90
lo = origins(round(linspace(1,no,cfg.long_origins))); Ed = sum(B3.^2,1); vd = var(B3,0,2);
stt = @(E,X) [mean(E) std(E) median(var(X,0,2)./vd)]; LR = [mean(Ed) std(Ed) 1]; fin = NaN;
runners = {@(x,n) eigRun(NETS{1},x,n,W,Winv,Sr), @(x,n) eigRun(NETS{2},x,n,W,Winv,Ss), []};
for k = 1:3
    E = []; X = []; nf = 0;
    for o = lo
        if k < 3, Xo = runners{k}(B3(:,o),cfg.long_steps);
        else
            Uw = (B3(:,o-4:o)-m0)./bs; Xo = zeros(r,cfg.long_steps);
            for h = 1:cfg.long_steps, u = Uw(:,end)+ensembleOut(nets5,lagVec(Uw)); Uw = [Uw(:,2:end) u]; Xo(:,h) = m0+bs.*u; end
        end
        Xo = Xo(:,101:end);
        if all(isfinite(Xo),'all'), nf = nf+1; E = [E sum(Xo.^2,1)]; X = [X Xo]; end %#ok<AGROW>
    end
    if isempty(E), LR = [LR; NaN NaN NaN]; else, LR = [LR; stt(E,X)]; end %#ok<AGROW>
    fin = [fin; nf]; %#ok<AGROW>
end
long_table = array2table(LR,'VariableNames',{'mean_energy','std_energy','median_variance_ratio'});
long_table = addvars(long_table,["Run 3 data";names(1);names(2);"Snapshot NN alone, d = 5"],fin,'Before',1,'NewVariableNames',{'source','runs_finite_of_10'});
disp(long_table);

%% Learned eigenvalues along one 200-step forecast (five most energetic pairs)
Zt = Winv*B3; [~,ip] = sort(mean(Zt(S.p1,:).^2+Zt(S.p2,:).^2,2),'descend'); top = ip(1:5);
x = B3(:,origins(1)); RHO = zeros(5,200); THE = RHO;
for h = 1:200
    z = Winv*x; a = 0; for s = 1:numel(NETS{1}), a = a+netOut(NETS{1}{s},z,Sr); end, a = a/numel(NETS{1});
    RHO(:,h) = S.rho(top).*exp(a(top)); THE(:,h) = S.theta(top)+a(S.np+top); x = eigRun(NETS{1},x,1,W,Winv,Sr);
end
save(fullfile(out,'long_91_results.mat'),'cfg','summary_table','long_table','origins','RHO','THE','top','S','-v7');
writetable(summary_table,fullfile(out,'summary_table.csv')); writetable(long_table,fullfile(out,'long_table.csv'));
fprintf('Code 91 finished (run-3 validation only). Results in %s\n',out);

% =============================================================== state-dependent eigenvalues
function zn = blockStep(z,a,S)
% a: [log-growth corrections for pairs (np); angle corrections for pairs (np); log-growth for real modes (nq)]
rho = S.rho.*exp(a(1:S.np,:)); th = S.theta+a(S.np+(1:S.np),:); al = rho.*cos(th); be = rho.*sin(th);
z1 = z(S.p1,:); z2 = z(S.p2,:); zq = S.lamq.*exp(a(2*S.np+(1:S.nq),:)).*z(S.q,:);
n = size(z,1);
rows1 = al.*z1+be.*z2; rows2 = -be.*z1+al.*z2;
idx = zeros(n,1); idx(S.p1) = 1:S.np; idx(S.p2) = S.np+(1:S.np); idx(S.q) = 2*S.np+(1:S.nq);
stacked = [rows1; rows2; zq]; zn = stacked(idx,:);
end

function F = feat(z,S,kind)
if kind == "radii", F = [z(S.p1,:).^2+z(S.p2,:).^2; z(S.q,:)]; else, F = z; end
end

function F = featN(z,S)
if S.input == "radii", F = (feat(z,S,"radii")-S.mf_radii)./S.sf_radii; else, F = (z-S.mf_state)./S.sf_state; end
end

function a = netOut(net,z,S), a = double(extractdata(forward(net,dlarray(featN(z,S),"CB")))); end

function [loss,g] = eigLoss(net,dX,Z,Yx,W,S,bs,l2)
a = stripdims(forward(net,dX)); zn = blockStep(Z,a,S);
loss = mean(((W*zn-Yx)./bs).^2,'all');
for k = 1:height(net.Learnables)
    if strcmp(net.Learnables.Parameter{k},'Weights'), loss = loss+0.5*l2*sum(net.Learnables.Value{k}.^2,'all'); end
end
g = dlgradient(loss,net.Learnables);
end

function X = eigRun(nets,x,H,W,Winv,S)
X = zeros(numel(x),H);
for h = 1:H
    z = Winv*x; v = 0; for s = 1:numel(nets), v = v+W*blockStep(z,netOut(nets{s},z,S),S); end
    x = v/numel(nets); X(:,h) = x;
    if ~all(isfinite(x)), X(:,h:end) = Inf; return; end
end
end

% =============================================================== shared helpers (Code 86)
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

function v = lagVec(Uw), v = reshape(fliplr(Uw),[],1); end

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
