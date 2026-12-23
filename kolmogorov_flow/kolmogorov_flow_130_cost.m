% Code 130: computational cost of the finished models (PROTOCOL_128 addendum). Timed on training data only (run 1),
% with no other job running. Training time of the neural networks is taken from their logs (Code 129 re-times it).
clear; clc;
root = fullfile(userpath,'drive_mirror'); out = fullfile(root,'long_130'); if ~isfolder(out), mkdir(out); end
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','cfg'); ri = find(L.cfg.ranks == 200); r = L.bases{ri}.r;
B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2}; m0 = mean([B1 B2],2); bs = std([B1 B2],0,2); pre = bs/sqrt(mean(bs.^2));
U1 = (B1-m0)./bs; U2 = (B2-m0)./bs; n = size(U1,2)+size(U2,2)-2; O = 1001:100:5901; H = 20;
fprintf('threads %d; training snapshots n = %d; rank r = %d; origins %d (run 1)\n',maxNumCompThreads,n,r,numel(O));
rows = {};

%% Persistence and global DMD (linear, rank 200)
t = zeros(numel(O),1); for j = 1:numel(O), tic; X = repmat(U1(:,O(j)),1,H); t(j) = toc; end
rows = [rows; {'Persistence',0,median(t)/H,median(t),0,0,'-','O(r)'}];
tic; X = [U1(:,1:end-1) U2(:,1:end-1)]; Y = [U1(:,2:end) U2(:,2:end)]; A = (Y*X')/(X*X'+1e-6*mean(diag(X*X'))*eye(r)); tf = toc;
for j = 1:numel(O), tic; u = U1(:,O(j)); for k = 1:H, u = A*u; end, t(j) = toc; end
rows = [rows; {'Global DMD (rank 200)',tf,median(t)/H,median(t),r^2,8*r^2,'O(n r^2 + r^3)','O(r^2)'}];

%% Random-feature EDMD: fit and forecast, N = 2500, 5000, 10000 (one seed timed; ensembles use 5)
for N = [2500 5000 10000]
    rf = rfMake(0.25,N,1:r,pre,1); tic; [G,A] = rfGram({U1,U2},rf); tg = toc; tic; M = rfSolve(G,A,1e-6,rf,r); ts = toc; clear G A
    m = r+N; tK = zeros(numel(O),1); tR = tK; tB = tK;
    for j = 1:numel(O)
        u0 = U1(:,O(j)); tic; p = [u0; rfFeat(u0,rf)]; for k = 1:H, p = M.K*p; end, tK(j) = toc;
        tic; u = u0; for k = 1:H, p = M.K*[u; rfFeat(u,rf)]; u = p(1:r); end, tR(j) = toc;
        tic; psi = [u0; rfFeat(u0,rf)]; for k = 1:H, p = M.K*psi; u = p(1:r); psi = 0.5*p+0.5*[u; rfFeat(u,rf)]; end, tB(j) = toc;
    end
    tr = sprintf('O(n m^2 + m^3), m = r+N = %d',m);
    rows = [rows; {sprintf('RF EDMD K^h, N = %d (1 seed)',N),tg+ts,median(tK)/H,median(tK),m^2,8*m^2,tr,'O(m^2)'}];
    rows = [rows; {sprintf('RF EDMD reprojected, N = %d (1 seed)',N),tg+ts,median(tR)/H,median(tR),m^2,8*m^2,tr,'O(m^2 + N r)'}];
    rows = [rows; {sprintf('RF EDMD relaxed beta = 0.5, N = %d (1 seed)',N),tg+ts,median(tB)/H,median(tB),m^2,8*m^2,tr,'O(m^2 + N r)'}];
    fprintf('N = %d: Gram %.1f s, solve %.1f s, peak Gram memory %.2f GB; K^h %.2f ms, reprojected %.2f ms per 20-step forecast\n',N,tg,ts,2*8*m^2/1e9,1e3*median(tK),1e3*median(tR));
    if N == 5000, M5 = M; end
    clear M
end
%% Stochastic ensemble (20 members, N = 5000, reprojected, one seed's K reused for timing)
for j = 1:numel(O)
    u0 = U1(:,O(j)); tic; Uq = repmat(u0,1,20); for k = 1:H, P = M5.K*[Uq; rfFeat(Uq,M5.rf)]; Uq = P(1:r,:)+0.01*randn(r,20); end, t(j) = toc;
end
rows = [rows; {'Stochastic RF ensemble, 20 members, N = 5000',0,median(t)/H,median(t),(r+5000)^2,8*(r+5000)^2,'as RF + residual pool O(n r)','O(M m^2) (members batched)'}];

%% EDMD with NN (Code 98) and snapshot NN (Code 103), 5 seeds each, forecast cost only
M98 = load(fullfile(root,'long_98','long_98_models.mat'),'models','R','cf'); np98 = 0;
for q = 1:numel(M98.models), np98 = np98+sum(cellfun(@numel,M98.models{q}.net.Learnables.Value))+numel(M98.models{q}.K); end
for j = 1:numel(O)
    tic; v0 = M98.R.enc(B1(:,O(j))); U = 0;
    for q = 1:numel(M98.models), p = [v0; double(extractdata(forward(M98.models{q}.net,dlarray(v0,"CB"))))]; for k = 1:H, p = M98.models{q}.K*p; end, U = U+p(1:M98.R.nu); end
    t(j) = toc;
end
rows = [rows; {'EDMD with NN, 5 seeds (Code 98)',NaN,median(t)/H,median(t),np98,8*np98,'NN training (log)','O(m^2) per seed'}];
M103 = load(fullfile(root,'long_103','long_103_models.mat'),'nets'); M77 = load(fullfile(root,'long_77','long_77_models.mat'),'m0','bs'); np103 = 0;
for q = 1:numel(M103.nets), np103 = np103+sum(cellfun(@numel,M103.nets{q}.Learnables.Value)); end
for j = 1:numel(O)
    Uw = (B1(:,O(j)-4:O(j))-M77.m0)./M77.bs; tic;
    for k = 1:H, x = dlarray(reshape(fliplr(Uw),[],1),"CB"); v = 0; for q = 1:numel(M103.nets), v = v+double(extractdata(forward(M103.nets{q},x))); end, Uw = [Uw(:,2:end) Uw(:,end)+v/numel(M103.nets)]; end
    t(j) = toc;
end
rows = [rows; {'Snapshot NN, 5 seeds (Code 103)',NaN,median(t)/H,median(t),np103,8*np103,'NN training (log)','O(d r w + w r) per seed'}];

%% Table
T = cell2table(rows,'VariableNames',{'model','fit_s','step_s','forecast20_s','parameters','memory_bytes','train_complexity','step_complexity'});
T.step_ms = 1e3*T.step_s; T.forecast20_ms = 1e3*T.forecast20_s; disp(T(:,{'model','fit_s','step_ms','forecast20_ms','parameters'}));
writetable(T,fullfile(out,'cost_table.csv')); save(fullfile(out,'long_130_cost.mat'),'T','-v7');
[~,lg] = system(sprintf('grep -h "elapsed\\|epoch 2000\\|done (finite" "%s"/long_98*console* "%s"/long_103*console* 2>/dev/null | tail -12',root,root)); fprintf('NN training log lines:\n%s\n',lg);
fprintf('Code 130 finished.\n');

% =============================================================== helpers
function F = rfFeat(U,rf), F = sqrt(2/size(rf.W,1))*cos(rf.W*(rf.pre.*U(rf.sel,:))+rf.b); end
function rf = rfMake(scale,N,sel,pre,seed), d = numel(sel); rng(seed); rf.W = scale*randn(N,d)/sqrt(d); rf.b = 2*pi*rand(N,1); rf.sel = sel; rf.pre = pre; end
function [G,A] = rfGram(segs,rf)
n = size(rf.W,1)+size(segs{1},1); G = zeros(n); A = zeros(n);
for q = 1:numel(segs), P = [segs{q}; rfFeat(segs{q},rf)]; X = P(:,1:end-1); Y = P(:,2:end); G = G+X*X'; A = A+Y*X'; end
end
function M = rfSolve(G,A,lam,rf,r), M.rf = rf; M.r = r; M.K = A/(G+lam*mean(diag(G))*eye(size(G))); end
function U = rfRoll(Ms,u,H)
U = zeros(numel(u),H); ps = cellfun(@(m) [u; rfFeat(u,m.rf)],Ms,'UniformOutput',false);
for h = 1:H, v = 0; for q = 1:numel(Ms), ps{q} = Ms{q}.K*ps{q}; v = v+ps{q}(1:Ms{q}.r); end, U(:,h) = v/numel(Ms); end
end
function g = bootGain(a,b)
no = numel(a); d = a-b; rng(1); nb = ceil(no/5); bt = zeros(10000,1);
for t = 1:10000, s0 = randi(no-4,nb,1); ix = reshape((s0+(0:4))',[],1); ix = ix(1:no); bt(t) = mean(d(ix))/mean(b(ix)); end
g = [mean(d)/mean(b), prctile(bt,[2.5 97.5])];
end
function C = projectQ(Q,bas)
F = fft(reshape(Q,256,256,2,[]),[],2)/sqrt(256); C = zeros(bas.r,size(Q,2));
for t = 1:numel(bas.blocks)
    b = bas.blocks{t}; fb = reshape(F(:,b.f,:,:),512,[]);
    if b.real_mode, C(b.rows,:) = b.U'*real(fb); else, c = b.U'*fb; C(b.rows,:) = sqrt(2)*[real(c);imag(c)]; end
end
end
function Q = readQ(root,i,ts,op)
Q = zeros(2*256*256,numel(ts));
for j = 1:numel(ts)
    s = diablo_restart('read',fullfile(root,sprintf('long_run_%d',i),sprintf('diablo.saved.%07d',ts(j))));
    Q(:,j) = [reshape(diablo_transform('inverse',s.u_hat,op),[],1); reshape(diablo_transform('inverse',s.w_hat,op),[],1)];
end
end
