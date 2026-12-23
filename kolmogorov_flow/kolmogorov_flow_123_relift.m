% Code 123: re-lifting at every step vs K^h, for random-feature EDMD (200B) and EDMD with NN (PROTOCOL_123_relift.md).
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_123'); if ~isfolder(out), mkdir(out); end
assert(~isfile(fullfile(out,'long_123_results.mat')),'Code 123 has already been run.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg'); ri = find(L.cfg.ranks == 200); bas = L.bases{ri}; r = bas.r;
M98 = load(fullfile(root,'long_98','long_98_models.mat'),'models','R','cf'); cf = M98.cf; assert(cf.multistep == 1 && cf.dmd == 0 && cf.const == 0 && cf.d == 1);
steps = L.steps(1:4);
for ir = [6 7], dd = dir(fullfile(root,sprintf('long_run_%d',ir),'diablo.saved.*')); st = sort(cellfun(@(x) str2double(x(end-6:end)),{dd.name})); steps{ir} = st(251:end); end
runsT = [3 4 6 7]; cfg.w = 50; cfg.hz = [1 5 10 20]; H = 20; batch = 50; tic;

%% 1. Data
B = cell(7,1); FE = cell(7,1); B{1} = L.Bs{ri,1}; B{2} = L.Bs{ri,2};
for i = runsT
    n = numel(steps{i}); B{i} = zeros(r,n); FE{i} = zeros(1,n);
    for first = 1:batch:n, cols = first:min(first+batch-1,n); Q = readQ(root,i,steps{i}(cols),dop); FE{i}(cols) = sum(Q.^2,1); B{i}(:,cols) = projectQ(Q,bas); end
end
assert(max(abs(B{3}-L.Bs{ri,3}),[],'all') < 1e-8); fprintf('data ready (%.0f s)\n',toc);

%% 2. Models
B1 = B{1}; B2 = B{2}; m0 = mean([B1 B2],2); bs = std([B1 B2],0,2); pre = bs/sqrt(mean(bs.^2)); Ms = cell(1,5);
for q = 1:5, rf = rfMake(0.25,5000,1:r,pre,q); [G,A] = rfGram({(B1-m0)./bs,(B2-m0)./bs},rf); Ms{q} = rfSolve(G,A,1e-6,rf,r); clear G A, end
Rn = M98.R; nets = cellfun(@(m) m.net,M98.models,'UniformOutput',false); Kn = cellfun(@(m) m.K,M98.models,'UniformOutput',false);
gN = @(q,u) double(extractdata(forward(nets{q},dlarray(u,"CB"))));
fprintf('models ready (%.0f s)\n',toc);

%% 3. Forecasts and scores
mn = ["Random features 200B, K^h","Random features 200B, re-lifted","EDMD with NN, K^h","EDMD with NN, re-lifted"];
Qt = nan(4,numel(cfg.hz),7); OQ = cell(4,7);
for i = runsT
    org = cfg.w+1:20:numel(steps{i})-H; no = numel(org); err = zeros(4,H,no); fe = zeros(H,no); pe = fe;
    for j = 1:no
        o = org(j); X = B{i}(:,o+(1:H)); u0 = (B{i}(:,o)-m0)./bs;
        F = cell(4,1); F{1} = m0+bs.*rfRoll(Ms,u0,H);
        U = 0; for q = 1:5, u = u0; Uq = zeros(r,H); for h = 1:H, p = Ms{q}.K*[u; rfFeat(u,Ms{q}.rf)]; u = p(1:r); Uq(:,h) = u; end, U = U+Uq/5; end
        F{2} = m0+bs.*U;
        v0 = Rn.enc(B{i}(:,o)); U3 = 0; U4 = 0;
        for q = 1:5
            p = [v0; gN(q,v0)]; u = v0; Ua = zeros(Rn.nu,H); Ub = Ua;
            for h = 1:H, p = Kn{q}*p; Ua(:,h) = p(1:Rn.nu); pp = Kn{q}*[u; gN(q,u)]; u = pp(1:Rn.nu); Ub(:,h) = u; end
            U3 = U3+Ua/5; U4 = U4+Ub/5;
        end
        F{3} = Rn.dec(U3); F{4} = Rn.dec(U4);
        fe(:,j) = FE{i}(o+(1:H))'; pe(:,j) = max(fe(:,j)-sum(X.^2,1)',0);
        for m = 1:4, err(m,:,j) = sum((F{m}-X).^2,1); end
    end
    for m = 1:4
        for ih = 1:numel(cfg.hz), hh = 1:cfg.hz(ih); Qt(m,ih,i) = sqrt(sum(squeeze(err(m,hh,:))+pe(hh,:),'all')/sum(fe(hh,:),'all')); end
        OQ{m,i} = sqrt((squeeze(sum(err(m,:,:),2))'+sum(pe,1))./sum(fe,1));
    end
    fprintf('run %d (%d origins): Q20 RF K^h %.4f, RF re-lifted %.4f | NN-EDMD K^h %.4f, re-lifted %.4f (%.0f s)\n',i,no,squeeze(Qt(:,end,i)),toc);
end
fprintf('controls: RF K^h %.4f / %.4f (Code 119: 0.3878 / 0.4494); NN-EDMD K^h %.4f / %.4f (Code 98: 0.4250 / 0.4866)\n',Qt(1,end,3),Qt(1,end,4),Qt(3,end,3),Qt(3,end,4));

%% 4. Decisions
V = strings(2,1); C = strings(2,1); G = zeros(2,2,3); G67 = zeros(2,3);
for k = 1:2
    a = 2*k; b = 2*k-1;
    G(k,1,:) = bootGain(OQ{a,3},OQ{b,3}); G(k,2,:) = bootGain(OQ{a,4},OQ{b,4}); g = squeeze(G(k,:,:));
    if all(g(:,1) < -0.01) && all(g(:,3) < 0), V(k) = "re-lifting helps"; elseif all(g(:,1) > 0.01) && all(g(:,2) > 0), V(k) = "re-lifting hurts"; else, V(k) = "tie"; end
    G67(k,:) = bootGain([OQ{a,6} OQ{a,7}],[OQ{b,6} OQ{b,7}]); C(k) = "not confirmed"; if G67(k,3) < 0, C(k) = "confirmed"; end
    fprintf('%s: run 3 %+.1f%% [%+.1f, %+.1f], run 4 %+.1f%% [%+.1f, %+.1f] -> %s; runs 6+7 %+.1f%% [%+.1f, %+.1f] -> %s\n', ...
        extractBefore(mn(a),','),100*g',V(k),100*G67(k,:),C(k));
end
for i = runsT
    tbl = addvars(array2table(Qt(:,:,i),'VariableNames',"Q_"+cfg.hz),mn','Before',1,'NewVariableNames','forecast'); writetable(tbl,fullfile(out,sprintf('run%d_table.csv',i)));
end
save(fullfile(out,'long_123_results.mat'),'Qt','OQ','G','G67','V','C','cfg','-v7');
fprintf('Code 123 finished (%.0f s).\n',toc);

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
