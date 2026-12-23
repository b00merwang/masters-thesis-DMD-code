% Code 117: random-feature EDMD at POD rank 200, 300 and 400 (PROTOCOL_117_pod_rank.md). No network is trained.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_117'); if ~isfolder(out), mkdir(out); end
assert(~isfile(fullfile(out,'long_117_results.mat')),'Code 117 has already been run.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
cfg.ranks = [200 300 400]; cfg.holdout = 1000; cfg.w = 50; cfg.hz = [1 5 10 20]; cfg.seeds = 1:5; cfg.selSeeds = 1:2; H = 20;
k = 256; nq = k/2+1; fw = 2*ones(nq,1); fw([1 end]) = 1; batch = 50; steps = L.steps; nR = numel(cfg.ranks); tic;

%% 1. Covariance per z-wavenumber from the Code 71 training pool, and nested bases
pool = {steps{1}, steps{2}(1:end-cfg.holdout)};
Cov = cell(nq,1); for j = 1:nq, Cov{j} = complex(zeros(2*k)); end
for i = 1:2
    for first = 1:batch:numel(pool{i})
        Q = readQ(root,i,pool{i}(first:min(first+batch-1,end)),dop); F = fft(reshape(Q,k,k,2,[]),[],2)/sqrt(k);
        for j = 1:nq, f = reshape(F(:,j,:,:),2*k,[]); if fw(j) == 1, f = real(f); end, Cov{j} = Cov{j}+f*f'; end
    end
    fprintf('covariance: run %d done (%.0f s)\n',i,toc);
end
sv = cell(nq,1); vec = cell(nq,1);
for j = 1:nq
    [Ev,D] = eig((Cov{j}+Cov{j}')/2,'vector'); [D,o] = sort(real(D),'descend');
    keep = 1:min(max(cfg.ranks),numel(D)); sv{j} = sqrt(max(D(keep),0)); vec{j} = Ev(:,o(keep));
end
clear Cov
bases = cell(nR,1);
for iR = 1:nR
    counts = allocateRanks(sv,fw,cfg.ranks(iR)); bl = {}; next = 1;
    for j = find(counts)'
        m = counts(j); wgt = 2-(fw(j) == 1); rows = next:next+wgt*m-1; next = rows(end)+1;
        bl{end+1} = struct('f',j,'rows',rows,'m',m,'real_mode',fw(j) == 1,'U',vec{j}(:,1:m)); %#ok<SAGROW>
    end
    bases{iR} = struct('r',cfg.ranks(iR),'counts',counts,'blocks',{bl});
end
assert(isequal(bases{1}.counts,L.bases{L.cfg.ranks == 200}.counts),'rank-200 allocation differs from Code 71');
map = cell(nR,1);   % rows of the rank-R state holding the rank-200 coordinates, in rank-200 order
for iR = 1:nR
    assert(all(bases{iR}.counts >= bases{1}.counts),'bases are not nested');
    mp = zeros(200,1);
    for t = 1:numel(bases{1}.blocks)
        b0 = bases{1}.blocks{t}; bR = bases{iR}.blocks{cellfun(@(b) b.f == b0.f,bases{iR}.blocks)};
        if b0.real_mode, mp(b0.rows) = bR.rows(1:b0.m); else, mp(b0.rows) = bR.rows([1:b0.m, bR.m+(1:b0.m)]); end
    end
    map{iR} = mp;
end
fprintf('bases built and nested; counts per rank: %s\n',mat2str(cellfun(@(b) nnz(b.counts),bases)'));

%% 2. Project runs 1-4 on every basis; field energy of every save
Bs = cell(nR,4); FE = cell(4,1);
for i = 1:4
    n = numel(steps{i}); for iR = 1:nR, Bs{iR,i} = zeros(cfg.ranks(iR),n); end; FE{i} = zeros(1,n);
    for first = 1:batch:n
        cols = first:min(first+batch-1,n); Q = readQ(root,i,steps{i}(cols),dop); FE{i}(cols) = sum(Q.^2,1);
        for iR = 1:nR, Bs{iR,i}(:,cols) = projectQ(Q,bases{iR}); end
    end
    fprintf('projected run %d (%.0f s)\n',i,toc);
end
ri = find(L.cfg.ranks == 200); cc = abs(sum(Bs{1,3}.*L.Bs{ri,3},2))./(vecnorm(Bs{1,3},2,2).*vecnorm(L.Bs{ri,3},2,2));
fprintf('rank-200 vs Code 71 projection, run 3: min |correlation| %.9f\n',min(cc)); assert(min(cc) > 0.999999);

%% 3. Persistence (field level) on runs 3 and 4
PERS = cell(2,1); ORG = cell(2,1);
for kk = 1:2
    i = kk+2; org = cfg.w+1:20:numel(steps{i})-H; ORG{kk} = org; P = zeros(H,numel(org));
    for j = 1:numel(org), Q = readQ(root,i,steps{i}(org(j):org(j)+H),dop); P(:,j) = sum((Q(:,2:end)-Q(:,1)).^2,1)'; end
    PERS{kk} = P;
end

%% 4. Hold-out selection
n2 = numel(steps{2}); hoOrig = (n2-cfg.holdout+1):20:(n2-H); hoQ = zeros(1,nR);
for iR = 1:nR
    B1 = Bs{iR,1}; B2 = Bs{iR,2}; m0 = mean([B1 B2],2); bs = std([B1 B2],0,2); r = cfg.ranks(iR); Ms = cell(1,numel(cfg.selSeeds));
    for q = 1:numel(cfg.selSeeds)
        rf = rfMake(0.25,5000,r,cfg.selSeeds(q)); [G,A] = rfGram({(B1-m0)./bs,(B2(:,1:n2-cfg.holdout)-m0)./bs},rf); Ms{q} = rfSolve(G,A,1e-6,rf,r);
    end
    clear G A
    e = 0; d = 0;
    for o = hoOrig
        X = B2(:,o+(1:H)); Xh = m0+bs.*rfRoll(Ms,(B2(:,o)-m0)./bs,H); fe = FE{2}(o+(1:H));
        e = e+sum(sum((Xh-X).^2,1)+max(fe-sum(X.^2,1),0)); d = d+sum(fe);
    end
    hoQ(iR) = sqrt(e/d); fprintf('hold-out Q20, rank %d: %.4f (%.0f s)\n',r,hoQ(iR),toc);
end
[~,b] = min(hoQ); ic = find(hoQ <= hoQ(b)*1.01,1,'first'); chosen = cfg.ranks(ic); fprintf('chosen rank: %d\n',chosen);
save(fullfile(out,'selection_117.mat'),'hoQ','chosen','cfg','-v7');

%% 5. Final fits (runs 1-2, seeds 1-5) and test scores on runs 3 and 4
Qt = nan(nR,numel(cfg.hz),2); E200 = Qt; Floor = Qt; OQ = cell(nR,2);
for iR = 1:nR
    B1 = Bs{iR,1}; B2 = Bs{iR,2}; m0 = mean([B1 B2],2); bs = std([B1 B2],0,2); r = cfg.ranks(iR); Ms = cell(1,5);
    for q = cfg.seeds, rf = rfMake(0.25,5000,r,q); [G,A] = rfGram({(B1-m0)./bs,(B2-m0)./bs},rf); Ms{q} = rfSolve(G,A,1e-6,rf,r); end
    clear G A
    for kk = 1:2
        i = kk+2; B = Bs{iR,i}; org = ORG{kk}; no = numel(org); err = zeros(H,no); e2 = err; fe = err; pe = err; mp = map{iR};
        for j = 1:no
            o = org(j); X = B(:,o+(1:H)); Xh = m0+bs.*rfRoll(Ms,(B(:,o)-m0)./bs,H);
            err(:,j) = sum((Xh-X).^2,1)'; e2(:,j) = sum((Xh(mp,:)-X(mp,:)).^2,1)';
            fe(:,j) = FE{i}(o+(1:H))'; pe(:,j) = max(fe(:,j)-sum(X.^2,1)',0);
        end
        for ih = 1:numel(cfg.hz)
            h = 1:cfg.hz(ih); den = sum(fe(h,:),'all');
            Qt(iR,ih,kk) = sqrt(sum(err(h,:)+pe(h,:),'all')/den); E200(iR,ih,kk) = sqrt(sum(e2(h,:),'all')/den); Floor(iR,ih,kk) = sqrt(sum(pe(h,:),'all')/den);
        end
        OQ{iR,kk} = sqrt(sum(err+pe,1)./sum(fe,1));
        if iR == 1, Pq = arrayfun(@(ih) sqrt(sum(PERS{kk}(1:cfg.hz(ih),:),'all')/sum(fe(1:cfg.hz(ih),:),'all')),1:numel(cfg.hz)); Pt(:,kk) = Pq'; end %#ok<SAGROW>
    end
    fprintf('rank %d: Q20 run 3 %.4f, run 4 %.4f | E200 %.4f, %.4f | floor %.4f, %.4f (%.0f s)\n',r,Qt(iR,end,1),Qt(iR,end,2),E200(iR,end,1),E200(iR,end,2),Floor(iR,end,1),Floor(iR,end,2),toc);
    clear Ms
end
fprintf('control: rank-200 Q20 %.4f / %.4f vs Code 115 0.4145 / 0.4741\n',Qt(1,end,1),Qt(1,end,2));

%% 6. Decision and tables
g = zeros(2,3); for kk = 1:2, g(kk,:) = bootGain(OQ{ic,kk},OQ{1,kk}); end
allG = nan(nR,2,3); for iR = 2:nR, for kk = 1:2, allG(iR,kk,:) = bootGain(OQ{iR,kk},OQ{1,kk}); end, end
if chosen == 200, verdict = "no gain on the hold-out (rank 200 chosen)";
elseif all(g(:,1) < -0.01) && all(g(:,3) < 0), verdict = sprintf("more POD modes help (rank %d)",chosen);
elseif all(g(:,1) > 0.01) && all(g(:,2) > 0), verdict = sprintf("more POD modes hurt (rank %d)",chosen);
else, verdict = sprintf("tie: rank %d matches rank 200",chosen); end
for kk = 1:2
    rows = [Qt(:,:,kk) E200(:,end,kk) Floor(:,end,kk)]; rows(end+1,:) = [Pt(:,kk)' NaN NaN]; %#ok<SAGROW>
    tbl = array2table(rows,'VariableNames',["Q_"+cfg.hz,"E200_20","Floor_20"]); tbl = addvars(tbl,["Rank "+cfg.ranks';"Persistence"],'Before',1,'NewVariableNames','forecast');
    fprintf('\nRun %d (%d origins)\n',kk+2,numel(ORG{kk})); disp(tbl); writetable(tbl,fullfile(out,sprintf('run%d_table.csv',kk+2)));
    for iR = 2:nR, fprintf('rank %d vs 200: %+.1f%% [%+.1f, %+.1f]\n',cfg.ranks(iR),100*squeeze(allG(iR,kk,:))); end
end
fprintf('\nDecision (runs 3 and 4): %s\n',verdict);
save(fullfile(out,'long_117_results.mat'),'Qt','E200','Floor','Pt','OQ','hoQ','chosen','g','allG','verdict','cfg','-v7');
save(fullfile(out,'bases_117.mat'),'bases','map','-v7.3');
fprintf('Code 117 finished (%.0f s).\n',toc);

% =============================================================== helpers
function F = rfFeat(U,rf), F = sqrt(2/size(rf.W,1))*cos(rf.W*U+rf.b); end
function rf = rfMake(scale,N,r,seed), rng(seed); rf.W = scale*randn(N,r)/sqrt(r); rf.b = 2*pi*rand(N,1); end
function [G,A] = rfGram(segs,rf)
n = size(rf.W,1)+size(rf.W,2); G = zeros(n); A = zeros(n);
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
function counts = allocateRanks(s,weights,budget)
singles = zeros(0,2); pairs = zeros(0,2);
for j = 1:numel(s)
    keep = min(numel(s{j}),floor(budget/weights(j))); values = [s{j}(1:keep).^2,repmat(j,keep,1)];
    if weights(j) == 1, singles = [singles;values]; else, pairs = [pairs;values]; end %#ok<AGROW>
end
[~,order] = sort(singles(:,1),'descend'); singles = singles(order,:); [~,order] = sort(pairs(:,1),'descend'); pairs = pairs(order,:);
e1 = [0;cumsum(singles(:,1))]; e2 = [0;2*cumsum(pairs(:,1))]; best = -Inf; chosen = [];
for n1 = 0:min(budget,size(singles,1))
    n2 = (budget-n1)/2;
    if n2 ~= floor(n2) || n2 > size(pairs,1), continue; end
    if e1(n1+1)+e2(n2+1) > best, best = e1(n1+1)+e2(n2+1); chosen = [singles(1:n1,2);pairs(1:n2,2)]; end
end
counts = accumarray(chosen,1,[numel(s),1]); assert(sum(weights.*counts) == budget);
end
