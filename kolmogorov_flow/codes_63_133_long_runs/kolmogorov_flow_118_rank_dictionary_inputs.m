% Code 118: more POD modes with large-scale (A) or energy-weighted (B) dictionary inputs (PROTOCOL_118_rank_dictionary_inputs.md).
% Random-feature EDMD only; no network is trained. Bases from Code 117 (bases_117.mat).
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_118'); if ~isfolder(out), mkdir(out); end
assert(~isfile(fullfile(out,'long_118_results.mat')),'Code 118 has already been run.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'steps'); S = load(fullfile(root,'long_117','bases_117.mat'),'bases','map');
bases = S.bases; map = S.map; steps = L.steps; ranks = [200 300 400];
cfg.holdout = 1000; cfg.w = 50; cfg.hz = [1 5 10 20]; cfg.seeds = 1:5; cfg.selSeeds = 1:2; H = 20; batch = 50; tic;
cand = struct('name',{"Rank 200","Rank 300, A (large-scale inputs)","Rank 300, B (energy-weighted inputs)","Rank 400, A (large-scale inputs)","Rank 400, B (energy-weighted inputs)"}, ...
              'iR',{1,2,2,3,3},'v',{'std','A','B','A','B'}); nC = numel(cand);

%% 1. Project runs 1-4 on the three bases; field energy of every save
Bs = cell(3,4); FE = cell(4,1);
for i = 1:4
    n = numel(steps{i}); for iR = 1:3, Bs{iR,i} = zeros(ranks(iR),n); end; FE{i} = zeros(1,n);
    for first = 1:batch:n
        cols = first:min(first+batch-1,n); Q = readQ(root,i,steps{i}(cols),dop); FE{i}(cols) = sum(Q.^2,1);
        for iR = 1:3, Bs{iR,i}(:,cols) = projectQ(Q,bases{iR}); end
    end
    fprintf('projected run %d (%.0f s)\n',i,toc);
end
PERS = cell(2,1); ORG = cell(2,1);
for kk = 1:2
    i = kk+2; org = cfg.w+1:20:numel(steps{i})-H; ORG{kk} = org; P = zeros(H,numel(org));
    for j = 1:numel(org), Q = readQ(root,i,steps{i}(org(j):org(j)+H),dop); P(:,j) = sum((Q(:,2:end)-Q(:,1)).^2,1)'; end
    PERS{kk} = P;
end
n2 = numel(steps{2}); hoOrig = (n2-cfg.holdout+1):20:(n2-H);

%% 2. Hold-out selection, then final fits and test scores for every candidate
hoQ = zeros(1,nC); Qt = nan(nC,numel(cfg.hz),2); E200 = Qt; Floor = Qt; OQ = cell(nC,2);
for c = 1:nC
    iR = cand(c).iR; r = ranks(iR); B1 = Bs{iR,1}; B2 = Bs{iR,2}; m0 = mean([B1 B2],2); bs = std([B1 B2],0,2);
    switch cand(c).v
        case 'std', sel = 1:r; pre = ones(r,1);
        case 'A',   sel = map{iR}; pre = ones(200,1);
        case 'B',   sel = 1:r; pre = bs/sqrt(mean(bs.^2));
    end
    Ms = cell(1,numel(cfg.selSeeds));
    for q = 1:numel(cfg.selSeeds), rf = rfMake(0.25,5000,sel,pre,cfg.selSeeds(q)); [G,A] = rfGram({(B1-m0)./bs,(B2(:,1:n2-cfg.holdout)-m0)./bs},rf); Ms{q} = rfSolve(G,A,1e-6,rf,r); end
    e = 0; d = 0;
    for o = hoOrig
        X = B2(:,o+(1:H)); Xh = m0+bs.*rfRoll(Ms,(B2(:,o)-m0)./bs,H); fe = FE{2}(o+(1:H));
        e = e+sum(sum((Xh-X).^2,1)+max(fe-sum(X.^2,1),0)); d = d+sum(fe);
    end
    hoQ(c) = sqrt(e/d);
    Ms = cell(1,5);
    for q = cfg.seeds, rf = rfMake(0.25,5000,sel,pre,q); [G,A] = rfGram({(B1-m0)./bs,(B2-m0)./bs},rf); Ms{q} = rfSolve(G,A,1e-6,rf,r); end
    clear G A
    for kk = 1:2
        i = kk+2; B = Bs{iR,i}; org = ORG{kk}; no = numel(org); err = zeros(H,no); e2 = err; fe = err; pe = err; mp = map{iR};
        for j = 1:no
            o = org(j); X = B(:,o+(1:H)); Xh = m0+bs.*rfRoll(Ms,(B(:,o)-m0)./bs,H);
            err(:,j) = sum((Xh-X).^2,1)'; e2(:,j) = sum((Xh(mp,:)-X(mp,:)).^2,1)'; fe(:,j) = FE{i}(o+(1:H))'; pe(:,j) = max(fe(:,j)-sum(X.^2,1)',0);
        end
        for ih = 1:numel(cfg.hz)
            h = 1:cfg.hz(ih); den = sum(fe(h,:),'all');
            Qt(c,ih,kk) = sqrt(sum(err(h,:)+pe(h,:),'all')/den); E200(c,ih,kk) = sqrt(sum(e2(h,:),'all')/den); Floor(c,ih,kk) = sqrt(sum(pe(h,:),'all')/den);
        end
        OQ{c,kk} = sqrt(sum(err+pe,1)./sum(fe,1));
        if c == 1, Pt(:,kk) = arrayfun(@(ih) sqrt(sum(PERS{kk}(1:cfg.hz(ih),:),'all')/sum(fe(1:cfg.hz(ih),:),'all')),1:numel(cfg.hz))'; end %#ok<SAGROW>
    end
    fprintf('%s: hold-out %.4f | Q20 run 3 %.4f, run 4 %.4f | E200 %.4f, %.4f (%.0f s)\n',cand(c).name,hoQ(c),Qt(c,end,1),Qt(c,end,2),E200(c,end,1),E200(c,end,2),toc);
    clear Ms
end
[~,b] = min(hoQ); ic = find(hoQ <= hoQ(b)*1.01,1,'first'); fprintf('chosen: %s\n',cand(ic).name);

%% 3. Decision and tables
allG = nan(nC,2,3); for c = 2:nC, for kk = 1:2, allG(c,kk,:) = bootGain(OQ{c,kk},OQ{1,kk}); end, end
g = squeeze(allG(ic,:,:));
if ic == 1, verdict = "no gain on the hold-out (rank 200 chosen)";
elseif all(g(:,1) < -0.01) && all(g(:,3) < 0), verdict = "more modes help ("+cand(ic).name+")";
elseif all(g(:,1) > 0.01) && all(g(:,2) > 0), verdict = "more modes hurt ("+cand(ic).name+")";
else, verdict = "tie ("+cand(ic).name+" matches rank 200)"; end
for kk = 1:2
    rows = [Qt(:,:,kk) E200(:,end,kk) Floor(:,end,kk)]; rows(end+1,:) = [Pt(:,kk)' NaN NaN]; %#ok<SAGROW>
    tbl = array2table(rows,'VariableNames',["Q_"+cfg.hz,"E200_20","Floor_20"]); tbl = addvars(tbl,[[cand.name]';"Persistence"],'Before',1,'NewVariableNames','forecast');
    fprintf('\nRun %d (%d origins)\n',kk+2,numel(ORG{kk})); disp(tbl); writetable(tbl,fullfile(out,sprintf('run%d_table.csv',kk+2)));
    for c = 2:nC, fprintf('%s vs rank 200: %+.1f%% [%+.1f, %+.1f]\n',cand(c).name,100*squeeze(allG(c,kk,:))); end
end
fprintf('\nHold-out Q20: %s\nDecision (runs 3 and 4): %s\n',mat2str(hoQ,4),verdict);
save(fullfile(out,'long_118_results.mat'),'Qt','E200','Floor','Pt','OQ','hoQ','ic','allG','verdict','cfg','-v7');
fprintf('Code 118 finished (%.0f s).\n',toc);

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
