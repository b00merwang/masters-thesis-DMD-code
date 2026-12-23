% Code 119: energy-weighted dictionary inputs at rank 200, and a check on fresh runs 6-7 (PROTOCOL_119_energy_weighting_control.md).
% Random-feature EDMD only; no network is trained. Bases from Code 117 (bases_117.mat).
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_119'); if ~isfolder(out), mkdir(out); end
assert(~isfile(fullfile(out,'long_119_results.mat')),'Code 119 has already been run.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'steps'); S = load(fullfile(root,'long_117','bases_117.mat'),'bases','map');
bases = S.bases(1:2); ranks = [200 300]; steps = L.steps(1:4);
for ir = [6 7]
    dd = dir(fullfile(root,sprintf('long_run_%d',ir),'diablo.saved.*')); st = sort(cellfun(@(x) str2double(x(end-6:end)),{dd.name})); steps{ir} = st(251:end);
end
runsT = [3 4 6 7]; cfg.w = 50; cfg.hz = [1 5 10 20]; cfg.seeds = 1:5; H = 20; batch = 50; tic;
cand = struct('name',{"200std","200B","300B"},'iR',{1,1,2},'v',{'std','B','B'}); nC = numel(cand);

%% 1. Project runs 1-4, 6, 7 on the rank-200 and rank-300 bases
Bs = cell(2,7); FE = cell(7,1);
for i = [1 2 runsT]
    n = numel(steps{i}); for iR = 1:2, Bs{iR,i} = zeros(ranks(iR),n); end; FE{i} = zeros(1,n);
    for first = 1:batch:n
        cols = first:min(first+batch-1,n); Q = readQ(root,i,steps{i}(cols),dop); FE{i}(cols) = sum(Q.^2,1);
        for iR = 1:2, Bs{iR,i}(:,cols) = projectQ(Q,bases{iR}); end
    end
    fprintf('projected run %d: %d saves (%.0f s)\n',i,n,toc);
end
PERS = cell(7,1); ORG = cell(7,1);
for i = runsT
    org = cfg.w+1:20:numel(steps{i})-H; ORG{i} = org; P = zeros(H,numel(org));
    for j = 1:numel(org), Q = readQ(root,i,steps{i}(org(j):org(j)+H),dop); P(:,j) = sum((Q(:,2:end)-Q(:,1)).^2,1)'; end
    PERS{i} = P;
end

%% 2. Fits (all of runs 1-2, seeds 1-5) and scores
Qt = nan(nC,numel(cfg.hz),7); OQ = cell(nC,7); Pt = nan(numel(cfg.hz),7);
for c = 1:nC
    iR = cand(c).iR; r = ranks(iR); B1 = Bs{iR,1}; B2 = Bs{iR,2}; m0 = mean([B1 B2],2); bs = std([B1 B2],0,2);
    if strcmp(cand(c).v,'std'), pre = ones(r,1); else, pre = bs/sqrt(mean(bs.^2)); end
    Ms = cell(1,5);
    for q = cfg.seeds, rf = rfMake(0.25,5000,1:r,pre,q); [G,A] = rfGram({(B1-m0)./bs,(B2-m0)./bs},rf); Ms{q} = rfSolve(G,A,1e-6,rf,r); end
    clear G A
    for i = runsT
        B = Bs{iR,i}; org = ORG{i}; no = numel(org); err = zeros(H,no); fe = err; pe = err;
        for j = 1:no
            o = org(j); X = B(:,o+(1:H)); Xh = m0+bs.*rfRoll(Ms,(B(:,o)-m0)./bs,H);
            err(:,j) = sum((Xh-X).^2,1)'; fe(:,j) = FE{i}(o+(1:H))'; pe(:,j) = max(fe(:,j)-sum(X.^2,1)',0);
        end
        for ih = 1:numel(cfg.hz), h = 1:cfg.hz(ih); Qt(c,ih,i) = sqrt(sum(err(h,:)+pe(h,:),'all')/sum(fe(h,:),'all')); end
        OQ{c,i} = sqrt(sum(err+pe,1)./sum(fe,1));
        if c == 1, for ih = 1:numel(cfg.hz), h = 1:cfg.hz(ih); Pt(ih,i) = sqrt(sum(PERS{i}(h,:),'all')/sum(fe(h,:),'all')); end, end
    end
    fprintf('%s: Q20 runs 3/4/6/7 %.4f / %.4f / %.4f / %.4f (%.0f s)\n',cand(c).name,squeeze(Qt(c,end,runsT)),toc);
    clear Ms
end

%% 3. Pre-registered questions and the fresh-run check
rule = @(g,lbl) pick(g,lbl);
g1 = [bootGain(OQ{2,3},OQ{1,3}); bootGain(OQ{2,4},OQ{1,4})]; v1 = rule(g1,["weighting helps","weighting hurts","tie: weighting"]);
g2 = [bootGain(OQ{3,3},OQ{2,3}); bootGain(OQ{3,4},OQ{2,4})]; v2 = rule(g2,["more modes help","more modes hurt","tie: more modes"]);
fprintf('\nQ1, 200B vs 200std: run 3 %+.1f%% [%+.1f, %+.1f], run 4 %+.1f%% [%+.1f, %+.1f] -> %s\n',100*g1',v1);
fprintf('Q2, 300B vs 200B:   run 3 %+.1f%% [%+.1f, %+.1f], run 4 %+.1f%% [%+.1f, %+.1f] -> %s\n',100*g2',v2);
f1 = bootGain([OQ{2,6} OQ{2,7}],[OQ{1,6} OQ{1,7}]); f2 = bootGain([OQ{3,6} OQ{3,7}],[OQ{1,6} OQ{1,7}]);
c1 = "not confirmed"; if f1(3) < 0, c1 = "confirmed"; end; c2 = "not confirmed"; if f2(3) < 0, c2 = "confirmed"; end
fprintf('Fresh runs 6+7 pooled (%d origins): 200B vs 200std %+.1f%% [%+.1f, %+.1f] -> %s; 300B vs 200std %+.1f%% [%+.1f, %+.1f] -> %s\n', ...
    numel([OQ{1,6} OQ{1,7}]),100*f1,c1,100*f2,c2);
for i = runsT
    rows = [Qt(:,:,i); Pt(:,i)']; tbl = addvars(array2table(rows,'VariableNames',"Q_"+cfg.hz),[[cand.name]';"Persistence"],'Before',1,'NewVariableNames','forecast');
    fprintf('\nRun %d (%d origins)\n',i,numel(ORG{i})); disp(tbl); writetable(tbl,fullfile(out,sprintf('run%d_table.csv',i)));
end
save(fullfile(out,'long_119_results.mat'),'Qt','Pt','OQ','g1','g2','v1','v2','f1','f2','c1','c2','cfg','-v7');
fprintf('Code 119 finished (%.0f s).\n',toc);

function v = pick(g,lbl)
if all(g(:,1) < -0.01) && all(g(:,3) < 0), v = lbl(1); elseif all(g(:,1) > 0.01) && all(g(:,2) > 0), v = lbl(2); else, v = lbl(3); end
end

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
