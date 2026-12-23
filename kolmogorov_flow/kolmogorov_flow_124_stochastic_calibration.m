% Code 124: calibrating the stochastic random-feature EDMD ensemble (PROTOCOL_124_stochastic_calibration.md). No training.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_124'); if ~isfolder(out), mkdir(out); end
assert(~isfile(fullfile(out,'long_124_results.mat')),'Code 124 has already been run.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg'); ri = find(L.cfg.ranks == 200); bas = L.bases{ri}; r = bas.r;
steps = L.steps(1:4);
for ir = [6 7], dd = dir(fullfile(root,sprintf('long_run_%d',ir),'diablo.saved.*')); st = sort(cellfun(@(x) str2double(x(end-6:end)),{dd.name})); steps{ir} = st(251:end); end
runsT = [3 4 6 7]; cfg.w = 50; H = 20; M = 20; batch = 50; cfg.holdout = 1000; tic;
cand = struct('name',{"iid x1","iid x1.5","iid x2","block x1","block x1.5"},'blk',{false,false,false,true,true},'a',{1,1.5,2,1,1.5}); nC = numel(cand);

%% 1. Data
B = cell(7,1); FE = cell(7,1); B{1} = L.Bs{ri,1}; B{2} = L.Bs{ri,2};
for i = runsT
    n = numel(steps{i}); B{i} = zeros(r,n); FE{i} = zeros(1,n);
    for first = 1:batch:n, cols = first:min(first+batch-1,n); Q = readQ(root,i,steps{i}(cols),dop); FE{i}(cols) = sum(Q.^2,1); B{i}(:,cols) = projectQ(Q,bas); end
end
B1 = B{1}; B2 = B{2}; m0 = mean([B1 B2],2); bs = std([B1 B2],0,2); pre = bs/sqrt(mean(bs.^2)); n2 = size(B2,2);
fprintf('data ready (%.0f s)\n',toc);

%% 2. Selection on the run-2 hold-out
[Ms,Es] = fitAll({(B1-m0)./bs,(B2(:,1:n2-cfg.holdout)-m0)./bs},r,pre);
hoOrig = (n2-cfg.holdout+1):20:(n2-H); ESho = zeros(nC,numel(hoOrig)); SSho = zeros(nC,2);
for c = 1:nC
    for j = 1:numel(hoOrig)
        o = hoOrig(j); rng(5000+j); Y = ensemble(Ms,Es,(B2(:,o)-m0)./bs,H,M,cand(c)); Y = m0+bs.*squeeze(Y(:,end,:)); y = B2(:,o+H);
        [ESho(c,j),sp,sk] = escore(Y,y); SSho(c,:) = SSho(c,:)+[sp sk];
    end
    fprintf('hold-out %s: energy score %.3f, spread/skill %.2f (%.0f s)\n',cand(c).name,mean(ESho(c,:)),sqrt(SSho(c,1)/SSho(c,2)),toc);
end
ho = mean(ESho,2)'; [~,b] = min(ho); ic = find(ho <= ho(b)*1.01,1,'first'); fprintf('chosen: %s\n',cand(ic).name);
save(fullfile(out,'selection_124.mat'),'ESho','SSho','ic','-v7');

%% 3. Test: chosen vs iid x1 (final fits on all of runs 1-2)
[Ms,Es] = fitAll({(B1-m0)./bs,(B2-m0)./bs},r,pre); xbar = m0; sel = unique([1 ic]); res = struct();
for c = sel
    for i = runsT
        org = cfg.w+1:20:numel(steps{i})-H; no = numel(org); ES = zeros(1,no); sp2 = 0; sk2 = 0; dS = 0; dT = 0; errm = zeros(H,no); fe = errm; pe = errm;
        for j = 1:no
            o = org(j); rng(1000*i+j); X = B{i}(:,o+(1:H)); Yall = m0+bs.*ensemble(Ms,Es,(B{i}(:,o)-m0)./bs,H,M,cand(c));
            Y = squeeze(Yall(:,end,:)); y = X(:,end); [ES(j),sp,sk] = escore(Y,y); sp2 = sp2+sp; sk2 = sk2+sk;
            dS = dS+mean(vecnorm(Y-xbar)); dT = dT+norm(y-xbar);
            errm(:,j) = sum((mean(Yall,3)-X).^2,1)'; fe(:,j) = FE{i}(o+(1:H))'; pe(:,j) = max(fe(:,j)-sum(X.^2,1)',0);
        end
        res(c,i).ES = ES; res(c,i).ss = sqrt(sp2/sk2); res(c,i).real = dS/dT; res(c,i).Q20 = sqrt(sum(errm+pe,'all')/sum(fe,'all'));
        fprintf('%s, run %d: ES %.3f | spread/skill %.2f | ensemble-mean Q20 %.4f | distance from mean %.2f (%.0f s)\n',cand(c).name,i,mean(ES),res(c,i).ss,res(c,i).Q20,res(c,i).real,toc);
    end
end

%% 4. Decision
if ic == 1
    verdict = "no change chosen (iid x1)"; g = nan(2,3); g67 = nan(1,3); conf = "n/a";
else
    g = [bootGain(res(ic,3).ES,res(1,3).ES); bootGain(res(ic,4).ES,res(1,4).ES)];
    if all(g(:,1) < -0.01) && all(g(:,3) < 0), verdict = "calibration helps ("+cand(ic).name+")"; elseif all(g(:,1) > 0.01) && all(g(:,2) > 0), verdict = "calibration hurts ("+cand(ic).name+")"; else, verdict = "tie ("+cand(ic).name+")"; end
    g67 = bootGain([res(ic,6).ES res(ic,7).ES],[res(1,6).ES res(1,7).ES]); conf = "not confirmed"; if g67(3) < 0, conf = "confirmed"; end
    fprintf('\n%s vs iid x1, energy score: run 3 %+.1f%% [%+.1f, %+.1f], run 4 %+.1f%% [%+.1f, %+.1f]; runs 6+7 %+.1f%% [%+.1f, %+.1f] -> %s\n',cand(ic).name,100*g',100*g67,conf);
end
fprintf('Decision: %s\n',verdict);
save(fullfile(out,'long_124_results.mat'),'res','ho','ic','g','g67','verdict','conf','-v7');
fprintf('Code 124 finished (%.0f s).\n',toc);

% =============================================================== ensemble helpers
function [Ms,Es] = fitAll(segs,r,pre)
Ms = cell(1,5); Es = cell(1,5);
for q = 1:5
    rf = rfMake(0.25,5000,1:r,pre,q); [G,A] = rfGram(segs,rf); Ms{q} = rfSolve(G,A,1e-6,rf,r); clear G A
    Es{q} = cell(1,numel(segs));
    for s = 1:numel(segs), U = segs{s}; P = [U; rfFeat(U,rf)]; Es{q}{s} = U(:,2:end)-Ms{q}.K(1:r,:)*P(:,1:end-1); end
end
end
function Y = ensemble(Ms,Es,u0,H,M,cd)
r = numel(u0); Y = zeros(r,H,M);
for m = 1:M
    q = 1+mod(m-1,5); u = u0; E = Es{q};
    if cd.blk, s = randi(numel(E)); j0 = randi(size(E{s},2)-H); end
    for h = 1:H
        p = Ms{q}.K*[u; rfFeat(u,Ms{q}.rf)];
        if cd.blk, e = E{s}(:,j0+h); else, s = randi(numel(E)); e = E{s}(:,randi(size(E{s},2))); end
        u = p(1:r)+cd.a*e; Y(:,h,m) = u;
    end
end
end
function [es,sp,sk] = escore(Y,y)
sq = sum(Y.^2,1); D = sqrt(max(sq'+sq-2*(Y'*Y),0)); es = mean(vecnorm(Y-y))-0.5*mean(D,'all');
mY = mean(Y,2); sp = mean(sum((Y-mY).^2,1)); sk = sum((mY-y).^2);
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
