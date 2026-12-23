% Code 125: do the new noise ideas make the forecast state more accurate? (PROTOCOL_125_noise_ideas.md). No training.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_125'); if ~isfolder(out), mkdir(out); end
assert(~isfile(fullfile(out,'long_125_results.mat')),'Code 125 has already been run.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg'); ri = find(L.cfg.ranks == 200); bas = L.bases{ri}; r = bas.r;
steps = L.steps(1:4);
for ir = [6 7], dd = dir(fullfile(root,sprintf('long_run_%d',ir),'diablo.saved.*')); st = sort(cellfun(@(x) str2double(x(end-6:end)),{dd.name})); steps{ir} = st(251:end); end
runsT = [3 4 6 7]; ostride = [0 0 40 40 0 20 20]; H = 80; Hs = 40; batch = 50; holdout = 1000; tic;
C = struct('fam',{"A","A","I","I","N","N","L","L"},'k',{20,100,0,0,20,100,0,0},'a',{1,1,1,1.5,1,1,1,1.5});
for c = 1:numel(C), C(c).M = 20; if C(c).fam == "A", C(c).M = 5; end, C(c).name = C(c).fam+"("+string(max(C(c).k,C(c).a))+")"; end
Dc = struct('fam',"D",'k',0,'a',0,'M',5,'name',"D");

%% 1. Data
B = cell(7,1); FE = cell(7,1); B{1} = L.Bs{ri,1}; B{2} = L.Bs{ri,2};
for i = runsT
    n = numel(steps{i}); B{i} = zeros(r,n); FE{i} = zeros(1,n);
    for first = 1:batch:n, cols = first:min(first+batch-1,n); Q = readQ(root,i,steps{i}(cols),dop); FE{i}(cols) = sum(Q.^2,1); B{i}(:,cols) = projectQ(Q,bas); end
end
B1 = B{1}; B2 = B{2}; m0 = mean([B1 B2],2); bs = std([B1 B2],0,2); pre = bs/sqrt(mean(bs.^2)); n2 = size(B2,2);
fprintf('data ready (%.0f s)\n',toc);

%% 2. Selection on the run-2 hold-out (H = 40)
S = fitPools({(B1-m0)./bs,(B2(:,1:n2-holdout)-m0)./bs},r,pre);
ho = (n2-holdout+1):20:(n2-Hs); hoQ = zeros(numel(C),numel(ho));
for c = 1:numel(C)
    for j = 1:numel(ho)
        o = ho(j); rng(5000+j); Y = roll(S,(B2(:,o)-m0)./bs,Hs,C(c)); F = m0+bs.*mean(Y,3); X = B2(:,o+(1:Hs));
        hoQ(c,j) = sqrt(sum((F-X).^2,'all')/sum(X.^2,'all'));
    end
    fprintf('hold-out %s: Q40 %.4f (%.0f s)\n',C(c).name,mean(hoQ(c,:)),toc);
end
hm = mean(hoQ,2)'; fams = ["A","I","N","L"]; ch = zeros(1,4);
for f = 1:4, ix = find([C.fam] == fams(f)); [~,b] = min(hm(ix)); ch(f) = ix(find(hm(ix) <= hm(ix(b))*1.01,1,'first')); end
fprintf('chosen: %s\n',strjoin([C(ch).name],', ')); save(fullfile(out,'selection_125.mat'),'hoQ','ch','-v7');

%% 3. Test (final fits on all of runs 1-2, H = 80)
S = fitPools({(B1-m0)./bs,(B2-m0)./bs},r,pre); Tm = [Dc C(ch)]; nm = [Tm.name]; R = struct();
for i = runsT
    org = 51:ostride(i):numel(steps{i})-H; no = numel(org);
    err = zeros(numel(Tm),H,no); fe = zeros(H,no); pe = fe; cl = fe; spr = zeros(numel(Tm),no);
    for j = 1:no
        o = org(j); X = B{i}(:,o+(1:H)); fe(:,j) = FE{i}(o+(1:H))'; pe(:,j) = max(fe(:,j)-sum(X.^2,1)',0); cl(:,j) = sum((m0-X).^2,1)';
        for t = 1:numel(Tm)
            rng(1000*i+j); Y = m0+bs.*roll(S,(B{i}(:,o)-m0)./bs,H,Tm(t)); F = mean(Y,3);
            err(t,:,j) = sum((F-X).^2,1); spr(t,j) = mean(sum((squeeze(Y(:,Hs,:))-F(:,Hs)).^2,1));
        end
    end
    R(i).curve = squeeze(sqrt((sum(err,3)+sum(pe,2)')./sum(fe,2)')); R(i).clim = sqrt(sum(cl+pe,2)./sum(fe,2))';
    R(i).Q40 = zeros(numel(Tm),no); R(i).Q20 = zeros(numel(Tm),1); R(i).hstar = nan(numel(Tm),1); R(i).ss = nan(numel(Tm),1); R(i).cor = nan(numel(Tm),1);
    for t = 1:numel(Tm)
        e = squeeze(err(t,:,:)); R(i).Q40(t,:) = sqrt((sum(e(1:Hs,:),1)+sum(pe(1:Hs,:),1))./sum(fe(1:Hs,:),1));
        R(i).Q20(t) = sqrt(sum(e(1:20,:)+pe(1:20,:),'all')/sum(fe(1:20,:),'all'));
        k = find(R(i).curve(t,:) >= R(i).clim,1,'first'); if ~isempty(k), R(i).hstar(t) = k; end
        if Tm(t).M > 5, R(i).ss(t) = sqrt(mean(spr(t,:))/mean(e(Hs,:))); c = corrcoef(sqrt(spr(t,:)),sqrt(e(Hs,:))); R(i).cor(t) = c(1,2); end
        fprintf('run %d (%d origins) %-7s Q20 %.4f  Q40 %.4f  useful horizon %s saves  spread/skill %.2f  spread-error corr %.2f\n', ...
            i,no,nm(t),R(i).Q20(t),sqrt(sum(e(1:Hs,:)+pe(1:Hs,:),'all')/sum(fe(1:Hs,:),'all')),num2str(R(i).hstar(t)),R(i).ss(t),R(i).cor(t));
    end
    fprintf('  error at h = 10/20/40/80:'); for t = 1:numel(Tm), fprintf(' %s %.3f/%.3f/%.3f/%.3f;',nm(t),R(i).curve(t,[10 20 40 80])); end
    fprintf(' climatology %.3f/%.3f/%.3f/%.3f (%.0f s)\n',R(i).clim([10 20 40 80]),toc);
end

%% 4. Decisions
pairs = [2 1; 3 1; 4 1; 5 1; 4 3; 5 3]; V = strings(size(pairs,1),1); CF = V; G = zeros(size(pairs,1),3,3);
for p = 1:size(pairs,1)
    a = pairs(p,1); b = pairs(p,2);
    G(p,1,:) = bootGain(R(3).Q40(a,:),R(3).Q40(b,:)); G(p,2,:) = bootGain(R(4).Q40(a,:),R(4).Q40(b,:));
    G(p,3,:) = bootGain([R(6).Q40(a,:) R(7).Q40(a,:)],[R(6).Q40(b,:) R(7).Q40(b,:)]); g = squeeze(G(p,1:2,:));
    if all(g(:,1) < -0.01) && all(g(:,3) < 0), V(p) = "helps"; elseif all(g(:,1) > 0.01) && all(g(:,2) > 0), V(p) = "hurts"; else, V(p) = "tie"; end
    CF(p) = "not confirmed"; if G(p,3,3) < 0, CF(p) = "confirmed"; end
    fprintf('%s vs %s (Q40): run 3 %+.1f%% [%+.1f, %+.1f], run 4 %+.1f%% [%+.1f, %+.1f] -> %s; runs 6+7 %+.1f%% [%+.1f, %+.1f] -> %s\n', ...
        nm(a),nm(b),100*squeeze(G(p,1:2,:))',V(p),100*squeeze(G(p,3,:)),CF(p));
end
save(fullfile(out,'long_125_results.mat'),'R','hoQ','ch','G','V','CF','nm','-v7');
fprintf('Code 125 finished (%.0f s).\n',toc);

% =============================================================== Code 125 helpers
function S = fitPools(segs,r,pre)
S = cell(1,5);
for q = 1:5
    rf = rfMake(0.25,5000,1:r,pre,q); [Gm,Am] = rfGram(segs,rf); M = rfSolve(Gm,Am,1e-6,rf,r); clear Gm Am
    U = []; E = []; Lp = [];
    for s = 1:numel(segs)
        P = [segs{s}; rfFeat(segs{s},rf)]; Ep = P(:,2:end)-M.K*P(:,1:end-1);
        U = [U segs{s}(:,1:end-1)]; E = [E Ep(1:r,:)]; Lp = [Lp M.K(1:r,:)*Ep]; clear P Ep
    end
    Z = pre.*U; S{q} = struct('M',M,'E',E,'Lp',Lp,'Z',Z,'zz',sum(Z.^2,1)','pre',pre);
end
end
function Y = roll(S,u0,H,cd)
r = numel(u0); M = cd.M; qm = 1+mod((1:M)-1,5); U = repmat(u0,1,M); Y = zeros(r,H,M);
for h = 1:H
    for q = 1:5
        ix = find(qm == q); s = S{q}; V = U(:,ix); P = s.M.K*[V; rfFeat(V,s.M.rf)]; W = P(1:r,:); n = size(s.E,2); m = numel(ix);
        switch cd.fam
            case "I", W = W+cd.a*s.E(:,randi(n,1,m));
            case "L", W = W+cd.a*s.Lp(:,randi(n,1,m));
            case {"A","N"}
                z = s.pre.*V; D2 = s.zz+sum(z.^2,1)-2*(s.Z'*z); [~,nn] = mink(D2,cd.k,1);
                if cd.fam == "A", W = W+reshape(mean(reshape(s.E(:,nn(:)),r,cd.k,m),2),r,m);
                else, W = W+s.E(:,nn(sub2ind(size(nn),randi(cd.k,1,m),1:m))); end
        end
        U(:,ix) = W;
    end
    Y(:,h,:) = reshape(U,r,1,M);
end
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
