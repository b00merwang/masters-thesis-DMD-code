% Code 133: rank 1000 vs rank 200 at the doubled training data, and how long the small scales stay predictable
% (PROTOCOL_133_more_modes.md). Bases built exactly as Code 120 (runs 1-2 without the hold-out).
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc); out = fullfile(root,'long_133'); if ~isfolder(out), mkdir(out); end
assert(~isfile(fullfile(out,'long_133_results.mat')),'Code 133 has already been run.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg'); steps = L.steps; cfg.holdout = 1000;
M129 = load(fullfile(root,'long_129','models_129.mat'),'lamF','kR'); rules = {"K^h",0,false; "clipped reprojection",1,true; "relaxed beta = 0.1",0.1,false}; rl = rules(M129.kR,:);
ranks = [200 1000]; nR = 2; H = 40; N = 10000;
k = 256; nq = k/2+1; fw = 2*ones(nq,1); fw([1 end]) = 1; batch = 50; tic;
%% 1. Covariance, captured energy, bases (Code 120)
pool = {steps{1}, steps{2}(1:end-cfg.holdout)}; Cov = cell(nq,1); for j = 1:nq, Cov{j} = complex(zeros(2*k)); end; Etot = 0;
for i = 1:2
    for first = 1:batch:numel(pool{i})
        Q = readQ(root,i,pool{i}(first:min(first+batch-1,end)),dop); Etot = Etot+sum(Q(:).^2); F = fft(reshape(Q,k,k,2,[]),[],2)/sqrt(k);
        for j = 1:nq, f = reshape(F(:,j,:,:),2*k,[]); if fw(j) == 1, f = real(f); end, Cov{j} = Cov{j}+f*f'; end
    end
end
sv = cell(nq,1); vec = cell(nq,1);
for j = 1:nq, [Ev,D] = eig((Cov{j}+Cov{j}')/2,'vector'); [D,o] = sort(real(D),'descend'); keep = 1:min(max(ranks),numel(D)); sv{j} = sqrt(max(D(keep),0)); vec{j} = Ev(:,o(keep)); end
clear Cov
B71 = L.bases{L.cfg.ranks == 200}; % platform fix: first modes of each block are Code 71's stored vectors, the rest orthogonalized to them
for t = 1:numel(B71.blocks), b = B71.blocks{t}; R = vec{b.f}(:,b.m+1:end); R = R-b.U*(b.U'*R); [R,~] = qr(R,0); vec{b.f} = [b.U R]; end
bases = cell(nR,1); capt = zeros(nR,1);
for iR = 1:nR
    counts = allocateRanks(sv,fw,ranks(iR)); bl = {}; next = 1; en = 0;
    for j = find(counts)'
        m = counts(j); wgt = 2-(fw(j) == 1); rows = next:next+wgt*m-1; next = rows(end)+1; en = en+wgt*sum(sv{j}(1:m).^2);
        bl{end+1} = struct('f',j,'rows',rows,'m',m,'real_mode',fw(j) == 1,'U',vec{j}(:,1:m)); %#ok<SAGROW>
    end
    bases{iR} = struct('r',ranks(iR),'counts',counts,'blocks',{bl}); capt(iR) = en/Etot;
    fprintf('rank %d: %d wavenumber blocks, training energy captured %.4f (missing %.4f, rms fraction %.3f) (%.0f s)\n',ranks(iR),nnz(counts),capt(iR),1-capt(iR),sqrt(1-capt(iR)),toc);
end
assert(isequal(bases{1}.counts,L.bases{L.cfg.ranks == 200}.counts),'rank-200 allocation differs from Code 71');
c2 = bases{1}.counts; c10 = bases{2}.counts; assert(all(c2 <= c10)); small = [];
for b = bases{2}.blocks, b = b{1}; extra = (c2(b.f)+1):b.m; if b.real_mode, small = [small b.rows(extra)]; else, small = [small b.rows(extra) b.rows(b.m+extra)]; end, end %#ok<AGROW>
big = [];
for b1 = bases{1}.blocks
    b1 = b1{1}; b2 = bases{2}.blocks{cellfun(@(x) x.f,bases{2}.blocks) == b1.f}; m = b1.m;
    if b1.real_mode, big = [big b2.rows(1:m)]; else, big = [big b2.rows(1:m) b2.rows(b2.m+(1:m))]; end %#ok<AGROW>
end
fprintf('rank-1000 coordinates beyond the rank-200 modes: %d; rank-200 rows mapped: %d (%.0f s)\n',numel(small),numel(big),toc);
st = @(i) stepsOf(root,i); runs = [1 2 10 11 3 4 8 9]; X = cell(nR,11); FE = cell(1,11);
for i = runs
    if i <= 4, s = steps{i}; else, s = st(i); end
    n = numel(s); for iR = 1:nR, X{iR,i} = zeros(ranks(iR),n); end; FE{i} = zeros(1,n);
    for f = 1:batch:n, c = f:min(f+batch-1,n); Q = readQ(root,i,s(c),dop); FE{i}(c) = sum(Q.^2,1); for iR = 1:nR, X{iR,i}(:,c) = projectQ(Q,bases{iR}); end, end
    fprintf('run %d projected (%d saves) (%.0f s)\n',i,n,toc);
end
assert(max(abs(X{1,1}-L.Bs{ri0(L),1}),[],'all') < 1e-8,'rank-200 projection differs from Code 71');
assert(max(abs(X{2,1}(big,:)-X{1,1}),[],'all') < 1e-8,'rank-200 rows not nested in rank 1000');
tr = [3 4 8 9]; org = cell(1,11); for i = tr, org{i} = 51:20:size(X{1,i},2)-H; end
Res = struct(); Efree = zeros(2,2);
for iR = 1:nR
    segF = {X{iR,1},X{iR,2},X{iR,10},X{iR,11}}; [mF,sF,pF] = stats(segF); stF = bounds(segF,mF,sF); r = ranks(iR); Y = cell(1,11); Ysl = Y; for i = tr, Y{i} = 0; Ysl{i} = 0; end
    if iR == 1, msm = mean([X{2,1}(small,:) X{2,2}(small,:) X{2,10}(small,:) X{2,11}(small,:)],2); end
    for q = 1:5
        rf = rfMake(0.25,N,1:r,pF,q); [G,Am] = rfGram(cellfun(@(x) (x-mF)./sF,segF,'UniformOutput',false),rf); M = rfSolve(G,Am,M129.lamF,rf,r);
        if iR == 1
            As = 0; for t = [1 2 10 11], Us = (X{1,t}-mF)./sF; Pl = [Us; rfFeat(Us,rf)]; As = As+(X{2,t}(small,:)-msm)*Pl'; end
            Ws = As/(G+M129.lamF*mean(diag(G))*eye(size(G))); clear As Pl
        end
        clear G Am
        for i = tr
            Yq = rfBatch(M,(X{iR,i}(:,org{i})-mF)./sF,H,rl{2},rl{3},stF); Y{i} = Y{i}+Yq/5;
            if iR == 1, Sq = zeros(numel(small),H,size(Yq,3)); for h = 1:H, U2 = squeeze(Yq(:,h,:)); Sq(:,h,:) = reshape(msm+Ws*[U2; rfFeat(U2,rf)],numel(small),1,[]); end, Ysl{i} = Ysl{i}+Sq/5; end
        end
        if q == 1
            nfr = 2000; Ufr = rfBatch(M,(X{iR,1}(:,1001)-mF)./sF,nfr,rl{2},rl{3},stF); Xfr = mF+sF.*Ufr; Xfr = Xfr(:,nfr/2+1:end);
            if iR == 1
                Sfr = msm+Ws*[Ufr(:,nfr/2+1:end); rfFeat(Ufr(:,nfr/2+1:end),rf)];
                Efree(1,:) = [mean(sum(Xfr.^2,1)) mean(sum(Sfr.^2,1))];
            else
                Efree(2,:) = [mean(sum(Xfr(big,:).^2,1)) mean(sum(Xfr(small,:).^2,1))];
            end
        end
        clear M; fprintf('rank %d seed %d (%.0f s)\n',r,q,toc);
    end
    for i = tr
        no = numel(org{i}); e = zeros(H,no); fe = e; pe = e; es = e; ep = e; ec = e; eb = e; nb = e;
        for j = 1:no
            o = org{i}(j); Xt = X{iR,i}(:,o+(1:H)); Fc = mF+sF.*Y{i}(:,:,j); e(:,j) = sum((Fc-Xt).^2,1)'; fe(:,j) = FE{i}(o+(1:H))'; pe(:,j) = max(fe(:,j)-sum(Xt.^2,1)',0);
            if iR == 2, eb(:,j) = sum((Fc(big,:)-Xt(big,:)).^2,1)'; nb(:,j) = sum(Xt(big,:).^2,1)'; es(:,j) = sum((Fc(small,:)-Xt(small,:)).^2,1)'; ep(:,j) = sum((X{iR,i}(small,o)-Xt(small,:)).^2,1)'; ec(:,j) = sum((mF(small)-Xt(small,:)).^2,1)'; end
        end
        if iR == 1
            e3 = zeros(H,no); pe3 = e3; es3 = e3; ec3 = e3; eb3 = e3; nb3 = e3;
            for j = 1:no
                o = org{i}(j); Xt = X{2,i}(:,o+(1:H)); F3 = zeros(1000,H); F3(big,:) = mF+sF.*Y{i}(:,:,j); F3(small,:) = Ysl{i}(:,:,j);
                e3(:,j) = sum((F3-Xt).^2,1)'; pe3(:,j) = max(fe(:,j)-sum(Xt.^2,1)',0);
                es3(:,j) = sum((F3(small,:)-Xt(small,:)).^2,1)'; ec3(:,j) = sum((msm-Xt(small,:)).^2,1)';
                eb3(:,j) = sum((F3(big,:)-Xt(big,:)).^2,1)'; nb3(:,j) = sum(Xt(big,:).^2,1)';
            end
            Res(3,i).Q5 = sqrt((sum(e3(1:5,:),1)+sum(pe3(1:5,:),1))./sum(fe(1:5,:),1)); Res(3,i).Q20 = sqrt((sum(e3(1:20,:),1)+sum(pe3(1:20,:),1))./sum(fe(1:20,:),1));
            Res(3,i).Q40 = sqrt((sum(e3,1)+sum(pe3,1))./sum(fe,1)); Res(3,i).curve = sqrt(sum(e3+pe3,2)./sum(fe,2))';
            Res(3,i).skillC = 1-sum(es3,2)'./sum(ec3,2)'; Res(3,i).bigErr = sqrt(sum(eb3,2)'./sum(nb3,2)');
        end
        Res(iR,i).Q5 = sqrt((sum(e(1:5,:),1)+sum(pe(1:5,:),1))./sum(fe(1:5,:),1)); Res(iR,i).Q20 = sqrt((sum(e(1:20,:),1)+sum(pe(1:20,:),1))./sum(fe(1:20,:),1));
        Res(iR,i).Q40 = sqrt((sum(e,1)+sum(pe,1))./sum(fe,1)); Res(iR,i).curve = sqrt(sum(e+pe,2)./sum(fe,2))';
        if iR == 2, Res(iR,i).skillC = 1-sum(es,2)'./sum(ec,2)'; Res(iR,i).skillP = 1-sum(es,2)'./sum(ep,2)'; Res(iR,i).bigErr = sqrt(sum(eb,2)'./sum(nb,2)'); end
    end
end
pool = @(iR,f,a,b) [Res(iR,a).(f) Res(iR,b).(f)];
for f = ["Q5","Q20","Q40"]
    g = bootGain(pool(2,f,8,9),pool(1,f,8,9)); gd = bootGain(pool(2,f,3,4),pool(1,f,3,4));
    fprintf('%s: rank 200 %.4f, rank 1000 %.4f (runs 8+9) | rank 1000 vs 200: runs 8+9 %+.1f%% [%+.1f, %+.1f]; runs 3+4 %+.1f%% [%+.1f, %+.1f]\n', ...
        f,sqrt(mean(pool(1,f,8,9).^2)),sqrt(mean(pool(2,f,8,9).^2)),100*g,100*gd);
    if f == "Q20", G20 = g; end
end
v = "rank 200 stays"; if G20(1) < -0.01 && G20(3) < 0, v = "rank 1000 adopted"; end; fprintf('Decision 1 (rank 1000 vs 200): %s\n',v);
for f = ["Q5","Q20","Q40"]
    g = bootGain(pool(3,f,8,9),pool(1,f,8,9)); gd = bootGain(pool(3,f,3,4),pool(1,f,3,4));
    fprintf('%s: 200 + slaved small scales %.4f vs rank 200 %.4f (runs 8+9) | %+.1f%% [%+.1f, %+.1f]; runs 3+4 %+.1f%% [%+.1f, %+.1f]\n',f,sqrt(mean(pool(3,f,8,9).^2)),sqrt(mean(pool(1,f,8,9).^2)),100*g,100*gd);
    if f == "Q20", G3 = g; end
end
v3 = "slaved small scales do not help"; if G3(1) < -0.01 && G3(3) < 0, v3 = "slaved small scales help"; end; fprintf('Decision 2 (200 + slaved 201-1000 vs 200): %s\n',v3);
sk = mean([Res(2,8).skillC; Res(2,9).skillC],1); skp = mean([Res(2,8).skillP; Res(2,9).skillP],1);
fprintf('small-scale skill (modes 201-1000) vs climatology at h = 1, 2, 5, 10, 20, 40 saves: %s\n',mat2str(sk([1 2 5 10 20 40]),3));
fprintf('small-scale skill vs persistence at the same h: %s\n',mat2str(skp([1 2 5 10 20 40]),3));
sk3 = mean([Res(3,8).skillC; Res(3,9).skillC],1); b2 = mean([Res(2,8).bigErr; Res(2,9).bigErr],1); b3 = mean([Res(3,8).bigErr; Res(3,9).bigErr],1);
fprintf('scale by scale, runs 8+9, h = 1, 2, 5, 10, 20, 40 saves:\n  small-scale skill vs climatology: rank 1000 %s | 200 + slaved %s\n',mat2str(sk([1 2 5 10 20 40]),3),mat2str(sk3([1 2 5 10 20 40]),3));
fprintf('  large-scale relative error (modes 1-200): rank 1000 %s | 200 + slaved (= rank 200) %s\n',mat2str(b2([1 2 5 10 20 40]),3),mat2str(b3([1 2 5 10 20 40]),3));
k0 = find(sk < 0.1,1,'first'); fprintf('small scales: skill above 0.1 for %d saves (%.1f time units)\n',k0-1,(k0-1)*0.2);
Etr = [X{2,1} X{2,2} X{2,10} X{2,11}]; Et = [mean(sum(Etr(big,:).^2,1)) mean(sum(Etr(small,:).^2,1))]; clear Etr
fprintf('Dynamics capture, free run (seed 1, steps 1001-2000), mean energy / training mean: large scales (modes 1-200) and small scales (201-1000)\n');
fprintf('  rank 200 + slaved small scales: %.3f, %.3f\n',Efree(1,1)/Et(1),Efree(1,2)/Et(2));
fprintf('  rank 1000:                      %.3f, %.3f\n',Efree(2,1)/Et(1),Efree(2,2)/Et(2));
save(fullfile(out,'long_133_results.mat'),'sk3','b2','b3','Efree','Et','Res','v','G20','v3','G3','sk','skp','small','-v7'); fprintf('Code 133 finished (%.0f s).\n',toc);

function k = ri0(L), k = find(L.cfg.ranks == 200); end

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

% =============================================================== Code 129 helpers
function s = stepsOf(root,i)
d = dir(fullfile(root,sprintf('long_run_%d',i),'diablo.saved.*')); s = sort(cellfun(@(x) str2double(x(end-6:end)),{d.name})); s = s(251:end);
end
function [m,s,p] = stats(segs), X = [segs{:}]; m = mean(X,2); s = std(X,0,2); p = s/sqrt(mean(s.^2)); end
function b = bounds(segs,m,s), U = ([segs{:}]-m)./s; b.lo = min(U,[],2); b.hi = max(U,[],2); end
function A = dmdFit(segs,m,s)
X = []; Y = []; for q = 1:numel(segs), U = (segs{q}-m)./s; X = [X U(:,1:end-1)]; Y = [Y U(:,2:end)]; end %#ok<AGROW>
G = X*X'; A = (Y*X')/(G+1e-6*mean(diag(G))*eye(size(G)));
end
function bank = analogBank(segs,m,s,p,H)
bank.U = []; bank.v = []; off = 0;
for q = 1:numel(segs), U = (segs{q}-m)./s; n = size(U,2); bank.U = [bank.U U]; bank.v = [bank.v off+(1:n-H)]; off = off+n; end %#ok<AGROW>
bank.Z = p.*bank.U(:,bank.v); bank.zz = sum(bank.Z.^2,1);
end
function X = analogF(bank,z,k,Hs,m,s)
[~,nn] = mink(bank.zz-2*(z'*bank.Z),k); st = bank.v(nn); Fm = 0;
for a = 1:k, Fm = Fm+bank.U(:,st(a)+(1:Hs))/k; end
X = m+s.*Fm;
end
function Y = rfBatch(M,U,H,beta,clip,stb)
r = M.r; K = M.K; rf = M.rf; no = size(U,2); Y = zeros(r,H,no); psi = [U; rfFeat(U,rf)];
for h = 1:H
    p = K*psi; u = p(1:r,:); if clip, u = min(max(u,stb.lo),stb.hi); end
    if beta == 1, psi = [u; rfFeat(u,rf)]; elseif beta == 0, psi = p; else, psi = (1-beta)*p+beta*[u; rfFeat(u,rf)]; end
    Y(:,h,:) = reshape(u,r,1,no);
end
end
function Fo = snapF(nets,Bt,org,m,s,H,d)
r = size(Bt,1); no = numel(org); Uw = zeros(r,d,no); for j = 1:no, Uw(:,:,j) = (Bt(:,org(j)-d+1:org(j))-m)./s; end
Fo = zeros(r,H,no);
for h = 1:H
    x = zeros(d*r,no); for k = 0:d-1, x(k*r+(1:r),:) = squeeze(Uw(:,d-k,:)); end
    v = 0; for q = 1:numel(nets), v = v+double(extractdata(forward(nets{q},dlarray(x,"CB")))); end
    u = squeeze(Uw(:,d,:))+v/numel(nets); Uw = cat(2,Uw(:,2:end,:),reshape(u,r,1,no)); Fo(:,h,:) = reshape(m+s.*u,r,1,no);
end
end
function Fo = edmdnnF(mods,R,X0,H)
no = size(X0,2); U = 0; v0 = R.enc(X0);
for q = 1:numel(mods)
    p = liftC(mods{q}.net,v0,0); Uq = zeros(R.nu,H,no);
    for h = 1:H, p = mods{q}.K*p; Uq(:,h,:) = reshape(p(1:R.nu,:),R.nu,1,no); end
    U = U+Uq/numel(mods);
end
Fo = zeros(size(X0,1),H,no); for j = 1:no, Fo(:,:,j) = R.dec(U(:,:,j)); end
end
function [ek,ekP,ekT] = spectra(Fc,Bt,org,bas,root,s,dop,ir)
hs = [20 40]; js = round(linspace(1,numel(org),20)); ek = zeros(1,2); ekP = ek; ekT = ek;
for a = 1:2
    Ef = 0; Et = 0; Ep = 0;
    for j = js
        o = org(j); h = hs(a); Ef = Ef+shell(recon(Fc(:,h,j),bas)); Ep = Ep+shell(recon(Bt(:,o+h),bas)); Et = Et+shell(readQ(root,ir,s(o+h),dop));
    end
    kc = numel(Et); top = round(0.75*kc):kc; ek(a) = sum(Ef(top))/sum(Et(top)); ekP(a) = sum(Ef(top))/sum(Ep(top)); ekT(a) = sum(Et(top));
end
end
function E = shell(Q)
U = reshape(Q,256,256,2); E2 = sum(abs(fft2(U)).^2,3)/256^4; k = [0:127 -128:-1]; [kx,ky] = meshgrid(k,k); kr = round(sqrt(kx.^2+ky.^2));
E = accumarray(kr(:)+1,E2(:)); E = E(1:86)';
end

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
function Qr = recon(x,bas)
F = zeros(256,256,2);
for t = 1:numel(bas.blocks)
    b = bas.blocks{t}; xb = x(b.rows); k = size(b.U,2);
    if b.real_mode, v = b.U*xb; else, v = b.U*((xb(1:k)+1i*xb(k+1:end))/sqrt(2)); end
    F(:,b.f,:) = reshape(v,256,1,2);
end
Qr = ifft(F*sqrt(256),[],2,'symmetric');
end

function R = makeRep(segs,cf,basis)
if cf.dmd, P = @(X) basis.Winv(basis.S,:)*X; Wd = basis.W(:,basis.S); else, P = @(X) X; Wd = []; end
Y = cellfun(P,segs,'UniformOutput',false); Y = [Y{:}]; m = mean(Y,2); s = std(Y,0,2);
R.enc = @(X) (P(X)-m)./s; R.nu = numel(m);
if cf.dmd, R.dec = @(U) Wd*(m+s.*U); else, R.dec = @(U) m+s.*U; end
end

function [Sall,nextOK,msOK] = stateSeq(segs,R,d,Htr)
Sall = []; nextOK = []; msOK = [];
for q = 1:numel(segs)
    U = R.enc(segs{q}); n = size(U,2); m = n-d+1; S = zeros(d*R.nu,m);
    for k = 0:d-1, S(k*R.nu+(1:R.nu),:) = U(:,(d-k):(n-k)); end
    Sall = [Sall S]; nextOK = [nextOK true(1,m-1) false]; msOK = [msOK true(1,max(m-Htr,0)) false(1,min(Htr,m))]; %#ok<AGROW>
end
end

function [models,R] = trainConf(cf,segs,basis,cfg,seeds)
R = makeRep(segs,cf,basis); [Sall,nextOK,msOK] = stateSeq(segs,R,cf.d,cfg.Htr); ns = size(Sall,1);
if cf.multistep, idx = find(msOK); else, idx = find(nextOK); end
models = cell(numel(seeds),1);
for q = 1:numel(seeds)
    rng(seeds(q)); layers = featureInputLayer(ns,Normalization="none");
    for w = cfg.hidden, layers = [layers; fullyConnectedLayer(w); geluLayer]; end %#ok<AGROW>
    net = dlupdate(@double,dlnetwork([layers; fullyConnectedLayer(cfg.nfeat)]));
    nb = floor(numel(idx)/cfg.batch); total = cfg.epochs*nb; it = 0; avg = []; avgsq = [];
    for ep = 1:cfg.epochs
        perm = idx(randperm(numel(idx)));
        for b = 1:nb
            it = it+1; j = perm((b-1)*cfg.batch+(1:cfg.batch)); lr = oneCycle(it,total,cfg.lr_max);
            T = []; if cf.multistep, T = zeros(R.nu,numel(j),cfg.Htr); for h = 1:cfg.Htr, T(:,:,h) = Sall(1:R.nu,j+h); end, end
            [loss,g] = dlfeval(@kLoss,net,dlarray(Sall(:,j),"CB"),dlarray(Sall(:,j+1),"CB"),T,cf,R.nu,ns,cfg);
            [net,avg,avgsq] = adamupdate(net,g,avg,avgsq,it,lr);
        end
        if mod(ep,100) == 0, fprintf('  %s seed %d epoch %d loss %.4f\n',cf.name,seeds(q),ep,double(extractdata(loss))); end
    end
    j = find(nextOK); PX = liftC(net,Sall(:,j),cf.const); PY = liftC(net,Sall(:,j+1),cf.const);
    models{q} = struct('net',net,'K',PY*pinv(PX),'const',cf.const);
end
end

function [loss,g] = kLoss(net,X,Y,T,cf,nu,ns,cfg)
FX = stripdims(forward(net,X)); FY = stripdims(forward(net,Y)); X = stripdims(X); Y = stripdims(Y); nb = size(X,2);
if cf.const, PX = [X; ones(1,nb); FX]; PY = [Y; ones(1,nb); FY]; else, PX = [X; FX]; PY = [Y; FY]; end
K = PY*pinv(PX); P1 = K*PX; nfx = size(FX,1);
if cf.multistep
    Zs = PX; e1 = 0;
    for h = 1:size(T,3), Zs = K*Zs; Th = T(:,:,h); e1 = e1+mean(sqrt(sum((Th-Zs(1:nu,:)).^2,1))./(sqrt(sum(Th.^2,1))+1e-6)); end
    e1 = e1/size(T,3);
else
    e1 = mean(sqrt(sum((Y-P1(1:ns,:)).^2,1))./(sqrt(sum(Y.^2,1))+1e-6));
end
e2 = mean(sqrt(sum((FY-P1(end-nfx+1:end,:)).^2,1))./(sqrt(sum(FY.^2,1))+1e-6));
loss = e1+cfg.lambda*e2;
for q = 1:height(net.Learnables)
    if strcmp(net.Learnables.Parameter{q},'Weights'), loss = loss+0.5*cfg.wd*sum(net.Learnables.Value{q}.^2,'all'); end
end
g = dlgradient(loss,net.Learnables);
end

function P = liftC(net,X,c)
F = double(extractdata(forward(net,dlarray(X,"CB"))));
if c, P = [X; ones(1,size(X,2)); F]; else, P = [X; F]; end
end

function lr = oneCycle(it,total,lmax)
w = round(0.3*total);
if it <= w, lr = lmax*(0.04+0.96*it/w); else, lr = max(lmax*0.5*(1+cos(pi*(it-w)/(total-w))),1e-6); end
end


function [S0,T] = msSeqs(segs,d,Htr)
S0 = []; T = [];
for q = 1:numel(segs)
    U = segs{q}; [r,n] = size(U); t = d:n-Htr; Sx = zeros(d*r,numel(t));
    for k = 0:d-1, Sx(k*r+(1:r),:) = U(:,t-k); end
    Tq = zeros(r,numel(t),Htr); for h = 1:Htr, Tq(:,:,h) = U(:,t+h); end
    S0 = [S0 Sx]; T = cat(2,T,Tq); %#ok<AGROW>
end
end

function [net,hist,ok] = trainMS(S0,T,r,cfg,seed,lrmax)
rng(seed);
layers = [featureInputLayer(cfg.d*r,Normalization="none"); fullyConnectedLayer(cfg.width); tanhLayer
    fullyConnectedLayer(r,WeightsInitializer="zeros",BiasInitializer="zeros")];
net = dlupdate(@double,dlnetwork(layers)); N = size(S0,2); nb = floor(N/cfg.batch); total = cfg.epochs*nb;
it = 0; avg = []; avgsq = []; hist = zeros(cfg.epochs,1); ok = true;
for ep = 1:cfg.epochs
    perm = randperm(N); el = 0;
    for b = 1:nb
        it = it+1; j = perm((b-1)*cfg.batch+(1:cfg.batch)); lr = oneCycle(it,total,lrmax);
        [loss,g] = dlfeval(@msLoss,net,dlarray(S0(:,j),"CB"),T(:,j,:),r,cfg.d,cfg.l2);
        lv = double(extractdata(loss)); if ~isfinite(lv), ok = false; return; end
        [net,avg,avgsq] = adamupdate(net,g,avg,avgsq,it,lr); el = el+lv/nb;
    end
    hist(ep) = el; if mod(ep,50) == 0, fprintf('    seed %d epoch %d loss %.4f\n',seed,ep,el); end
end
end

function [loss,g] = msLoss(net,S,T,r,d,l2)
e = 0; H = size(T,3);
for h = 1:H
    u = stripdims(S(1:r,:))+stripdims(forward(net,S)); th = T(:,:,h);
    e = e+mean(sqrt(sum((u-th).^2,1))./(sqrt(sum(th.^2,1))+1e-6));
    S = dlarray([u; stripdims(S(1:(d-1)*r,:))],"CB");
end
loss = e/H;
for q = 1:height(net.Learnables)
    if strcmp(net.Learnables.Parameter{q},'Weights'), loss = loss+0.5*l2*sum(net.Learnables.Value{q}.^2,'all'); end
end
g = dlgradient(loss,net.Learnables);
end

