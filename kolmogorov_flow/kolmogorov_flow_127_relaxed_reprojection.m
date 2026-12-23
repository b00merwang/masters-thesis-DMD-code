% Code 127: Lyapunov-matched relaxed reprojection (PROTOCOL_127_relaxed_reprojection.md; notes/relaxed_reprojection_theory.md).
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_127'); if ~isfolder(out), mkdir(out); end
assert(~isfile(fullfile(out,'long_127_results.mat')),'Code 127 has already been run.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg'); ri = find(L.cfg.ranks == 200); bas = L.bases{ri}; r = bas.r;
steps = L.steps(1:4);
for ir = [5 6 7], dd = dir(fullfile(root,sprintf('long_run_%d',ir),'diablo.saved.*')); sv = sort(cellfun(@(x) str2double(x(end-6:end)),{dd.name})); steps{ir} = sv(251:end); end
runsT = [5 3 4 6 7]; ostride = [0 0 40 40 40 20 20]; batch = 50; holdout = 1000; betas = 0:0.1:1;
LF = load(fullfile(out,'lambda_flow_run1.mat'),'lamFlow'); lamFlow = LF.lamFlow; fprintf('lambda_flow from training run 1 (Code 127a): %.3f\n',lamFlow); dt = 0.2; tic;

%% 1. Data
B = cell(7,1); FE = cell(7,1); B{1} = L.Bs{ri,1}; B{2} = L.Bs{ri,2};
for i = runsT
    n = numel(steps{i}); B{i} = zeros(r,n); FE{i} = zeros(1,n);
    for first = 1:batch:n, cols = first:min(first+batch-1,n); Q = readQ(root,i,steps{i}(cols),dop); FE{i}(cols) = sum(Q.^2,1); B{i}(:,cols) = projectQ(Q,bas); end
end
B1 = B{1}; B2 = B{2}; m0 = mean([B1 B2],2); bs = std([B1 B2],0,2); pre = bs/sqrt(mean(bs.^2)); n2 = size(B2,2);
U1 = (B1-m0)./bs; U2 = (B2-m0)./bs; Ut = [U1 U2]; stb.lo = min(Ut,[],2); stb.hi = max(Ut,[],2); clear Ut
fprintf('data ready (%.0f s)\n',toc);

%% 2. Step 1: model Lyapunov exponent vs beta (training data only, final fits)
Ms = fitN({U1,U2},r,pre,5000); starts = [1001 4001 7001]; lam = nan(numel(betas),5,3);
for ib = 1:numel(betas)
    for q = 1:5, for s = 1:3, lam(ib,q,s) = lyap(Ms{q},U1(:,starts(s)),betas(ib),550,50,dt,100*q+s); end, end
    fprintf('beta %.1f: model Lyapunov exponent %.3f per time unit (seeds/starts range %.3f to %.3f) (%.0f s)\n',betas(ib),mean(lam(ib,:,:),'all'),min(lam(ib,:,:),[],'all'),max(lam(ib,:,:),[],'all'),toc);
end
lm = mean(lam,[2 3]); ok = find(lm <= lamFlow); if isempty(ok), ok = 1; fprintf('no beta meets the rule; beta* set to 0 (K^h)\n'); end; bstar = betas(max(ok)); fprintf('rule: beta* = %.1f (largest beta with lambda_model <= %.2f)\n',bstar,lamFlow);

%% 3. Step 2: hold-out check (description)
Mh = fitN({U1,U2(:,1:n2-holdout)},r,pre,5000); ho = (n2-holdout+1):20:(n2-40); hoQ = zeros(numel(betas),numel(ho));
for ib = 1:numel(betas)
    for j = 1:numel(ho), o = ho(j); X = B2(:,o+(1:40)); F = m0+bs.*relax(Mh,U2(:,o),40,betas(ib),false,stb); hoQ(ib,j) = sqrt(sum((F-X).^2,'all')/sum(X.^2,'all')); end
end
clear Mh; hm = mean(hoQ,2); [~,ibh] = min(hm);
fprintf('hold-out Q40 by beta: %s\n',strjoin(compose('%.1f:%.4f',[betas; hm']'),'  '));
fprintf('hold-out best beta %.1f; beta* is %d grid steps away (%.0f s)\n',betas(ibh),abs(ibh-find(betas == bstar)),toc);

%% 4. Step 3: test (H = 80)
H = 80; nm = ["K^h","R","R+clip","beta*="+string(bstar)]; cfgs = {{0,false},{1,false},{1,true},{bstar,false}}; T = struct();
for i = runsT
    org = 51:ostride(i):numel(steps{i})-H; no = numel(org); err = zeros(4,H,no); fe = zeros(H,no); pe = fe; cl = fe;
    for j = 1:no
        o = org(j); X = B{i}(:,o+(1:H)); u0 = (B{i}(:,o)-m0)./bs; fe(:,j) = FE{i}(o+(1:H))'; pe(:,j) = max(fe(:,j)-sum(X.^2,1)',0); cl(:,j) = sum((m0-X).^2,1)';
        for t = 1:4, err(t,:,j) = sum((m0+bs.*relax(Ms,u0,H,cfgs{t}{1},cfgs{t}{2},stb)-X).^2,1); end
    end
    T(i).curve = sqrt((sum(err,3)+sum(pe,2)')./sum(fe,2)'); T(i).clim = sqrt(sum(cl+pe,2)./sum(fe,2))';
    for t = 1:4
        e = squeeze(err(t,:,:)); T(i).Q40(t,:) = sqrt((sum(e(1:40,:),1)+sum(pe(1:40,:),1))./sum(fe(1:40,:),1)); T(i).Q20o(t,:) = sqrt((sum(e(1:20,:),1)+sum(pe(1:20,:),1))./sum(fe(1:20,:),1));
        T(i).Q20(t) = sqrt(sum(e(1:20,:)+pe(1:20,:),'all')/sum(fe(1:20,:),'all')); T(i).Q40p(t) = sqrt(sum(e(1:40,:)+pe(1:40,:),'all')/sum(fe(1:40,:),'all'));
        T(i).run(t) = sum(any(sqrt((e+pe)./fe) > 2,1)); k = find(T(i).curve(t,:) >= T(i).clim,1,'first'); T(i).hstar(t) = NaN; if ~isempty(k), T(i).hstar(t) = k; end
        fprintf('run %d (%d origins) %-9s Q20 %.4f  Q40 %.4f  runaways %d  useful horizon %g saves  error at h = 20/40/80: %.3f/%.3f/%.3g\n', ...
            i,no,nm(t),T(i).Q20(t),T(i).Q40p(t),T(i).run(t),T(i).hstar(t),T(i).curve(t,[20 40 80]));
    end
    fprintf('  climatology %.3f (%.0f s)\n',T(i).clim(40),toc);
end

%% 5. Decisions (primary: run 5, never read by a random-feature model; development: runs 3, 4, 6+7)
D = struct('name',{"D1 beta* vs K^h (Q40)","D2 beta* vs R+clip (Q40)","D3 beta* vs R (Q20)"},'a',{4,4,4},'b',{1,3,2},'f',{"Q40","Q40","Q20o"});
for d = 1:3
    a = D(d).a; b = D(d).b; f = D(d).f;
    g5 = bootGain(T(5).(f)(a,:),T(5).(f)(b,:));
    g = [bootGain(T(3).(f)(a,:),T(3).(f)(b,:)); bootGain(T(4).(f)(a,:),T(4).(f)(b,:))]; g67 = bootGain([T(6).(f)(a,:) T(7).(f)(a,:)],[T(6).(f)(b,:) T(7).(f)(b,:)]);
    if g5(1) < -0.01 && g5(3) < 0, v = "helps"; elseif g5(1) > 0.01 && g5(2) > 0, v = "hurts"; else, v = "tie"; end
    if d == 3, v = "not kept"; if g5(1) <= 0.01, v = "kept"; end, end
    fprintf('%s, PRIMARY run 5: %+.1f%% [%+.1f, %+.1f] -> %s | development: run 3 %+.1f%% [%+.1f, %+.1f], run 4 %+.1f%% [%+.1f, %+.1f], runs 6+7 %+.1f%% [%+.1f, %+.1f]\n',D(d).name,100*g5,v,100*g',100*g67);
    D(d).g5 = g5; D(d).g = g; D(d).g67 = g67; D(d).v = v;
end
stable = T(5).run(4) == 0; fprintf('D4 stable on run 5 (zero runaways for beta*): %d; development runaways runs 3/4/6/7: %s\n',stable,mat2str(arrayfun(@(i) T(i).run(4),[3 4 6 7])));
save(fullfile(out,'long_127_results.mat'),'lam','lm','bstar','hoQ','T','D','stable','betas','-v7');
fprintf('Code 127 finished (%.0f s).\n',toc);

% =============================================================== Code 127 helpers
function Ms = fitN(segs,r,pre,N)
Ms = cell(1,5); for q = 1:5, rf = rfMake(0.25,N,1:r,pre,q); [G,A] = rfGram(segs,rf); Ms{q} = rfSolve(G,A,1e-6,rf,r); clear G A, end
end
function U = relax(Ms,u0,H,beta,clip,stb)
r = numel(u0); U = zeros(r,H);
for q = 1:numel(Ms)
    K = Ms{q}.K; rf = Ms{q}.rf; psi = [u0; rfFeat(u0,rf)];
    for h = 1:H
        p = K*psi; u = p(1:r); if clip, u = min(max(u,stb.lo),stb.hi); end
        if beta == 1, psi = [u; rfFeat(u,rf)]; elseif beta == 0, psi = p; else, psi = (1-beta)*p+beta*[u; rfFeat(u,rf)]; end
        U(:,h) = U(:,h)+u/numel(Ms);
    end
end
end
function lam = lyap(M,u0,beta,T,burn,dt,seed)
K = M.K; rf = M.rf; r = M.r; N = size(rf.W,1); psi = [u0; rfFeat(u0,rf)]; rng(seed); v = randn(size(psi)); v = v/norm(v); s = 0;
for t = 1:T
    p = K*psi; u = p(1:r); a = K*v; du = a(1:r);
    df = -sqrt(2/N)*sin(rf.W*(rf.pre.*u)+rf.b).*(rf.W*(rf.pre.*du));
    psi = (1-beta)*p+beta*[u; rfFeat(u,rf)]; v = (1-beta)*a+beta*[du; df];
    g = norm(v); if ~isfinite(g) || g == 0 || ~all(isfinite(psi)), lam = Inf; return, end
    v = v/g; if t > burn, s = s+log(g); end
end
lam = s/((T-burn)*dt);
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
