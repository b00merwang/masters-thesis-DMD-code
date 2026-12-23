% Code 126: stable re-lifted forecast, and data vs features (PROTOCOL_126_stable_relift_and_scaling.md). No training beyond least squares.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_126'); if ~isfolder(out), mkdir(out); end
assert(~isfile(fullfile(out,'long_126_results.mat')),'Code 126 has already been run.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg'); ri = find(L.cfg.ranks == 200); bas = L.bases{ri}; r = bas.r;
steps = L.steps(1:4);
for ir = [6 7], dd = dir(fullfile(root,sprintf('long_run_%d',ir),'diablo.saved.*')); st = sort(cellfun(@(x) str2double(x(end-6:end)),{dd.name})); steps{ir} = st(251:end); end
runsT = [3 4 6 7]; ostride = [0 0 40 40 0 20 20]; batch = 50; holdout = 1000; tic;

%% 1. Data
B = cell(7,1); FE = cell(7,1); B{1} = L.Bs{ri,1}; B{2} = L.Bs{ri,2};
for i = runsT
    n = numel(steps{i}); B{i} = zeros(r,n); FE{i} = zeros(1,n);
    for first = 1:batch:n, cols = first:min(first+batch-1,n); Q = readQ(root,i,steps{i}(cols),dop); FE{i}(cols) = sum(Q.^2,1); B{i}(:,cols) = projectQ(Q,bas); end
end
B1 = B{1}; B2 = B{2}; m0 = mean([B1 B2],2); bs = std([B1 B2],0,2); pre = bs/sqrt(mean(bs.^2)); n1 = size(B1,2); n2 = size(B2,2);
U1 = (B1-m0)./bs; U2 = (B2-m0)./bs; Ut = [U1 U2];
stb.lo = min(Ut,[],2); stb.hi = max(Ut,[],2); stb.pre = pre; stb.cap = max(vecnorm(pre.*Ut)); clear Ut
fprintf('data ready (%.0f s); training energy-norm max %.2f\n',toc,stb.cap);

%% 2. Part 1, selection on the run-2 hold-out (H = 40)
Ms = fitN({U1,U2(:,1:n2-holdout)},r,pre,5000);
ho = (n2-holdout+1):20:(n2-40); cand = ["clip","cap"]; hoQ = zeros(2,numel(ho));
for c = 1:2
    for j = 1:numel(ho), o = ho(j); X = B2(:,o+(1:40)); F = m0+bs.*relift(Ms,U2(:,o),40,cand(c),stb); hoQ(c,j) = sqrt(sum((F-X).^2,'all')/sum(X.^2,'all')); end
    fprintf('hold-out %s: Q40 %.4f (%.0f s)\n',cand(c),mean(hoQ(c,:)),toc);
end
hm = mean(hoQ,2); ic = 1; if hm(2) < hm(1)*0.99, ic = 2; end; S = cand(ic); fprintf('chosen stabilizer: %s\n',S);

%% 3. Part 1, test (final fits, H = 80)
Ms = fitN({U1,U2},r,pre,5000); H = 80; nm = ["K^h","R",S]; P1 = struct();
for i = runsT
    org = 51:ostride(i):numel(steps{i})-H; no = numel(org); err = zeros(3,H,no); fe = zeros(H,no); pe = fe; cl = fe;
    for j = 1:no
        o = org(j); X = B{i}(:,o+(1:H)); u0 = (B{i}(:,o)-m0)./bs; fe(:,j) = FE{i}(o+(1:H))'; pe(:,j) = max(fe(:,j)-sum(X.^2,1)',0); cl(:,j) = sum((m0-X).^2,1)';
        F = {m0+bs.*rfRoll(Ms,u0,H), m0+bs.*relift(Ms,u0,H,"none",stb), m0+bs.*relift(Ms,u0,H,S,stb)};
        for t = 1:3, err(t,:,j) = sum((F{t}-X).^2,1); end
    end
    P1(i).curve = sqrt((sum(err,3)+sum(pe,2)')./sum(fe,2)'); P1(i).clim = sqrt(sum(cl+pe,2)./sum(fe,2))';
    for t = 1:3
        e = squeeze(err(t,:,:)); P1(i).Q40(t,:) = sqrt((sum(e(1:40,:),1)+sum(pe(1:40,:),1))./sum(fe(1:40,:),1)); P1(i).Q20o(t,:) = sqrt((sum(e(1:20,:),1)+sum(pe(1:20,:),1))./sum(fe(1:20,:),1));
        P1(i).Q20(t) = sqrt(sum(e(1:20,:)+pe(1:20,:),'all')/sum(fe(1:20,:),'all')); P1(i).Q40p(t) = sqrt(sum(e(1:40,:)+pe(1:40,:),'all')/sum(fe(1:40,:),'all'));
        P1(i).blow(t) = sum(any(sqrt((e+pe)./fe) > 1,1)); k = find(P1(i).curve(t,:) >= P1(i).clim,1,'first'); P1(i).hstar(t) = NaN; if ~isempty(k), P1(i).hstar(t) = k; end
        fprintf('run %d (%d origins) %-5s Q20 %.4f  Q40 %.4f  blow-ups %d  useful horizon %g saves  error at h = 20/40/80: %.3f/%.3f/%.3g\n', ...
            i,no,nm(t),P1(i).Q20(t),P1(i).Q40p(t),P1(i).blow(t),P1(i).hstar(t),P1(i).curve(t,[20 40 80]));
    end
    fprintf('  climatology %.3f (%.0f s)\n',P1(i).clim(40),toc);
end
g = [bootGain(P1(3).Q40(3,:),P1(3).Q40(2,:)); bootGain(P1(4).Q40(3,:),P1(4).Q40(2,:))]; g67 = bootGain([P1(6).Q40(3,:) P1(7).Q40(3,:)],[P1(6).Q40(2,:) P1(7).Q40(2,:)]);
if all(g(:,1) < -0.01) && all(g(:,3) < 0), v1 = "helps"; elseif all(g(:,1) > 0.01) && all(g(:,2) > 0), v1 = "hurts"; else, v1 = "tie"; end
c1 = "not confirmed"; if g67(3) < 0, c1 = "confirmed"; end
stable = sum(arrayfun(@(i) P1(i).blow(3),runsT)) == 0; guard = all(arrayfun(@(i) P1(i).Q20(3) <= 1.01*P1(i).Q20(2),[3 4]));
fprintf('%s vs R (Q40): run 3 %+.1f%% [%+.1f, %+.1f], run 4 %+.1f%% [%+.1f, %+.1f] -> %s; runs 6+7 %+.1f%% [%+.1f, %+.1f] -> %s\n',S,100*g',v1,100*g67,c1);
fprintf('stable: %d; guard (Q20 within 1%% of R): %d\n',stable,guard);
adopt = "none"; if stable && guard, adopt = S; end; fprintf('Part 1 decision: adopted stabilizer = %s\n',adopt);
save(fullfile(out,'part1_126.mat'),'P1','hoQ','S','g','g67','v1','c1','stable','guard','adopt','-v7');

%% 4. Part 2: data or features (H = 20)
H = 20; vn = ["full (N=5000)","half data","N=2500","N=10000"]; Mv = cell(1,4);
Mv{1} = Ms; Mv{2} = fitN({U1(:,1:floor(n1/2)),U2(:,1:floor(n2/2))},r,pre,5000); fprintf('half-data fits (%.0f s)\n',toc);
Mv{3} = fitN({U1,U2},r,pre,2500); fprintf('N=2500 fits (%.0f s)\n',toc);
P2 = struct(); OQ = cell(4,7);
for i = runsT
    org = 51:20:numel(steps{i})-H; no = numel(org); err = zeros(4,H,no); fe = zeros(H,no); pe = fe;
    for j = 1:no
        o = org(j); X = B{i}(:,o+(1:H)); u0 = (B{i}(:,o)-m0)./bs; fe(:,j) = FE{i}(o+(1:H))'; pe(:,j) = max(fe(:,j)-sum(X.^2,1)',0);
        for t = 1:3, err(t,:,j) = sum((m0+bs.*relift(Mv{t},u0,H,adopt,stb)-X).^2,1); end
    end
    P2(i).err = err; P2(i).fe = fe; P2(i).pe = pe;
end
clear Mv; Mv10 = fitN({U1,U2},r,pre,10000); fprintf('N=10000 fits (%.0f s)\n',toc);
for i = runsT
    org = 51:20:numel(steps{i})-H; err = P2(i).err; fe = P2(i).fe; pe = P2(i).pe;
    for j = 1:numel(org), o = org(j); X = B{i}(:,o+(1:H)); err(4,:,j) = sum((m0+bs.*relift(Mv10,(B{i}(:,o)-m0)./bs,H,adopt,stb)-X).^2,1); end
    for t = 1:4
        e = squeeze(err(t,:,:)); OQ{t,i} = sqrt((sum(e,1)+sum(pe,1))./sum(fe,1)); P2(i).Q20(t) = sqrt(sum(e+pe,'all')/sum(fe,'all'));
    end
    fprintf('run %d (%d origins) Q20: %s (%.0f s)\n',i,numel(org),strjoin(vn+" "+compose('%.4f',P2(i).Q20),' | '),toc);
end
G2 = zeros(3,3,3);
for t = 2:4
    G2(t-1,1,:) = bootGain(OQ{t,3},OQ{1,3}); G2(t-1,2,:) = bootGain(OQ{t,4},OQ{1,4}); G2(t-1,3,:) = bootGain([OQ{t,6} OQ{t,7}],[OQ{1,6} OQ{1,7}]);
    fprintf('%s vs full (Q20): run 3 %+.1f%% [%+.1f, %+.1f], run 4 %+.1f%% [%+.1f, %+.1f], runs 6+7 %+.1f%% [%+.1f, %+.1f]\n',vn(t),100*reshape(permute(G2(t-1,:,:),[3 2 1]),1,[]));
end
gd = squeeze(G2(1,1:2,:)); gf = squeeze(G2(3,1:2,:));
dl = all(gd(:,1) > 0.02) && all(gd(:,2) > 0); fl = all(gf(:,1) < -0.01) && all(gf(:,3) < 0);
fprintf('Part 2 reading: data-limited = %d; feature-limited = %d\n',dl,fl);
save(fullfile(out,'long_126_results.mat'),'P1','S','g','g67','v1','c1','stable','guard','adopt','P2','OQ','G2','dl','fl','-v7');
fprintf('Code 126 finished (%.0f s).\n',toc);

% =============================================================== Code 126 helpers
function Ms = fitN(segs,r,pre,N)
Ms = cell(1,5); for q = 1:5, rf = rfMake(0.25,N,1:r,pre,q); [G,A] = rfGram(segs,rf); Ms{q} = rfSolve(G,A,1e-6,rf,r); clear G A, end
end
function U = relift(Ms,u0,H,stab,stb)
r = numel(u0); U = zeros(r,H);
for q = 1:numel(Ms)
    u = u0;
    for h = 1:H
        p = Ms{q}.K*[u; rfFeat(u,Ms{q}.rf)]; u = p(1:r);
        switch stab
            case "clip", u = min(max(u,stb.lo),stb.hi);
            case "cap", nr = norm(stb.pre.*u); if nr > stb.cap, u = u*(stb.cap/nr); end
        end
        U(:,h) = U(:,h)+u/numel(Ms);
    end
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
