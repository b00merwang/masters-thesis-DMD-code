% Code 131: data-scaling curve for Code 129's final random-feature model (PROTOCOL_131_132_followups.md).
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc); out = fullfile(root,'long_131'); if ~isfolder(out), mkdir(out); end
assert(~isfile(fullfile(out,'long_131_results.mat')),'Code 131 has already been run.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','cfg','steps'); ri = find(L.cfg.ranks == 200); bas = L.bases{ri}; r = bas.r;
M129 = load(fullfile(root,'long_129','models_129.mat'),'lamF','kR'); rules = {"K^h",0,false; "clipped reprojection",1,true; "relaxed beta = 0.1",0.1,false};
rl = rules(M129.kR,:); st = @(i) stepsOf(root,i); H = 40; batch = 50; N = 10000; fr = [0.25 0.5 0.75 1]; tic;
fprintf('final model: ridge %g, rule %s\n',M129.lamF,rl{1});
B = cell(11,1); B{1} = L.Bs{ri,1}; B{2} = L.Bs{ri,2}; TD = struct();
for i = [10 11 3 4 8 9]
    s = st(i); if i == 3 || i == 4, s = stepsDev(root,L,i); end
    n = numel(s); X = zeros(r,n); fe = zeros(1,n);
    for f = 1:batch:n, c = f:min(f+batch-1,n); Q = readQ(root,i,s(c),dop); fe(c) = sum(Q.^2,1); X(:,c) = projectQ(Q,bas); end
    if i >= 10, B{i} = X; else, TD(i).B = X; TD(i).FE = fe; TD(i).org = 51:20:n-H; end
end
segF = {B{1},B{2},B{10},B{11}}; [mF,sF,pF] = stats(segF); stF = bounds(segF,mF,sF); fprintf('data ready (%.0f s)\n',toc);
OQ = cell(numel(fr),9); Q20 = OQ;
for a = 1:numel(fr)
    seg = cellfun(@(x) (x(:,1:round(fr(a)*size(x,2)))-mF)./sF,segF,'UniformOutput',false); Y = cell(1,9); for i = [3 4 8 9], Y{i} = 0; end
    for q = 1:5
        rf = rfMake(0.25,N,1:r,pF,q); [G,Am] = rfGram(seg,rf); M = rfSolve(G,Am,M129.lamF,rf,r); clear G Am
        for i = [3 4 8 9], Y{i} = Y{i}+rfBatch(M,(TD(i).B(:,TD(i).org)-mF)./sF,H,rl{2},rl{3},stF)/5; end
        clear M
    end
    for i = [3 4 8 9]
        no = numel(TD(i).org); e = zeros(H,no); fe = e; pe = e;
        for j = 1:no, o = TD(i).org(j); X = TD(i).B(:,o+(1:H)); e(:,j) = sum((mF+sF.*Y{i}(:,:,j)-X).^2,1)'; fe(:,j) = TD(i).FE(o+(1:H))'; pe(:,j) = max(fe(:,j)-sum(X.^2,1)',0); end
        OQ{a,i} = sqrt((sum(e,1)+sum(pe,1))./sum(fe,1)); Q20{a,i} = sqrt((sum(e(1:20,:),1)+sum(pe(1:20,:),1))./sum(fe(1:20,:),1));
    end
    fprintf('%3.0f%% of the training data (%d saves): Q40 runs 8+9 %.4f, runs 3+4 %.4f | Q20 runs 8+9 %.4f (%.0f s)\n',100*fr(a), ...
        sum(cellfun(@(x) size(x,2),seg)),sqrt(mean([OQ{a,8} OQ{a,9}].^2)),sqrt(mean([OQ{a,3} OQ{a,4}].^2)),sqrt(mean([Q20{a,8} Q20{a,9}].^2)),toc);
end
for a = 1:3
    g = bootGain([OQ{a,8} OQ{a,9}],[OQ{4,8} OQ{4,9}]); gd = bootGain([OQ{a,3} OQ{a,4}],[OQ{4,3} OQ{4,4}]);
    fprintf('%3.0f%% vs 100%% (Q40): runs 8+9 %+.1f%% [%+.1f, %+.1f]; runs 3+4 %+.1f%% [%+.1f, %+.1f]\n',100*fr(a),100*g,100*gd);
    if a == 3, v = "saturating"; if g(1) > 0.01 && g(2) > 0, v = "still data-limited"; end, fprintf('Reading: %s\n',v); end
end
save(fullfile(out,'long_131_results.mat'),'OQ','Q20','fr','-v7'); fprintf('Code 131 finished (%.0f s).\n',toc);

function s = stepsDev(root,L,i), s = L.steps{i}; end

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

