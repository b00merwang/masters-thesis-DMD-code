% Code 116: stride ("jump") fits for random-feature EDMD and EDMD with NN (PROTOCOL_116_stride.md).
% No network is trained: random features are refitted, EDMD with NN keeps the Code 98 networks and refits K only.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_116'); if ~isfolder(out), mkdir(out); end
assert(~isfile(fullfile(out,'long_116_results.mat')),'Code 116 has already been run.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
M77 = load(fullfile(root,'long_77','long_77_models.mat'),'m0','bs'); M98 = load(fullfile(root,'long_98','long_98_models.mat'),'models','R','cf');
cf = M98.cf; assert(cf.multistep == 1 && cf.dmd == 0 && cf.const == 0 && cf.d == 1,'Unexpected Code 98 configuration.');
cfg.S = [1 2 4 5]; cfg.hz = [4 5 10 20]; cfg.holdout = 1000; cfg.w = 50; cfg.dt = 0.2; cfg.seeds = 1:5; cfg.selSeeds = 1:2; H = 20;
ri = find(L.cfg.ranks == 200); bas = L.bases{ri}; r = bas.r; B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2}; B3 = L.Bs{ri,3};
m0 = M77.m0; bs = M77.bs; n2 = size(B2,2); U1 = (B1-m0)./bs; U2 = (B2-m0)./bs; nS = numel(cfg.S); tic;

%% 0. Test data: states at the origins and truth at h in hz (runs 3 and 4), with field energies
T = struct();
for k = 1:2
    ir = k+2; s = L.steps{ir}; org = cfg.w+1:20:numel(s)-H; no = numel(org); T(k).run = ir; T(k).org = org;
    T(k).X0 = zeros(r,no); T(k).X = zeros(r,no,numel(cfg.hz)); T(k).FE = zeros(numel(cfg.hz),no); T(k).PE = T(k).FE; T(k).PERS = T(k).FE;
    for j = 1:no
        o = org(j); Q = readQ(root,ir,s([o o+cfg.hz]),dop); C = projectQ(Q,bas); e = sum(Q.^2,1);
        T(k).X0(:,j) = C(:,1); T(k).X(:,j,:) = reshape(C(:,2:end),r,1,[]);
        T(k).FE(:,j) = e(2:end); T(k).PE(:,j) = max(e(2:end)-sum(C(:,2:end).^2,1),0); T(k).PERS(:,j) = sum((Q(:,2:end)-Q(:,1)).^2,1);
    end
    if ir == 3, d3 = max(abs(T(k).X0-B3(:,org)),[],'all')/max(abs(B3),[],'all'); fprintf('run 3 projection check vs stored B3: %.1e\n',d3); assert(d3 < 1e-8); end
    fprintf('test data run %d: %d origins (%.0f s)\n',ir,no,toc);
end

%% 1. EDMD with NN: lifted training data from the saved networks (no training)
nets = cellfun(@(m) m.net,M98.models,'UniformOutput',false); R = M98.R; nu = R.nu;
lift = @(q,B) [R.enc(B); double(extractdata(forward(nets{q},dlarray(R.enc(B),"CB"))))];
P1 = cellfun(@(q) lift(q,B1),num2cell(1:5),'UniformOutput',false); P2 = cellfun(@(q) lift(q,B2),num2cell(1:5),'UniformOutput',false);
KN = cell(nS,5); KNsel = cell(nS,5);
for is = 1:nS
    s = cfg.S(is);
    for q = 1:5
        KN{is,q} = strideFit({P1{q},P2{q}},s);
        KNsel{is,q} = strideFit({P1{q},P2{q}(:,1:n2-cfg.holdout)},s);
    end
end
ctrl = max(cellfun(@(a,b) norm(a-b,'fro')/norm(b,'fro'),KN(1,:),cellfun(@(m) m.K,M98.models','UniformOutput',false)));
fprintf('EDMD with NN, s = 1 refit vs Code 98 K: max relative difference %.1e\n',ctrl);
nnFc = @(is,Kset,B,nstep) R.dec(nnRoll(Kset(is,:),nets,R,B,nstep));

%% 2. Hold-out selection
hoOrig = (n2-cfg.holdout+1):20:(n2-H); ratio = zeros(2,nS);
for is = 1:nS
    s = cfg.S(is); ns = H/s;
    Ms = cell(1,numel(cfg.selSeeds));
    for q = 1:numel(cfg.selSeeds)
        rf = rfMake('fourier',0.25,5000,r,cfg.selSeeds(q)); [G,A] = rfGramS({U1,U2(:,1:n2-cfg.holdout)},rf,s); Ms{q} = rfSolve(G,A,1e-6,rf,r);
    end
    clear G A
    e = zeros(2,1); p = 0;
    for o = hoOrig
        x = B2(:,o+H); Xr = m0+bs.*rfRoll(Ms,(B2(:,o)-m0)./bs,ns); Xn = nnFc(is,KNsel,B2(:,o),ns);
        e(1) = e(1)+sum((Xr(:,end)-x).^2); e(2) = e(2)+sum((Xn(:,end)-x).^2); p = p+sum((B2(:,o)-x).^2);
    end
    ratio(:,is) = sqrt(e/p); fprintf('hold-out s = %d: random features %.4f, EDMD with NN %.4f (%.0f s)\n',s,ratio(1,is),ratio(2,is),toc);
end
chosen = zeros(2,1);
for m = 1:2
    [~,b] = min(ratio(m,:)); c = find(ratio(m,:) <= ratio(m,b)*1.01,1,'first'); chosen(m) = cfg.S(c);
end
fprintf('chosen stride: random features s = %d, EDMD with NN s = %d\n',chosen);
save(fullfile(out,'selection_116.mat'),'ratio','chosen','cfg','-v7');

%% 3. Final fits and test scores (runs 3 and 4), all strides; spectra
mn = ["Random features","EDMD with NN"]; E = nan(2,nS,numel(cfg.hz),2); EO = cell(2,nS,2); spec = struct(); hz = cfg.hz;
for is = 1:nS
    s = cfg.S(is); ns = H/s; Ms = cell(1,5);
    for q = 1:5, rf = rfMake('fourier',0.25,5000,r,q); [G,A] = rfGramS({U1,U2},rf,s); Ms{q} = rfSolve(G,A,1e-6,rf,r); end
    clear G A
    for k = 1:2
        no = numel(T(k).org); err = zeros(2,numel(hz),no);
        for j = 1:no
            Fr = m0+bs.*rfRoll(Ms,(T(k).X0(:,j)-m0)./bs,ns); Fn = nnFc(is,KN,T(k).X0(:,j),ns);
            for ih = 1:numel(hz)
                if mod(hz(ih),s), err(:,ih,j) = NaN; continue; end
                x = T(k).X(:,j,ih); err(1,ih,j) = sum((Fr(:,hz(ih)/s)-x).^2); err(2,ih,j) = sum((Fn(:,hz(ih)/s)-x).^2);
            end
        end
        for m = 1:2
            for ih = 1:numel(hz), E(m,is,ih,k) = sqrt(sum(squeeze(err(m,ih,:))'+T(k).PE(ih,:))/sum(T(k).FE(ih,:))); end
            EO{m,is,k} = sqrt((squeeze(err(m,end,:))'+T(k).PE(end,:))./T(k).FE(end,:));
        end
    end
    % spectra: EDMD with NN all seeds; random features seed 1 (double precision for the eigenvalues)
    for q = 1:5, lam = eig(KN{is,q}); spec(is).nn{q} = log(lam)/(s*cfg.dt); spec(is).gapNN(q) = norm(KN{is,q}-KN{1,q}^s,'fro')/norm(KN{is,q},'fro'); end
    K = double(Ms{1}.K); lam = eig(K); spec(is).rf = log(lam)/(s*cfg.dt);
    if is == 1, K1 = K; spec(is).gapRF = 0; else, spec(is).gapRF = norm(K-K1^s,'fro')/norm(K,'fro'); end
    fprintf('s = %d done: E20 run 3 RF %.4f NN %.4f | run 4 RF %.4f NN %.4f | gap RF %.3f NN %.3f (%.0f s)\n',s, ...
        E(1,is,end,1),E(2,is,end,1),E(1,is,end,2),E(2,is,end,2),spec(is).gapRF,mean(spec(is).gapNN),toc);
    clear Ms K
end
Epers = zeros(numel(hz),2); for k = 1:2, Epers(:,k) = sqrt(sum(T(k).PERS,2)./sum(T(k).FE,2)); end

%% 4. Decision per model: chosen stride vs s = 1 on E_20
res = struct();
for m = 1:2
    ic = find(cfg.S == chosen(m)); g = zeros(2,3);
    for k = 1:2, g(k,:) = bootGain(EO{m,ic,k},EO{m,1,k}); end
    if chosen(m) == 1, v = "no stride chosen (hold-out prefers s = 1)";
    elseif all(g(:,1) < -0.01) && all(g(:,3) < 0), v = sprintf("stride %d helps",chosen(m));
    elseif all(g(:,1) > 0.01) && all(g(:,2) > 0), v = sprintf("stride %d hurts",chosen(m));
    else, v = sprintf("tie: stride %d matches s = 1",chosen(m)); end
    res(m).model = mn(m); res(m).chosen = chosen(m); res(m).gain = g; res(m).verdict = v;
    % description: every stride vs s = 1
    for is = 2:nS, for k = 1:2, res(m).allGain(is,k,:) = bootGain(EO{m,is,k},EO{m,1,k}); end, end
    fprintf('\n%s: %s', mn(m), v); if chosen(m) > 1, fprintf(' (run 3 %+.1f%% [%+.1f, %+.1f]; run 4 %+.1f%% [%+.1f, %+.1f])',100*g'); end
end
fprintf('\n');
for k = 1:2
    rows = []; nmr = strings(0);
    for m = 1:2, for is = 1:nS, rows(end+1,:) = squeeze(E(m,is,:,k))'; nmr(end+1) = sprintf('%s, s = %d',mn(m),cfg.S(is)); end, end %#ok<SAGROW>
    rows(end+1,:) = Epers(:,k)'; nmr(end+1) = "Persistence";
    tbl = addvars(array2table(rows,'VariableNames',"E_"+hz),nmr','Before',1,'NewVariableNames','forecast');
    fprintf('\nRun %d (%d origins): field error at exactly h steps (NaN: h not a multiple of s)\n',T(k).run,numel(T(k).org)); disp(tbl);
    writetable(tbl,fullfile(out,sprintf('run%d_table.csv',T(k).run)));
end

%% 5. Spectrum figure (description only)
col = {[37 125 224]/255,[244 114 48]/255,[0 184 148]/255,[120 80 200]/255}; f = figure('Color','w','Position',[50 50 1300 520]); try, theme(f,'light'); catch, end
tl = tiledlayout(f,1,2,'TileSpacing','compact');
for p = 1:2
    ax = nexttile(tl); hold(ax,'on');
    for is = 1:nS
        if p == 1, w = spec(is).rf; ttl = 'Random features (seed 1)'; else, w = spec(is).nn{1}; ttl = 'EDMD with NN (seed 1)'; end
        w = w(isfinite(w)); scatter(ax,real(w),imag(w),10,col{is},'filled','MarkerFaceAlpha',0.6,'DisplayName',sprintf('s = %d',cfg.S(is)));
    end
    xline(ax,0,':'); xlabel(ax,'growth rate Re \omega'); ylabel(ax,'frequency Im \omega'); title(ax,ttl,'FontWeight','normal'); box(ax,'off'); grid(ax,'on');
    xlim(ax,[-6 0.5]);
end
legend(ax,'Location','eastoutside','Box','off'); title(tl,'Continuous-time eigenvalues \omega = log(\lambda)/(s\Deltat) of K_s for each stride s','FontSize',12);
exportgraphics(f,fullfile(out,'stride_spectra.png'),'Resolution',200); exportgraphics(f,fullfile(out,'stride_spectra.pdf'),'ContentType','image','Resolution',200);
save(fullfile(out,'long_116_results.mat'),'E','EO','Epers','ratio','chosen','res','spec','cfg','ctrl','-v7');
fprintf('Code 116 finished (%.0f s).\n',toc);

% =============================================================== helpers
function K = strideFit(segs,s)
X = []; Y = []; for q = 1:numel(segs), P = segs{q}; X = [X P(:,1:end-s)]; Y = [Y P(:,1+s:end)]; end %#ok<AGROW>
K = Y*pinv(X);
end

function U = nnRoll(Ks,nets,R,B,nstep)
U = 0; u0 = R.enc(B);
for q = 1:numel(Ks)
    p = [u0; double(extractdata(forward(nets{q},dlarray(u0,"CB"))))]; Uq = zeros(R.nu,nstep);
    for h = 1:nstep, p = Ks{q}*p; Uq(:,h) = p(1:R.nu); end
    U = U+Uq/numel(Ks);
end
end

function F = rfFeat(U,rf), F = sqrt(2/size(rf.W,1))*cos(rf.W*U+rf.b); end

function rf = rfMake(type,scale,N,r,seed)
rng(seed); rf.type = type; rf.W = scale*randn(N,r)/sqrt(r); rf.b = 2*pi*rand(N,1);
end

function [G,A] = rfGramS(segs,rf,s)
n = size(rf.W,1)+size(rf.W,2); G = zeros(n); A = zeros(n);
for q = 1:numel(segs), P = [segs{q}; rfFeat(segs{q},rf)]; X = P(:,1:end-s); Y = P(:,1+s:end); G = G+X*X'; A = A+Y*X'; end
end

function M = rfSolve(G,A,lam,rf,r), M.rf = rf; M.r = r; M.K = single(A/(G+lam*mean(diag(G))*eye(size(G)))); end

function U = rfRoll(Ms,u,nstep)
U = zeros(numel(u),nstep); ps = cellfun(@(m) [u; rfFeat(u,m.rf)],Ms,'UniformOutput',false);
for h = 1:nstep
    v = 0; for q = 1:numel(Ms), ps{q} = double(Ms{q}.K*single(ps{q})); v = v+ps{q}(1:Ms{q}.r); end
    U(:,h) = v/numel(Ms);
end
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
