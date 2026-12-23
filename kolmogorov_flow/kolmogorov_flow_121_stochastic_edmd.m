% Code 121: stochastic random-feature EDMD with residual-noise ensembles (PROTOCOL_121_stochastic_edmd.md).
% Base model: rank 200, energy-weighted inputs (Code 119, 200B). No network is trained; nothing is tuned.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_121'); if ~isfolder(out), mkdir(out); end
assert(~isfile(fullfile(out,'long_121_results.mat')),'Code 121 has already been run.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg'); ri = find(L.cfg.ranks == 200); bas = L.bases{ri}; r = bas.r;
steps = L.steps(1:4);
for ir = [6 7], dd = dir(fullfile(root,sprintf('long_run_%d',ir),'diablo.saved.*')); st = sort(cellfun(@(x) str2double(x(end-6:end)),{dd.name})); steps{ir} = st(251:end); end
runsT = [3 4 6 7]; cfg.w = 50; cfg.hz = [1 5 10 20]; cfg.M = 20; H = 20; batch = 50; tic;

%% 1. Data: runs 1-2 stored; runs 3, 4, 6, 7 projected with field energies
B = cell(7,1); FE = cell(7,1); B{1} = L.Bs{ri,1}; B{2} = L.Bs{ri,2};
for i = runsT
    n = numel(steps{i}); B{i} = zeros(r,n); FE{i} = zeros(1,n);
    for first = 1:batch:n
        cols = first:min(first+batch-1,n); Q = readQ(root,i,steps{i}(cols),dop); FE{i}(cols) = sum(Q.^2,1); B{i}(:,cols) = projectQ(Q,bas);
    end
end
d3 = max(abs(B{3}-L.Bs{ri,3}),[],'all'); fprintf('run 3 projection vs stored: %.1e (%.0f s)\n',d3,toc); assert(d3 < 1e-8);

%% 2. Fits (200B) and one-step residual pools
B1 = B{1}; B2 = B{2}; m0 = mean([B1 B2],2); bs = std([B1 B2],0,2); xbar = m0; pre = bs/sqrt(mean(bs.^2));
U1 = (B1-m0)./bs; U2 = (B2-m0)./bs; Ms = cell(1,5); E = cell(1,5);
for q = 1:5
    rf = rfMake(0.25,5000,1:r,pre,q); [G,A] = rfGram({U1,U2},rf); Ms{q} = rfSolve(G,A,1e-6,rf,r); clear G A
    res = [];
    for U = {U1,U2}, P = [U{1}; rfFeat(U{1},rf)]; res = [res, U{1}(:,2:end)-Ms{q}.K(1:r,:)*P(:,1:end-1)]; end %#ok<AGROW>
    E{q} = res;
end
fprintf('fits and residual pools done; residual rms (standardized) %.3f (%.0f s)\n',sqrt(mean(E{1}.^2,'all')),toc);
lift = @(q,u) [u; rfFeat(u,Ms{q}.rf)];

%% 3. Scores
res = struct();
for i = runsT
    org = cfg.w+1:20:numel(steps{i})-H; no = numel(org);
    errD = zeros(H,no); errR = errD; errS = errD; fe = errD; pe = errD; ESd = zeros(1,no); ESs = ESd; sp2 = ESd; sk2 = ESd; dS = ESd; dD = ESd; dT = ESd;
    for j = 1:no
        o = org(j); X = B{i}(:,o+(1:H)); u0 = (B{i}(:,o)-m0)./bs; y = X(:,end); rng(1000*i+j);
        XD = m0+bs.*rfRoll(Ms,u0,H);
        UR = 0; for q = 1:5, u = u0; Uq = zeros(r,H); for h = 1:H, p = Ms{q}.K*lift(q,u); u = p(1:r); Uq(:,h) = u; end, UR = UR+Uq/5; end
        XR = m0+bs.*UR;
        XS = zeros(r,H,cfg.M);
        for m = 1:cfg.M
            q = 1+mod(m-1,5); u = u0;
            for h = 1:H, p = Ms{q}.K*lift(q,u); u = p(1:r)+E{q}(:,randi(size(E{q},2))); XS(:,h,m) = m0+bs.*u; end
        end
        XSm = mean(XS,3);
        fe(:,j) = FE{i}(o+(1:H))'; pe(:,j) = max(fe(:,j)-sum(X.^2,1)',0);
        errD(:,j) = sum((XD-X).^2,1)'; errR(:,j) = sum((XR-X).^2,1)'; errS(:,j) = sum((XSm-X).^2,1)';
        Y = squeeze(XS(:,end,:)); sq = sum(Y.^2,1); Dm = sqrt(max(sq'+sq-2*(Y'*Y),0)); ESs(j) = mean(vecnorm(Y-y)) - 0.5*mean(Dm,'all'); ESd(j) = norm(XD(:,end)-y);
        sp2(j) = mean(sum((Y-XSm(:,end)).^2,1)); sk2(j) = sum((XSm(:,end)-y).^2);
        dS(j) = mean(vecnorm(Y-xbar)); dD(j) = norm(XD(:,end)-xbar); dT(j) = norm(y-xbar);
    end
    Qf = @(err) arrayfun(@(hh) sqrt(sum(err(1:hh,:)+pe(1:hh,:),'all')/sum(fe(1:hh,:),'all')),cfg.hz);
    res(i).no = no; res(i).Q = [Qf(errD); Qf(errR); Qf(errS)]; res(i).ESs = ESs; res(i).ESd = ESd;
    res(i).ESrel = [sum(ESd) sum(ESs)]/sum(dT); res(i).spreadSkill = sqrt(sum(sp2)/sum(sk2)); res(i).realism = [sum(dS) sum(dD)]/sum(dT);
    fprintf('run %d (%d origins): Q20 D %.4f | R %.4f | S-mean %.4f; ES/|y| D %.4f S %.4f; spread/skill %.2f; distance from mean (truth = 1): S members %.2f, D %.2f (%.0f s)\n', ...
        i,no,res(i).Q(1,end),res(i).Q(2,end),res(i).Q(3,end),res(i).ESrel,res(i).spreadSkill,res(i).realism,toc);
end
fprintf('control: D Q20 %.4f / %.4f vs Code 119 0.3878 / 0.4494\n',res(3).Q(1,end),res(4).Q(1,end));

%% 4. Decision
g = [bootGain(res(3).ESs,res(3).ESd); bootGain(res(4).ESs,res(4).ESd)];
if all(g(:,1) < -0.01) && all(g(:,3) < 0), verdict = "stochastic ensemble is the better probabilistic forecast";
elseif all(g(:,1) > 0.01) && all(g(:,2) > 0), verdict = "stochastic ensemble is worse"; else, verdict = "tie"; end
g67 = bootGain([res(6).ESs res(7).ESs],[res(6).ESd res(7).ESd]);
fprintf('\nEnergy score S vs D: run 3 %+.1f%% [%+.1f, %+.1f], run 4 %+.1f%% [%+.1f, %+.1f]; runs 6+7 pooled %+.1f%% [%+.1f, %+.1f]\nDecision: %s\n',100*g',100*g67,verdict);
for i = runsT
    tbl = addvars(array2table(res(i).Q,'VariableNames',"Q_"+cfg.hz),["D (deterministic, K^h)";"R (deterministic, re-lifted)";"S (stochastic, ensemble mean)"],'Before',1,'NewVariableNames','forecast');
    writetable(tbl,fullfile(out,sprintf('run%d_table.csv',i)));
end
save(fullfile(out,'long_121_results.mat'),'res','g','g67','verdict','cfg','-v7');

%% 5. Figure
o0 = 2011; Hf = 40; Qv = readQ(root,3,steps{3}(o0:o0+Hf),dop); vort = @(U) vortField(U,dc.lx,dc.lz); cl = prctile(abs(vort(reshape(Qv(:,1),256,256,2))),99.5,'all');
u0 = (B{3}(:,o0)-m0)./bs; rng(7); XS = zeros(r,Hf,cfg.M);
for m = 1:cfg.M, q = 1+mod(m-1,5); u = u0; for h = 1:Hf, p = Ms{q}.K*lift(q,u); u = p(1:r)+E{q}(:,randi(size(E{q},2))); XS(:,h,m) = m0+bs.*u; end, end
XD = m0+bs.*rfRoll(Ms,u0,Hf); e2 = sum(Qv(:,2:end).^2,1); Xt = B{3}(:,o0+(1:Hf)); pe = max(e2-sum(Xt.^2,1),0);
er = @(X) sqrt((sum((X-Xt).^2,1)+pe)./e2);
R = {struct('nm',"Actual flow",'F',[]), struct('nm',"Stochastic member 1",'F',XS(:,:,1)), struct('nm',"Stochastic member 2",'F',XS(:,:,2)), ...
     struct('nm',"Stochastic member 3",'F',XS(:,:,3)), struct('nm',"Stochastic ensemble mean (20 members)",'F',mean(XS,3)), struct('nm',"Deterministic (best model)",'F',XD)};
hs = [1 5 10 20 40];
f = figure('Color','w','Position',[50 50 1700 2050],'Visible','off'); try, f.Theme = 'light'; catch, end
tl = tiledlayout(f,numel(R),numel(hs),'TileSpacing','tight','Padding','compact');
for ii = 1:numel(R)
    for jj = 1:numel(hs)
        h = hs(jj); ax = nexttile(tl);
        if ii == 1, W = vort(reshape(Qv(:,h+1),256,256,2)); else, W = vort(recon(R{ii}.F(:,h),bas)); ee = er(R{ii}.F); end
        imagesc(ax,W'); axis(ax,'image'); set(ax,'YDir','normal','XTick',[],'YTick',[]); clim(ax,[-cl cl]); colormap(ax,redblue());
        if ii == 1, title(ax,sprintf('%d step%s ahead (t + %.1f)',h,repmat('s',1,h>1),0.2*h),'FontWeight','normal','FontSize',14); end
        if jj == 1, ylabel(ax,cellstr(split(replace(R{ii}.nm,' (','|('),'|')),'FontSize',12); end
        if ii > 1, text(ax,8,244,sprintf('error %.2f',ee(h)),'FontSize',11,'BackgroundColor','w','Margin',1); end
    end
end
title(tl,'Run 3, start time 402: stochastic random-feature EDMD (rank 200, energy-weighted) vs the deterministic forecast','FontSize',15);
exportgraphics(f,fullfile(out,'vorticity_stochastic.png'),'Resolution',150,'BackgroundColor','white');
exportgraphics(f,fullfile(out,'vorticity_stochastic.pdf'),'ContentType','image','Resolution',200,'BackgroundColor','white'); close(f);
fprintf('Code 121 finished (%.0f s).\n',toc);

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
function W = vortField(U,lx,lz)
% spectral vorticity on the periodic grid; U(:,:,1) = u, U(:,:,2) = w; arrays are nx x nz (diablo_transform): dim 1 = x, dim 2 = z
n1 = size(U,1); n2 = size(U,2); kx = 2*pi/lx*[0:n1/2-1 -n1/2:-1]'; kz = 2*pi/lz*[0:n2/2-1 -n2/2:-1];
dudz = real(ifft(1i*kz.*fft(U(:,:,1),[],2),[],2)); dwdx = real(ifft(1i*kx.*fft(U(:,:,2),[],1),[],1)); W = dwdx-dudz;   % omega = w_x - u_z, as defined in the thesis (fixed 2026-12-10; was u_z - w_x)
end
function c = redblue()
n = 128; a = linspace(0,1,n)'; c = [[a a ones(n,1)]; [ones(n,1) flipud(a) flipud(a)]];
end

% =============================================================== helpers
function Qr = recon(x,bas)
F = zeros(256,256,2);
for t = 1:numel(bas.blocks)
    b = bas.blocks{t}; xb = x(b.rows); k = size(b.U,2);
    if b.real_mode, v = b.U*xb; else, v = b.U*((xb(1:k)+1i*xb(k+1:end))/sqrt(2)); end
    F(:,b.f,:) = reshape(v,256,1,2);
end
Qr = ifft(F*sqrt(256),[],2,'symmetric');
end
