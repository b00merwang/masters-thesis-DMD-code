% kolmogorov_flow_fig_vorticity_grid.m: still figures of the true vs forecast vorticity (figures only, no scoring).
% Same start, models and forecasts as Code 112 (run 3, index 2011, time 402.2); rows: actual flow and the three forecasters.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'fig_vorticity_v3'); if ~isfolder(out), mkdir(out); end
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
M77 = load(fullfile(root,'long_77','long_77_models.mat'),'m0','bs'); M87 = load(fullfile(root,'long_87','long_87_models.mat'),'Ag');
M98 = load(fullfile(root,'long_98','long_98_models.mat'),'models','R','cf'); M103 = load(fullfile(root,'long_103','long_103_models.mat'),'nets');
D111 = load(fullfile(root,'long_111','figures_111_data.mat'),'oq','origins');
ri = find(L.cfg.ranks == 200); bas = L.bases{ri}; r = bas.r; B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2}; B3 = L.Bs{ri,3}; s3 = L.steps{3};
m0 = M77.m0; bs = M77.bs; H = 60; Hs = 20; dt = 0.2;

%% start: the median-error start of Code 111 (Koopman, 20-step loss)
[~,ord] = sort(D111.oq(6,:)); j0 = ord(round(numel(ord)/2)); o = D111.origins(j0); fprintf('start index %d, time %.1f\n',o,o*dt);
assert(o+H <= size(B3,2),'run 3 too short for the horizon');

%% random features N = 5000 (Code 110 setting), refitted in double precision
U1 = (B1-m0)./bs; U2 = (B2-m0)./bs; RF = cell(1,5); tic;
for q = 1:5, rf = rfMake('fourier',0.25,5000,r,q); [G,A] = rfGram({U1,U2},rf); RF{q} = rfSolveD(G,A,1e-6,rf,r); clear G A; end
pre = bs/sqrt(mean(bs.^2)); RFw = cell(1,5);   % energy-weighted inputs (Code 119 model): cos(W*(pre.*u)+b)
for q = 1:5, rf = rfMake('fourier',0.25,5000,r,q); rf.W = rf.W.*pre'; [G,A] = rfGram({U1,U2},rf); RFw{q} = rfSolveD(G,A,1e-6,rf,r); clear G A; end
fprintf('random-feature fits done (%.0f s)\n',toc);

%% forecasts (POD coefficients)
F = {B3(:,o+(1:H)), ...   % 1: projection of the truth on the 200 POD modes
     forecastConf(M98.models,M98.R,M98.cf,B3(:,o),H), nnForecast(M103.nets,m0,bs,B3(:,o-4:o),H), ...
     m0+bs.*rfForecast(RF,(B3(:,o)-m0)./bs,H), dmdF(M87.Ag,B3(:,o),H), m0+bs.*rfForecast(RFw,(B3(:,o)-m0)./bs,H)};
names = ["actual flow","200 POD modes (best possible)","Koopman, 20-step loss","NN, 20-step loss","random features (5,000)","global DMD","random features, energy-weighted"];
for m = 1:numel(F), fprintf('%-30s finite at all steps: %d\n',names(m+1),all(isfinite(F{m}),'all')); end

%% truth fields and errors
Q = readQ(root,3,s3(o:o+H),dop); e2 = sum(Q(:,2:end).^2,1); vort = @(U) vortField(U,dc.lx,dc.lz);
X = B3(:,o+(1:H)); PE = max(e2-sum(X.^2,1),0);
err = zeros(numel(F),H); for m = 1:numel(F), err(m,:) = sqrt((sum((F{m}-X).^2,1)+PE)./e2); end
sc = @(m) sqrt(sum(sum((F{m}(:,1:Hs)-X(:,1:Hs)).^2,1)+PE(1:Hs))/sum(e2(1:Hs)));
fprintf('20-step score at this start: Koopman %.4f (Code 111: %.4f), NN %.4f (Code 111: %.4f)\n',sc(2),D111.oq(6,j0),sc(3),D111.oq(4,j0));
cl = prctile(abs(vort(reshape(Q(:,1),256,256,2))),99.5,'all');

%% rank-400 model with energy-weighted inputs (Code 118 variant B basis): finer scales in the state
S117 = load(fullfile(root,'long_117','bases_117.mat'),'bases'); bas4 = S117.bases{3}; st = L.steps;
P4 = cell(1,3); for i = 1:3, P4{i} = zeros(bas4.r,numel(st{i})); for c0 = 1:50:numel(st{i}), cols = c0:min(c0+49,numel(st{i})); P4{i}(:,cols) = projectQ(readQ(root,i,st{i}(cols),dop),bas4); end, end
m4 = mean([P4{1} P4{2}],2); s4 = std([P4{1} P4{2}],0,2); pre4 = s4/sqrt(mean(s4.^2)); RF4 = cell(1,5);
for q = 1:5, rf = rfMake('fourier',0.25,5000,bas4.r,q); rf.W = rf.W.*pre4'; [G,A] = rfGram({(P4{1}-m4)./s4,(P4{2}-m4)./s4},rf); RF4{q} = rfSolveD(G,A,1e-6,rf,bas4.r); clear G A; end
F4 = m4+s4.*rfForecast(RF4,(P4{3}(:,o)-m4)./s4,H); X4 = P4{3}(:,o+(1:H)); err4 = sqrt((sum((F4-X4).^2,1)+max(e2-sum(X4.^2,1),0))./e2);
fprintf('rank-400 energy-weighted: error at steps 1/20/40 %.2f / %.2f / %.2f (%.0f s)\n',err4([1 20 40]),toc);

%% grids: rows = actual, 200 modes (perfect forecast), rank 400 weighted, rank 200 weighted, EDMD with NN, snapshot NN
hs = [1 5 10 20 40];
R = {struct('nm',"Actual flow",'F',[],'bas',[],'e',[]), ...
     struct('nm',"Actual flow on 200 POD modes (perfect forecast)",'F',F{1},'bas',bas,'e',err(1,:)), ...
     struct('nm',"Random features, 400 modes (energy-weighted)",'F',F4,'bas',bas4,'e',err4), ...
     struct('nm',"Random features, 200 modes (energy-weighted, best)",'F',F{6},'bas',bas,'e',err(6,:)), ...
     struct('nm',"EDMD with NN",'F',F{2},'bas',bas,'e',err(2,:)), ...
     struct('nm',"Snapshot NN",'F',F{3},'bas',bas,'e',err(3,:))};
for kind = 1:2
    f = figure('Color','w','Position',[50 50 1700 2050],'Visible','off'); try, f.Theme = 'light'; catch, end
    tl = tiledlayout(f,numel(R),numel(hs),'TileSpacing','tight','Padding','compact');
    for i = 1:numel(R)
        for j = 1:numel(hs)
            h = hs(j); ax = nexttile(tl); WT = vort(reshape(Q(:,h+1),256,256,2));
            if i == 1, W = WT; else, W = vort(recon(R{i}.F(:,h),R{i}.bas)); end
            if kind == 2 && i > 1, W = abs(W-WT); end
            imagesc(ax,W'); axis(ax,'image'); set(ax,'YDir','normal','XTick',[],'YTick',[]);
            if kind == 1 || i == 1, clim(ax,[-cl cl]); colormap(ax,redblue()); else, clim(ax,[0 cl]); colormap(ax,flipud(gray)); end
            if i == 1, title(ax,sprintf('%d step%s ahead (t + %.1f)',h,repmat('s',1,h>1),h*dt),'FontWeight','normal','FontSize',14); end
            if j == 1, ylabel(ax,cellstr(split(replace(R{i}.nm,' (','|('),'|')),'FontSize',12); end
            if i > 1, text(ax,8,244,sprintf('error %.2f',R{i}.e(h)),'FontSize',11,'BackgroundColor','w','Margin',1); end
        end
    end
    if kind == 1
        title(tl,sprintf('Kolmogorov flow, run 3, start time %.0f: vorticity of the actual flow and of each forecast',o*dt),'FontSize',15); nm = 'vorticity_true_vs_forecast';
    else
        title(tl,sprintf('Run 3, start time %.0f: top row actual vorticity; other rows |forecast - actual| (darker = larger error)',o*dt),'FontSize',15); nm = 'vorticity_forecast_errors';
    end
    exportgraphics(f,fullfile(out,[nm '.png']),'Resolution',150,'BackgroundColor','white');
    exportgraphics(f,fullfile(out,[nm '.pdf']),'ContentType','image','Resolution',200,'BackgroundColor','white'); close(f);
end
fprintf('figures done\n');

% =============================================================== helpers
function [G,A] = rfGram(segs,rf)
n = size(rf.W,1)+size(rf.W,2); G = zeros(n); A = zeros(n);
for q = 1:numel(segs), U = segs{q}; P = [U; rfFeat(U,rf)]; X = P(:,1:end-1); Y = P(:,2:end); G = G+X*X'; A = A+Y*X'; end
end
function M = rfSolveD(G,A,lam,rf,r)
% as Code 110's rfSolve, but K kept in double precision
M.rf = rf; M.r = r; M.K = A/(G+lam*mean(diag(G))*eye(size(G)));
end
function X = dmdF(A,x,H), X = zeros(numel(x),H); for h = 1:H, x = A*x; X(:,h) = x; end, end
function f = nf(sz)
f = figure('Color','w','Position',[100 100 sz]); try, f.Theme = 'light'; catch, end
set(f,'DefaultAxesColor','w','DefaultAxesXColor','k','DefaultAxesYColor','k','DefaultAxesFontSize',13,'DefaultTextColor','k');
end
function sv(f,out,name)
exportgraphics(f,fullfile(out,[name '.png']),'Resolution',200,'BackgroundColor','white');
exportgraphics(f,fullfile(out,[name '.pdf']),'BackgroundColor','white','ContentType','vector'); close(f);
end
function E = radSpec(q)
Q = reshape(q,256,256,2); E2 = sum(abs(fft2(Q)).^2,3)/256^4; [kx,ky] = ndgrid([0:127 -128:-1]); kr = round(sqrt(kx.^2+ky.^2));
E = accumarray(kr(:)+1,E2(:),[182 1])'; E = E(2:end); E(end+1) = 0; E = E(1:182);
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
function C = projectQ(Q,bas)
F = fft(reshape(Q,256,256,2,[]),[],2)/sqrt(256); C = zeros(bas.r,size(Q,2));
for t = 1:numel(bas.blocks)
    b = bas.blocks{t}; fb = reshape(F(:,b.f,:,:),512,[]);
    if b.real_mode, C(b.rows,:) = b.U'*real(fb); else, c = b.U'*fb; C(b.rows,:) = sqrt(2)*[real(c);imag(c)]; end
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
function Q = readQ(root,i,ts,op)
Q = zeros(2*256*256,numel(ts));
for j = 1:numel(ts)
    s = diablo_restart('read',fullfile(root,sprintf('long_run_%d',i),sprintf('diablo.saved.%07d',ts(j))));
    Q(:,j) = [reshape(diablo_transform('inverse',s.u_hat,op),[],1); reshape(diablo_transform('inverse',s.w_hat,op),[],1)];
end
end
function F = rfFeat(U,rf)
Z = rf.W*U+rf.b;
if strcmp(rf.type,'tanh'), F = tanh(Z); else, F = sqrt(2/size(rf.W,1))*cos(Z); end
end
function rf = rfMake(type,scale,N,r,seed)
rng(seed); rf.type = type; rf.W = scale*randn(N,r)/sqrt(r);
if strcmp(type,'tanh'), rf.b = scale*randn(N,1); else, rf.b = 2*pi*rand(N,1); end
end
function M = rfFit(segs,rf)
% K = Psi_Y Psi_X^+ (DMD least squares on the lifted data), segments kept separate
PX = []; PY = [];
for q = 1:numel(segs), U = segs{q}; P = [U; rfFeat(U,rf)]; PX = [PX P(:,1:end-1)]; PY = [PY P(:,2:end)]; end %#ok<AGROW>
M.rf = rf; M.K = PY*pinv(PX); M.r = size(segs{1},1);
end
function U = rfForecast(Ms,u,H)
U = zeros(numel(u),H); ps = cellfun(@(m) [u; rfFeat(u,m.rf)],Ms,'UniformOutput',false);
for h = 1:H
    v = 0; for s = 1:numel(Ms), ps{s} = Ms{s}.K*ps{s}; v = v+ps{s}(1:Ms{s}.r); end
    U(:,h) = v/numel(Ms);
end
end
function U = learnedForecast(models,u,H)
U = zeros(numel(u),H); ps = cellfun(@(m) [u; double(extractdata(forward(m.net,dlarray(u,"CB"))))],models,'UniformOutput',false);
for h = 1:H
    v = 0; for s = 1:numel(models), ps{s} = models{s}.K*ps{s}; v = v+ps{s}(1:models{s}.r); end
    U(:,h) = v/numel(models);
end
end
function X = nnForecast(nets,m0,bs,Bw,H)
Uw = (Bw-m0)./bs; X = zeros(size(Bw,1),H);
for h = 1:H, u = Uw(:,end)+ensembleOut(nets,lagVec(Uw)); Uw = [Uw(:,2:end) u]; X(:,h) = m0+bs.*u; end
end
function P = liftC(net,X,c)
F = double(extractdata(forward(net,dlarray(X,"CB"))));
if c, P = [X; ones(1,size(X,2)); F]; else, P = [X; F]; end
end
function Xh = forecastConf(models,R,cf,Bw,H)
s0 = lagVec(R.enc(Bw)); U = 0;
for q = 1:numel(models)
    c = isfield(models{q},'const') && models{q}.const; p = liftC(models{q}.net,s0,c); Uq = zeros(R.nu,H);
    for h = 1:H, p = models{q}.K*p; Uq(:,h) = p(1:R.nu); end
    U = U+Uq/numel(models);
end
Xh = R.dec(U);
end
function v = ensembleOut(nets,x)
v = 0; dx = dlarray(x,"CB");
for s = 1:numel(nets), v = v+double(extractdata(forward(nets{s},dx))); end
v = v/numel(nets);
end
function v = lagVec(Uw), v = reshape(fliplr(Uw),[],1); end

