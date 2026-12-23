% Code 111b: replot of the vorticity figures (sign fixed to omega = w_x - u_z) and the ablation label; Code 111 for the Kolmogorov forecasting results (descriptive, no decision rule; PROTOCOL_111_figures.md).
% Run 3 only (validation). No training; random-feature model refitted exactly as Code 109 (N = 2000, tanh, scale 0.5).
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_111'); if ~isfolder(out), mkdir(out); end
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
M77 = load(fullfile(root,'long_77','long_77_models.mat'),'final','cfg','m0','bs'); M87 = load(fullfile(root,'long_87','long_87_models.mat'),'Ag');
M90 = load(fullfile(root,'long_90','long_90_models.mat'),'models','curves'); M98 = load(fullfile(root,'long_98','long_98_models.mat'),'models','R','cf');
M103 = load(fullfile(root,'long_103','long_103_models.mat'),'nets','hist');
ri = find(L.cfg.ranks == 200); bas = L.bases{ri}; r = bas.r; B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2}; B3 = L.Bs{ri,3}; s3 = L.steps{3};
m0 = M77.m0; bs = M77.bs; Ag = M87.Ag; nets1 = M77.final{M77.cfg.ds == 5}; H = 20; dt = 0.2;
% RF not needed here
% RF = arrayfun(@(sd) rfFit({(B1-m0)./bs,(B2-m0)./bs},rfMake('tanh',0.5,2000,r,sd)),1:5,'UniformOutput',false);
names = ["Persistence","Global DMD","NN, one-step loss","NN, 20-step loss","Koopman, one-step loss","Koopman, 20-step loss","Random features (2,000)"];
cols = [0.45 0.45 0.45; 0.15 0.40 0.70; 0.55 0.75 0.45; 0.30 0.60 0.25; 0.95 0.62 0.35; 0.80 0.33 0.10; 0.50 0.30 0.65];
sty = {'--','-',':','-',':','-','-.'}; nm = numel(names);
fcs = {@(o) repmat(B3(:,o),1,H), @(o) dmdF(Ag,B3(:,o),H), @(o) nnForecast(nets1,m0,bs,B3(:,o-4:o),H), @(o) nnForecast(M103.nets,m0,bs,B3(:,o-4:o),H), ...
       @(o) m0+bs.*learnedForecast(M90.models,(B3(:,o)-m0)./bs,H), @(o) forecastConf(M98.models,M98.R,M98.cf,B3(:,o),H), @(o) []};

%% start used by Code 111 (median-error start, Koopman 20-step)
D = load(fullfile(out,'figures_111_data.mat'),'oq','origins'); [~,ord] = sort(D.oq(6,:)); o = D.origins(ord(round(numel(ord)/2)));
Q = readQ(root,3,s3(o:o+H),dop); Fk = fcs{6}(o); Fn = fcs{4}(o); hs = [1 10 20];
%% F10 vorticity snapshots: truth vs forecasts, same start as F4 (dim 1 = x, dim 2 = z; shown with x horizontal)
vort = @(U) vortField(U,dc.lx,dc.lz); f = nf([1500 900]); tl = tiledlayout(f,3,5,'TileSpacing','compact','Padding','compact');
for c = 1:3
    h = hs(c); T = vort(reshape(Q(:,h+1),256,256,2)); K = vort(recon(Fk(:,h),bas)); N = vort(recon(Fn(:,h),bas)); cl = prctile(abs(T(:)),99.5);
    panels = {T,K,N,abs(K-T),abs(N-T)}; ttl = {sprintf('truth, t + %.1f',h*dt),'Koopman (20-step loss)','NN (20-step loss)','|Koopman - truth|','|NN - truth|'};
    for p = 1:5
        ax = nexttile(tl); imagesc(ax,panels{p}'); axis(ax,'image','off'); set(ax,'YDir','normal');
        if p <= 3, clim(ax,[-cl cl]); colormap(ax,redblue()); else, clim(ax,[0 cl]); colormap(ax,flipud(gray)); end
        title(ax,ttl{p},'FontWeight','normal','Color','k');
    end
end
title(tl,sprintf('Run 3, vorticity \\omega = \\partial w/\\partial x - \\partial u/\\partial z, starting time %.0f; rows: %.1f, %.0f and %.0f time units ahead',o*dt,hs*dt),'Color','k');
sv(f,out,'fig_vorticity_fields');

%% F11 the data: true vorticity at six times of run 3, and what 200 POD modes keep
tt = round(linspace(1,size(B3,2),6)); Qg = readQ(root,3,s3(tt),dop); f = nf([1500 560]); tl = tiledlayout(f,2,6,'TileSpacing','compact','Padding','compact');
cl = prctile(abs(vort(reshape(Qg(:,1),256,256,2))),99.5,'all');
for i = 1:6, ax = nexttile(tl); imagesc(ax,vort(reshape(Qg(:,i),256,256,2))'); axis(ax,'image','off'); set(ax,'YDir','normal'); clim(ax,[-cl cl]); colormap(ax,redblue()); title(ax,sprintf('t = %.0f',tt(i)*dt),'FontWeight','normal','Color','k'); end
T = vort(reshape(Qg(:,3),256,256,2)); P = vort(recon(B3(:,tt(3)),bas));
for p = 1:3
    ax = nexttile(tl,[1 2]); M = {T,P,abs(P-T)}; imagesc(ax,M{p}'); axis(ax,'image','off'); set(ax,'YDir','normal');
    if p < 3, clim(ax,[-cl cl]); colormap(ax,redblue()); else, clim(ax,[0 cl]); colormap(ax,flipud(gray)); end
    lbls = ["actual field","200 POD modes","difference (lost small scales)"]; title(ax,lbls(p)+sprintf(' (t = %.0f)',tt(3)*dt),'FontWeight','normal','Color','k');
end
title(tl,'Kolmogorov flow, run 3: vorticity over time (top) and what the rank-200 POD keeps (bottom)','Color','k'); sv(f,out,'fig_data_and_pod');

%% F8 which parts matter (run 3, 20-step score; numbers from Codes 87-110 protocols)
vals = [0.470 0.465 0.466 0.460 0.437 0.428 0.415 0.440 0.425 0.441 0.425];   % 5,000 random (ridge) from Code 110
lbl = ["Plain DMD (no constraint)","Quadratic dictionary","Learned, re-lifted","Random, 200","Random, 1,000","Random, 2,000","Random, 5,000 (ridge)","Learned, one-step","Learned, 20-step","NN, one-step","NN, 20-step"];
f = nf([1000 520]); ax = gca; b = barh(ax,vals,'FaceColor','flat'); b.CData = repmat([0.6 0.6 0.6],numel(vals),1); b.CData([8 9],:) = repmat(cols(6,:),2,1); b.CData(4:7,:) = repmat(cols(7,:),4,1); b.CData([10 11],:) = repmat(cols(4,:),2,1);
set(ax,'YTick',1:numel(vals),'YTickLabel',lbl); xlim(ax,[0.40 0.48]); xlabel(ax,'20-step error, run 3 (lower is better)'); title(ax,'Which parts matter?','FontWeight','normal','Color','k');
for i = 1:numel(vals), text(ax,vals(i)+0.001,i,sprintf('%.3f',vals(i)),'VerticalAlignment','middle','Color','k'); end
sv(f,out,'fig_ablation');

%% F9 forecast cost (Code 94 timing, MacBook Air)
f = nf([760 380]); ax = gca; t = [48 21 5.9]; b = barh(ax,t,'FaceColor','flat'); b.CData = [cols(4,:); cols(6,:); cols(6,:)*0.8];
set(ax,'YTick',1:3,'YTickLabel',["NN, 20 steps","Koopman, 20 steps (stepping)","Koopman, step 20 only (K^{20})"]); xlabel(ax,'milliseconds per forecast'); xlim(ax,[0 58]);
for i = 1:3, text(ax,t(i)+0.8,i,sprintf('%.1f ms',t(i)),'Color','k'); end; title(ax,'Forecast cost','FontWeight','normal','Color','k'); sv(f,out,'fig_cost');
fprintf('Code 111 finished. Figures in %s\n',out);

% =============================================================== local
fprintf('Code 111b finished.\n');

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
