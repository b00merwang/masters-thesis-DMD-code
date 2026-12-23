% Code 112: animation of the true flow and each model's forecast (descriptive; PROTOCOL_112_animation.md). Run 3 only.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_112'); if ~isfolder(out), mkdir(out); end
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
fprintf('random-feature fits done (%.0f s)\n',toc);

%% forecasts (POD coefficients)
F = {B3(:,o+(1:H)), ...   % 1: projection of the truth on the 200 POD modes
     forecastConf(M98.models,M98.R,M98.cf,B3(:,o),H), nnForecast(M103.nets,m0,bs,B3(:,o-4:o),H), ...
     m0+bs.*rfForecast(RF,(B3(:,o)-m0)./bs,H), dmdF(M87.Ag,B3(:,o),H)};
names = ["actual flow","200 POD modes (best possible)","Koopman, 20-step loss","NN, 20-step loss","random features (5,000)","global DMD"];
for m = 1:numel(F), fprintf('%-30s finite at all steps: %d\n',names(m+1),all(isfinite(F{m}),'all')); end

%% truth fields and errors
Q = readQ(root,3,s3(o:o+H),dop); e2 = sum(Q(:,2:end).^2,1); vort = @(U) vortField(U,dc.lx,dc.lz);
X = B3(:,o+(1:H)); PE = max(e2-sum(X.^2,1),0);
err = zeros(numel(F),H); for m = 1:numel(F), err(m,:) = sqrt((sum((F{m}-X).^2,1)+PE)./e2); end
sc = @(m) sqrt(sum(sum((F{m}(:,1:Hs)-X(:,1:Hs)).^2,1)+PE(1:Hs))/sum(e2(1:Hs)));
fprintf('20-step score at this start: Koopman %.4f (Code 111: %.4f), NN %.4f (Code 111: %.4f)\n',sc(2),D111.oq(6,j0),sc(3),D111.oq(4,j0));
cl = prctile(abs(vort(reshape(Q(:,1),256,256,2))),99.5,'all');

%% movie
vw = VideoWriter(fullfile(out,'flow_forecasts_run3.mp4'),'MPEG-4'); vw.FrameRate = 10; vw.Quality = 95; open(vw);
f = figure('Color','w','Position',[50 50 1500 1000],'Visible','off'); try, f.Theme = 'light'; catch, end
tl = tiledlayout(f,2,3,'TileSpacing','compact','Padding','compact'); ax = gobjects(6,1); im = gobjects(6,1);
for p = 1:6
    ax(p) = nexttile(tl); im(p) = imagesc(ax(p),zeros(256)); axis(ax(p),'image','off'); set(ax(p),'YDir','normal'); clim(ax(p),[-cl cl]); colormap(ax(p),redblue());
end
cb = colorbar(ax(3)); cb.Layout.Tile = 'east'; cb.Label.String = 'vorticity \omega'; cb.Color = 'k';
for h = 0:H
    for p = 1:6
        if p == 1, W = vort(reshape(Q(:,h+1),256,256,2));
        elseif h == 0, W = vort(recon(B3(:,o),bas));
        else, W = vort(recon(F{p-1}(:,h),bas)); end
        im(p).CData = W';
        if p == 1, t = names(p); elseif h == 0, t = names(p)+" (start)"; else, t = names(p)+sprintf(", error %.2f",err(p-1,h)); end
        title(ax(p),t,'FontWeight','normal','Color','k','FontSize',14);
    end
    if h <= Hs, tag = sprintf('step %d of %d (scored horizon)',h,Hs); else, tag = sprintf('step %d, beyond the scored 20 steps',h); end
    title(tl,sprintf('Kolmogorov flow, run 3, start time %.0f: forecast time %.1f time units, %s',o*dt,h*dt,tag),'Color','k','FontSize',15);
    drawnow; fr = getframe(f); fr.cdata = fr.cdata(1:2*floor(size(fr.cdata,1)/2),1:2*floor(size(fr.cdata,2)/2),:); writeVideo(vw,fr);
    if h == 0 || h == Hs, for k = 1:9, writeVideo(vw,fr); end, end     % hold the start and the last scored frame for 1 s
    if h == Hs, exportgraphics(f,fullfile(out,'flow_forecasts_run3_step20.png'),'Resolution',150,'BackgroundColor','white'); end
end
close(vw); close(f);
save(fullfile(out,'animation_112_data.mat'),'err','o','names','-v7');
fprintf('Code 112 finished.\n');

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

