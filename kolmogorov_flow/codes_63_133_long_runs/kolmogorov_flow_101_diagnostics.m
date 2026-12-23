% Code 101 (descriptive; figure colours/styles revised 2026-12-09, same computations)
% Code 101 (descriptive, no pass rule): diagnostic figures for the Koopman (multi-step) model
% on run 3 (validation run; no run-5 data is read). PROTOCOL_101_diagnostics.md. No training.
clear; clc;
root = fullfile(userpath,'drive_mirror');
out = fullfile(root,'long_101'); if ~isfolder(out), mkdir(out); end
L = load(fullfile(root,'long_71','long_71_bases.mat'),'Bs','cfg');
M77 = load(fullfile(root,'long_77','long_77_models.mat'),'final','cfg','m0','bs'); M87 = load(fullfile(root,'long_87','long_87_models.mat'),'Ag');
M98 = load(fullfile(root,'long_98','long_98_models.mat'),'models','R','cf');
ri = find(L.cfg.ranks == 200); B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2}; B3 = L.Bs{ri,3}; r = size(B3,1);
m0 = M77.m0; bs = M77.bs; nets5 = M77.final{M77.cfg.ds == 5}; Ag = M87.Ag; mbar = mean([B1 B2],2);
models = M98.models; R = M98.R; cf = M98.cf; assert(cf.d == 1 && ~cf.const,'Code 101 assumes the chosen model has d = 1, no constant.');
H = 20; HL = 500; w = 50; origins = w+1:20:size(B3,2)-H; no = numel(origins);
cK = [0.80 0.33 0.10]; cN = [0.30 0.60 0.25]; cG = [0.15 0.40 0.70]; cT = [0 0 0]; cP = [0.85 0.85 0.85];   % colour plus line style
lsK = '-'; lsN = '-'; lsG = ':'; lsT = '-';
nnfc = @(Bw,Hn) nnForecast(nets5,m0,bs,Bw,Hn);

%% 1. Per-origin relative error vs horizon (POD space), median and quartiles
eK = zeros(H,no); eN = eK; eG = eK; eP = eK;
for j = 1:no
    o = origins(j); X = B3(:,o+1:o+H); nx = sqrt(sum((X-mbar).^2,1));
    XK = forecastConf(models,R,cf,B3(:,o),H); XN = nnfc(B3(:,o-4:o),H);
    XG = zeros(r,H); x = B3(:,o); for h = 1:H, x = Ag*x; XG(:,h) = x; end
    eK(:,j) = sqrt(sum((XK-X).^2,1))./nx; eN(:,j) = sqrt(sum((XN-X).^2,1))./nx;
    eG(:,j) = sqrt(sum((XG-X).^2,1))./nx; eP(:,j) = sqrt(sum((B3(:,o)-X).^2,1))./nx;
end
f = newFig([900 520]); ax = gca; hold(ax,'on'); hz = 1:H;
band(ax,hz,eN,cN); band(ax,hz,eK,cK);
plot(ax,hz,median(eP,2),'--','Color',[0.45 0.45 0.45],'LineWidth',2); plot(ax,hz,median(eG,2),'Color',cG,'LineStyle',lsG,'LineWidth',2);
plot(ax,hz,median(eN,2),'Color',cN,'LineStyle',lsN,'LineWidth',2.5); plot(ax,hz,median(eK,2),'Color',cK,'LineStyle',lsK,'LineWidth',3);
xlabel(ax,'forecast step h'); ylabel(ax,'relative error  ||x_h^{pred} - x_h|| / ||x_h - mean||');
legend(ax,{'NN quartiles','Koopman quartiles','persistence','global DMD','snapshot NN','Koopman (multi-step)'},'Location','northwest','Color','w','TextColor','k');
title(ax,sprintf('Run 3, %d origins: median and middle 50%%',no),'FontWeight','normal','Color','k'); save1(f,out,'diag_error_horizon');
fprintf('Median relative error at h = 20: Koopman %.3f, NN %.3f, global DMD %.3f, persistence %.3f\n',median(eK(H,:)),median(eN(H,:)),median(eG(H,:)),median(eP(H,:)));

%% 2. Phase portraits on the two leading principal directions of run 3
Z = B3-mbar; [~,~,Vp] = svd(Z','econ'); P2 = Vp(:,1:2)'; pc = @(X) P2*(X-mbar);
Zall = pc(B3); o = origins(round(no/2));
XK = forecastConf(models,R,cf,B3(:,o),HL); XN = nnfc(B3(:,o-4:o),HL);
XG = zeros(r,HL); x = B3(:,o); for h = 1:HL, x = Ag*x; XG(:,h) = x; end
for pane = 1:2
    if pane == 1, n = 60; tag = 'diag_phase_short'; ttl = '60 steps from one origin, zoomed (markers = step 20)';
    else, n = HL; tag = 'diag_phase_long'; ttl = sprintf('%d steps (long run)',HL); end
    f = newFig([760 640]); ax = gca; hold(ax,'on');
    plot(ax,Zall(1,:),Zall(2,:),'.','Color',cP,'MarkerSize',4);
    nt = min(n,size(B3,2)-o); T = pc(B3(:,o:o+nt)); K2 = pc([B3(:,o) XK(:,1:n)]); N2 = pc([B3(:,o) XN(:,1:n)]); G2 = pc([B3(:,o) XG(:,1:n)]);
    plot(ax,T(1,:),T(2,:),'Color',cT,'LineStyle',lsT,'LineWidth',3); plot(ax,G2(1,:),G2(2,:),'Color',cG,'LineStyle',lsG,'LineWidth',1.5);
    plot(ax,N2(1,:),N2(2,:),'Color',cN,'LineStyle',lsN,'LineWidth',2); plot(ax,K2(1,:),K2(2,:),'Color',cK,'LineStyle','--','LineWidth',2.5);
    plot(ax,T(1,1),T(2,1),'ko','MarkerFaceColor','k','MarkerSize',8);
    if pane == 1
        plot(ax,T(1,21),T(2,21),'s','Color',cT,'MarkerFaceColor',cT,'MarkerSize',9); plot(ax,N2(1,21),N2(2,21),'^','Color',cN,'MarkerFaceColor',cN,'MarkerSize',9);
        plot(ax,K2(1,21),K2(2,21),'o','Color',cK,'MarkerFaceColor','w','MarkerSize',9); plot(ax,G2(1,21),G2(2,21),'d','Color',cG,'MarkerFaceColor',cG,'MarkerSize',9);
    end
    m2 = pc(mbar); plot(ax,m2(1),m2(2),'k+','MarkerSize',14,'LineWidth',2);
    xlabel(ax,'principal coordinate 1'); ylabel(ax,'principal coordinate 2'); axis(ax,'equal');
    if pane == 1, A = [T K2 N2 G2]; c0 = mean([min(A,[],2) max(A,[],2)],2); hw = 0.65*max(max(A,[],2)-min(A,[],2)); xlim(ax,c0(1)+[-hw hw]); ylim(ax,c0(2)+[-hw hw]); end
    legend(ax,{'run 3 (all states)','truth','global DMD','snapshot NN','Koopman (multi-step)','start'},'Location','southoutside','NumColumns',3,'Color','w','TextColor','k');
    title(ax,ttl,'FontWeight','normal','Color','k'); save1(f,out,tag);
end

%% 3. Fluctuation energy of long forecasts, averaged over 20 origins
sel = origins(round(linspace(1,find(origins <= size(B3,2)-HL,1,'last'),20)));
EK = zeros(HL,numel(sel)); EN = EK; EG = EK; ET = EK;
for j = 1:numel(sel)
    o = sel(j); XK = forecastConf(models,R,cf,B3(:,o),HL); XN = nnfc(B3(:,o-4:o),HL);
    x = B3(:,o); for h = 1:HL, x = Ag*x; EG(h,j) = sum((x-mbar).^2); end
    EK(:,j) = sum((XK-mbar).^2,1); EN(:,j) = sum((XN-mbar).^2,1); ET(:,j) = sum((B3(:,o+1:o+HL)-mbar).^2,1);
end
e0 = mean(ET,'all'); f = newFig([900 480]); ax = gca; hold(ax,'on'); t = 1:HL;
yline(ax,1,'Color',[0.6 0.6 0.6],'LineStyle','-.','LineWidth',2); plot(ax,t,mean(EG,2)/e0,'Color',cG,'LineStyle',lsG,'LineWidth',2);
plot(ax,t,mean(EN,2)/e0,'Color',cN,'LineStyle',lsN,'LineWidth',2); plot(ax,t,mean(EK,2)/e0,'Color',cK,'LineStyle',lsK,'LineWidth',2.5); xline(ax,20,':k');
xlabel(ax,'forecast step h'); ylabel(ax,'fluctuation energy / true average');
legend(ax,{'truth (average)','global DMD','snapshot NN','Koopman (multi-step)','h = 20'},'Location','northeast','Color','w','TextColor','k');
title(ax,'Energy of long forecasts (20 origins, run 3)','FontWeight','normal','Color','k'); save1(f,out,'diag_energy_long');
fprintf('Energy ratio at h = 20 / 100 / 500: Koopman %.2f %.2f %.2f; NN %.2f %.2f %.2f\n',mean(EK([20 100 500],:),2)/e0,mean(EN([20 100 500],:),2)/e0);

%% 4. Koopman eigenfunctions: does phi(x_{t+h}) = lambda^h phi(x_t) hold along the true trajectory?
m1 = models{1}; [V,D] = eig(m1.K); lam = diag(D); Wl = inv(V);
psi = @(X) liftC(m1.net,R.enc(X),false);
Pt = psi(B3(:,origins(1):origins(end)+H)); phiAll = Wl*Pt;
c = Wl*psi(B3(:,origins)); amp = vecnorm(V(1:R.nu,:)).'.*mean(abs(c),2).*abs(lam).^H;   % share of the 20-step forecast
cand = find(abs(lam) < 0.999 & imag(lam) >= 0); [~,ix] = sort(amp(cand),'descend'); top = cand(ix(1:3));
f = newFig([1200 380]); tl = tiledlayout(f,1,3,'TileSpacing','compact');
corrs = zeros(3,1);
for k = 1:3
    i = top(k); pred = zeros(1,no); act = pred;
    for j = 1:no, o = origins(j)-origins(1)+1; pred(j) = real(lam(i)^H*phiAll(i,o)); act(j) = real(phiAll(i,o+H)); end
    ax = nexttile(tl); hold(ax,'on'); plot(ax,act,pred,'.','Color',cK,'MarkerSize',10);
    lim = [min([act pred]) max([act pred])]; plot(ax,lim,lim,'k-'); axis(ax,'square');
    cc = mycorr(act,pred); corrs(k) = cc;
    title(ax,sprintf('|\\lambda| = %.3f, r = %.2f',abs(lam(i)),cc),'FontWeight','normal','Color','k');
    xlabel(ax,'Re \phi(x_{t+20}) (true)'); if k == 1, ylabel(ax,'Re \lambda^{20}\phi(x_t) (predicted)'); end
end
title(tl,'Leading Koopman eigenfunctions, 20 steps ahead (run 3, seed 1)','Color','k'); save1(f,out,'diag_eigenfunctions');
fprintf('Eigenfunction 20-step correlations: %.2f %.2f %.2f (|lambda| %.3f %.3f %.3f)\n',corrs,abs(lam(top)));

%% 5. Closure of the learned observables: one step and 20 steps
Ps = psi(B3); nu = R.nu; o1 = 1:size(B3,2)-H;
r1 = vecnorm(Ps(nu+1:end,o1+1)-m1.K(nu+1:end,:)*Ps(:,o1),2,2)./vecnorm(Ps(nu+1:end,o1+1)-mean(Ps(nu+1:end,:),2),2,2);
K20 = m1.K^H; r20 = vecnorm(Ps(nu+1:end,o1+H)-K20(nu+1:end,:)*Ps(:,o1),2,2)./vecnorm(Ps(nu+1:end,o1+H)-mean(Ps(nu+1:end,:),2),2,2);
f = newFig([900 460]); ax = gca; hold(ax,'on');
histogram(ax,r1,30,'FaceColor',cG,'EdgeColor','w'); histogram(ax,r20,30,'FaceColor',cK,'EdgeColor','w');
xlabel(ax,'relative residual of each learned observable  ||g(x_{t+h}) - [K^h\psi(x_t)]_g|| / ||g - mean||'); ylabel(ax,'number of observables');
legend(ax,{'h = 1','h = 20'},'Color','w','TextColor','k'); title(ax,'How well K advances the 200 learned observables (run 3, seed 1)','FontWeight','normal','Color','k');
save1(f,out,'diag_closure');
fprintf('Observable residual median: h = 1 %.3f, h = 20 %.3f\n',median(r1),median(r20));
save(fullfile(out,'long_101_results.mat'),'eK','eN','eG','eP','EK','EN','EG','ET','lam','top','corrs','r1','r20','-v7');
fprintf('Code 101 finished. Figures in %s\n',out);

% ------------------------------------------------------------------ helpers
function f = newFig(sz)
f = figure('Color','w','Position',[100 100 sz]); try, f.Theme = 'light'; catch, end
set(f,'DefaultAxesColor','w','DefaultAxesXColor','k','DefaultAxesYColor','k','DefaultAxesFontSize',13,'DefaultTextColor','k');
end
function save1(f,out,name)
exportgraphics(f,fullfile(out,[name '.png']),'Resolution',200,'BackgroundColor','white');
exportgraphics(f,fullfile(out,[name '.pdf']),'BackgroundColor','white','ContentType','vector'); close(f);
end
function band(ax,x,E,c)
q = prctile(E,[25 75],2); fill(ax,[x fliplr(x)],[q(:,1)' fliplr(q(:,2)')],c,'FaceAlpha',0.18,'EdgeColor','none');
end
function c = mycorr(a,b), a = a-mean(a); b = b-mean(b); c = sum(a.*b)/sqrt(sum(a.^2)*sum(b.^2)); end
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
