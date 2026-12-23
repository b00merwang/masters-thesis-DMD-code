% kolmogorov_flow_fig_phase_portraits.m: phase portraits of the three forecasters on run 3 (figures only).
% Descriptive: no model is trained or selected, nothing is scored, no rule. Uses the saved models of
% Code 98 (EDMD with NN, 200 features), Code 103 (snapshot NN, 20-step loss) and refits random features
% N = 5000 exactly as Code 115 (fourier, scale 0.25, ridge 1e-6, seeds 1-5).
% Plane: the two POD coordinates with the largest variance on run 3.
% Fig 1: 20-step forecasts (4 time units) from 4 origins vs the true path.
% Fig 2: free rollouts of 250 steps (50 time units) from the Code 112 origin vs the true path.
% Fig 3: distance from the training mean along the rollouts (one origin, and the average over 20 origins).
clearvars; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
out = fullfile(root,'fig_phase'); if ~isfolder(out), mkdir(out); end
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','cfg');
M98 = load(fullfile(root,'long_98','long_98_models.mat'),'models','R','cf');
M77 = load(fullfile(root,'long_77','long_77_models.mat'),'m0','bs'); m0 = M77.m0; bs = M77.bs;
M103 = load(fullfile(root,'long_103','long_103_models.mat'),'nets');
ri = find(L.cfg.ranks == 200); r = L.bases{ri}.r; B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2}; B3 = L.Bs{ri,3};
U1 = (B1-m0)./bs; U2 = (B2-m0)./bs; RF5 = cell(1,5);
for q = 1:5
    rf = rfMake('fourier',0.25,5000,r,q); [G,A] = rfGram({U1,U2},rf);
    RF5{q} = struct('rf',rf,'r',r,'K',A/(G+1e-6*mean(diag(G))*eye(size(G)))); fprintf('random features seed %d fitted\n',q);
end
clear G A
fc = {@(o,H) rfFeatFc(RF5,B3,o,H,m0,bs), @(o,H) forecastConf(M98.models,M98.R,M98.cf,B3(:,o),H), @(o,H) nnForecast(M103.nets,m0,bs,B3(:,o-4:o),H)};
mn = ["EDMD, random features (N = 5000)","EDMD with NN (200 learned features)","Snapshot NN (20-step loss)"];
col = {[37 125 224]/255,[244 114 48]/255,[0 184 148]/255}; gry = [0.78 0.78 0.78];

[~,ord] = sort(var(B3,0,2),'descend'); i1 = ord(1); i2 = ord(2); xb = mean([B1 B2],2);
fprintf('plane: POD coordinates %d and %d (variance %.3g, %.3g)\n',i1,i2,var(B3(i1,:)),var(B3(i2,:)));

%% Fig 1: 20-step forecasts from 4 origins (rows: models; columns: origins; each panel zoomed)
H = 20; O = [611 1411 2011 3211]; F1 = cell(3,numel(O));
f = figure('Color','w','Position',[50 50 1400 1000]); lightTheme(f); tl = tiledlayout(3,numel(O),'TileSpacing','compact');
for m = 1:3
    for j = 1:numel(O)
        o = O(j); X = fc{m}(o,H); F1{m,j} = X; T = B3(:,o:o+H); ax = nexttile; hold(ax,'on');
        P = [T(i1,:) X(i1,:); T(i2,:) X(i2,:)]; pad = 0.15*max(max(P,[],2)-min(P,[],2)); lim = [min(P,[],2)-pad, max(P,[],2)+pad];
        scatter(ax,B3(i1,:),B3(i2,:),4,gry,'filled');
        plot(ax,T(i1,:),T(i2,:),'k-','LineWidth',1.6);
        plot(ax,[B3(i1,o) X(i1,:)],[B3(i2,o) X(i2,:)],'-','Color',col{m},'LineWidth',2.4);
        plot(ax,T(i1,end),T(i2,end),'ks','MarkerFaceColor','k','MarkerSize',6);
        plot(ax,X(i1,end),X(i2,end),'s','Color',col{m},'MarkerFaceColor',col{m},'MarkerSize',7);
        plot(ax,B3(i1,o),B3(i2,o),'ko','MarkerFaceColor','w','MarkerSize',7);
        xlim(ax,lim(1,:)); ylim(ax,lim(2,:)); box(ax,'off');
        if m == 1, title(ax,sprintf('start t = %.1f',0.2*(o-1)),'FontWeight','normal'); end
        if j == 1, ylabel(ax,{mn(m),sprintf('POD coordinate %d',i2)}); end
        if m == 3, xlabel(ax,sprintf('POD coordinate %d',i1)); end
    end
end
title(tl,{'Run 3: 20-step forecasts (4 time units). Black: true path; colour: forecast; circle: start; squares: end points', ...
    'Grey dots: all run-3 states. Each panel is zoomed on its own start.'},'FontSize',11);
exportgraphics(f,fullfile(out,'phase_forecasts_20step.pdf'),'ContentType','vector'); exportgraphics(f,fullfile(out,'phase_forecasts_20step.png'),'Resolution',200);

%% Fig 2: free rollouts of 250 steps
H = 250; o = 2011; F2 = cell(3,1); T = B3(:,o:o+H);
f = figure('Color','w','Position',[50 50 1500 470]); lightTheme(f); tl = tiledlayout(1,3,'TileSpacing','compact');
for m = 1:3
    X = fc{m}(o,H); F2{m} = X; ax = nexttile; hold(ax,'on');
    scatter(ax,B3(i1,:),B3(i2,:),4,gry,'filled');
    plot(ax,T(i1,:),T(i2,:),'k-','LineWidth',0.9);
    plot(ax,[B3(i1,o) X(i1,:)],[B3(i2,o) X(i2,:)],'-','Color',col{m},'LineWidth',2.2);
    plot(ax,B3(i1,o),B3(i2,o),'ko','MarkerFaceColor','w','MarkerSize',7); plot(ax,xb(i1),xb(i2),'k+','MarkerSize',12,'LineWidth',1.5);
    title(ax,mn(m),'FontWeight','normal'); xlabel(ax,sprintf('POD coordinate %d',i1)); ylabel(ax,sprintf('POD coordinate %d',i2)); box(ax,'off'); axis(ax,'tight');
end
title(tl,'Run 3: free rollout of 250 steps (50 time units) from one start (Code 112 origin). Black: true path; colour: model','FontSize',11);
exportgraphics(f,fullfile(out,'phase_rollouts_250step.pdf'),'ContentType','vector'); exportgraphics(f,fullfile(out,'phase_rollouts_250step.png'),'Resolution',200);

%% Fig 3: distance from the training mean along rollouts
O3 = 51:200:51+19*200; D = zeros(4,H,numel(O3)); tt = 0.2*(1:H);
for j = 1:numel(O3)
    o = O3(j); D(4,:,j) = vecnorm(B3(:,o+(1:H))-xb);
    for m = 1:3, D(m,:,j) = vecnorm(fc{m}(o,H)-xb); end
end
d1 = [vecnorm(F2{1}-xb); vecnorm(F2{2}-xb); vecnorm(F2{3}-xb); vecnorm(B3(:,2011+(1:H))-xb)];
f = figure('Color','w','Position',[50 50 1200 420]); lightTheme(f); tl = tiledlayout(1,2,'TileSpacing','compact');
for p = 1:2
    ax = nexttile; hold(ax,'on'); if p == 1, Y = d1; ttl = 'one start (Code 112 origin)'; else, Y = mean(D,3); ttl = sprintf('average over %d starts',numel(O3)); end
    plot(ax,tt,Y(4,:),'k-','LineWidth',1.4); for m = 1:3, plot(ax,tt,Y(m,:),'-','Color',col{m},'LineWidth',2); end
    xline(ax,4,':','20-step training horizon'); xlabel(ax,'forecast time (time units)'); ylabel(ax,'distance from training mean');
    title(ax,ttl,'FontWeight','normal'); box(ax,'off'); grid(ax,'on');
end
legend(ax,["True","Random features","EDMD with NN","Snapshot NN"],'Location','northeast','Box','off');
title(tl,'Run 3: how far each forecast stays from the mean state (POD state norm)','FontSize',11);
exportgraphics(f,fullfile(out,'phase_distance_from_mean.pdf'),'ContentType','vector'); exportgraphics(f,fullfile(out,'phase_distance_from_mean.png'),'Resolution',200);
P3 = B3([i1 i2],:); save(fullfile(out,'phase_portraits.mat'),'F1','F2','D','d1','i1','i2','O','O3','mn','P3','xb','-v7'); fprintf('figures done\n');

% =============================================================== helpers (copied from Code 115)
function lightTheme(f), try, theme(f,'light'); catch, end, end

function X = rfFeatFc(RF5,B3,o,H,m0,bs), X = m0+bs.*rfForecast(RF5,(B3(:,o)-m0)./bs,H); end

function P = liftC(net,X,c)
F = double(extractdata(forward(net,dlarray(X,"CB"))));
if c, P = [X; ones(1,size(X,2)); F]; else, P = [X; F]; end
end

function Xh = forecastConf(models,R,cf,Bw,H) %#ok<INUSD>
s0 = lagVec(R.enc(Bw)); U = 0;
for q = 1:numel(models)
    c = isfield(models{q},'const') && models{q}.const; p = liftC(models{q}.net,s0,c); Uq = zeros(R.nu,H);
    for h = 1:H, p = models{q}.K*p; Uq(:,h) = p(1:R.nu); end
    U = U+Uq/numel(models);
end
Xh = R.dec(U);
end

function X = nnForecast(nets,m0,bs,Bw,H)
Uw = (Bw-m0)./bs; X = zeros(size(Bw,1),H);
for h = 1:H, u = Uw(:,end)+ensembleOut(nets,lagVec(Uw)); Uw = [Uw(:,2:end) u]; X(:,h) = m0+bs.*u; end
end

function v = ensembleOut(nets,x)
v = 0; dx = dlarray(x,"CB");
for s = 1:numel(nets), v = v+double(extractdata(forward(nets{s},dx))); end
v = v/numel(nets);
end

function v = lagVec(Uw), v = reshape(fliplr(Uw),[],1); end

function F = rfFeat(U,rf)
Z = rf.W*U+rf.b;
if strcmp(rf.type,'tanh'), F = tanh(Z); else, F = sqrt(2/size(rf.W,1))*cos(Z); end
end

function rf = rfMake(type,scale,N,r,seed)
rng(seed); rf.type = type; rf.W = scale*randn(N,r)/sqrt(r);
if strcmp(type,'tanh'), rf.b = scale*randn(N,1); else, rf.b = 2*pi*rand(N,1); end
end

function [G,A] = rfGram(segs,rf)
n = size(rf.W,1)+size(rf.W,2); G = zeros(n); A = zeros(n);
for q = 1:numel(segs), U = segs{q}; P = [U; rfFeat(U,rf)]; X = P(:,1:end-1); Y = P(:,2:end); G = G+X*X'; A = A+Y*X'; end
end

function U = rfForecast(Ms,u,H)
U = zeros(numel(u),H); ps = cellfun(@(m) [u; rfFeat(u,m.rf)],Ms,'UniformOutput',false);
for h = 1:H
    v = 0; for s = 1:numel(Ms), ps{s} = Ms{s}.K*ps{s}; v = v+ps{s}(1:Ms{s}.r); end
    U(:,h) = v/numel(Ms);
end
end
