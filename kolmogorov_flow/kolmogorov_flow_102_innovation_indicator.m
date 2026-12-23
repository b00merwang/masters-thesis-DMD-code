% Code 102: does the Koopman innovation predict forecast error? (PROTOCOL_102_innovation_indicator.md)
% Run 3 only, saved models, no training.
clear; clc;
root = fullfile(userpath,'drive_mirror');
out = fullfile(root,'long_102'); if ~isfolder(out), mkdir(out); end
assert(~isfile(fullfile(out,'long_102_results.mat')),'Code 102 has already been run.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'Bs','cfg');
M77 = load(fullfile(root,'long_77','long_77_models.mat'),'final','cfg','m0','bs');
M98 = load(fullfile(root,'long_98','long_98_models.mat'),'models','R','cf');
ri = find(L.cfg.ranks == 200); B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2}; B3 = L.Bs{ri,3}; n = size(B3,2);
m0 = M77.m0; bs = M77.bs; nets5 = M77.final{M77.cfg.ds == 5}; mbar = mean([B1 B2],2);
models = M98.models; R = M98.R; cf = M98.cf; nu = R.nu; assert(cf.d == 1 && ~cf.const);
H = 20; m = 5; origins = 51:20:n-H; no = numel(origins);

%% Innovation series (seed-averaged), using only observed data
innL = zeros(1,n-1); innS = innL;
for q = 1:numel(models)
    P = liftC(models{q}.net,R.enc(B3),false); KP = models{q}.K*P(:,1:end-1); D = P(:,2:end)-KP;
    innL = innL+vecnorm(D)./vecnorm(P(:,2:end))/numel(models);
    innS = innS+vecnorm(D(1:nu,:))./vecnorm(P(1:nu,2:end))/numel(models);
end

%% Indicators, baselines and targets per origin
IL = zeros(no,1); IS = IL; En = IL; Td = IL; tK = IL; tN = IL;
for j = 1:no
    o = origins(j);
    IL(j) = mean(innL(o-m:o-1)); IS(j) = mean(innS(o-m:o-1));       % innL(t) uses x_t and x_{t+1}, t <= o-1
    En(j) = mean(sum((B3(:,o-4:o)-mbar).^2,1)); Td(j) = mean(vecnorm(B3(:,o-4:o)-B3(:,o-5:o-1)));
    X = B3(:,o+1:o+H);
    XK = forecastConf(models,R,cf,B3(:,o),H); tK(j) = sqrt(sum((XK-X).^2,'all'));
    XN = nnForecast(nets5,m0,bs,B3(:,o-4:o),H); tN(j) = sqrt(sum((XN-X).^2,'all'));
end

%% Statistics
sp = @(a,b) mycorr(rk(a),rk(b));
rhoI = sp(IL,tK); rhoE = sp(En,tK); rhoT = sp(Td,tK); rhoS = sp(IS,tK); rhoIN = sp(IL,tN);
rng(1); nb = ceil(no/5); B = 10000; bI = zeros(B,1); bD = bI;
for b = 1:B
    s = randi(no-4,nb,1); ix = reshape((s+(0:4))',[],1); ix = ix(1:no);
    a = sp(IL(ix),tK(ix)); bI(b) = a; bD(b) = a-max(abs(sp(En(ix),tK(ix))),abs(sp(Td(ix),tK(ix))));
end
ciI = prctile(bI,[2.5 97.5]); ciD = prctile(bD,[2.5 97.5]);
pass1 = ciI(1) > 0; pass2 = ciD(1) > 0;
q5 = prctile(IL,[20 80]); topK = mean(tK(IL >= q5(2))); botK = mean(tK(IL <= q5(1)));
fprintf('%d origins on run 3\n',no);
fprintf('Spearman with Koopman 20-step error: innovation (lifted) %.3f [%.3f, %.3f]; innovation (state part) %.3f; energy %.3f; tendency %.3f\n',rhoI,ciI,rhoS,rhoE,rhoT);
fprintf('Indicator minus best baseline: %.3f, 95%% interval [%.3f, %.3f]\n',rhoI-max(abs(rhoE),abs(rhoT)),ciD);
fprintf('Spearman of innovation with NN 20-step error (secondary): %.3f\n',rhoIN);
fprintf('Mean Koopman error, top fifth of innovation %.1f vs bottom fifth %.1f (ratio %.2f)\n',topK,botK,topK/botK);
fprintf('Rule 1 (indicator > 0): %d. Rule 2 (beats baselines): %d. H2 holds: %d\n',pass1,pass2,pass1 && pass2);

%% Figure
cK = [0.80 0.33 0.10]; cI = [0.15 0.40 0.70];
f = figure('Color','w','Position',[100 100 1300 460]); try, f.Theme = 'light'; catch, end
tl = tiledlayout(f,1,2,'TileSpacing','compact');
ax = nexttile(tl); plot(ax,IL,tK,'.','Color',cK,'MarkerSize',12); set(ax,'Color','w','XColor','k','YColor','k','FontSize',13);
xlabel(ax,'recent innovation  I_o'); ylabel(ax,'Koopman 20-step error'); title(ax,sprintf('Spearman \\rho = %.2f',rhoI),'FontWeight','normal','Color','k');
ax = nexttile(tl); hold(ax,'on'); z = @(v) (v-mean(v))/std(v);
plot(ax,origins,z(tK),'Color',cK,'LineWidth',2); plot(ax,origins,z(IL),'--','Color',cI,'LineWidth',2);
set(ax,'Color','w','XColor','k','YColor','k','FontSize',13); xlabel(ax,'origin (save index, run 3)'); ylabel(ax,'standardised value');
legend(ax,{'Koopman 20-step error','recent innovation'},'Color','w','TextColor','k','Location','northeast');
title(tl,'Does the Koopman innovation flag hard forecasts? (run 3)','Color','k');
exportgraphics(f,fullfile(out,'innovation_indicator.png'),'Resolution',200,'BackgroundColor','white');
exportgraphics(f,fullfile(out,'innovation_indicator.pdf'),'BackgroundColor','white','ContentType','vector');
save(fullfile(out,'long_102_results.mat'),'IL','IS','En','Td','tK','tN','origins','rhoI','rhoE','rhoT','rhoS','rhoIN','ciI','ciD','pass1','pass2','-v7');
fprintf('Code 102 finished. Results in %s\n',out);

% ------------------------------------------------------------------ helpers
function r = rk(v), [~,i] = sort(v(:)); r = zeros(numel(v),1); r(i) = 1:numel(v); end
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
