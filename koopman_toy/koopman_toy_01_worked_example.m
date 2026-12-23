% Koopman worked example (thesis Background 2.4): a nonlinear map that is exactly linear in (x1, x2, x1^2).
%   x1' = a x1,   x2' = b x2 + c x1^2
% Shows: (1) plain DMD on x is biased; (2) EDMD with psi = (x1, x2, x1^2) recovers K exactly;
% (3) EDMD-DL with psi = (x1, x2, g(x)), g a small network trained through K = Psi_Y Psi_X^+, learns g ~ x1^2.
clear; clc; rng(1);
a = 0.9; b = 0.5; c = 1.0; f = @(x) [a*x(1,:); b*x(2,:)+c*x(1,:).^2];
out = fileparts(mfilename('fullpath')); if isempty(out), out = pwd; end

%% data: 60 random starts in [-1,1]^2, 25 steps each
n0 = 60; T = 25; X = []; Y = [];
for i = 1:n0
    x = 2*rand(2,1)-1; tr = zeros(2,T+1); tr(:,1) = x;
    for t = 1:T, tr(:,t+1) = f(tr(:,t)); end
    X = [X tr(:,1:end-1)]; Y = [Y tr(:,2:end)]; %#ok<AGROW>
end

%% (1) plain DMD on x
A = Y*pinv(X); fprintf('Plain DMD eigenvalues: %s (true linear part: a = %.2f, b = %.2f)\n',mat2str(eig(A)',4),a,b);

%% (2) EDMD with the right dictionary
psi = @(x) [x(1,:); x(2,:); x(1,:).^2];
K = psi(Y)*pinv(psi(X)); Kex = [a 0 0; 0 b c; 0 0 a^2];
fprintf('\nEDMD K:\n'); disp(round(K,6)); fprintf('exact K:\n'); disp(Kex);
fprintf('max |K - K_exact| = %.1e;  eigenvalues %s (exact a, b, a^2 = %.2f, %.2f, %.2f)\n',max(abs(K-Kex),[],'all'),mat2str(sort(eig(K))',6),a,b,a^2);
fprintf('eigenfunction for b: phi_2 = x2 - c/(b-a^2) x1^2 = x2 %+.4f x1^2\n',-c/(b-a^2));

%% (3) EDMD-DL: dictionary (x1, x2, g(x)), g learned through the 10-step forecast loss
layers = [featureInputLayer(2,Normalization="none"); fullyConnectedLayer(16); tanhLayer; fullyConnectedLayer(1)];
net = dlupdate(@double,dlnetwork(layers)); H = 10;
S0 = []; Tg = [];                                           % starts and 10-step targets
for i = 1:n0
    cols = (i-1)*T+(1:T-H+1); S0 = [S0 X(:,cols)]; %#ok<AGROW>
end
Tg = zeros(2,size(S0,2),H); x = S0; for h = 1:H, x = f(x); Tg(:,:,h) = x; end
avg = []; avgsq = []; it = 0;
for it = 1:3000
    [loss,g] = dlfeval(@dlLoss,net,X,Y,S0,Tg,H);
    [net,avg,avgsq] = adamupdate(net,g,avg,avgsq,it,3e-3);
    if mod(it,500) == 0, fprintf('  iteration %d, 10-step loss %.2e\n',it,double(extractdata(loss))); end
end
gfun = @(x) double(extractdata(forward(net,dlarray(x,"CB"))));
PsiX = [X; gfun(X)]; PsiY = [Y; gfun(Y)]; KL = PsiY*pinv(PsiX);
% is g a combination of 1, x1, x2 and x1^2?
G = gfun(X)'; R = [ones(size(X,2),1) X' (X(1,:).^2)']; coef = R\G; R2 = 1-sum((G-R*coef).^2)/sum((G-mean(G)).^2);
R2lin = 1-sum((G-R(:,1:3)*(R(:,1:3)\G)).^2)/sum((G-mean(G)).^2);
fprintf('\nLearned g = %.3f %+.3f x1 %+.3f x2 %+.3f x1^2  (R^2 = %.4f; without x1^2 only R^2 = %.4f)\n',coef,R2,R2lin);
fprintf('Learned-dictionary K eigenvalues: %s\n',mat2str(sort(eig(KL))',4));

%% forecasts from a new start, 15 steps
x0 = [0.9; -0.6]; Hf = 15; tru = zeros(2,Hf+1); tru(:,1) = x0; for h = 1:Hf, tru(:,h+1) = f(tru(:,h)); end
fD = zeros(2,Hf+1); fD(:,1) = x0; for h = 1:Hf, fD(:,h+1) = A*fD(:,h); end
p = psi(x0); fE = zeros(2,Hf+1); fE(:,1) = x0; for h = 1:Hf, p = K*p; fE(:,h+1) = p(1:2); end
p = [x0; gfun(x0)]; fL = zeros(2,Hf+1); fL(:,1) = x0; for h = 1:Hf, p = KL*p; fL(:,h+1) = p(1:2); end
er = @(F) norm(F(:,2:end)-tru(:,2:end),'fro')/norm(tru(:,2:end),'fro');
fprintf('\n15-step forecast error from x0 = (0.9, -0.6): plain DMD %.3f, EDMD (exact dictionary) %.1e, EDMD-DL %.1e\n',er(fD),er(fE),er(fL));

%% figure
fg = figure('Color','w','Position',[100 100 1300 520]); try, fg.Theme = 'light'; catch, end
tl = tiledlayout(fg,1,3,'TileSpacing','compact');
ax = nexttile(tl); hold(ax,'on'); plot(ax,tru(1,:),tru(2,:),'k-o','LineWidth',2,'MarkerSize',5);
plot(ax,fD(1,:),fD(2,:),'--','Color',[0.15 0.40 0.70],'LineWidth',2); plot(ax,fE(1,:),fE(2,:),'-','Color',[0.80 0.33 0.10],'LineWidth',2);
plot(ax,fL(1,:),fL(2,:),':','Color',[0.30 0.60 0.25],'LineWidth',2.5); xlabel(ax,'x_1'); ylabel(ax,'x_2');
legend(ax,{'truth','plain DMD on x','EDMD, \psi = (x_1, x_2, x_1^2)','EDMD-DL, \psi = (x_1, x_2, g)'},'Location','southoutside','Color','w','TextColor','k');
title(ax,'Forecasts from x_0 = (0.9, -0.6)','FontWeight','normal','Color','k');
ax = nexttile(tl); hold(ax,'on'); gr = G-R(:,1:3)*coef(1:3); plot(ax,X(1,:).^2,gr,'.','Color',[0.30 0.60 0.25],'MarkerSize',8);
plot(ax,[0 1],coef(4)*[0 1],'k-'); xlabel(ax,'x_1^2'); ylabel(ax,'g(x) minus its linear part');
title(ax,sprintf('Learned observable: g \\approx %.2f x_1^2 + linear (R^2 = %.3f)',coef(4),R2),'FontWeight','normal','Color','k');
ax = nexttile(tl); hold(ax,'on'); th = linspace(0,2*pi,200); plot(ax,cos(th),sin(th),'Color',[0.7 0.7 0.7]);
plot(ax,real(eig(A)),imag(eig(A)),'s','Color',[0.15 0.40 0.70],'MarkerSize',10,'LineWidth',2);
plot(ax,real(eig(K)),imag(eig(K)),'o','Color',[0.80 0.33 0.10],'MarkerSize',12,'LineWidth',2);
plot(ax,real(eig(KL)),imag(eig(KL)),'x','Color',[0.30 0.60 0.25],'MarkerSize',12,'LineWidth',2);
plot(ax,[a b a^2],[0 0 0],'k+','MarkerSize',14,'LineWidth',1.5); axis(ax,'equal'); xlim(ax,[-0.2 1.1]); ylim(ax,[-0.6 0.6]);
legend(ax,{'unit circle','plain DMD','EDMD (exact dictionary)','EDMD-DL','exact a, b, a^2'},'Location','southwest','Color','w','TextColor','k');
title(ax,'Eigenvalues','FontWeight','normal','Color','k'); set(findall(fg,'Type','axes'),'Color','w','XColor','k','YColor','k','FontSize',12);
exportgraphics(fg,fullfile(out,'koopman_toy_example.png'),'Resolution',200,'BackgroundColor','white');
exportgraphics(fg,fullfile(out,'koopman_toy_example.pdf'),'BackgroundColor','white','ContentType','vector');
save(fullfile(out,'koopman_toy_results.mat'),'A','K','Kex','KL','coef','R2','R2lin','-v7');

function [loss,gr] = dlLoss(net,X,Y,S0,Tg,H)
gX = forward(net,dlarray(X,"CB")); gY = forward(net,dlarray(Y,"CB"));
PX = [dlarray(X); stripdims(gX)]; PY = [dlarray(Y); stripdims(gY)]; K = PY*pinv(PX);
p = [dlarray(S0); stripdims(forward(net,dlarray(S0,"CB")))]; loss = 0;
for h = 1:H, p = K*p; loss = loss+mean(sum((p(1:2,:)-Tg(:,:,h)).^2,1)); end
loss = loss/H; gr = dlgradient(loss,net.Learnables);
end
