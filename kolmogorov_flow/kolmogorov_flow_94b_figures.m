% Code 94b: thesis figures for Code 94 (Koopman spectrum and leading modes), light theme, black and white.
% Recomputes seed 1's eigen-decomposition and mode shares exactly as Code 94. Run 4 is not read.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
out = fullfile(root,'long_94');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','cfg');
M77 = load(fullfile(root,'long_77','long_77_models.mat'),'m0','bs');
M87 = load(fullfile(root,'long_87','long_87_models.mat'),'Ag'); M90 = load(fullfile(root,'long_90','long_90_models.mat'),'models');
ri = find(L.cfg.ranks == 200); bas = L.bases{ri}; r = bas.r; B3 = L.Bs{ri,3}; m0 = M77.m0; bs = M77.bs; H = 20;
origins = 51:20:size(B3,2)-H; models = M90.models; lamG = eig(M87.Ag);
[V,D] = eig(models{1}.K); lam = diag(D); Vi = inv(V); keep = imag(lam) >= -1e-12; P20 = zeros(numel(lam),1);
for o = origins
    c = Vi*lift(models{1}.net,(B3(:,o)-m0)./bs);
    for j = find(keep)', w = 1+(abs(imag(lam(j))) > 1e-12); P20(j) = P20(j)+w*sum(abs(bs.*V(1:r,j)*c(j)*lam(j)^H).^2); end
end
[~,ord] = sort(P20,'descend'); ord = ord(keep(ord)); top = ord(1:3);

f1 = figure('Color','w','Position',[100 100 900 300]); try, f1.Theme = 'light'; catch, end
tiledlayout(1,3,'TileSpacing','compact');
for k = 1:3
    q = reshape(recon(real(V(1:r,top(k)).*bs),bas),256,256,2); nexttile; imagesc(q(:,:,1)'); axis image off; colormap(gray);
    ang = abs(angle(lam(top(k)))); if ang < 1e-9, per = 'no oscillation'; else, per = sprintf('period %.0f steps',2*pi/ang); end
    title(sprintf('Mode %d: |\\lambda| = %.3f, %s',k,abs(lam(top(k))),per),'Color','k','FontWeight','normal');
end
exportgraphics(f1,fullfile(out,'koopman_modes_top3.pdf'),'BackgroundColor','white','ContentType','vector');

f2 = figure('Color','w','Position',[100 100 520 460]); try, f2.Theme = 'light'; catch, end
ax = axes(f2,'Color','w','XColor','k','YColor','k'); hold(ax,'on'); t = linspace(0,2*pi,400);
plot(ax,cos(t),sin(t),'k-','LineWidth',0.8);
plot(ax,real(lamG),imag(lamG),'o','Color',[0.55 0.55 0.55],'MarkerSize',4);
sz = 8+200*P20/max(P20); sel = keep;
scatter(ax,[real(lam(sel)); real(lam(sel))],[imag(lam(sel)); -imag(lam(sel))],[sz(sel); sz(sel)],'k','filled','MarkerFaceAlpha',0.7);
axis(ax,'equal'); xlim(ax,[0.55 1.05]); ylim(ax,[-0.4 0.4]); box(ax,'on'); grid(ax,'on');
xlabel(ax,'Re \lambda'); ylabel(ax,'Im \lambda');
legend(ax,{'unit circle','global DMD','learned Koopman K (size = share of 20-step forecast)'},'Location','southwest','TextColor','k','Color','w');
exportgraphics(f2,fullfile(out,'koopman_spectrum.pdf'),'BackgroundColor','white','ContentType','vector');
fprintf('Code 94b figures written to %s\n',out);

function P = lift(net,X), P = [X; double(extractdata(forward(net,dlarray(X,"CB"))))]; end

function Qr = recon(c,bas)
% Inverse of the Fourier/POD projection used in Codes 74/89 (one snapshot).
F = zeros(256,256,2);
for t = 1:numel(bas.blocks)
    b = bas.blocks{t};
    if b.real_mode, f = b.U*c(b.rows); F(:,b.f,:) = reshape(f,256,1,2);
    else
        n = numel(b.rows)/2; z = (c(b.rows(1:n))+1i*c(b.rows(n+1:end)))/sqrt(2); f = reshape(b.U*z,256,1,2);
        F(:,b.f,:) = f; F(:,258-b.f,:) = conj(f);
    end
end
Qr = reshape(real(ifft(F*sqrt(256),[],2)),[],1);
end

