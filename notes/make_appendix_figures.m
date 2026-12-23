% make_appendix_figures.m: phase portraits for the setup appendix.
% Page 1-2: irrational flow (states, operators, eigenvalues).
% Page 3: Kolmogorov forecasts in phase space from two run-3 origins.
R = fullfile(userpath,'masters-thesis-DMD'); D = fullfile(userpath,'drive_mirror');
pdf = fullfile(R,'notes','figures','appendix_phase_portraits.pdf'); if isfile(pdf), delete(pdf); end
S = load(fullfile(R,'synthetic_flows','kinematic_irrational_long','kinematic_irrational_long_02_dmd_results.mat'),'B','t','A_sequence','t_A','eigenvalues');

%% Page 1: irrational states and operators
f = figure('Color','w','Position',[100 100 1000 460]); try, f.Theme='light'; catch, end
tiledlayout(1,2,'TileSpacing','compact');
nexttile; scatter(S.B(1,:),S.B(2,:),8,S.t,'filled'); hold on; plot(S.B(1,:),S.B(2,:),'-','Color',[0.5 0.5 0.5 0.3]);
grid on; axis equal; xlabel('POD coefficient a_1'); ylabel('POD coefficient a_2'); title('States: the orbit never closes');
cb = colorbar; cb.Label.String = 'Time';
nexttile; scatter(S.A_sequence(1,:),S.A_sequence(2,:),8,S.t_A,'filled'); grid on
xlabel(['Operator entry ' char(195) '_{11}']); ylabel(['Operator entry ' char(195) '_{21}']);
title('Window operators: the sequence does not repeat'); cb = colorbar; cb.Label.String = 'Time';
sgtitle('Irrational-frequency flow: phase portraits of the states and of the operator sequence');
exportgraphics(f,pdf,'ContentType','image','Resolution',200,'BackgroundColor','white','Append',true); close(f);

%% Page 2: irrational eigenvalues
f = figure('Color','w','Position',[100 100 900 520]); try, f.Theme='light'; catch, end
ev = S.eigenvalues; th = linspace(0,2*pi,200);
plot(cos(th),sin(th),'k:'); hold on
tc = repmat(S.t_A,size(ev,1),1); scatter(real(ev(:)),imag(ev(:)),8,tc(:),'filled'); grid on; axis equal
xlabel('Real part'); ylabel('Imaginary part'); cb = colorbar; cb.Label.String = 'Time';
title(['Irrational flow: eigenvalues of the window operators ' char(195) '_k drift over time (unit circle dotted)']);
exportgraphics(f,pdf,'ContentType','image','Resolution',200,'BackgroundColor','white','Append',true); close(f);

%% Page 3: Kolmogorov forecasts in phase space (run 3)
L = load(fullfile(D,'long_71','long_71_bases.mat'),'bases','Bs','cfg'); ri = find(L.cfg.ranks == 200);
bas = L.bases{ri}; C = makeC(bas); B3 = L.Bs{ri,3}; B1 = L.Bs{ri,1};
M2 = load(fullfile(D,'long_73','long_73_model.mat')); H = 20; w = 50;
[~,ix] = sort(var(B1,0,2),'descend'); i2 = ix(1:2);
step = @(u1,u0) u1+ensembleOut(M2.nets,[u1;u0]);
f = figure('Color','w','Position',[100 100 1000 460]); try, f.Theme='light'; catch, end
tiledlayout(1,2,'TileSpacing','compact'); origins = [1051 3051];
for j = 1:2
    o = origins(j); win = B3(:,o-w:o); u1 = (B3(:,o)-M2.m0)./M2.bs; u0 = (B3(:,o-1)-M2.m0)./M2.bs;
    bn = B3(:,o); bf = B3(:,o); Af = decode(C,fitWindow(C,win)); xn = zeros(C.r,H); xf = xn;
    for h = 1:H
        u2 = step(u1,u0); u0 = u1; u1 = u2; win = [win(:,2:end) M2.m0+M2.bs.*u1];
        bn = decode(C,fitWindow(C,win))*bn; xn(:,h) = bn; bf = Af*bf; xf(:,h) = bf;
    end
    nexttile; tt = o:o+H;
    plot(B3(i2(1),o-60:o),B3(i2(2),o-60:o),'-','Color',[0.6 0.6 0.6]); hold on
    plot(B3(i2(1),tt),B3(i2(2),tt),'k-o','MarkerSize',4,'LineWidth',1.5);
    plot([B3(i2(1),o) xn(i2(1),:)],[B3(i2(2),o) xn(i2(2),:)],'-s','MarkerSize',4,'LineWidth',1.5);
    plot([B3(i2(1),o) xf(i2(1),:)],[B3(i2(2),o) xf(i2(2),:)],':x','MarkerSize',4,'LineWidth',1.2);
    plot(B3(i2(1),o),B3(i2(2),o),'p','MarkerSize',14,'MarkerFaceColor','y','MarkerEdgeColor','k');
    grid on; xlabel('POD coefficient a_1'); ylabel('POD coefficient a_2'); title(sprintf('Run 3, origin at snapshot %d',o));
    xl = xlim; yl = ylim; pad = 0.15;
    xlim(xl+[-1 1]*pad*diff(xl)); ylim(yl+[-1 1]*pad*diff(yl));
    if j == 1, legend({'Past 12 time units','Truth (4 time units)',['Snapshot NN + ' char(195) ' refit'],'Frozen DMD','Origin (= persistence)'},'Location','best','Interpreter','none'); end
end
sgtitle('Kolmogorov flow: 20-step forecasts in the two most energetic coordinates');
exportgraphics(f,pdf,'ContentType','image','Resolution',200,'BackgroundColor','white','Append',true); close(f);
disp(pdf)

% =============================================================== helpers
function C = makeC(bas)
C.r = bas.r; C.blocks = bas.blocks; next = 1;
for j = 1:numel(C.blocks)
    b = C.blocks{j}; n = (2-b.real_mode)*b.m^2; C.blocks{j}.indices = next:next+n-1; next = next+n;
end
C.q = next-1;
end

function p = fitWindow(C,Bw)
X = Bw(:,1:end-1); Y = Bw(:,2:end); p = zeros(C.q,1);
for j = 1:numel(C.blocks)
    b = C.blocks{j}; m = b.m;
    if b.real_mode, x = X(b.rows,:); y = Y(b.rows,:);
    else
        x = (X(b.rows(1:m),:)+1i*X(b.rows(m+1:end),:))/sqrt(2);
        y = (Y(b.rows(1:m),:)+1i*Y(b.rows(m+1:end),:))/sqrt(2);
    end
    [Uu,D,Vv] = svd(x,'econ'); sd = diag(D); keep = sd > max(size(x))*eps(max(sd));
    A = ((y*Vv(:,keep))./sd(keep)')*Uu(:,keep)';
    if b.real_mode, p(b.indices) = real(A(:)); else, p(b.indices) = [real(A(:));imag(A(:))]; end
end
end

function A = decode(C,p)
A = zeros(C.r);
for j = 1:numel(C.blocks)
    b = C.blocks{j}; m = b.m; v = p(b.indices); re = reshape(v(1:m*m),m,m);
    if b.real_mode, A(b.rows,b.rows) = re;
    else, im = reshape(v(m*m+1:end),m,m); A(b.rows,b.rows) = [re,-im;im,re]; end
end
end

function v = ensembleOut(nets,x)
v = 0; dx = dlarray(x,"CB");
for s = 1:numel(nets), v = v+double(extractdata(forward(nets{s},dx))); end
v = v/numel(nets);
end

