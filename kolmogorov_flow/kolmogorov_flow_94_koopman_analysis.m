% Code 94: what the linear Koopman model (Code 90, B) contains -- spectra, leading Koopman modes, and cost.
% Descriptive analysis on the saved models, training data and run 3. No training; run 4 is not read.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_94'); if ~isfolder(out), mkdir(out); end
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
M77 = load(fullfile(root,'long_77','long_77_models.mat'),'final','cfg','m0','bs');
M87 = load(fullfile(root,'long_87','long_87_models.mat'),'Ag'); M90 = load(fullfile(root,'long_90','long_90_models.mat'),'models','K0');
ri = find(L.cfg.ranks == 200); bas = L.bases{ri}; r = bas.r; B3 = L.Bs{ri,3}; s3 = L.steps{3};
m0 = M77.m0; bs = M77.bs; nets5 = M77.final{M77.cfg.ds == 5}; models = M90.models; Ag = M87.Ag; H = 20;
origins = 51:20:size(B3,2)-H;

%% 1. Spectra
lamK = cellfun(@(m) eig(m.K),models,'UniformOutput',false); lamG = eig(Ag); lamD = eig(M90.K0);
for s = 1:numel(models), fprintf('Seed %d K: max|lam| %.4f, %d of %d with |lam|>0.95\n',s,max(abs(lamK{s})),sum(abs(lamK{s})>0.95),numel(lamK{s})); end
fprintf('Global piDMD: max|lam| %.4f, %d of %d with |lam|>0.95\n',max(abs(lamG)),sum(abs(lamG)>0.95),numel(lamG));

%% 2. Koopman-mode decomposition of seed 1's forecasts on run 3
K1 = models{1}.K; [V,D] = eig(K1); lam = diag(D); Vi = inv(V); keep = imag(lam) >= -1e-12;   % one of each conjugate pair
P0 = zeros(numel(lam),1); P20 = P0;
for o = origins
    c = Vi*lift(models{1}.net,(B3(:,o)-m0)./bs);
    for j = find(keep)'
        w = 1+(abs(imag(lam(j))) > 1e-12);           % a complex pair counts twice
        v = bs.*V(1:r,j)*c(j);
        P0(j) = P0(j)+w*sum(abs(v).^2); P20(j) = P20(j)+w*sum(abs(v*lam(j)^H).^2);
    end
end
P0 = P0/numel(origins); P20 = P20/numel(origins); [~,ord] = sort(P20,'descend'); ord = ord(keep(ord));
top = ord(1:10); ang = abs(angle(lam(top)));
mode_table = table((1:10)',abs(lam(top)),ang,2*pi./max(ang,eps),log(0.5)./log(abs(lam(top))),P20(top)/sum(P20),P0(top)/sum(P0), ...
    'VariableNames',{'rank','abs_lambda','angle_rad_per_step','period_steps','half_life_steps','share_at_20_steps','share_at_0_steps'});
disp(mode_table); fprintf('Modes with |lam| > 0.95 carry %.1f%% of the 20-step mode energy.\n',100*sum(P20(abs(lam)>0.95))/sum(P20));

%% 3. Field pictures of the three leading modes (first velocity component), if the inverse projection checks out
Qs = readQ(root,3,s3(origins(1)),dop); cs = B3(:,origins(1)); Qr = recon(cs,bas);
chk = norm(proj(Qr,bas)-cs)/norm(cs); fprintf('Inverse projection check: %.2e; field floor %.3f\n',chk,norm(Qs-Qr)/norm(Qs));
if chk < 1e-8
    f1 = figure('Color','w','Position',[100 100 1000 300]); tiledlayout(1,3,'TileSpacing','compact');
    for k = 1:3
        q = recon(real(V(1:r,top(k)).*bs),bas); q = reshape(q,256,256,2);
        nexttile; imagesc(q(:,:,1)'); axis image off; colormap(gca,parula);
        title(sprintf('|\\lambda| = %.3f, period %.0f steps',abs(lam(top(k))),2*pi/max(abs(angle(lam(top(k)))),eps)));
    end
    exportgraphics(f1,fullfile(out,'koopman_modes_top3.pdf'));
end
f2 = figure('Color','w','Position',[100 100 500 450]); hold on; t = linspace(0,2*pi,400); plot(cos(t),sin(t),'k-');
plot(real(lamG),imag(lamG),'o','Color',[0.5 0.5 0.5]); sz = 10+300*P20/max(P20);
scatter(real(lam(keep)),imag(lam(keep)),sz(keep),'k','filled'); scatter(real(lam(keep)),-imag(lam(keep)),sz(keep),'k','filled');
axis equal; xlim([-0.2 1.05]); ylim([-0.6 0.6]); xlabel('Re \lambda'); ylabel('Im \lambda'); legend({'unit circle','global DMD','learned Koopman K (size = share at 20 steps)'},'Location','southwest');
exportgraphics(f2,fullfile(out,'koopman_spectrum.pdf'));

%% 4. Cost: wall time per 20-step forecast (50 run-3 origins, averaged)
oo = origins(1:50); tB = 0; tE = 0; tN = 0; tA = 0;
[Vs,Ds] = cellfun(@(m) eig(m.K),models,'UniformOutput',false); Vis = cellfun(@inv,Vs,'UniformOutput',false);
for o = oo
    u0 = (B3(:,o)-m0)./bs;
    tic; Ub = unprojected(models,u0,H); tB = tB+toc;                       % step through h = 1..20
    tic; v = 0; for s = 1:numel(models), z = Vs{s}*(diag(Ds{s}).^H.*(Vis{s}*lift(models{s}.net,u0))); v = v+real(z(1:r)); end, tE = tE+toc;   % jump straight to h = 20
    tic; Ua = projected(models,u0,H); tA = tA+toc; %#ok<NASGU>
    tic; Uw = (B3(:,o-4:o)-m0)./bs; for h = 1:H, u = Uw(:,end)+ensembleOut(nets5,lagVec(Uw)); Uw = [Uw(:,2:end) u]; end, tN = tN+toc;
    assert(norm(v/numel(models)-Ub(:,end)) < 1e-6*norm(Ub(:,end)),'Closed-form horizon disagrees with stepping.');
end
n = numel(oo); timing = table(["B, stepping 20 times";"B, closed form (straight to step 20)";"A, projected";"Snapshot NN, d = 5"],1e3*[tB;tE;tA;tN]/n,'VariableNames',{'forecast','ms_per_20_step_forecast_5_seeds'});
disp(timing);
save(fullfile(out,'long_94_results.mat'),'lamK','lamG','lamD','mode_table','timing','P0','P20','-v7');
writetable(mode_table,fullfile(out,'mode_table.csv')); writetable(timing,fullfile(out,'timing.csv'));
fprintf('Code 94 finished. Results in %s\n',out);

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

function c = proj(Q,bas)
F = fft(reshape(Q,256,256,2),[],2)/sqrt(256); c = zeros(bas.r,1);
for t = 1:numel(bas.blocks)
    b = bas.blocks{t}; f = reshape(F(:,b.f,:),512,1);
    if b.real_mode, c(b.rows) = b.U'*real(f); else, z = b.U'*f; c(b.rows) = sqrt(2)*[real(z);imag(z)]; end
end
end

% =============================================================== helpers (Code 90)
function P = lift(net,X), P = [X; double(extractdata(forward(net,dlarray(X,"CB"))))]; end

function U = projected(models,u,H)
U = zeros(numel(u),H);
for h = 1:H
    v = 0; for s = 1:numel(models), z = models{s}.K*lift(models{s}.net,u); v = v+z(1:models{s}.r); end
    u = v/numel(models); U(:,h) = u;
    if ~all(isfinite(u)), U(:,h:end) = Inf; return; end
end
end

function U = unprojected(models,u,H)
U = zeros(numel(u),H); ps = cellfun(@(m) lift(m.net,u),models,'UniformOutput',false);
for h = 1:H
    v = 0; for s = 1:numel(models), ps{s} = models{s}.K*ps{s}; v = v+ps{s}(1:models{s}.r); end
    U(:,h) = v/numel(models);
end
end

function v = ensembleOut(nets,x)
v = 0; dx = dlarray(x,"CB");
for s = 1:numel(nets), v = v+double(extractdata(forward(nets{s},dx))); end
v = v/numel(nets);
end

function Q = readQ(root,i,ts,op)
Q = zeros(2*256*256,numel(ts));
for j = 1:numel(ts)
    s = diablo_restart('read',fullfile(root,sprintf('long_run_%d',i),sprintf('diablo.saved.%07d',ts(j))));
    Q(:,j) = [reshape(diablo_transform('inverse',s.u_hat,op),[],1); reshape(diablo_transform('inverse',s.w_hat,op),[],1)];
end
end

function v = lagVec(Uw), v = reshape(fliplr(Uw),[],1); end
