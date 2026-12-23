% Code 120: rank 1000 and 2000 POD bases with energy-weighted random-feature EDMD (PROTOCOL_120_many_modes.md).
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_120'); if ~isfolder(out), mkdir(out); end
assert(~isfile(fullfile(out,'long_120_results.mat')),'Code 120 has already been run.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','steps','cfg'); steps = L.steps;
ranks = [200 1000 2000]; nR = numel(ranks); cfg.holdout = 1000; cfg.w = 50; cfg.hz = [1 5 10 20]; H = 20;
k = 256; nq = k/2+1; fw = 2*ones(nq,1); fw([1 end]) = 1; batch = 50; tic;

%% 1. Covariance, captured energy, bases
pool = {steps{1}, steps{2}(1:end-cfg.holdout)}; Cov = cell(nq,1); for j = 1:nq, Cov{j} = complex(zeros(2*k)); end; Etot = 0;
for i = 1:2
    for first = 1:batch:numel(pool{i})
        Q = readQ(root,i,pool{i}(first:min(first+batch-1,end)),dop); Etot = Etot+sum(Q(:).^2); F = fft(reshape(Q,k,k,2,[]),[],2)/sqrt(k);
        for j = 1:nq, f = reshape(F(:,j,:,:),2*k,[]); if fw(j) == 1, f = real(f); end, Cov{j} = Cov{j}+f*f'; end
    end
end
sv = cell(nq,1); vec = cell(nq,1);
for j = 1:nq, [Ev,D] = eig((Cov{j}+Cov{j}')/2,'vector'); [D,o] = sort(real(D),'descend'); keep = 1:min(max(ranks),numel(D)); sv{j} = sqrt(max(D(keep),0)); vec{j} = Ev(:,o(keep)); end
clear Cov
bases = cell(nR,1); capt = zeros(nR,1);
for iR = 1:nR
    counts = allocateRanks(sv,fw,ranks(iR)); bl = {}; next = 1; en = 0;
    for j = find(counts)'
        m = counts(j); wgt = 2-(fw(j) == 1); rows = next:next+wgt*m-1; next = rows(end)+1; en = en+wgt*sum(sv{j}(1:m).^2);
        bl{end+1} = struct('f',j,'rows',rows,'m',m,'real_mode',fw(j) == 1,'U',vec{j}(:,1:m)); %#ok<SAGROW>
    end
    bases{iR} = struct('r',ranks(iR),'counts',counts,'blocks',{bl}); capt(iR) = en/Etot;
    fprintf('rank %d: %d wavenumber blocks, training energy captured %.4f (missing %.4f, rms fraction %.3f) (%.0f s)\n',ranks(iR),nnz(counts),capt(iR),1-capt(iR),sqrt(1-capt(iR)),toc);
end
assert(isequal(bases{1}.counts,L.bases{L.cfg.ranks == 200}.counts),'rank-200 allocation differs from Code 71');

%% 2. Projections and field energies (runs 1-4)
Bs = cell(nR,4); FE = cell(4,1);
for i = 1:4
    n = numel(steps{i}); for iR = 1:nR, Bs{iR,i} = zeros(ranks(iR),n); end; FE{i} = zeros(1,n);
    for first = 1:batch:n
        cols = first:min(first+batch-1,n); Q = readQ(root,i,steps{i}(cols),dop); FE{i}(cols) = sum(Q.^2,1);
        for iR = 1:nR, Bs{iR,i}(:,cols) = projectQ(Q,bases{iR}); end
    end
    fprintf('projected run %d (%.0f s)\n',i,toc);
end

%% 3. Fits, scores, and the figure forecasts
o0 = 2011; Hf = 40; Fig = cell(nR,1); Qt = nan(nR,numel(cfg.hz),2); Floor = Qt; OQ = cell(nR,2);
for iR = 1:nR
    r = ranks(iR); B1 = Bs{iR,1}; B2 = Bs{iR,2}; m0 = mean([B1 B2],2); bs = std([B1 B2],0,2); pre = bs/sqrt(mean(bs.^2)); Ms = cell(1,5);
    for q = 1:5, rf = rfMake(0.25,5000,r,q); rf.W = rf.W.*pre'; [G,A] = rfGram({(B1-m0)./bs,(B2-m0)./bs},rf); Ms{q} = rfSolve(G,A,1e-6,rf,r); clear G A; end
    for kk = 1:2
        i = kk+2; B = Bs{iR,i}; org = cfg.w+1:20:numel(steps{i})-H; no = numel(org); err = zeros(H,no); fe = err; pe = err;
        for j = 1:no
            o = org(j); X = B(:,o+(1:H)); Xh = m0+bs.*rfRoll(Ms,(B(:,o)-m0)./bs,H);
            err(:,j) = sum((Xh-X).^2,1)'; fe(:,j) = FE{i}(o+(1:H))'; pe(:,j) = max(fe(:,j)-sum(X.^2,1)',0);
        end
        for ih = 1:numel(cfg.hz), h = 1:cfg.hz(ih); Qt(iR,ih,kk) = sqrt(sum(err(h,:)+pe(h,:),'all')/sum(fe(h,:),'all')); Floor(iR,ih,kk) = sqrt(sum(pe(h,:),'all')/sum(fe(h,:),'all')); end
        OQ{iR,kk} = sqrt(sum(err+pe,1)./sum(fe,1));
    end
    Fig{iR} = m0+bs.*rfRoll(Ms,(Bs{iR,3}(:,o0)-m0)./bs,Hf);
    fprintf('rank %d: Q20 run 3 %.4f, run 4 %.4f | floor %.4f, %.4f (%.0f s)\n',r,Qt(iR,end,1),Qt(iR,end,2),Floor(iR,end,1),Floor(iR,end,2),toc);
    clear Ms
end
fprintf('control: rank-200 energy-weighted Q20 %.4f / %.4f vs Code 119 0.3878 / 0.4494\n',Qt(1,end,1),Qt(1,end,2));
verdict = strings(nR,1); G = nan(nR,2,3);
for iR = 2:nR
    for kk = 1:2, G(iR,kk,:) = bootGain(OQ{iR,kk},OQ{1,kk}); end
    g = squeeze(G(iR,:,:));
    if all(g(:,1) < -0.01) && all(g(:,3) < 0), verdict(iR) = "more modes help"; elseif all(g(:,1) > 0.01) && all(g(:,2) > 0), verdict(iR) = "more modes hurt"; else, verdict(iR) = "tie"; end
    fprintf('rank %d vs 200 (both energy-weighted): run 3 %+.1f%% [%+.1f, %+.1f], run 4 %+.1f%% [%+.1f, %+.1f] -> %s\n',ranks(iR),100*g',verdict(iR));
end
for kk = 1:2
    tbl = array2table([Qt(:,:,kk) Floor(:,end,kk)],'VariableNames',["Q_"+cfg.hz,"Floor_20"]); tbl = addvars(tbl,"Rank "+ranks'+", energy-weighted",'Before',1,'NewVariableNames','forecast');
    fprintf('\nRun %d\n',kk+2); disp(tbl); writetable(tbl,fullfile(out,sprintf('run%d_table.csv',kk+2)));
end

%% 4. Vorticity figure
Qf = readQ(root,3,steps{3}(o0:o0+Hf),dop); e2 = sum(Qf(:,2:end).^2,1); vort = @(U) vortField(U,dc.lx,dc.lz); cl = prctile(abs(vort(reshape(Qf(:,1),256,256,2))),99.5,'all');
Xp = Bs{3,3}(:,o0+(1:Hf)); ePerf = sqrt(max(e2-sum(Xp.^2,1),0)./e2);
er = @(iR) sqrt((sum((Fig{iR}-Bs{iR,3}(:,o0+(1:Hf))).^2,1)+max(e2-sum(Bs{iR,3}(:,o0+(1:Hf)).^2,1),0))./e2);
R = {struct('nm',"Actual flow",'F',[],'bas',[],'e',[]), struct('nm',"Actual flow on 2000 POD modes (perfect forecast)",'F',Xp,'bas',bases{3},'e',ePerf), ...
     struct('nm',"Random features, 2000 modes (energy-weighted)",'F',Fig{3},'bas',bases{3},'e',er(3)), ...
     struct('nm',"Random features, 1000 modes (energy-weighted)",'F',Fig{2},'bas',bases{2},'e',er(2)), ...
     struct('nm',"Random features, 200 modes (energy-weighted)",'F',Fig{1},'bas',bases{1},'e',er(1))};
hs = [1 5 10 20 40];
f = figure('Color','w','Position',[50 50 1700 1720],'Visible','off'); try, f.Theme = 'light'; catch, end
tl = tiledlayout(f,numel(R),numel(hs),'TileSpacing','tight','Padding','compact');
for i = 1:numel(R)
    for j = 1:numel(hs)
        h = hs(j); ax = nexttile(tl);
        if i == 1, W = vort(reshape(Qf(:,h+1),256,256,2)); else, W = vort(recon(R{i}.F(:,h),R{i}.bas)); end
        imagesc(ax,W'); axis(ax,'image'); set(ax,'YDir','normal','XTick',[],'YTick',[]); clim(ax,[-cl cl]); colormap(ax,redblue());
        if i == 1, title(ax,sprintf('%d step%s ahead (t + %.1f)',h,repmat('s',1,h>1),0.2*h),'FontWeight','normal','FontSize',14); end
        if j == 1, ylabel(ax,cellstr(split(replace(R{i}.nm,' (','|('),'|')),'FontSize',12); end
        if i > 1, text(ax,8,244,sprintf('error %.2f',R{i}.e(h)),'FontSize',11,'BackgroundColor','w','Margin',1); end
    end
end
title(tl,'Kolmogorov flow, run 3, start time 402: vorticity with 200, 1000 and 2000 POD modes','FontSize',15);
exportgraphics(f,fullfile(out,'vorticity_many_modes.png'),'Resolution',150,'BackgroundColor','white');
exportgraphics(f,fullfile(out,'vorticity_many_modes.pdf'),'ContentType','image','Resolution',200,'BackgroundColor','white'); close(f);
save(fullfile(out,'long_120_results.mat'),'Qt','Floor','OQ','G','verdict','capt','ranks','cfg','-v7');
fprintf('Code 120 finished (%.0f s).\n',toc);

% =============================================================== helpers
function F = rfFeat(U,rf), F = sqrt(2/size(rf.W,1))*cos(rf.W*U+rf.b); end
function rf = rfMake(scale,N,r,seed), rng(seed); rf.W = scale*randn(N,r)/sqrt(r); rf.b = 2*pi*rand(N,1); end
function [G,A] = rfGram(segs,rf)
n = size(rf.W,1)+size(rf.W,2); G = zeros(n); A = zeros(n);
for q = 1:numel(segs), P = [segs{q}; rfFeat(segs{q},rf)]; G = G+P(:,1:end-1)*P(:,1:end-1)'; A = A+P(:,2:end)*P(:,1:end-1)'; end
end
function M = rfSolve(G,A,lam,rf,r), M.rf = rf; M.r = r; M.K = A/(G+lam*mean(diag(G))*eye(size(G))); end
function U = rfRoll(Ms,u,H)
U = zeros(numel(u),H); ps = cellfun(@(m) [u; rfFeat(u,m.rf)],Ms,'UniformOutput',false);
for h = 1:H, v = 0; for q = 1:numel(Ms), ps{q} = Ms{q}.K*ps{q}; v = v+ps{q}(1:Ms{q}.r); end, U(:,h) = v/numel(Ms); end
end
function g = bootGain(a,b)
no = numel(a); d = a-b; rng(1); nb = ceil(no/5); bt = zeros(10000,1);
for t = 1:10000, s0 = randi(no-4,nb,1); ix = reshape((s0+(0:4))',[],1); ix = ix(1:no); bt(t) = mean(d(ix))/mean(b(ix)); end
g = [mean(d)/mean(b), prctile(bt,[2.5 97.5])];
end
function C = projectQ(Q,bas)
F = fft(reshape(Q,256,256,2,[]),[],2)/sqrt(256); C = zeros(bas.r,size(Q,2));
for t = 1:numel(bas.blocks)
    b = bas.blocks{t}; fb = reshape(F(:,b.f,:,:),512,[]);
    if b.real_mode, C(b.rows,:) = b.U'*real(fb); else, c = b.U'*fb; C(b.rows,:) = sqrt(2)*[real(c);imag(c)]; end
end
end
function Q = readQ(root,i,ts,op)
Q = zeros(2*256*256,numel(ts));
for j = 1:numel(ts)
    s = diablo_restart('read',fullfile(root,sprintf('long_run_%d',i),sprintf('diablo.saved.%07d',ts(j))));
    Q(:,j) = [reshape(diablo_transform('inverse',s.u_hat,op),[],1); reshape(diablo_transform('inverse',s.w_hat,op),[],1)];
end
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
function counts = allocateRanks(s,weights,budget)
singles = zeros(0,2); pairs = zeros(0,2);
for j = 1:numel(s)
    keep = min(numel(s{j}),floor(budget/weights(j))); values = [s{j}(1:keep).^2,repmat(j,keep,1)];
    if weights(j) == 1, singles = [singles;values]; else, pairs = [pairs;values]; end %#ok<AGROW>
end
[~,order] = sort(singles(:,1),'descend'); singles = singles(order,:); [~,order] = sort(pairs(:,1),'descend'); pairs = pairs(order,:);
e1 = [0;cumsum(singles(:,1))]; e2 = [0;2*cumsum(pairs(:,1))]; best = -Inf; chosen = [];
for n1 = 0:min(budget,size(singles,1))
    n2 = (budget-n1)/2;
    if n2 ~= floor(n2) || n2 > size(pairs,1), continue; end
    if e1(n1+1)+e2(n2+1) > best, best = e1(n1+1)+e2(n2+1); chosen = [singles(1:n1,2);pairs(1:n2,2)]; end
end
counts = accumarray(chosen,1,[numel(s),1]); assert(sum(weights.*counts) == budget);
end
