% Code 122: twin experiments with the Fortran solver: predictability of the flow itself (PROTOCOL_122_predictability.md).
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); op = diablo_operators(dc);
out = fullfile(root,'long_122'); if ~isfolder(out), mkdir(out); end
assert(~isfile(fullfile(out,'long_122_results.mat')),'Code 122 has already been run.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg'); ri = find(L.cfg.ranks == 200); bas = L.bases{ri}; r = bas.r;
s3 = L.steps{3}; B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2}; B3 = L.Bs{ri,3}; src = fullfile(root,'long_run_3');
O = [611 1411 2011 2811]; NS = 40; dt = 0.2; names = ["A2","P6","P4","P2","T200"]; eps = [1e-6 1e-4 1e-2]; tic;
fileOf = @(k) fullfile(src,sprintf('diablo.saved.%07d',s3(k)));
vel = @(s) [reshape(diablo_transform('inverse',s.u_hat,op),[],1); reshape(diablo_transform('inverse',s.w_hat,op),[],1)];

%% 0. Consistency: velocities from vorticity, and vorticity from velocities
s0 = diablo_restart('read',fileOf(O(1))); d = zeros(1,2);
for sg = [1 -1], [u,w] = velFromOmega(s0.omega,op,sg,s0.u_hat(1,1),s0.w_hat(1,1)); d((3-sg)/2) = norm([u(:)-s0.u_hat(:);w(:)-s0.w_hat(:)])/norm([s0.u_hat(:);s0.w_hat(:)]); end
[dm,isg] = min(d); sgn = 3-2*isg; om2 = op.dx.*s0.w_hat-op.dz.*s0.u_hat; dom = norm(om2(:)-s0.omega(:))/norm(s0.omega(:));
fprintf('velocity from vorticity: relative difference %.1e (sign %+d; other sign %.1e); vorticity from velocity %.1e\n',dm,sgn,max(d),dom);
assert(dm < 1e-2,'Stored velocities and vorticity disagree by more than 1%%.');   % amendment: stored triple consistent only to ~1e-3; all twins start from omega-consistent states

%% 1. Twin runs
E = nan(numel(names),NS,numel(O)); Edata = nan(NS,numel(O)); Eraw = Edata; Ttrue = cell(numel(O),1); runtime = [];
for io = 1:numel(O)
    o = O(io); sraw = diablo_restart('read',fileOf(o)); Qd = readQ3(root,s3(o+(1:NS)),op); Ttrue{io} = Qd;
    s0 = sraw; [s0.u_hat,s0.w_hat] = velFromOmega(sraw.omega,op,sgn,sraw.u_hat(1,1),sraw.w_hat(1,1));   % consistent reference state
    t1 = tic; QA = runTwin(src,s0,NS,dc,op); runtime(end+1) = toc(t1); %#ok<SAGROW>
    QR = runTwin(src,sraw,NS,dc,op); Edata(:,io) = (vecnorm(QR-Qd)./vecnorm(Qd))'; Eraw(:,io) = (vecnorm(QR-QA)./vecnorm(QA))';
    for t = 1:numel(names)
        s = s0;
        switch names(t)
            case "A2"
            case {"P6","P4","P2"}
                e = eps(t-1); rng(100*io+t);
                R = diablo_transform('inverse',s0.omega.*exp(2i*pi*rand(size(s0.omega))),op); Rh = diablo_transform('forward',R,op);
                Rh = Rh*e*norm(diablo_transform('inverse',s0.omega,op),'fro')/norm(diablo_transform('inverse',Rh,op),'fro');
                s.omega = s0.omega+Rh; [s.u_hat,s.w_hat] = velFromOmega(s.omega,op,sgn,s0.u_hat(1,1),s0.w_hat(1,1));
            case "T200"
                Qr = recon(B3(:,o),bas); uh = diablo_transform('forward',Qr(:,:,1),op); wh = diablo_transform('forward',Qr(:,:,2),op);
                s.omega = op.dx.*wh-op.dz.*uh; [s.u_hat,s.w_hat] = velFromOmega(s.omega,op,sgn,uh(1,1),wh(1,1));
        end
        if names(t) ~= "A2", e0 = norm(vel(s)-vel(s0))/norm(vel(s0)); fprintf('  start %d %s: initial error %.2e\n',o,names(t),e0); end
        Q = runTwin(src,s,NS,dc,op); E(t,:,io) = vecnorm(Q-QA)./vecnorm(QA);
    end
    fprintf('start %d: stored vs consistent start, after 1/10/40 saves %.2e / %.2e / %.2e\n',o,Eraw([1 10 40],io));
    fprintf('start %d done: stored start vs data at 1/10/40 saves %.2e / %.2e / %.2e; A2 vs A max %.1e; T200 at 1/5/10/20/40 %s (one solver run %.0f s; total %.0f s)\n', ...
        o,Edata([1 10 40],io),max(E(1,:,io)),mat2str(E(5,[1 5 10 20 40],io),2),runtime(end),toc);
end

%% 2. Best data-driven model from the same starts (rank 200, energy-weighted, Code 119), error vs the saved data
m0 = mean([B1 B2],2); bs = std([B1 B2],0,2); pre = bs/sqrt(mean(bs.^2)); Ms = cell(1,5);
for q = 1:5, rf = rfMake(0.25,5000,1:r,pre,q); [G,A] = rfGram({(B1-m0)./bs,(B2-m0)./bs},rf); Ms{q} = rfSolve(G,A,1e-6,rf,r); clear G A, end
Em = nan(NS,numel(O)); Eperf = Em;
for io = 1:numel(O)
    o = O(io); X = B3(:,o+(1:NS)); Xh = m0+bs.*rfRoll(Ms,(B3(:,o)-m0)./bs,NS); e2 = sum(Ttrue{io}.^2,1); pe = max(e2-sum(X.^2,1),0);
    Em(:,io) = sqrt((sum((Xh-X).^2,1)+pe)./e2)'; Eperf(:,io) = sqrt(pe./e2)';
end

%% 3. Summary
tt = dt*(1:NS); mE = mean(E,3); mD = mean(Edata,2)'; mM = mean(Em,2)';
k = find(mE(2,:) > 1e-5 & mE(2,:) < 1e-2); lam = NaN; if numel(k) >= 3, p = polyfit(tt(k),log(mE(2,k)),1); lam = p(1); end
first = @(v) tt(find(v > 0.5,1,'first'));
fprintf('\nError-growth rate (P6, error 1e-5 to 1e-2, %d points): %.2f per time unit -> Lyapunov time %.2f time units\n',numel(k),lam,1/lam);
lab = ["A2 (repeat)","P6 (1e-6)","P4 (1e-4)","P2 (1e-2)","T200 (200 POD modes)"];
for t = 2:numel(names)
    pt = first(mE(t,:)); if isempty(pt), pt = NaN; end
    fprintf('%-22s error at t = 1, 2, 4, 8: %.2e %.2e %.2e %.2e | reaches 0.5 at t = %.1f\n',lab(t),mE(t,[5 10 20 40]),pt);
end
pt = first(mM); if isempty(pt), pt = NaN; end
fprintf('%-22s error at t = 1, 2, 4, 8: %.2e %.2e %.2e %.2e | reaches 0.5 at t = %.1f\n',"Best model vs data",mM([5 10 20 40]),pt);
fprintf('%-22s error at t = 1, 2, 4, 8: %.2e %.2e %.2e %.2e\n',"Solver A vs data",mD([5 10 20 40]));
save(fullfile(out,'long_122_results.mat'),'E','Edata','Eraw','Em','Eperf','O','names','lam','runtime','sgn','-v7');

f = figure('Color','w','Position',[50 50 1000 600],'Visible','off'); try, f.Theme = 'light'; catch, end; ax = axes(f); hold(ax,'on');
c = {[0.6 0.6 0.6],[37 125 224]/255,[120 80 200]/255,[0 184 148]/255,[244 114 48]/255};
for t = 2:numel(names), semilogy(ax,tt,mE(t,:),'-','Color',c{t},'LineWidth',2,'DisplayName',"Exact equations, start "+lab(t)); end
semilogy(ax,tt,mM,'k-','LineWidth',2.5,'DisplayName',"Best data-driven model (rank 200, energy-weighted)");
semilogy(ax,tt,mD,'k:','LineWidth',1.5,'DisplayName',"Exact equations from the exact start vs archived run");
set(ax,'YScale','log'); ylim(ax,[1e-7 2]); yline(ax,0.5,'--','half the field wrong'); xlabel(ax,'forecast time (time units)'); ylabel(ax,'relative velocity error');
legend(ax,'Location','southeast','Box','off'); grid(ax,'on'); box(ax,'off'); title(ax,'Run 3, four starts: how fast forecast errors grow','FontWeight','normal');
exportgraphics(f,fullfile(out,'predictability.png'),'Resolution',200); exportgraphics(f,fullfile(out,'predictability.pdf'),'ContentType','vector'); close(f);
fprintf('Code 122 finished (%.0f s).\n',toc);

% =============================================================== twin helpers
function [u,w] = velFromOmega(om,op,sg,u00,w00)
psi = om./op.k2; psi(1,1) = 0; u = sg*op.dz.*psi; w = -sg*op.dx.*psi; u(1,1) = u00; w(1,1) = w00;
end
function Q = runTwin(src,s,NS,dc,op)
w = tempname; mkdir(w); c = onCleanup(@() rmdir(w,'s'));
copyfile(fullfile(src,'diablo_randphase'),fullfile(w,'diablo')); diablo_restart('write',fullfile(w,'diablo.start'),s,dc);
txt = fileread(fullfile(src,'input.dat')); txt = regexprep(txt,'(\n\s*)\d+(\s+0\.002\s)',sprintf('$1%d$2',100*NS),1);
fid = fopen(fullfile(w,'input.dat'),'w'); fwrite(fid,txt); fclose(fid);
for f = {'grid_def','input_per.dat','input_th.dat'}, if isfile(fullfile(src,f{1})), copyfile(fullfile(src,f{1}),w); end, end
[st,~] = system(sprintf('cd "%s" && ./diablo > log.txt 2>&1',w));
d = dir(fullfile(w,'diablo.saved.*')); [~,ix] = sort({d.name}); d = d(ix);
assert(st == 0 && numel(d) >= NS,'Solver run failed (status %d, %d saves): %s',st,numel(d),fileread(fullfile(w,'log.txt')));
d = d(end-NS+1:end); Q = zeros(2*256*256,NS);
for j = 1:NS
    s = diablo_restart('read',fullfile(w,d(j).name));
    Q(:,j) = [reshape(diablo_transform('inverse',s.u_hat,op),[],1); reshape(diablo_transform('inverse',s.w_hat,op),[],1)];
end
end
function Q = readQ3(root,ts,op), Q = readQ(root,3,ts,op); end

% =============================================================== helpers
function F = rfFeat(U,rf), F = sqrt(2/size(rf.W,1))*cos(rf.W*(rf.pre.*U(rf.sel,:))+rf.b); end
function rf = rfMake(scale,N,sel,pre,seed), d = numel(sel); rng(seed); rf.W = scale*randn(N,d)/sqrt(d); rf.b = 2*pi*rand(N,1); rf.sel = sel; rf.pre = pre; end
function [G,A] = rfGram(segs,rf)
n = size(rf.W,1)+size(segs{1},1); G = zeros(n); A = zeros(n);
for q = 1:numel(segs), P = [segs{q}; rfFeat(segs{q},rf)]; X = P(:,1:end-1); Y = P(:,2:end); G = G+X*X'; A = A+Y*X'; end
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
function Qr = recon(x,bas)
F = zeros(256,256,2);
for t = 1:numel(bas.blocks)
    b = bas.blocks{t}; xb = x(b.rows); k = size(b.U,2);
    if b.real_mode, v = b.U*xb; else, v = b.U*((xb(1:k)+1i*xb(k+1:end))/sqrt(2)); end
    F(:,b.f,:) = reshape(v,256,1,2);
end
Qr = ifft(F*sqrt(256),[],2,'symmetric');
end
