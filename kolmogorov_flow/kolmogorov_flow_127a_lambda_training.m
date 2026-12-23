% Code 127a: the flow's error-growth rate from twins started on TRAINING run 1 (amendment to PROTOCOL_127).
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); op = diablo_operators(dc);
out = fullfile(root,'long_127'); if ~isfolder(out), mkdir(out); end
assert(~isfile(fullfile(out,'lambda_flow_run1.mat')),'Code 127a has already been run.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'steps'); s1 = L.steps{1}; src = fullfile(root,'long_run_1');
O = [1001 3001 5001 7001]; NS = 40; dt = 0.2; e2 = 1e-2; tic;
fileOf = @(k) fullfile(src,sprintf('diablo.saved.%07d',s1(k)));
s0 = diablo_restart('read',fileOf(O(1))); d = zeros(1,2);
for sg = [1 -1], [u,w] = velFromOmega(s0.omega,op,sg,s0.u_hat(1,1),s0.w_hat(1,1)); d((3-sg)/2) = norm([u(:)-s0.u_hat(:);w(:)-s0.w_hat(:)])/norm([s0.u_hat(:);s0.w_hat(:)]); end
[dm,isg] = min(d); sgn = 3-2*isg; fprintf('velocity from vorticity: relative difference %.1e (sign %+d)\n',dm,sgn); assert(dm < 1e-2);
E = nan(NS,numel(O)); lamS = nan(1,numel(O));
for io = 1:numel(O)
    o = O(io); sraw = diablo_restart('read',fileOf(o)); s0 = sraw; [s0.u_hat,s0.w_hat] = velFromOmega(sraw.omega,op,sgn,sraw.u_hat(1,1),sraw.w_hat(1,1));
    QA = runTwin(src,s0,NS,dc,op); s = s0; rng(100*io+4);
    R = diablo_transform('inverse',s0.omega.*exp(2i*pi*rand(size(s0.omega))),op); Rh = diablo_transform('forward',R,op);
    Rh = Rh*e2*norm(diablo_transform('inverse',s0.omega,op),'fro')/norm(diablo_transform('inverse',Rh,op),'fro');
    s.omega = s0.omega+Rh; [s.u_hat,s.w_hat] = velFromOmega(s.omega,op,sgn,s0.u_hat(1,1),s0.w_hat(1,1));
    Q = runTwin(src,s,NS,dc,op); E(:,io) = (vecnorm(Q-QA)./vecnorm(QA))'; lamS(io) = log(E(40,io)/E(5,io))/(7);
    fprintf('start %d: P2 error at t = 1, 2, 4, 8: %.2e %.2e %.2e %.2e; growth %.3f per time unit (%.0f s)\n',o,E([5 10 20 40],io),lamS(io),toc);
end
me = mean(E,2); lamFlow = log(me(40)/me(5))/7;
fprintf('lambda_flow (run 1, mean curve, t = 1 to 8): %.3f per time unit; per-start mean %.3f (run 3, Code 122: 0.31)\n',lamFlow,mean(lamS));
save(fullfile(out,'lambda_flow_run1.mat'),'E','lamS','lamFlow','O','-v7'); fprintf('Code 127a finished (%.0f s).\n',toc);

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
