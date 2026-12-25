% Code 156b: the added comparison of PROTOCOL_156_diffusion_sol.md on run 34. Forecasts run 34 with Code 157's final models
% (tuned on Sol, exactly as saved) and scores them like Code 156: same start points, full-field error, 1% rule and block
% bootstrap. Verdicts: the diffusion model (one network, mean of 16 samples) against seed 1 of every other model (two-scale: its
% large scales from seed 1); the 5-seed averages are printed without a verdict. Nothing is fitted or chosen here.
% Runs only after Code 156's registered scoring (long_156/long_156_results.mat), whose diffusion scores it must reproduce. The run
% is read once and kept in long_156b/test_34.mat; models that are not finished yet are skipped and added by a later run.
% Dry run (C156B_DRY=1): the dry-run models of Codes 157a-c, f, g; run 7 stands in for run 34, persistence for the diffusion model.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
DRY = strcmp(getenv('C156B_DRY'),'1'); dc = diablo_config('case1'); dop = diablo_operators(dc); sfx = ''; if DRY, sfx = '_dry'; end
sd = '/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow/sol_diffusion'; dirOf = @(c) fullfile(root,['long_157' c sfx]);
out = fullfile(root,['long_156b' sfx]); if ~isfolder(out), mkdir(out); end
TE = 34; maxTe = Inf; if DRY, TE = 7; maxTe = 600; end
H = 40; k = 256; batch = 50; s64 = (k/64)^2; s128 = (k/128)^2; T0 = tic;
fReg = fullfile(root,'long_156','long_156_results.mat'); assert(DRY || isfile(fReg),'Code 156''s registered scoring comes first');
%% 1. Run 34: rank-4000 coordinates, field energies, 64 x 64 band (read once); the 128 x 128 fields are Code 156's test file
M = matfile(fullfile(dirOf('a'),'coords_157a.mat')); bases = M.bases; bt = bases{end}; f34 = fullfile(out,'test_34.mat');
if DRY && isfile(f34), delete(f34); end
if ~isfile(f34)
    s = stepsOf(root,TE); s = s(1:min(end,maxTe)); n = numel(s); X = zeros(bt.r,n); FE = zeros(1,n); V64 = zeros(64,64,2,n,'single'); V128 = zeros(128,128,2,n,'single');
    for f = 1:batch:n
        c = f:min(f+batch-1,n); Q = readQ(root,TE,s(c),dop); FE(c) = sum(Q.^2,1); X(:,c) = projectQ(Q,bt); V64(:,:,:,c) = single(downsample(Q,64)); V128(:,:,:,c) = single(downsample(Q,128));
    end
    if ~DRY
        f5 = fullfile(sd,'kf128_test34.h5'); V5 = h5read(f5,'/run_34/V'); fe5 = h5read(f5,'/run_34/FE');
        assert(isequal(size(V5),size(V128)) && max(abs(fe5(:)'-FE)) <= 1e-9*max(FE) && max(abs(V5(:)-V128(:))) <= 1e-4*max(abs(V5(:))),'the run differs from Code 156''s test file'); V128 = V5; clear V5
    end
    save(f34,'X','FE','V64','V128','s','-v7.3'); fprintf('run %d read: %d saves (%.0f s)\n',TE,n,toc(T0));
else
    load(f34,'X','FE','V64','V128'); n = size(X,2); fprintf('run %d loaded (read before): %d saves\n',TE,n);
end
org = 51:20:n-H; no = numel(org); fe = zeros(H,no); for h = 1:H, fe(h,:) = FE(org+h); end
E = struct(); E1 = struct(); % squared full-field error (leads x origins): average of the seeds, seed 1
restC = @(rows) outside(X(rows,:),org,H,fe); restV = @(V,sc) fe-sc*energy(V,org,H);
%% 2. The diffusion model's forecasts (Code 156)
if DRY
    P = repmat(reshape(V128(:,:,:,org),128,128,2,no,1),1,1,1,1,H); E.diffusion = s128*insideErr(P,V128,org,H)+restV(V128,s128); one = E.diffusion; clear P
else
    J = jsondecode(fileread(fullfile(sd,'test34','scores.json'))); assert(isequal(J.jobs(:,2)'+1,org),'the diffusion model''s origins differ');
    P = permute(readNpy(fullfile(sd,'test34','ensemble_mean.npy')),[1 2 3 5 4]); E.diffusion = s128*insideErr(P,V128,org,H)+restV(V128,s128); clear P
    R = load(fReg,'Qs'); d = max(abs(qh(E.diffusion,fe,20)-R.Qs.Q20(1,:))./R.Qs.Q20(1,:)); fprintf('diffusion Q20 per origin against Code 156''s scoring: largest relative difference %.1e\n',d); assert(d < 1e-4);
    one = E.diffusion+J.spread'; % one sample instead of the mean of 16: the samples' mean squared distance from their mean is added
end
E1.diffusion = E.diffusion;
%% 3. Code 157's final models
fA = fullfile(dirOf('a'),'models_157a.mat');
if isfile(fA) && isfile(fullfile(dirOf('a'),'choices_157a.mat'))
    A = load(fA); ch = A.ch; d = A.chS.d; nA = numel(A.seeds); Tc = X(A.selC,:); U = (Tc-A.m1)./A.s1; Ub = (X(A.selB,:)-A.mL)./A.sL; Y = 0; rest = restC(A.selC);
    for q = 1:nA
        Yq = rfFore(A.Ks{q},rfMakeT(ch.type,ch.scale,ch.N,A.r,A.pre,A.seeds(q)),U(:,org),H,A.st); Y = Y+Yq/nA;
        if q == 1, [P1,P2] = bothScales(Yq,A,U,Ub,org,H,d); E1.EDMD = insideErr(P1,Tc,org,H)+rest; E1.two_scale = insideErr(P2,Tc,org,H)+rest; end
    end
    [P1,P2] = bothScales(Y,A,U,Ub,org,H,d); E.EDMD = insideErr(P1,Tc,org,H)+rest; E.two_scale = insideErr(P2,Tc,org,H)+rest;
    fprintf('EDMD (rank %d, %d features, %d seeds) and two-scale (%.0f s)\n',A.r,ch.N,nA,toc(T0)); clear A U Ub Tc Y Yq P1 P2
else, fprintf('Code 157a is not finished: skipped\n');
end
fC = fullfile(dirOf('c'),'models_157c.mat');
if isfile(fC) && isfile(fullfile(dirOf('c'),'choices_157c.mat'))
    C = load(fC); ch = C.ch; sel = M.sel; s1000 = sel{M.rkAll == 1000}; Tc = X(s1000,:); Ur = (Tc-C.m1)./C.s1; Y = 0; nC = numel(C.seeds); rest = restC(s1000);
    for q = 1:nC
        Yq = esnFore(C.Ks{q},esnMake(ch.Nr,ch.rho,ch.sigma,ch.leak,1000,C.pre,C.seeds(q)),Ur,org,H,C.st,C.wu); Y = Y+Yq/nC;
        if q == 1, E1.reservoir = insideErr(C.m1+C.s1.*Yq,Tc,org,H)+rest; end
    end
    E.reservoir = insideErr(C.m1+C.s1.*Y,Tc,org,H)+rest; fprintf('reservoir (%d nodes, %d seeds) (%.0f s)\n',ch.Nr,nC,toc(T0)); clear C Ur Tc Y Yq
else, fprintf('Code 157c is not finished: skipped\n');
end
two = @(V,o) cat(3,V(:,:,:,o),V(:,:,:,o-1)); cur = @(V,o) V(:,:,:,o); cfg = struct('gpu',canUseGPU());
for v = {'b','FNO_64',64,cur; 'f','FNO_128',128,cur; 'g','FNO_128_two_saves',128,two}'
    [c,nmF,ng,inp] = v{:}; fc = fullfile(dirOf(c),['choices_157' c '.mat']);
    if ~isfile(fc), fprintf('Code 157%s is not finished: skipped\n',c); continue; end
    if ~cfg.gpu && ~DRY, fprintf('Code 157%s needs a GPU: skipped\n',c); continue; end
    S = load(fc,'ch'); ch = S.ch; Pn = load(fullfile(dirOf(c),['prep_157' c '.mat']),'vm','vs'); if ng == 64, V = V64; sc = s64; else, V = V128; sc = s128; end
    Vn = (V-Pn.vm)./Pn.vs; Y = 0; nF = numel(ch.files); rest = restV(V,sc);
    for q = 1:nF
        Sq = load(ch.files{q},'v'); Yq = fnoFore(Sq.v.M,inp(Vn,org),H,cfg); Y = Y+Yq/nF;
        if q == 1, E1.(nmF) = sc*insideErr(Yq.*Pn.vs+Pn.vm,V,org,H)+rest; end
    end
    E.(nmF) = sc*insideErr(Y.*Pn.vs+Pn.vm,V,org,H)+rest; fprintf('%s (%d networks) (%.0f s)\n',nmF,nF,toc(T0)); clear Vn Y Yq
end
P = X(:,org); Y = zeros(H,no); for h = 1:H, Y(h,:) = sum((P-X(:,org+h)).^2,1)+max(fe(h,:)-sum(X(:,org+h).^2,1),0); end; E.persistence = Y; E1.persistence = Y;
%% 4. Scores and verdicts
hs = [2 5 20 40]; mn = fieldnames(E); fprintf('\nRun %d, %d start points. Q_h, root mean square over them\n%-20s %-36s %s\n%-20s',TE,no,'','one network or seed','average of the seeds',''); fprintf(repmat(' %8s',1,4),"Q"+hs); fprintf('  '); fprintf(repmat(' %8s',1,4),"Q"+hs); fprintf('\n');
Q = struct(); Q1 = struct();
for a = 1:numel(mn)
    for h = hs, Q.(mn{a}).(sprintf('Q%d',h)) = qh(E.(mn{a}),fe,h); Q1.(mn{a}).(sprintf('Q%d',h)) = qh(E1.(mn{a}),fe,h); end
    fprintf('%-20s',strrep(mn{a},'_',' ')); fprintf(' %8.4f',arrayfun(@(h) rms(qh(E1.(mn{a}),fe,h)),hs)); fprintf('  '); fprintf(' %8.4f',arrayfun(@(h) rms(qh(E.(mn{a}),fe,h)),hs)); fprintf('\n');
end
fprintf('%-20s','one diffusion sample'); fprintf(' %8.4f',arrayfun(@(h) rms(qh(one,fe,h)),hs)); fprintf('\n');
fprintf('\nDiffusion model (one network) against seed 1 of each model, Q20, relative difference of the mean [95%% interval]:\n'); D = struct();
for a = 2:numel(mn)
    g = bootGain(Q1.diffusion.Q20,Q1.(mn{a}).Q20); D.(mn{a}) = g; fprintf('  against %-18s %+.1f%% [%+.1f, %+.1f] -> %s\n',strrep(mn{a},'_',' '),100*g,three(g,"diffusion better",strrep(mn{a},'_',' ')+" better"));
end
save(fullfile(out,'results_156b.mat'),'Q','Q1','D','E','E1','one','fe','org','-v7'); fprintf('Code 156b finished (%.0f s).\n',toc(T0));

% ============================================================== helpers: Code 156b
function q = qh(E,fe,h), q = sqrt(sum(E(1:h,:),1)./sum(fe(1:h,:),1)); end
function e = outside(T,org,H,fe), e = zeros(H,numel(org)); for h = 1:H, e(h,:) = max(fe(h,:)-sum(T(:,org+h).^2,1),0); end, end % energy outside a model's modes
function e = energy(V,org,H), e = zeros(H,numel(org)); for h = 1:H, e(h,:) = reshape(sum(double(V(:,:,:,org+h)).^2,[1 2 3]),1,[]); end, end

% ============================================================== helpers (Code 157e, copied unchanged)
function [P1,P2] = bothScales(Y,A,U,Ub,org,H,d)
% EDMD and two-scale forecasts in physical coordinates from the EDMD's standardized forecast Y: in the two-scale model the
% small-scale model, driven by the EDMD's large scales, replaces modes 201-1000
P1 = A.m1+A.s1.*Y; P2 = P1; P2(A.small,:,:) = A.m1(A.small)+A.s1(A.small).*smallFore(A.Ksm,U(A.small,:),Ub,(P1(A.big,:,:)-A.mL)./A.sL,org,H,d,A.phi);
end
function e = insideErr(Y,T,org,H)
% squared error (H x origins) of forecasts Y against the run T, both in one model's representation: POD coordinates (Y r x H x
% origins, T r x saves) or velocity fields (Y n x n x 2 x origins x H, T n x n x 2 x saves)
e = zeros(H,numel(org));
for h = 1:H
    if ismatrix(T), e(h,:) = sum((reshape(Y(:,h,:),size(Y,1),[])-T(:,org+h)).^2,1);
    else, e(h,:) = reshape(sum((double(Y(:,:,:,:,h))-double(T(:,:,:,org+h))).^2,[1 2 3]),1,[]); end
end
end
function rf = rfMakeT(ty,sc,N,r,pre,seed)
rng(seed); rf.W = sc*randn(N,r)/sqrt(r); rf.sel = 1:r; rf.pre = pre; rf.type = ty;
if ty == "cos", rf.b = 2*pi*rand(N,1); elseif ty == "quad", rf.C = randn(N,r)/sqrt(r); rf.b = zeros(N,1); else, rf.b = 2*rand(N,1)-1; end
end
function F = rfFeat(U,rf)
Z = rf.pre.*U(rf.sel,:); N = size(rf.W,1);
switch rf.type
    case "cos", F = sqrt(2/N)*cos(rf.W*Z+rf.b);
    case "relu", F = sqrt(2/N)*max(0,rf.W*Z+rf.b);
    case "tanh", F = sqrt(1/N)*tanh(rf.W*Z+rf.b);
    case "quad", F = sqrt(1/N)*(rf.W*Z).*(rf.C*Z);
end
end
function Y = rfFore(K,rf,U0,H,st)
r = size(K,1); no = size(U0,2); Y = zeros(r,H,no); u = U0;
for h = 1:H, u = K*[u; rfFeat(u,rf)]; u = min(max(u,st.lo),st.hi); Y(:,h,:) = reshape(u,r,1,no); end
end
function Y = smallFore(K,S,U,Yl,org,H,d,phi,Ch)
no = numel(org); Y = zeros(800,H,no); hist = zeros(800*d,no); for l = 0:d-1, hist(800*l+(1:800),:) = S(:,org-l); end
u = U(:,org); noisy = nargin > 8 && ~isempty(Ch);
for h = 1:H
    s = K*[hist; rfFeat(u,phi); ones(1,no)]; if noisy, s = s+Ch*randn(800,no); end
    Y(:,h,:) = reshape(s,800,1,no); hist = [s; hist(1:800*(d-1),:)]; u = reshape(Yl(:,h,:),[],no);
end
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
function s = stepsOf(root,i)
d = dir(fullfile(root,sprintf('long_run_%d',i),'diablo.saved.*')); s = sort(cellfun(@(x) str2double(x(end-6:end)),{d.name})); s = s(251:end);
end
function V = downsample(Q,ng)
k = 256; n = size(Q,2); F = fft2(reshape(Q,k,k,2,n)); h = ng/2-1; keep = [1:h+1, k-h+1:k];
G = zeros(ng,ng,2,n); kk = [1:h+1, ng-h+1:ng]; G(kk,kk,:,:) = F(keep,keep,:,:); V = real(ifft2(G))*(ng/k)^2;
end
function Y = fnoFore(M,X0,H,cfg)
P = structfun(@(x) onDev(x,cfg),rmfield(M,{'m','depth'}),'UniformOutput',false); B = size(X0,4); Y = zeros(size(X0,1),size(X0,2),2,B,H,'single'); x = double(X0); ch = max(1,round(64*64^2/(size(X0,1)*size(X0,2)))); % 64 origins at a time at 64 x 64, 16 at 128 x 128
for f = 1:ch:B
    c = f:min(f+ch-1,B); xx = onDev(x(:,:,:,c),cfg);
    for h = 1:H, y = fnoStep(P,xx,M.m,M.depth); if size(xx,3) == 4, xx = cat(3,y,xx(:,:,1:2,:)); else, xx = y; end, Y(:,:,:,c,h) = gather(single(y)); end % 4 channels: two past saves (Code 157g)
end
end
function Y = fnoStep(P,Xin,m,depth)
[n1,n2,~,B] = size(Xin); x = pw(P.Wl,P.bl,Xin); w = size(x,3); m2 = 2*m; [A1r,A1i,B1r,B1i] = dftMats(n1,m); [A2r,A2i,B2r,B2i] = dftMats(n2,m);
for l = 1:depth
    X2 = reshape(x,n1,[]); Tr = reshape(A1r*X2,m2,n2,[]); Ti = reshape(A1i*X2,m2,n2,[]);
    Fr = pagemtimes(Tr,A2r.')-pagemtimes(Ti,A2i.'); Fi = pagemtimes(Tr,A2i.')+pagemtimes(Ti,A2r.');
    Xr = reshape(permute(reshape(Fr,m2,m2,w,B),[4 3 1 2]),B,w,[]); Xi = reshape(permute(reshape(Fi,m2,m2,w,B),[4 3 1 2]),B,w,[]);
    Wr = blk(P.(sprintf('Sr%d',l))); Wi = blk(P.(sprintf('Si%d',l))); Wr = reshape(permute(Wr,[3 4 1 2]),w,w,[]); Wi = reshape(permute(Wi,[3 4 1 2]),w,w,[]);
    Yr = permute(reshape(pagemtimes(Xr,Wr)-pagemtimes(Xi,Wi),B,w,m2,m2),[3 4 2 1]); Yi = permute(reshape(pagemtimes(Xr,Wi)+pagemtimes(Xi,Wr),B,w,m2,m2),[3 4 2 1]);
    Y2r = reshape(Yr,m2,[]); Y2i = reshape(Yi,m2,[]); Zr = reshape(B1r*Y2r-B1i*Y2i,n1,m2,[]); Zi = reshape(B1r*Y2i+B1i*Y2r,n1,m2,[]);
    xs = reshape(pagemtimes(Zr,B2r.')-pagemtimes(Zi,B2i.'),n1,n2,w,B);
    x = xs+pw(P.(sprintf('Wp%d',l)),P.(sprintf('bp%d',l)),x); if l < depth, x = gelu(x); end
end
Y = Xin(:,:,1:2,:)+pw(P.W2,P.b2,gelu(pw(P.W1,P.b1,x)));
end
function [Ar,Ai,Br,Bi] = dftMats(n,m)
kk = [0:m-1, n-m:n-1]; a = 0:n-1; E = exp(-2i*pi*(kk(:)*a)/n); Ar = real(E); Ai = imag(E); D = exp(2i*pi*(a(:)*kk)/n)/n; Br = real(D); Bi = imag(D);
end
function W = blk(S), W = cat(1,cat(2,S(:,:,:,:,1),S(:,:,:,:,2)),cat(2,S(:,:,:,:,3),S(:,:,:,:,4))); end
function y = pw(W,b,x), [n1,n2,ci,B] = size(x); y = reshape(permute(reshape(W*reshape(permute(x,[3 1 2 4]),ci,[])+b,[],n1,n2,B),[2 3 1 4]),n1,n2,[],B); end
function y = gelu(x), y = 0.5*x.*(1+erf(x/sqrt(2))); end
function a = onDev(a,cfg), if cfg.gpu, a = gpuArray(a); end, end
function E = esnMake(Nr,rho,sigma,leak,r,pre,seed)
rng(seed); W = sprandn(Nr,Nr,0.01); if rho > 0, ev = abs(eigs(W,1,'largestabs','StartVector',ones(Nr,1)/sqrt(Nr),'MaxIterations',1000)); W = W*(rho/ev); else, W = sparse(Nr,Nr); end
E = struct('W',W,'Win',sigma*randn(Nr,r)/sqrt(r),'b',2*rand(Nr,1)-1,'leak',leak,'pre',pre);
end
function Y = esnFore(K,E,Zrun,org,H,st,wu)
r = size(Zrun,1); no = numel(org); Nr = size(E.W,1); Y = zeros(r,H,no); a = E.leak; rr = zeros(Nr,no);
for t = -wu:0, rr = (1-a)*rr+a*tanh(E.W*rr+E.Win*(E.pre.*Zrun(:,org+t))+E.b); end
u = Zrun(:,org);
for h = 1:H
    u = K*[rr; u]; u = min(max(u,st.lo),st.hi); Y(:,h,:) = reshape(u,r,1,no);
    rr = (1-a)*rr+a*tanh(E.W*rr+E.Win*(E.pre.*u)+E.b);
end
end
function A = readNpy(file)
fid = fopen(file,'r','ieee-le'); magic = fread(fid,6,'uint8=>char')'; assert(strcmp(magic(2:6),'NUMPY'),'not an .npy file');
ver = fread(fid,2,'uint8'); if ver(1) == 1, hl = fread(fid,1,'uint16'); else, hl = fread(fid,1,'uint32'); end
hdr = fread(fid,hl,'uint8=>char')'; assert(contains(hdr,'<f4') && contains(hdr,'False'),'expected little-endian float32 in C order');
tok = regexp(hdr,'\((.*?)\)','tokens','once'); shp = str2num(regexprep(tok{1},',\s*$','')); %#ok<ST2NM>
A = fread(fid,prod(shp),'single=>single'); fclose(fid); A = reshape(A,fliplr(shp));
end
% ============================================================== helpers (Code 156, copied unchanged)
function g = bootGain(a,b)
no = numel(a); d = a-b; rng(1); nb = ceil(no/5); bt = zeros(10000,1);
for t = 1:10000, s0 = randi(no-4,nb,1); ix = reshape((s0+(0:4))',[],1); ix = ix(1:no); bt(t) = mean(d(ix))/mean(b(ix)); end
g = [mean(d)/mean(b), prctile(bt,[2.5 97.5])];
end
function s = three(g,a,b), if g(1) < -0.01 && g(3) < 0, s = a; elseif g(1) > 0.01 && g(2) > 0, s = b; else, s = "no meaningful difference"; end, end
