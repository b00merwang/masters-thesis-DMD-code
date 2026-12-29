% Code 162, FNO: Code 157g's Fourier neural operator (128 x 128, two past saves) that is also given the carried fields of the local
% EDMD (PROTOCOL_162_same_physics.md): 12 more input channels, made by sol_162/carried162.m from the network's own last two states at every
% step, in training and in forecasts; no gradient is taken through them. Everything else is Code 157g: data, network, loss, optimizer, 4-save training
% forecasts, rule, starting grid, seeds and caps. The rule itself runs in sol_162/select162.py; stage 'choose' here only averages the 5 final networks.
% Stages (C157_MODE): 'prep' (statistics, windows, check of the fields against Python), 'train' (one network), 'choose'. No test run is read here.
% Dry run (C157_DRY=1): tiny networks, 600 saves per run, short training.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(fileparts(mfilename('fullpath')),'sol_162'));
DRY = strcmp(getenv('C157_DRY'),'1'); MODE = getenv('C157_MODE'); 
out = fullfile(root,'long_162','fno'); if DRY, out = fullfile(root,'long_162','fno_dry'); end; if ~isfolder(out), mkdir(out); end; ed = fullfile(out,'nets'); if ~isfolder(ed), mkdir(ed); end
h5 = '/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow/sol_diffusion/kf128_trainval.h5'; if DRY && ~isempty(getenv('C162_H5')), h5 = getenv('C162_H5'); end % Code 156's export
TRN = [1 2 10 11 12 13 14 15]; HO = [8 9]; NS = 5; maxTr = Inf; ng = 128; H = 40; capH = 24; ckMin = 30;

cfg = struct('depth',4,'batch',16,'R',4,'lr',1e-3,'proj',128); cfg.gpu = canUseGPU();
if DRY
    maxTr = 600; cfg.proj = 16; cfg.batch = 8; capH = 1; ckMin = 0.05;
    fprintf('DRY RUN: tiny networks, 600 saves per run, short training\n');
end
k = 256; T0 = tic; sc = (k/ng)^2; pf = fullfile(out,'prep_162.mat'); rf = fullfile(out,'reference.h5'); % reference.h5: a few carried fields from physics162.py with the number of path passes
switch MODE
%% ---------------------------------------------------------------- stage 1: statistics and windows
case 'prep'
    carried162('check',rf);
    S1 = 0; S2 = 0; n1 = 0; idx = []; org = cell(1,15); ns = zeros(1,15);
    for i = TRN
        V = double(readH5(h5,i,maxTr)); n = size(V,4); ns(i) = n; S1 = S1+sum(V,[1 2 4]); S2 = S2+sum(V.^2,[1 2 4]); n1 = n1+ng*ng*n;
        idx = [idx; repmat(i,n-cfg.R-1,1) (2:n-cfg.R)']; fprintf('run %d read (%d saves) (%.0f s)\n',i,n,toc(T0)); %#ok<AGROW>
    end
    vm = single(S1/n1); vs = single(sqrt(S2/n1-(S1/n1).^2)); clear V
    for i = HO, [V,fe] = readH5(h5,i,maxTr); ns(i) = size(V,4); org{i} = 51:20:ns(i)-H; eb = sc*squeeze(sum(double(V).^2,[1 2 3]))'; assert(all(eb <= fe*(1+1e-5)),'band energy exceeds the field energy'); fprintf('hold-out run %d: %dx%d band holds %.5f of the energy, %d origins\n',i,ng,ng,sum(eb)/sum(fe),numel(org{i})); end
    hm = double(h5read(h5,'/stats/mean')); hs = double(h5read(h5,'/stats/std')); fprintf('channel mean %s, std %s (stored with the data: %s, %s)\n',mat2str(double(vm(:))',4),mat2str(double(vs(:))',4),mat2str(hm(:)',4),mat2str(hs(:)',4));
    if ~DRY
        assert(max(abs(double(vs(:))-hs(:))./hs(:)) < 1e-4,'statistics differ from the diffusion model''s');
        Sb = load(fullfile(root,'long_157f','prep_157f.mat')); dv = max(abs(double([Sb.vm(:)-vm(:); Sb.vs(:)-vs(:)])))/max(double(vs(:))); assert(isequal(Sb.idx(Sb.idx(:,2) > 1,:),idx) && isequal(Sb.org,org) && dv < 1e-6,'training windows, hold-out origins or statistics differ from Code 157f''s');
        fprintf('hold-out origins and statistics identical to Code 157f''s; training windows too, except the first of each run (no save before it)\n');
    end
    phys = struct('passes',double(h5read(rf,'/passes')),'dm',double(h5read(rf,'/dmean')),'ds',double(h5read(rf,'/dstd')),'vm',double(vm),'vs',double(vs)); save(pf,'vm','vs','idx','org','ns','phys'); fprintf('%d training windows of %d steps; saved %s (%.0f s)\n',size(idx,1),cfg.R,pf,toc(T0));
%% ---------------------------------------------------------------- stage 2: one network
case 'train'
    m = str2double(getenv('C157_M')); w = str2double(getenv('C157_W')); p = str2double(getenv('C157_P')); seed = str2double(getenv('C157_SEED'));
    Dv = loadDv(pf,h5,TRN,HO,sc,maxTr); cfg.phys = Dv.phys; nIt = max(20,round(p*size(Dv.idx,1)/cfg.batch)); f = netFile(ed,m,w,p,seed);
    if ~cfg.gpu && ~DRY, error('no GPU available'); end
    ck = [f(1:end-4) '_ckpt.mat']; capV = @(why,tP) struct('q',Inf,'capped',true,'reason',why,'tPred',tP,'nIt',nIt,'tf',NaN,'Y',[],'M',[]);
    if ~isfile(ck)
        % 2 warm-up iterations, then 20 timed iterations from a fresh network, predict the training time
        try
            if DRY && m == 2 && w == 16, error('parallel:gpu:array:OOM','Out of memory on device (dry-run test of the GPU-memory cap path).'); end
            fnoTrain157(fnoInit(m,w,cfg,seed),Dv,cfg,2,seed,m,'',Inf); P0 = fnoInit(m,w,cfg,seed); tic; fnoTrain157(P0,Dv,cfg,20,seed,m,'',Inf); tIt = toc/20; clear P0
        catch e
            if ~isOOM(e), rethrow(e); end
            saveAtomic(f,capV('GPU memory',NaN)); fprintf('modes %d width %d does not fit in the GPU''s memory (%s): over the memory cap, not trained\n',m,w,e.message); return
        end
        tPred = nIt*tIt/3600; fprintf('modes %d width %d, %g passes = %d iterations, %.3f s per iteration -> %.1f hours (cap %g)\n',m,w,p,nIt,tIt,tPred,capH);
        if DRY && m == 6 && w == 16, tPred = capH+1; fprintf('dry-run test of the time-cap path: predicted time set to %.1f hours\n',tPred); end
        if tPred > capH, saveAtomic(f,capV('time',tPred)); fprintf('over the %g-hour cap: not trained\n',capH); return; end
    end
    if DRY
        ckT = [f(1:end-4) '_rtest.mat']; if isfile(ckT), delete(ckT); end
        Pa = fnoTrain157(fnoInit(m,w,cfg,seed),Dv,cfg,40,seed,m,'',Inf); fnoTrain157(fnoInit(m,w,cfg,seed),Dv,cfg,40,seed,m,ckT,0,20);
        Pb = fnoTrain157(fnoInit(m,w,cfg,seed),Dv,cfg,40,seed,m,ckT,0); fn = fieldnames(rmfield(Pa,{'m','depth'}));
        dd = max(cellfun(@(x) max(abs(Pa.(x)(:)-Pb.(x)(:)))/max(abs(Pa.(x)(:))+eps),fn)); fprintf('checkpoint test: stopped at 20 of 40 iterations and resumed; relative difference to an uninterrupted run %.2e\n',dd);
        assert(dd < 1e-6,'resumed training differs from uninterrupted training'); delete(ckT); clear Pa Pb
        try, error('parallel:gpu:array:OOM','Out of memory on device.'); catch e, assert(isOOM(e),'GPU out-of-memory errors are not recognized'); end
        try, error('MATLAB:test:other','Index exceeds the number of array elements.'); catch e, assert(~isOOM(e),'other errors are taken for GPU out-of-memory errors'); end
        try, error('MATLAB:nomem','Out of memory.'); catch e, assert(~isOOM(e),'host out-of-memory errors are taken for GPU out-of-memory errors'); end
    end
    try
        [M,tf] = fnoTrain157(fnoInit(m,w,cfg,seed),Dv,cfg,nIt,seed,m,ck,ckMin);
    catch e
        if ~isOOM(e), rethrow(e); end
        saveAtomic(f,capV('GPU memory',NaN)); if isfile(ck), delete(ck); end; fprintf('modes %d width %d ran out of GPU memory during training (%s): over the memory cap\n',m,w,e.message); return
    end
    Y = cell(1,15); for i = HO, Y{i} = fnoFore(M,twoSaves(Dv.Vn{i},Dv.org{i}),20,cfg); end
    q = Inf; if all(cellfun(@(y) all(isfinite(y(:))),Y(HO))), q = fnoQ(Y,Dv,HO,Dv.org,20); end
    v = struct('q',q,'capped',false,'reason','','tPred',NaN,'nIt',nIt,'tf',tf,'Y',{Y},'M',M); saveAtomic(f,v); if isfile(ck), delete(ck); end
    fprintf('FNO modes %d width %d, %g passes (%d iterations), seed %d: hold-out Q20 %.4f (training %.0f s) -> %s\n',m,w,p,nIt,seed,q,tf,f);
%% ---------------------------------------------------------------- stage 3: the rule
case 'choose'
    S = jsondecode(fileread(fullfile(out,'choice162.json'))); Dv = loadDv(pf,h5,[],HO,sc,maxTr); cfg.phys = Dv.phys; files = S.models; assert(numel(files) == NS);
    Ym = cell(1,15); for i = HO, Ym{i} = 0; end; tfs = zeros(1,NS); qs = zeros(1,NS);
    for s = 1:NS, L = load(files{s},'v'); tfs(s) = L.v.tf; qs(s) = L.v.q; for i = HO, Ym{i} = Ym{i}+L.v.Y{i}/NS; end, if s == 1, M1 = L.v.M; end, clear L, end
    Yc = cell(1,15); for i = HO, Yc{i} = fnoFore(M1,twoSaves(Dv.Vn{i},Dv.org{i}),20,cfg); end
    q1 = fnoQ(Yc,Dv,HO,Dv.org,20); fprintf('saved seed-1 network re-scored: %.6f (stored %.6f)\n',q1,qs(1)); assert(abs(q1-qs(1)) <= 1e-4*qs(1),'saved network does not reproduce its hold-out score');
    ch = struct('q',fnoQ(Ym,Dv,HO,Dv.org,20),'qs',qs,'tf',tfs,'files',{files}); save(fullfile(out,'final_162.mat'),'ch','-v7'); fprintf('final (%d networks): hold-out Q20 %.4f, one network %s; training %.1f hours each\n',NS,ch.q,mat2str(qs,4),mean(tfs)/3600);
otherwise
    error('set C157_MODE to prep, train or choose');
end

% ============================================================== helpers
function X = twoSaves(V,org), X = cat(3,V(:,:,:,org),V(:,:,:,org-1)); end % the current save and the one before it, 4 channels
function [V,fe] = readH5(h5,i,maxTr)
% velocity (128 x 128 x 2 x n, single) and full-field energies of one run from Code 156's export, saves 1..min(n,maxTr)
nf = sprintf('/run_%d/',i); I = h5info(h5,[nf 'V']); n = min(I.Dataspace.Size(4),maxTr);
V = h5read(h5,[nf 'V'],[1 1 1 1],[128 128 2 n]); fe = double(h5read(h5,[nf 'FE'],[1 1],[1 n]));
end
function Dv = loadDv(pf,h5,TR,HO,sc,maxTr)
% standardized fields of runs TR and HO; the raw fields and energies are kept for the hold-out runs only
S = load(pf); Vn = cell(1,15); V = Vn; FE = Vn;
for i = [TR HO], [v,fe] = readH5(h5,i,maxTr); assert(size(v,4) == S.ns(i),'run %d has %d saves, %d expected',i,size(v,4),S.ns(i)); Vn{i} = (v-S.vm)./S.vs; if ismember(i,HO), V{i} = v; FE{i} = fe; end, end
Dv = struct('phys',S.phys,'Vn',{Vn},'V',{V},'FE',{FE},'vm',S.vm,'vs',S.vs,'HO',HO,'org',{S.org},'idx',S.idx,'sc',sc);
end
function f = netFile(ed,m,w,p,seed), f = fullfile(ed,sprintf('net_m%d_w%d_p%s_s%d.mat',m,w,strrep(sprintf('%.12g',p),'.','p'),seed)); end
function saveAtomic(f,v), q = v.q; capped = v.capped; reason = v.reason; tmp = [f(1:end-4) '_tmp.mat']; save(tmp,'v','q','capped','reason','-v7.3'); movefile(tmp,f,'f'); end
function tf = isOOM(e)
% a GPU out-of-memory error, also when wrapped by dlarray or dlfeval
tf = contains(e.identifier,'OOM') || contains(lower(e.message),'out of memory on device');
for c = 1:numel(e.cause), tf = tf || isOOM(e.cause{c}); end
end
function [P,el] = fnoTrain157(P,Dv,cfg,nIt,seed,m,ck,ckMin,stopAt)
% Code 154's fnoTrain with a checkpoint (parameters, Adam state, iteration and random-number state) every ckMin
% minutes, resumed if present, so a stopped job continues exactly where it was. stopAt (dry-run test only) saves a
% checkpoint at that iteration and returns, as if the job had been stopped. el: training seconds, all segments.
if nargin < 9, stopAt = Inf; end
rng(1000+seed); avg = []; avgsq = []; N = size(Dv.idx,1); it0 = 1; tck = tic; tseg = tic; el0 = 0;
if ~isempty(ck) && isfile(ck)
    S = load(ck); P = structfun(@(x) dlarray(onDev(x,cfg)),S.P,'UniformOutput',false); avg = structfun(@(x) dlarray(onDev(x,cfg)),S.avg,'UniformOutput',false);
    avgsq = structfun(@(x) dlarray(onDev(x,cfg)),S.avgsq,'UniformOutput',false); it0 = S.it+1; rng(S.rs); el0 = S.el; fprintf('     resumed at iteration %d (%.0f s of training before)\n',it0,el0);
end
for it = it0:nIt
    j = Dv.idx(randi(N,cfg.batch,1),:); n = size(Dv.Vn{j(1,1)},1); X0 = zeros(n,n,4,cfg.batch,'single'); T = zeros(n,n,2,cfg.batch,cfg.R,'single');
    for b = 1:cfg.batch, X0(:,:,:,b) = twoSaves(Dv.Vn{j(b,1)},j(b,2)); for r = 1:cfg.R, T(:,:,:,b,r) = Dv.Vn{j(b,1)}(:,:,:,j(b,2)+r); end, end
    [loss,g] = dlfeval(@fnoLoss,P,dlarray(onDev(double(X0),cfg)),dlarray(onDev(double(T),cfg)),m,cfg.depth,cfg.phys); [P,avg,avgsq] = adamupdate(P,g,avg,avgsq,it,oneCycle(it,nIt,cfg.lr));
    if mod(it,max(1,round(nIt/5))) == 0, fprintf('     seed %d iteration %d/%d loss %.4f\n',seed,it,nIt,double(gather(extractdata(loss)))); end
    if ~isempty(ck) && (toc(tck) > 60*ckMin || it == stopAt) && it < nIt
        gx = @(s) structfun(@(x) gather(extractdata(x)),s,'UniformOutput',false); Sv = struct('P',gx(P),'avg',gx(avg),'avgsq',gx(avgsq),'it',it,'rs',rng,'el',el0+toc(tseg));
        tmp = [ck(1:end-4) '_tmp.mat']; save(tmp,'-struct','Sv','-v7.3','-nocompression'); movefile(tmp,ck,'f'); tck = tic;
        if it == stopAt, P = []; el = el0+toc(tseg); return; end
    end
end
P = structfun(@(x) gather(extractdata(x)),P,'UniformOutput',false); P.m = m; P.depth = cfg.depth; el = el0+toc(tseg);
end

% ============================================================== helpers shared with Codes 154, 157b and 157f (as in Code 157g; fnoInit, fnoLoss and fnoFore with the carried fields)
function P = fnoInit(m,w,cfg,seed)
rng(seed); P = struct(); P.Wl = randn(w,16)/sqrt(16); P.bl = zeros(w,1);
for l = 1:cfg.depth
    P.(sprintf('Sr%d',l)) = randn(m,m,w,w,4)/(w*w); P.(sprintf('Si%d',l)) = randn(m,m,w,w,4)/(w*w);
    P.(sprintf('Wp%d',l)) = randn(w,w)/sqrt(w); P.(sprintf('bp%d',l)) = zeros(w,1);
end
P.W1 = randn(cfg.proj,w)/sqrt(w); P.b1 = zeros(cfg.proj,1); P.W2 = randn(2,cfg.proj)/sqrt(cfg.proj)*0.1; P.b2 = zeros(2,1);
P = structfun(@(x) dlarray(onDev(x,cfg)),P,'UniformOutput',false);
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
function X = withPhysics(x,phys)
% the last two states (standardized, 4 channels) followed by the carried fields made from them; no gradient through the fields
s = x; if isa(s,'dlarray'), s = extractdata(s); end; s = single(s); v = single(reshape(phys.vs,1,1,2)); m = single(reshape(phys.vm,1,1,2));
X = cat(3,x,double(carried162(s(:,:,3:4,:).*v+m,s(:,:,1:2,:).*v+m,phys)));
end
function W = blk(S), W = cat(1,cat(2,S(:,:,:,:,1),S(:,:,:,:,2)),cat(2,S(:,:,:,:,3),S(:,:,:,:,4))); end
function y = pw(W,b,x), [n1,n2,ci,B] = size(x); y = reshape(permute(reshape(W*reshape(permute(x,[3 1 2 4]),ci,[])+b,[],n1,n2,B),[2 3 1 4]),n1,n2,[],B); end
function y = gelu(x), y = 0.5*x.*(1+erf(x/sqrt(2))); end
function a = onDev(a,cfg), if cfg.gpu, a = gpuArray(a); end, end
function [loss,g] = fnoLoss(P,X0,T,m,depth,phys)
x = X0; loss = 0; R = size(T,5);
for r = 1:R, y = fnoStep(P,withPhysics(x,phys),m,depth); x = cat(3,y,x(:,:,1:2,:)); Tr = T(:,:,:,:,r); loss = loss+mean(sqrt(sum((y-Tr).^2,[1 2 3]))./(sqrt(sum(Tr.^2,[1 2 3]))+1e-6),'all'); end
loss = loss/R; g = dlgradient(loss,P);
end
function Y = fnoFore(M,X0,H,cfg)
P = structfun(@(x) onDev(x,cfg),rmfield(M,{'m','depth'}),'UniformOutput',false); B = size(X0,4); Y = zeros(size(X0,1),size(X0,2),2,B,H,'single'); x = double(X0); ch = 16;
for f = 1:ch:B
    c = f:min(f+ch-1,B); xx = onDev(x(:,:,:,c),cfg);
    for h = 1:H, y = fnoStep(P,withPhysics(xx,cfg.phys),M.m,M.depth); xx = cat(3,y,xx(:,:,1:2,:)); Y(:,:,:,c,h) = gather(single(y)); end
end
end
function q = fnoQ(Y,Dv,HO,org,hh)
v = [];
for i = HO
    for j = 1:numel(org{i})
        o = org{i}(j); Fv = double(squeeze(Y{i}(:,:,:,j,1:hh))).*double(Dv.vs)+double(Dv.vm); Tv = double(Dv.V{i}(:,:,:,o+(1:hh))); fe = Dv.FE{i}(o+(1:hh));
        e = Dv.sc*squeeze(sum((Fv-Tv).^2,[1 2 3]))'+fe-Dv.sc*squeeze(sum(Tv.^2,[1 2 3]))'; v(end+1) = sqrt(sum(e)/sum(fe)); %#ok<AGROW>
    end
end
q = sqrt(mean(v.^2));
end
function lr = oneCycle(it,total,lmax)
w = max(1,round(0.3*total));
if it <= w, lr = lmax*(0.04+0.96*it/w); else, lr = max(lmax*0.5*(1+cos(pi*(it-w)/max(1,total-w))),1e-6); end
end
