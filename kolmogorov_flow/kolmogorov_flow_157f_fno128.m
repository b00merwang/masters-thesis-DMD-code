% Code 157f: the Fourier neural operator of Code 157b on the 128 x 128 grid (PROTOCOL_157_head_to_head.md, amendment
% "FNO at 128 x 128"), so that the FNO and the diffusion model see the same fields. The data are the diffusion model's
% own training file (kf128_trainval.h5: runs 1, 2, 10-15 and hold-out runs 8, 9). Network, loss, optimizer, rule, seeds
% and caps are Code 157b's; only the grid, the range of modes (16 to 64 in steps of 16) and the reading of the data
% differ. Stages (C157_MODE): 'prep' (training-run statistics, window list), 'time' (seconds per iteration and memory of
% candidate networks; no scores), 'train' (one network), 'choose' (the rule). No sealed run is read here.
% Dry run (C157_DRY=1): tiny networks, 600 saves per run, short training.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
DRY = strcmp(getenv('C157_DRY'),'1'); MODE = getenv('C157_MODE'); 
out = fullfile(root,'long_157f'); if DRY, out = fullfile(root,'long_157f_dry'); end; if ~isfolder(out), mkdir(out); end; ed = fullfile(out,'nets'); if ~isfolder(ed), mkdir(ed); end
h5 = '/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow/sol_diffusion/kf128_trainval.h5'; % Code 156's export
TRN = [1 2 10 11 12 13 14 15]; HO = [8 9]; NS = 5; maxTr = Inf; ng = 128; H = 40; capH = 24; ckMin = 30;
pA0 = [1 2 4 8 16]; pLo = 0.25; pHi = Inf; mStep = 16; mLo = 16; mHi = ng/2; wLad = [8 16 32 64 96 128];
cfg = struct('depth',4,'batch',16,'R',4,'lr',1e-3,'proj',128); cfg.gpu = canUseGPU();
if DRY
    maxTr = 600; pA0 = [0.02 0.04 0.08]; pLo = 0.01; pHi = 0.16; mStep = 2; mLo = 2; mHi = 8; wLad = [4 8 16]; cfg.proj = 16; cfg.batch = 8; capH = 1; ckMin = 0.05;
    fprintf('DRY RUN: tiny networks, 600 saves per run, short training\n');
end
k = 256; T0 = tic; sc = (k/ng)^2; pf = fullfile(out,'prep_157f.mat');
switch MODE
%% ---------------------------------------------------------------- stage 1: statistics and windows
case 'prep'
    S1 = 0; S2 = 0; n1 = 0; idx = []; org = cell(1,15); ns = zeros(1,15);
    for i = TRN
        V = double(readH5(h5,i,maxTr)); n = size(V,4); ns(i) = n; S1 = S1+sum(V,[1 2 4]); S2 = S2+sum(V.^2,[1 2 4]); n1 = n1+ng*ng*n;
        idx = [idx; repmat(i,n-cfg.R,1) (1:n-cfg.R)']; fprintf('run %d read (%d saves) (%.0f s)\n',i,n,toc(T0)); %#ok<AGROW>
    end
    vm = single(S1/n1); vs = single(sqrt(S2/n1-(S1/n1).^2)); clear V
    for i = HO, [V,fe] = readH5(h5,i,maxTr); ns(i) = size(V,4); org{i} = 51:20:ns(i)-H; eb = sc*squeeze(sum(double(V).^2,[1 2 3]))'; assert(all(eb <= fe*(1+1e-5)),'band energy exceeds the field energy'); fprintf('hold-out run %d: %dx%d band holds %.5f of the energy, %d origins\n',i,ng,ng,sum(eb)/sum(fe),numel(org{i})); end
    hm = double(h5read(h5,'/stats/mean')); hs = double(h5read(h5,'/stats/std')); fprintf('channel mean %s, std %s (stored with the data: %s, %s)\n',mat2str(double(vm(:))',4),mat2str(double(vs(:))',4),mat2str(hm(:)',4),mat2str(hs(:)',4));
    if ~DRY
        assert(max(abs(double(vs(:))-hs(:))./hs(:)) < 1e-4,'statistics differ from the diffusion model''s');
        Sb = load(fullfile(root,'long_157b','prep_157b.mat'),'idx','org'); assert(isequal(Sb.idx,idx) && isequal(Sb.org,org),'training windows or hold-out origins differ from Code 157b''s'); fprintf('training windows and hold-out origins identical to Code 157b''s\n');
    end
    save(pf,'vm','vs','idx','org','ns'); fprintf('%d training windows of %d steps; saved %s (%.0f s)\n',size(idx,1),cfg.R,pf,toc(T0));
%% ---------------------------------------------------------------- timing only: no scores
case 'time'
    Dv = loadDv(pf,h5,TRN(1),HO,sc,maxTr); Dv.idx = Dv.idx(Dv.idx(:,1) == TRN(1),:); gd = gpuDevice; nW = 73497;
    for mw = [32 64; 16 64; 48 64; 64 64; 32 32; 64 32; 32 96; 48 96; 32 128]'
        try
            fnoTrain157(fnoInit(mw(1),mw(2),cfg,1),Dv,cfg,2,1,mw(1),'',Inf); P0 = fnoInit(mw(1),mw(2),cfg,1); tic; fnoTrain157(P0,Dv,cfg,20,1,mw(1),'',Inf); tIt = toc/20; clear P0
            fprintf('modes %d width %d: %.3f s per iteration, %.1f hours per pass, %.1f passes in %g hours; GPU memory free %.0f GB\n',mw,tIt,nW/cfg.batch*tIt/3600,capH*3600/(nW/cfg.batch*tIt),capH,gd.AvailableMemory/2^30);
        catch e
            if ~isOOM(e), rethrow(e); end
            clear P0; fprintf('modes %d width %d: does not fit in the GPU''s memory\n',mw);
        end
        reset(gd);
    end
%% ---------------------------------------------------------------- stage 2: one network
case 'train'
    m = str2double(getenv('C157_M')); w = str2double(getenv('C157_W')); p = str2double(getenv('C157_P')); seed = str2double(getenv('C157_SEED'));
    Dv = loadDv(pf,h5,TRN,HO,sc,maxTr); nIt = max(20,round(p*size(Dv.idx,1)/cfg.batch)); f = netFile(ed,m,w,p,seed);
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
    Y = cell(1,15); for i = HO, Y{i} = fnoFore(M,Dv.Vn{i}(:,:,:,Dv.org{i}),20,cfg); end
    q = Inf; if all(cellfun(@(y) all(isfinite(y(:))),Y(HO))), q = fnoQ(Y,Dv,HO,Dv.org,20); end
    v = struct('q',q,'capped',false,'reason','','tPred',NaN,'nIt',nIt,'tf',tf,'Y',{Y},'M',M); saveAtomic(f,v); if isfile(ck), delete(ck); end
    fprintf('FNO modes %d width %d, %g passes (%d iterations), seed %d: hold-out Q20 %.4f (training %.0f s) -> %s\n',m,w,p,nIt,seed,q,tf,f);
%% ---------------------------------------------------------------- stage 3: the rule
case 'choose'
    mf = fullfile(out,'missing.txt'); if isfile(mf), delete(mf); end
    Dv = loadDv(pf,h5,[],HO,sc,maxTr); nWin = size(Dv.idx,1);
    if DRY, m154 = 4; w154 = 8; it154 = NaN; else, S154 = load(fullfile(root,'long_154','choices_154.mat'),'ch'); m154 = S154.ch.modes; w154 = S154.ch.width; it154 = S154.ch.iters; end
    logs = {sprintf('start: Code 154 chose modes %d, width %d (%d iterations, %.2f passes over the %d training windows)',m154,w154,it154,it154*cfg.batch/nWin,nWin)};
    rd = @(vv) readNet(ed,vv(1),vv(2),vv(3),1);
    % step A: training length at Code 154's architecture
    [gA,RA,miss] = searchFiles({pA0},{@(v,dr) extPow2Lim(v,dr,pLo,pHi)},@(v) rd([m154 w154 v]),@(v) [m154 w154 v 1]);
    if ~isempty(miss), writeMissing(mf,miss); return; end
    [qA,vA] = bestCombo(gA,RA); assert(isfinite(qA),'step A: no finite setting'); pA = vA;
    logs{end+1} = sprintf('step A (modes %d, width %d): passes %s -> %g passes, hold-out Q20 %.4f%s%s',m154,w154,mat2str(gA{1}),pA,qA,edgeTxt(pA,gA{1},'passes'),capTxt(RA,gA,1)); fprintf('%s\n',logs{end});
    % step B: modes x width at step A's length
    mG = unique(min(max(m154+[-mStep 0 mStep],mLo),mHi)); iw = find(wLad == w154); assert(isscalar(iw),'Code 154''s width %d is not on the ladder %s',w154,mat2str(wLad)); wG = wLad(max(1,iw-1):min(numel(wLad),iw+1));
    extB = {@(v,dr) extStepLim(v,dr,mStep,mLo,mHi), @(v,dr) extLadder(v,dr,wLad)};
    [gB,RB,miss] = searchFiles({mG,wG},extB,@(v) rd([v pA]),@(v) [v pA 1]);
    if ~isempty(miss), writeMissing(mf,miss); return; end
    [qB,vB] = bestCombo(gB,RB); assert(isfinite(qB),'step B: no finite setting');
    logs{end+1} = sprintf('step B (%g passes): modes %s x width %s -> modes %d, width %d, hold-out Q20 %.4f%s%s%s',pA,mat2str(gB{1}),mat2str(gB{2}),vB,qB,edgeTxt(vB(1),gB{1},'modes'),edgeTxt(vB(2),gB{2},'width'),capTxt(RB,gB,2)); fprintf('%s\n',logs{end});
    % step C: training length again at step B's architecture
    [gC,RC,miss] = searchFiles({pA*[0.5 1 2]},{@(v,dr) extPow2Lim(v,dr,pLo,pHi)},@(v) rd([vB v]),@(v) [vB v 1]);
    if ~isempty(miss), writeMissing(mf,miss); return; end
    [qC,pC] = bestCombo(gC,RC); assert(isfinite(qC),'step C: no finite setting');
    logs{end+1} = sprintf('step C (modes %d, width %d): passes %s -> %g passes, hold-out Q20 %.4f%s%s',vB,mat2str(gC{1}),pC,qC,edgeTxt(pC,gC{1},'passes'),capTxt(RC,gC,1)); fprintf('%s\n',logs{end});
    % final: 5 seeds of the chosen setting (seed 1 reused); forecast = seed mean
    miss = zeros(0,4); for s = 1:NS, if ~isfile(netFile(ed,vB(1),vB(2),pC,s)), miss(end+1,:) = [vB pC s]; end, end %#ok<AGROW>
    if ~isempty(miss), writeMissing(mf,miss); return; end
    Ym = cell(1,15); for i = HO, Ym{i} = 0; end; tfs = zeros(1,NS); files = cell(1,NS);
    for s = 1:NS, files{s} = netFile(ed,vB(1),vB(2),pC,s); S = load(files{s},'v'); tfs(s) = S.v.tf; for i = HO, Ym{i} = Ym{i}+S.v.Y{i}/NS; end, clear S, end
    S1 = load(files{1},'v'); Yc = cell(1,15); for i = HO, Yc{i} = fnoFore(S1.v.M,Dv.Vn{i}(:,:,:,Dv.org{i}),20,cfg); end
    q1 = fnoQ(Yc,Dv,HO,Dv.org,20); fprintf('saved seed-1 network re-scored: %.6f (stored %.6f)\n',q1,S1.v.q); assert(abs(q1-S1.v.q) <= 1e-4*S1.v.q,'saved network does not reproduce its hold-out score');
    q5 = fnoQ(Ym,Dv,HO,Dv.org,20);
    ch = struct('modes',vB(1),'width',vB(2),'passes',pC,'iters',S1.v.nIt,'q1',qC,'q',q5,'tf',tfs,'files',{files},'gA',{gA},'gB',{gB},'gC',{gC});
    logs{end+1} = sprintf('final (%d seeds): modes %d, width %d, %g passes: hold-out Q20 %.4f (seed 1: %.4f); training %.1f hours per network',NS,vB,pC,q5,qC,mean(tfs)/3600); fprintf('%s\n',logs{end});
    save(fullfile(out,'choices_157f.mat'),'ch','logs','-v7'); fid = fopen(fullfile(out,'final_networks.txt'),'w'); fprintf(fid,'%s\n',files{:}); fclose(fid);
    fprintf('Code 157f choices fixed (%.0f s)\n',toc(T0));
otherwise
    error('set C157_MODE to prep, time, train or choose');
end

% ============================================================== Code 157f helpers
function [V,fe] = readH5(h5,i,maxTr)
% velocity (128 x 128 x 2 x n, single) and full-field energies of one run from Code 156's export, saves 1..min(n,maxTr)
nf = sprintf('/run_%d/',i); I = h5info(h5,[nf 'V']); n = min(I.Dataspace.Size(4),maxTr);
V = h5read(h5,[nf 'V'],[1 1 1 1],[128 128 2 n]); fe = double(h5read(h5,[nf 'FE'],[1 1],[1 n]));
end
function Dv = loadDv(pf,h5,TR,HO,sc,maxTr)
% standardized fields of runs TR and HO; the raw fields and energies are kept for the hold-out runs only
S = load(pf); Vn = cell(1,15); V = Vn; FE = Vn;
for i = [TR HO], [v,fe] = readH5(h5,i,maxTr); assert(size(v,4) == S.ns(i),'run %d has %d saves, %d expected',i,size(v,4),S.ns(i)); Vn{i} = (v-S.vm)./S.vs; if ismember(i,HO), V{i} = v; FE{i} = fe; end, end
Dv = struct('Vn',{Vn},'V',{V},'FE',{FE},'vm',S.vm,'vs',S.vs,'HO',HO,'org',{S.org},'idx',S.idx,'sc',sc);
end
function f = netFile(ed,m,w,p,seed), f = fullfile(ed,sprintf('net_m%d_w%d_p%s_s%d.mat',m,w,strrep(sprintf('%.12g',p),'.','p'),seed)); end
function v = readNet(ed,m,w,p,seed)
% score only (the file also holds the network and its hold-out forecasts)
f = netFile(ed,m,w,p,seed); if ~isfile(f), v = []; return; end
S = load(f,'q','capped','reason'); v = struct('q',S.q,'lam',1,'capped',S.capped,'reason',S.reason);
end
function [G,R,miss] = searchFiles(G,ext,getV,missRow)
% Code 150's gridSearch over saved results; settings without a result are returned in miss (trained in parallel by
% the Sol wrapper, then this stage reruns). A setting over the time cap counts as not finite.
R = containers.Map(); miss = zeros(0,4);
while true
    C = allCombos(G);
    for c = 1:size(C,1), kk = keyOf(C(c,:)); if isKey(R,kk), continue; end, v = getV(C(c,:)); if isempty(v), miss(end+1,:) = missRow(C(c,:)); else, R(kk) = v; end, end %#ok<AGROW>
    if ~isempty(miss), return; end
    [~,bv] = bestCombo(G,R); added = false;
    for dm = 1:numel(G)
        v = G{dm};
        if bv(dm) == v(1), nv = ext{dm}(v(1),-1); if ~isnan(nv), G{dm} = [nv v]; added = true; end
        elseif bv(dm) == v(end), nv = ext{dm}(v(end),1); if ~isnan(nv), G{dm} = [v nv]; added = true; end
        end
    end
    if ~added, break; end
end
end
function saveAtomic(f,v), q = v.q; capped = v.capped; reason = v.reason; tmp = [f(1:end-4) '_tmp.mat']; save(tmp,'v','q','capped','reason','-v7.3'); movefile(tmp,f,'f'); end
function tf = isOOM(e)
% a GPU out-of-memory error, also when wrapped by dlarray or dlfeval
tf = contains(e.identifier,'OOM') || contains(lower(e.message),'out of memory on device');
for c = 1:numel(e.cause), tf = tf || isOOM(e.cause{c}); end
end
function writeMissing(mf,miss)
fid = fopen(mf,'w'); fprintf(fid,'%d %d %.12g %d\n',miss'); fclose(fid);
fprintf('%d networks not yet trained (listed in %s); the Sol wrapper trains them and reruns this stage\n',size(miss,1),mf);
end
function s = capTxt(R,G,d)
s = ''; C = allCombos(G);
for c = 1:size(C,1), v = R(keyOf(C(c,:))); if v.capped, s = [s sprintf(' [%s over the %s cap]',mat2str(C(c,:)),capName(v.reason))]; end, end %#ok<AGROW>
end
function s = capName(why), if strcmp(why,'time'), s = '24-hour'; else, s = 'GPU-memory'; end, end
function nv = extPow2Lim(v,dr,lo,hi), nv = v*2^dr; if nv < lo*(1-1e-9) || nv > hi*(1+1e-9), nv = NaN; end, end
function nv = extStepLim(v,dr,st,lo,hi), nv = v+dr*st; if nv < lo || nv > hi, nv = NaN; end, end
function nv = extLadder(v,dr,lad), i = find(lad == v)+dr; if isempty(i) || i < 1 || i > numel(lad), nv = NaN; else, nv = lad(i); end, end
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
    j = Dv.idx(randi(N,cfg.batch,1),:); X0 = zeros(size(Dv.Vn{j(1,1)},1),size(Dv.Vn{j(1,1)},2),2,cfg.batch,'single'); T = zeros([size(X0) cfg.R],'single');
    for b = 1:cfg.batch, X0(:,:,:,b) = Dv.Vn{j(b,1)}(:,:,:,j(b,2)); for r = 1:cfg.R, T(:,:,:,b,r) = Dv.Vn{j(b,1)}(:,:,:,j(b,2)+r); end, end
    [loss,g] = dlfeval(@fnoLoss,P,dlarray(onDev(double(X0),cfg)),dlarray(onDev(double(T),cfg)),m,cfg.depth); [P,avg,avgsq] = adamupdate(P,g,avg,avgsq,it,oneCycle(it,nIt,cfg.lr));
    if mod(it,max(1,round(nIt/5))) == 0, fprintf('     seed %d iteration %d/%d loss %.4f\n',seed,it,nIt,double(gather(extractdata(loss)))); end
    if ~isempty(ck) && (toc(tck) > 60*ckMin || it == stopAt) && it < nIt
        gx = @(s) structfun(@(x) gather(extractdata(x)),s,'UniformOutput',false); Sv = struct('P',gx(P),'avg',gx(avg),'avgsq',gx(avgsq),'it',it,'rs',rng,'el',el0+toc(tseg));
        tmp = [ck(1:end-4) '_tmp.mat']; save(tmp,'-struct','Sv','-v7.3','-nocompression'); movefile(tmp,ck,'f'); tck = tic;
        if it == stopAt, P = []; el = el0+toc(tseg); return; end
    end
end
P = structfun(@(x) gather(extractdata(x)),P,'UniformOutput',false); P.m = m; P.depth = cfg.depth; el = el0+toc(tseg);
end

% ============================================================== helpers shared with Codes 154 and 157b (copied unchanged; fnoFore: 16 origins at a time)
function P = fnoInit(m,w,cfg,seed)
rng(seed); P = struct(); P.Wl = randn(w,2)/sqrt(2); P.bl = zeros(w,1);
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
Y = Xin+pw(P.W2,P.b2,gelu(pw(P.W1,P.b1,x)));
end
function [Ar,Ai,Br,Bi] = dftMats(n,m)
kk = [0:m-1, n-m:n-1]; a = 0:n-1; E = exp(-2i*pi*(kk(:)*a)/n); Ar = real(E); Ai = imag(E); D = exp(2i*pi*(a(:)*kk)/n)/n; Br = real(D); Bi = imag(D);
end
function W = blk(S), W = cat(1,cat(2,S(:,:,:,:,1),S(:,:,:,:,2)),cat(2,S(:,:,:,:,3),S(:,:,:,:,4))); end
function y = pw(W,b,x), [n1,n2,ci,B] = size(x); y = reshape(permute(reshape(W*reshape(permute(x,[3 1 2 4]),ci,[])+b,[],n1,n2,B),[2 3 1 4]),n1,n2,[],B); end
function y = gelu(x), y = 0.5*x.*(1+erf(x/sqrt(2))); end
function a = onDev(a,cfg), if cfg.gpu, a = gpuArray(a); end, end
function [loss,g] = fnoLoss(P,X0,T,m,depth)
x = X0; loss = 0; R = size(T,5);
for r = 1:R, x = fnoStep(P,x,m,depth); Tr = T(:,:,:,:,r); loss = loss+mean(sqrt(sum((x-Tr).^2,[1 2 3]))./(sqrt(sum(Tr.^2,[1 2 3]))+1e-6),'all'); end
loss = loss/R; g = dlgradient(loss,P);
end
function Y = fnoFore(M,X0,H,cfg)
P = structfun(@(x) onDev(x,cfg),rmfield(M,{'m','depth'}),'UniformOutput',false); B = size(X0,4); Y = zeros(size(X0,1),size(X0,2),2,B,H,'single'); x = double(X0); ch = 16;
for f = 1:ch:B
    c = f:min(f+ch-1,B); xx = onDev(x(:,:,:,c),cfg);
    for h = 1:H, xx = fnoStep(P,xx,M.m,M.depth); Y(:,:,:,c,h) = gather(single(xx)); end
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
function C = allCombos(G)
n = numel(G); ix = cell(1,n); [ix{:}] = ndgrid(G{:}); C = zeros(numel(ix{1}),n); for d = 1:n, C(:,d) = ix{d}(:); end
end
function [best,bv,lb] = bestCombo(G,R)
C = allCombos(G); best = inf; bv = C(1,:); lb = NaN;
for c = 1:size(C,1), s = R(keyOf(C(c,:))); [mq,a] = min(s.q); if mq < best, best = mq; bv = C(c,:); lb = s.lam(a); end, end
end
function k = keyOf(v), k = sprintf('%.12g,',v); k = k(1:end-1); end
function s = edgeTxt(v,g,name)
if numel(g) > 1 && v ~= g(1) && v ~= g(end), s = ''; else, s = sprintf(' [%s %g at the end of its grid]',name,v); end
end
