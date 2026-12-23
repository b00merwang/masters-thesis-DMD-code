% Code 144: resolved DIABLO dynamics plus a learned history correction.
clear; clc;
root = fullfile(userpath,'drive_mirror');
addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))),'diablo_matlab'));
dryRun = strcmp(getenv('C144_DRY'),'1');
TRN = [1 2 10 11 12 13 14 15]; HO = [8 9];
if dryRun
    TE = [6 7]; maxTr = 600; fitStarts = 4; validationStarts = 6; testStarts = 6;
    out = fullfile(root,'long_144_dry'); refDir = fullfile(root,'long_140_dry');
else
    TE = 24; maxTr = Inf; fitStarts = 96; validationStarts = 48; testStarts = Inf;
    out = fullfile(root,'long_144'); refDir = fullfile(root,'long_140');
    assert(isfile(fullfile(root,'long_run_24','generation_complete.json')), ...
        'Run 24 generation has not been verified.');
end
if ~isfolder(out), mkdir(out); end
choicesPath = fullfile(out,'choices_144.mat');
resultsPath = fullfile(out,'long_144_results.mat');
assert(~isfile(choicesPath) && ~isfile(resultsPath),'A previous Code 144 attempt exists.');
cfg = diablo_config('case1'); dop = diablo_operators(cfg);
if dryRun, checkSourceReplay(root,cfg,dop); end
ref = load(fullfile(refDir,'choices_140.mat'),'choices','featureCounts','seedCounts');
assert(sum(ref.featureCounts>0)==1 && ref.seedCounts(1)==1);
if ~dryRun
    assert(ref.featureCounts(2)==20000 && ref.seedCounts(2)==5 && ...
        ref.choices(1).ridge==1e-3 && ref.choices(2).ridge==1e-7,'Frozen baseline settings differ.');
end
T0 = tic; H = 5;
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
steps = L.steps; holdout = 1000;
ranks = [200 1000]; k = 256; nq = k/2+1; fw = 2*ones(nq,1); fw([1 end]) = 1; batch = 50;


%% 1. Bases (exactly as Code 133 / Code 120)
pool = {steps{1}, steps{2}(1:end-holdout)}; Cov = cell(nq,1); for j = 1:nq, Cov{j} = complex(zeros(2*k)); end; Etot = 0;
for i = 1:2
    for first = 1:batch:numel(pool{i})
        Q = readQ(root,i,pool{i}(first:min(first+batch-1,end)),dop); Etot = Etot+sum(Q(:).^2); F = fft(reshape(Q,k,k,2,[]),[],2)/sqrt(k);
        for j = 1:nq, f = reshape(F(:,j,:,:),2*k,[]); if fw(j) == 1, f = real(f); end, Cov{j} = Cov{j}+f*f'; end
    end
end
sv = cell(nq,1); vec = cell(nq,1);
for j = 1:nq, [Ev,D] = eig((Cov{j}+Cov{j}')/2,'vector'); [D,o] = sort(real(D),'descend'); keep = 1:min(max(ranks),numel(D)); sv{j} = sqrt(max(D(keep),0)); vec{j} = Ev(:,o(keep)); end
clear Cov
B71 = L.bases{L.cfg.ranks == 200}; % platform fix: first modes of each block are Code 71's stored vectors, the rest orthogonalized to them
for t = 1:numel(B71.blocks), b = B71.blocks{t}; R = vec{b.f}(:,b.m+1:end); R = R-b.U*(b.U'*R); [R,~] = qr(R,0); vec{b.f} = [b.U R]; end
bases = cell(2,1);
for iR = 1:2
    counts = allocateRanks(sv,fw,ranks(iR)); bl = {}; next = 1; en = 0;
    for j = find(counts)'
        m = counts(j); wgt = 2-(fw(j) == 1); rows = next:next+wgt*m-1; next = rows(end)+1; en = en+wgt*sum(sv{j}(1:m).^2);
        bl{end+1} = struct('f',j,'rows',rows,'m',m,'real_mode',fw(j) == 1,'U',vec{j}(:,1:m)); %#ok<SAGROW>
    end
    bases{iR} = struct('r',ranks(iR),'counts',counts,'blocks',{bl});
    fprintf('rank %d: training energy captured %.4f (%.0f s)\n',ranks(iR),en/Etot,toc(T0));
end
assert(isequal(bases{1}.counts,L.bases{L.cfg.ranks == 200}.counts),'rank-200 allocation differs from Code 71');
c2 = bases{1}.counts; small = [];
for t = 1:numel(bases{2}.blocks)
    b = bases{2}.blocks{t}; extra = (c2(b.f)+1):b.m;
    if b.real_mode, small = [small b.rows(extra)]; else, small = [small b.rows(extra) b.rows(b.m+extra)]; end %#ok<AGROW>
end
big = bigRows(bases); assert(numel(small) == 800 && numel(big) == 200);


%% Build normalized training and validation coordinates
X = cell(1,24); U = cell(1,24); FE = cell(1,24); origins = cell(1,24);
for i = [TRN HO]
    [pair,FE{i}] = projRun(root,i,steps,bases,dop,batch,maxTr);
    X{i} = pair{2};
    if i == 1
        assert(max(abs(X{i}(big,:)-L.Bs{L.cfg.ranks == 200,1}(:,1:size(X{i},2))),[],'all') < 1e-8);
    end
    fprintf('Run %d projected (%d saves, %.0f s).\n',i,size(X{i},2),toc(T0));
end
[S.m,S.s,S.pE] = stats(X(TRN));
assert(all(S.s > 0,'all'),'Zero scale in the retained POD basis.');
for i = [TRN HO]
    U{i} = (X{i}-S.m)./S.s;
    if ismember(i,HO), origins{i} = 51:20:size(X{i},2)-40; end
end
basis = bases{2};
probe = sin((1:1000)');
reconstructed = decodePOD(probe,basis,dop);
assert(norm(projectQ(reconstructed(:),basis)-probe)/norm(probe) < 1e-10,'POD reconstruction check failed.');
workerCount = 0;
if license('test','Distrib_Computing_Toolbox')
    try
        pool = parpool('Threads',min(8,feature('numcores')));
        workerCount = pool.NumWorkers;
    catch poolError
        warning('Code144:Serial','Could not start a thread pool: %s',poolError.message);
    end
end
fprintf('Physics worker threads: %d (0 means serial).\n',workerCount);



%% Verify the saved Code 140 baselines on their original validation origins
linear = loadFit(refDir,ref.choices,1,1);
linRF = rfMake(0.25,0,1:1000,S.pE,1);
nonlinear = cell(1,ref.seedCounts(2)); rf = nonlinear;
for seed = 1:ref.seedCounts(2)
    nonlinear{seed} = loadFit(refDir,ref.choices,2,seed);
    rf{seed} = rfMake(0.25,ref.featureCounts(2),1:1000,S.pE,seed);
end
refSSE = zeros(1,2);
for i = HO
    initial = U{i}(:,origins{i});
    refSSE(1) = refSSE(1)+sum(smallSSE(forecast(linear,linRF,initial,H),X{i},origins{i},S,small,H));
    refSSE(2) = refSSE(2)+sum(smallSSE(ensembleForecast(nonlinear,rf,initial,H),X{i},origins{i},S,small,H));
end
expected = arrayfun(@(c) c.validationSSE(c.index),ref.choices);
assert(all(abs(refSSE-expected)<=5e-6*expected),'The Code 140 validation scores did not reproduce.');
fprintf('Reproduced the Code 140 validation h=5 SSE: %s.\n',mat2str(refSSE,8));

%% Learn a one-save residual on the physics step using two past states
histories = cell(size(TRN)); residuals = cell(size(TRN));
for j = 1:numel(TRN)
    i = TRN(j);
    starts = spacedSubset(3:size(U{i},2)-1,fitStarts);
    z = U{i}(:,starts);
    physical = nan(1000,numel(starts));
    parfor (q = 1:numel(starts),workerCount)
        physical(:,q) = physicsForecast(z(:,q),basis,S,dop,cfg);
    end
    assert(all(isfinite(physical),'all'),'The physics update was nonfinite on a training state.');
    histories{j} = historyFeatures(z,U{i}(:,starts-1),U{i}(:,starts-2));
    residuals{j} = U{i}(:,starts+1)-physical;
    fprintf('Physics residuals from run %d, %d starts (%.0f s).\n',i,numel(starts),toc(T0));
end
D = [histories{:}]; residual = [residuals{:}];
dm = mean(D,2); rm = mean(residual,2);
D = D-dm; residual = residual-rm;
G = D'*D;
ridgeScale = sum(D.^2,'all')/size(D,1);
grid = [1e-3 1e-2 1e-1];
candidates = cell(1,numel(grid));
for q = 1:numel(grid)
    W = (residual/(G+(grid(q)*ridgeScale)*eye(size(G))))*D';
    candidates{q} = struct('W',W,'b',rm-W*dm);
end
clear D residual G W histories residuals

%% Select the history correction on deterministic held-out starts
validationSSE = zeros(1,numel(grid));
for j = 1:numel(grid)
    for i = HO
        starts = spacedSubset(origins{i},validationStarts);
        Y = hybridForecast(U{i},starts,basis,S,dop,cfg,candidates{j},H,workerCount);
        validationSSE(j) = validationSSE(j)+sum(smallSSE(Y,X{i},starts,S,small,H));
    end
    fprintf('Validation ridge %g: h=5 small-scale SSE %.8g (%.0f s).\n', ...
        grid(j),validationSSE(j),toc(T0));
end
[best,index] = min(validationSSE);
assert(isfinite(best),'No finite history-corrected validation forecast. Run 24 remains sealed.');
fit = candidates{index};
save(choicesPath,'fit','grid','index','validationSSE','refSSE','fitStarts','validationStarts','-v7');
fprintf('Selected ridge %g. Choices saved before opening test arrays.\n',grid(index));

%% Compare the frozen forecasts on one fresh trajectory
labels = ["Code 140 linear","Code 140 nonlinear","resolved DIABLO physics","physics plus history correction"];
scores = cell(1,numel(labels)); q5 = scores; persistence = [];
for i = TE
    [pair,FE{i}] = projRun(root,i,[],bases,dop,batch,Inf);
    X{i} = pair{2}; U{i} = (X{i}-S.m)./S.s;
    starts = spacedSubset(51:20:size(U{i},2)-40,testStarts);
    if ~dryRun, assert(numel(starts)==246 && size(U{i},2)==5001,'Unexpected run 24 size.'); end
    initial = U{i}(:,starts);
    y = cell(1,numel(labels));
    y{1} = forecast(linear,linRF,initial,H);
    y{2} = ensembleForecast(nonlinear,rf,initial,H);
    y{3} = hybridForecast(U{i},starts,basis,S,dop,cfg,[],H,workerCount);
    fprintf('Physics-only test forecast for run %d, %d origins (%.0f s).\n',i,numel(starts),toc(T0));
    y{4} = hybridForecast(U{i},starts,basis,S,dop,cfg,fit,H,workerCount);
    fprintf('History-corrected test forecast for run %d, %d origins (%.0f s).\n',i,numel(starts),toc(T0));
    errors = zeros(H,numel(starts));
    for m = 1:numel(labels)
        for h = 1:H
            errors(h,:) = smallSSE(y{m},X{i},starts,S,small,h);
        end
        scores{m} = [scores{m} errors];
        q5{m} = [q5{m} fullQ(y{m},X{i},FE{i},starts,S)];
    end
    persistence = [persistence sum((X{i}(small,starts)-X{i}(small,starts+H)).^2,1)]; %#ok<AGROW>
end
horizons = [1 2 5];
skill = nan(numel(horizons),3,3);
for j = 1:numel(horizons)
    h = horizons(j);
    for m = 1:3
        R = pairedSkill(scores{4}(h,:),scores{m}(h,:));
        skill(j,m,:) = R;
        fprintf('h=%d small-scale skill of history correction vs %s: %+.2f%% [%+.2f%%, %+.2f%%].\n', ...
            h,labels(m),100*R);
    end
end
primary = squeeze(skill(horizons==5,:,:));
comparison = primary(1:2,:);
if all(comparison(:,1)>=0.01 & comparison(:,2)>0)
    decision = "five-step small-scale improvement against both Code 140 models";
elseif any(~isfinite(comparison),'all')
    decision = "nonfinite forecast or undefined comparison";
elseif any(comparison(:,3)<0)
    decision = "at least one Code 140 model is better at five steps";
else
    decision = "no clear five-step improvement against both Code 140 models";
end
fieldQ5 = cellfun(@(v) sqrt(mean(v.^2)),q5);
fprintf('Primary decision: %s.\n',decision);
fprintf('Full-field Q5 (linear / nonlinear / physics / physics+history): %s.\n',mat2str(fieldQ5,6));
fprintf('Small-scale h=5 skill vs persistence (same model order): %s.\n', ...
    mat2str(cellfun(@(E) 1-sum(E(H,:))/sum(persistence),scores),6));
pending = fullfile(out,'pending_144_results.mat');
save(pending,'TE','labels','scores','q5','fieldQ5','persistence','horizons','skill', ...
    'primary','decision','validationSSE','refSSE','-v7');
[moved,message] = movefile(pending,resultsPath);
assert(moved,'%s',message);
fprintf('Code 144 finished (%.0f s).\n',toc(T0));

function subset = spacedSubset(values,n)
subset = values(unique(round(linspace(1,numel(values),min(n,numel(values))))));
end

function Z = historyFeatures(current,previous,earlier)
Z = [current;current-previous;previous-earlier];
end

function Y = hybridForecast(U,starts,basis,S,op,cfg,fit,H,workers)
Y = nan(1000,H,numel(starts));
initial = U(:,starts); previous = U(:,starts-1); earlier = U(:,starts-2);
parfor (j = 1:numel(starts),workers)
    last = initial(:,j); prev = previous(:,j); prev2 = earlier(:,j);
    trajectory = nan(1000,H);
    for h = 1:H
        z = physicsForecast(last,basis,S,op,cfg);
        if ~isempty(fit), z = z+fit.W*historyFeatures(last,prev,prev2)+fit.b; end
        if any(~isfinite(z)) || max(abs(z))>200, break; end
        trajectory(:,h) = z;
        prev2 = prev; prev = last; last = z;
    end
    Y(:,:,j) = trajectory;
end
end

function z = physicsForecast(z,basis,S,op,cfg)
if any(~isfinite(z)) || max(abs(z))>200, z(:) = NaN; return; end
q = decodePOD(S.m+S.s.*z,basis,op);
u = diablo_transform('forward',q(:,:,1),op);
w = diablo_transform('forward',q(:,:,2),op);
omega = op.dx.*w-op.dz.*u;
psi = -omega.*op.inverse_k2;
for step = 1:99
    [omega,psi] = code144_velocity_step(omega,psi,op,cfg,0.5);
    if mod(step,10)==0 && any(~isfinite(omega),'all'), z(:)=NaN; return; end
end
[~,~,u,w] = code144_velocity_step(omega,psi,op,cfg,0.5);
q = [reshape(diablo_transform('inverse',u,op),[],1); ...
     reshape(diablo_transform('inverse',w,op),[],1)];
z = (projectQ(q,basis)-S.m)./S.s;
end

function q = decodePOD(c,basis,op)
n = op.nx; nz = op.nz;
F = complex(zeros(n,nz,2));
for j = 1:numel(basis.blocks)
    b = basis.blocks{j};
    x = c(b.rows);
    if b.real_mode
        xc = x;
    else
        xc = (x(1:b.m)+1i*x(b.m+1:end))/sqrt(2);
    end
    f = reshape(b.U*xc,n,1,2);
    F(:,b.f,:) = f;
    if b.f>1 && b.f<nz/2+1, F(:,nz-b.f+2,:) = conj(f); end
end
q = real(ifft(F,[],2))*sqrt(nz);
end

function y = ensembleForecast(K,rf,z,H)
y = zeros(size(z,1),H,size(z,2));
for j = 1:numel(K)
    y = y+forecast(K{j},rf{j},z,H)/numel(K);
end
end

function E = smallSSE(Y,X,origins,S,small,h)
pred = S.m(small)+S.s(small).*reshape(Y(small,h,:),numel(small),[]);
E = sum((pred-X(small,origins+h)).^2,1);
E(~isfinite(E)) = Inf;
end

function q = fullQ(Y,X,FE,origins,S)
H = size(Y,2);
q = nan(1,numel(origins));
for j = 1:numel(origins)
    keep = origins(j)+(1:H);
    truth = X(:,keep);
    pred = S.m+S.s.*Y(:,:,j);
    q(j) = sqrt((sum((pred-truth).^2,'all')+sum(max(FE(keep)-sum(truth.^2,1),0)))/sum(FE(keep)));
end
q(~isfinite(q)) = Inf;
end

function checkSourceReplay(root,cfg,op)
base = fullfile(root,'long_143_execution','production','run08_origin0501','base_a');
a = diablo_restart('read',fullfile(base,'diablo.start'));
b = diablo_restart('read',fullfile(base,sprintf('diablo.saved.%07d',a.step+100)));
lines = strtrim(readlines(fullfile(base,'code143_forcing_used.dat')));
phase = str2double(lines(strlength(lines)>0));
assert(numel(phase)==500 && all(isfinite(phase)));
omega = a.omega; psi = -a.omega.*op.inverse_k2;
for h = 1:100
    [omega,psi,u,w] = code144_velocity_step(omega,psi,op,cfg,phase(h));
end
err = [norm(omega-b.omega,'fro')/norm(b.omega,'fro'), ...
       norm(u-b.u_hat,'fro')/norm(b.u_hat,'fro'),norm(w-b.w_hat,'fro')/norm(b.w_hat,'fro')];
assert(all(err<5e-8),'The physics update failed the taped DIABLO source replay.');
fprintf('DIABLO 100-step replay passed, relative [omega,u,w] errors %s.\n',mat2str(err,4));
end


function K = loadFit(referenceDir,choices,family,seed)
name = sprintf('family_%d_seed_%d_ridge_%d.mat',family,seed,choices(family).index);
fit = load(fullfile(referenceDir,'candidate_fits',name),'K');
K = fit.K;
end

function P = dictionary(Z,rf)
if isempty(rf.W), P = Z; else, P = [Z;rfFeat(Z,rf)]; end
P = [P;ones(1,size(Z,2))];
end

function Y = forecast(K,rf,Z,H)
Y = nan(size(Z,1),H,size(Z,2));
for h = 1:H
    Z = K*dictionary(Z,rf);
    if any(~isfinite(Z),'all'), break; end
    Y(:,h,:) = reshape(Z,size(Z,1),1,[]);
end
end

function interval = pairedSkill(nonlinear,linear)
interval = [NaN NaN NaN];
if any(~isfinite([nonlinear linear])) || sum(linear) <= 0, return; end
n = numel(linear); block = 5; nb = ceil(n/block); B = zeros(10000,1);
rng(1);
for b = 1:numel(B)
    starts = randi(n-block+1,nb,1);
    ind = reshape((starts+(0:block-1))',[],1);
    ind = ind(1:n);
    B(b) = 1-sum(nonlinear(ind))/sum(linear(ind));
end
interval = [1-sum(nonlinear)/sum(linear),prctile(B,[2.5 97.5])];
end


function [Xc,fe] = projRun(root,i,steps,bases,dop,batch,maxTr)
if i <= 4 && ~isempty(steps), s = steps{i}; else, s = stepsOf(root,i); end
s = s(1:min(end,maxTr)); n = numel(s); Xc = {zeros(200,n); zeros(1000,n)}; fe = zeros(1,n);
for f = 1:batch:n, c = f:min(f+batch-1,n); Q = readQ(root,i,s(c),dop); fe(c) = sum(Q.^2,1); Xc{1}(:,c) = projectQ(Q,bases{1}); Xc{2}(:,c) = projectQ(Q,bases{2}); end
end
function big = bigRows(bases)
big = [];
for t = 1:numel(bases{1}.blocks)
    b1 = bases{1}.blocks{t}; b2 = bases{2}.blocks{cellfun(@(x) x.f,bases{2}.blocks) == b1.f}; m = b1.m;
    if b1.real_mode, big = [big b2.rows(1:m)]; else, big = [big b2.rows(1:m) b2.rows(b2.m+(1:m))]; end %#ok<AGROW>
end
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
function s = stepsOf(root,i)
d = dir(fullfile(root,sprintf('long_run_%d',i),'diablo.saved.*')); s = sort(cellfun(@(x) str2double(x(end-6:end)),{d.name})); s = s(251:end);
end
function [m,s,p] = stats(segs), X = [segs{:}]; m = mean(X,2); s = std(X,0,2); p = s/sqrt(mean(s.^2)); end
function F = rfFeat(U,rf), F = sqrt(2/size(rf.W,1))*cos(rf.W*(rf.pre.*U(rf.sel,:))+rf.b); end
function rf = rfMake(scale,N,sel,pre,seed), d = numel(sel); rng(seed); rf.W = scale*randn(N,d)/sqrt(d); rf.b = 2*pi*rand(N,1); rf.sel = sel; rf.pre = pre; end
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
