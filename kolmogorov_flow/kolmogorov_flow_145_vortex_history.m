% Code 145: matched data-only rank-1000 models for five vortex snapshots.
clear; clc;
root = fullfile(userpath,'drive_mirror');
addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))),'diablo_matlab'));
dryRun = strcmp(getenv('C145_DRY'),'1');
TRN = [1 2 10 11 12 13 14 15]; HO = [8 9];
H = 5; trainingStride = 2;
if dryRun
    TE = [6 7]; maxTr = 600; NS = 2; N = 400;
    out = fullfile(root,'long_145_dry');
else
    TE = 25; maxTr = Inf; NS = 5; N = 4096;
    out = fullfile(root,'long_145');
    assert(isfile(fullfile(root,'long_run_25','generation_complete.json')), ...
        'Run 25 generation has not been verified.');
end
if ~isfolder(out), mkdir(out); end
resultsPath = fullfile(out,'long_145_results.mat');
choicesPath = fullfile(out,'choices_145.mat');
fitDir = fullfile(out,'candidate_fits');
assert(~isfile(resultsPath) && ~isfile(choicesPath) && ~isfolder(fitDir), ...
    'An earlier Code 145 attempt exists. Preserve it before retrying.');
mkdir(fitDir);
dc = diablo_config('case1'); dop = diablo_operators(dc);
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
steps = L.steps; holdout = 1000;
ranks = [200 1000]; k = 256; nq = k/2+1;
fw = 2*ones(nq,1); fw([1 end]) = 1; batch = 50; T0 = tic;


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




%% Shared rank-1000 inputs and physical-coordinate targets
X = cell(1,25); U = cell(1,25); FE = cell(1,25); origins = cell(1,25);
for i = [TRN HO]
    [pair,FE{i}] = projRun(root,i,steps,bases,dop,batch,maxTr);
    X{i} = pair{2};
    if i == 1
        assert(max(abs(X{i}(big,:)-L.Bs{L.cfg.ranks == 200,1}(:,1:size(X{i},2))),[],'all') < 1e-8);
    end
    fprintf('Run %d projected (%d saves, %.0f s).\n',i,size(X{i},2),toc(T0));
end
[S.m,S.s,~] = stats(X(TRN));
assert(all(S.s > 0,'all'),'Zero scale in the retained POD basis.');
for i = [TRN HO]
    U{i} = (X{i}-S.m)./S.s;
    if ismember(i,HO), origins{i} = 51:20:size(X{i},2)-40; end
end
basis = bases{2};
probe = sin((1:1000)');
reconstructed = decodePOD(probe,basis,dop);
assert(norm(projectQ(reconstructed(:),basis)-probe)/norm(probe)<1e-10,'POD reconstruction check failed.');


%% Fit both models on the same three snapshots and five target horizons
labels = ["linear history","nonlinear history"];
featureCounts = [0 N]; seedCounts = [1 NS]; pre = ones(3000,1);
ridgeGrid = [1e-7 1e-5 1e-3];
choices = repmat(struct('index',0,'ridge',NaN,'validationSSE',[]),1,2);
for family = 1:2
    meanForecast = cell(numel(HO),numel(ridgeGrid));
    for seed = 1:seedCounts(family)
        rf = rfMake(0.5,featureCounts(family),1:3000,pre,seed);
        [G,A,count] = fiveStepGram(U(TRN),rf,H,trainingStride);
        diagonal = 1:size(G,1)+1:numel(G); diagonal(end) = [];
        ridgeScale = mean(G(diagonal(1:3000))); appliedRidge = 0;
        for candidate = 1:numel(ridgeGrid)
            ridge = ridgeGrid(candidate)*ridgeScale;
            G(diagonal) = G(diagonal)+(ridge-appliedRidge); appliedRidge = ridge;
            K = A/G;
            save(candidatePath(fitDir,family,seed,candidate),'K','-v7.3');
            for j = 1:numel(HO)
                i = HO(j);
                Y = directForecast(K,rf,U{i},origins{i},H);
                if seed == 1, meanForecast{j,candidate} = Y/seedCounts(family);
                else, meanForecast{j,candidate} = meanForecast{j,candidate}+Y/seedCounts(family); end
            end
        end
        clear A G K Y
        fprintf('%s seed %d/%d fit on %d identical-origin windows (%.0f s).\n', ...
            labels(family),seed,seedCounts(family),count,toc(T0));
    end
    validationSSE = zeros(1,numel(ridgeGrid));
    for candidate = 1:numel(ridgeGrid)
        for j = 1:numel(HO)
            i = HO(j);
            v = smallErrors(meanForecast{j,candidate},X{i},origins{i},S,small);
            validationSSE(candidate) = validationSSE(candidate)+sum(v(H,:));
        end
    end
    [best,index] = min(validationSSE);
    assert(isfinite(best),'No finite validation prediction for %s.',labels(family));
    choices(family) = struct('index',index,'ridge',ridgeGrid(index),'validationSSE',validationSSE);
    fprintf('%s validation h=5 small-scale SSE %s; selected ridge %g (%.0f s).\n', ...
        labels(family),mat2str(validationSSE,7),ridgeGrid(index),toc(T0));
end
save(choicesPath,'choices','ridgeGrid','labels','featureCounts','seedCounts','trainingStride','-v7');
fprintf('Choices saved before reading test arrays.\n');

%% Score once on the fresh run
scores = repmat(struct('smallSSE',[],'q5',[],'vorticitySSE',[]),1,2);
persistenceVorticity = []; vorticityReference = [];
imageDir = fullfile(out,'vortex_snapshots');
if ~dryRun
    mkdir(imageDir);
    limit = trainingColorLimit(root,TRN,steps,dop);
end
for i = TE
    [pair,FE{i}] = projRun(root,i,[],bases,dop,batch,Inf);
    X{i} = pair{2}; U{i} = (X{i}-S.m)./S.s;
    retainedSteps = stepsOf(root,i);
    orig = 51:20:size(U{i},2)-40;
    if ~dryRun, assert(size(U{i},2)==5001 && numel(orig)==246,'Unexpected run 25 dimensions.'); end
    fprintf('Test run %d projected (%d saves, %d origins), %.0f s.\n', ...
        i,size(U{i},2),numel(orig),toc(T0));
    forecastMean = cell(1,2);
    for family = 1:2
        Y = zeros(1000,H,numel(orig));
        for seed = 1:seedCounts(family)
            rf = rfMake(0.5,featureCounts(family),1:3000,pre,seed);
            fit = load(candidatePath(fitDir,family,seed,choices(family).index),'K');
            Y = Y+directForecast(fit.K,rf,U{i},orig,H)/seedCounts(family);
        end
        forecastMean{family} = S.m+S.s.*Y;
        scores(family).smallSSE = [scores(family).smallSSE smallErrors(Y,X{i},orig,S,small)];
        scores(family).q5 = [scores(family).q5 fullQ5(forecastMean{family},X{i},FE{i},orig)];
    end
    renderOrigins = [1 123 246];
    for j = 1:numel(orig)
        target = realVorticity(root,i,retainedSteps(orig(j)+H),dop);
        fixed = realVorticity(root,i,retainedSteps(orig(j)),dop);
        vorticityReference(end+1) = sum(target.^2,'all'); %#ok<SAGROW>
        persistenceVorticity(end+1) = sum((target-fixed).^2,'all'); %#ok<SAGROW>
        for family = 1:2
            omega = forecastVorticity(forecastMean{family}(:,H,j),basis,dop);
            e = sum((target-omega).^2,'all');
            if ~isfinite(e), e = Inf; end
            scores(family).vorticitySSE = [scores(family).vorticitySSE e];
        end
        if ~dryRun && ismember(j,renderOrigins)
            renderStrip(imageDir,root,i,j,retainedSteps,orig(j),forecastMean,basis,dop,limit);
        end
    end
end
smallSkill = zeros(H,3);
for h = 1:H
    smallSkill(h,:) = pairedSkill(scores(2).smallSSE(h,:),scores(1).smallSSE(h,:));
    fprintf('Small-mode h=%d nonlinear skill vs linear: %+.2f%% [%+.2f%%, %+.2f%%].\n',h,100*smallSkill(h,:));
end
primary = smallSkill(H,:);
vorticitySkill = [pairedSkill(scores(2).vorticitySSE,scores(1).vorticitySSE); ...
                  pairedSkill(scores(2).vorticitySSE,persistenceVorticity)];
smallPass = all(isfinite(primary)) && primary(1)>=0.01 && primary(2)>0;
imagePass = all(isfinite(vorticitySkill),'all') && vorticitySkill(1,2)>=-0.01 && vorticitySkill(2,2)>0;
q5 = arrayfun(@(m) sqrt(mean(m.q5.^2)),scores);
vorticityError = sqrt([sum(scores(1).vorticitySSE),sum(scores(2).vorticitySSE), ...
    sum(persistenceVorticity)]/sum(vorticityReference));
if smallPass && imagePass
    decision = "nonlinear small-scale improvement with adequate vortex forecasts";
else
    decision = "did not meet both small-scale and vortex-forecast criteria";
end
fprintf('h=5 vorticity skill: nonlinear vs linear %+.2f%% [%+.2f%%, %+.2f%%].\n',100*vorticitySkill(1,:));
fprintf('h=5 vorticity skill: nonlinear vs persistence %+.2f%% [%+.2f%%, %+.2f%%].\n',100*vorticitySkill(2,:));
fprintf('h=5 full-field relative vorticity RMS (linear / nonlinear / persistence): %s.\n',mat2str(vorticityError,6));
fprintf('Full-field Q5 velocity (linear / nonlinear): %s.\n',mat2str(q5,6));
fprintf('Primary decision: %s.\n',decision);
pending = fullfile(out,'pending_145_results.mat');
save(pending,'TE','labels','scores','primary','smallSkill','vorticitySkill','vorticityError', ...
    'persistenceVorticity','vorticityReference','smallPass','imagePass','decision','q5','-v7');
[moved,message] = movefile(pending,resultsPath);
assert(moved,'%s',message);
fprintf('Code 145 finished (%.0f s).\n',toc(T0));

function path = candidatePath(fitDir,family,seed,candidate)
path = fullfile(fitDir,sprintf('family_%d_seed_%d_ridge_%d.mat',family,seed,candidate));
end

function [G,A,count] = fiveStepGram(segs,rf,H,stride)
r = size(segs{1},1);
n = 3*r+size(rf.W,1)+1;
G = zeros(n); A = zeros(r*H,n); count = 0;
for i = 1:numel(segs)
    Z = segs{i};
    starts = 3:stride:size(Z,2)-H;
    for first = 1:768:numel(starts)
        ix = starts(first:min(first+767,numel(starts)));
        P = dictionary(historyInputs(Z,ix),rf);
        targets = zeros(r*H,numel(ix));
        for h = 1:H
            targets(r*(h-1)+(1:r),:) = Z(:,ix+h);
        end
        G = G+P*P';
        A = A+targets*P';
        count = count+numel(ix);
    end
end
assert(count>0,'No complete three-input/five-target training windows.');
end

function D = historyInputs(Z,i)
D = [Z(:,i); Z(:,i-1); Z(:,i-2)];
end

function Y = directForecast(K,rf,Z,i,H)
r = size(Z,1);
flat = K*dictionary(historyInputs(Z,i),rf);
Y = reshape(flat,r,H,numel(i));
end

function q = fullQ5(Y,X,FE,origins)
H = size(Y,2);
q = nan(1,numel(origins));
for j = 1:numel(origins)
    id = origins(j)+(1:H);
    T = X(:,id);
    q(j) = sqrt((sum((Y(:,:,j)-T).^2,'all')+sum(max(FE(id)-sum(T.^2,1),0)))/sum(FE(id)));
end
q(~isfinite(q)) = Inf;
end

function omega = realVorticity(root,run,step,op)
path = fullfile(root,sprintf('long_run_%d',run),sprintf('diablo.saved.%07d',step));
s = diablo_restart('read',path);
omega = diablo_transform('inverse',op.dx.*s.w_hat-op.dz.*s.u_hat,op);
end

function omega = forecastVorticity(a,basis,op)
q = decodePOD(a,basis,op);
u = diablo_transform('forward',q(:,:,1),op);
w = diablo_transform('forward',q(:,:,2),op);
omega = diablo_transform('inverse',op.dx.*w-op.dz.*u,op);
end

function q = decodePOD(c,basis,op)
n = op.nx; nz = op.nz; F = complex(zeros(n,nz,2));
for j = 1:numel(basis.blocks)
    b = basis.blocks{j};
    x = c(b.rows);
    if b.real_mode, xc = x; else, xc = (x(1:b.m)+1i*x(b.m+1:end))/sqrt(2); end
    f = reshape(b.U*xc,n,1,2);
    F(:,b.f,:) = f;
    if b.f>1 && b.f<nz/2+1, F(:,nz-b.f+2,:) = conj(f); end
end
q = real(ifft(F,[],2))*sqrt(nz);
end

function range = trainingColorLimit(root,runs,steps,op)
pooled = zeros(op.nx*op.nz,numel(runs));
for j = 1:numel(runs)
    i = runs(j);
    if i <= 4, ids = steps{i}; else, ids = stepsOf(root,i); end
    f = realVorticity(root,i,ids(501),op);
    pooled(:,j) = abs(f(:));
end
range = prctile(pooled(:),99);
assert(isfinite(range) && range>0,'Invalid training vorticity color range.');
end

function renderStrip(out,root,run,j,steps,t,models,basis,op,scale)
leads = [1 2 5];
rows = cell(size(leads));
fixed = realVorticity(root,run,steps(t),op);
for a = 1:numel(leads)
    h = leads(a);
    truth = realVorticity(root,run,steps(t+h),op);
    lin = forecastVorticity(models{1}(:,h,j),basis,op);
    nonlin = forecastVorticity(models{2}(:,h,j),basis,op);
    rows{a} = cat(2,colorVorticity(truth,scale),colorVorticity(lin,scale), ...
        colorVorticity(nonlin,scale),colorVorticity(fixed,scale));
end
png = fullfile(out,sprintf('run%02d_origin%03d.png',run,j));
imwrite(cat(1,rows{:}),png);
description = sprintf(['Run %d, forecast origin %d, DIABLO step %d\n' ...
    'Columns: observed target | linear | nonlinear | persistence\n' ...
    'Rows: horizons one, two and five saves\n' ...
    'Shared blue-white-red vorticity range: [-%g, +%g]\n'],run,j,steps(t),scale,scale);
writelines(string(description),replace(png,'.png','.txt'));
end

function rgb = colorVorticity(z,lim)
p = max(-1,min(1,z/lim));
red = 1+min(p,0); green = 1-abs(p); blue = 1-max(p,0);
rgb = uint8(255*cat(3,red,green,blue));
end


function P = dictionary(Z,rf)
if isempty(rf.W), P = Z; else, P = [Z;rfFeat(Z,rf)]; end
P = [P;ones(1,size(Z,2))];
end

function E = smallErrors(Y,X,origins,S,small)
H = size(Y,2);
E = zeros(H,numel(origins));
for j = 1:numel(origins)
    forecastSmall = S.m(small)+S.s(small).*Y(small,:,j);
    diff = forecastSmall-X(small,origins(j)+(1:H));
    E(:,j) = sum(diff.^2,1)';
end
E(~isfinite(E)) = Inf;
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
