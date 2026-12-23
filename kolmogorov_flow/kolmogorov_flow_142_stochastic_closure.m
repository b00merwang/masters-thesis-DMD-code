% Code 142: stochastic small-scale closure around the unchanged Code 141 map.
clear; clc;
root = fullfile(userpath,'drive_mirror');
addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))),'diablo_matlab'));
dryRun = strcmp(getenv('C142_DRY'),'1');
TRN = [1 2 10 11 12 13 14 15]; HO = [8 9];
if dryRun
    TE = [6 7]; maxTr = 600; freeSteps = 120; members = 2; residualsPerRun = 24;
    out = fullfile(root,'long_142_dry');
    referenceDir = fullfile(root,'long_140_dry');
    rolloutDir = fullfile(root,'long_141_dry');
else
    TE = 23; maxTr = Inf; freeSteps = 2000; members = 4; residualsPerRun = 384;
    out = fullfile(root,'long_142');
    referenceDir = fullfile(root,'long_140');
    rolloutDir = fullfile(root,'long_141');
    assert(isfile(fullfile(root,'long_run_23','generation_complete.json')), ...
        'Run 23 generation has not been verified.');
end
if ~isfolder(out), mkdir(out); end
resultsPath = fullfile(out,'long_142_results.mat');
choicesPath = fullfile(out,'choices_142.mat');
assert(~isfile(resultsPath) && ~isfile(choicesPath),'An earlier Code 142 attempt exists.');
assert(isfile(fullfile(rolloutDir,'long_141_results.mat')),'Code 141 did not finish.');
frozen = load(fullfile(rolloutDir,'choices_141.mat'),'gates','bestIndex','small','groupMap','reference','validationSSE');
reference = frozen.reference;
NS = reference.seedCounts(2); N = reference.featureCounts(2);
dc = diablo_config('case1'); dop = diablo_operators(dc);
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
steps = L.steps; holdout = 1000;
ranks = [200 1000]; H = 40; k = 256; nq = k/2+1;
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
c2 = bases{1}.counts; small = []; blockOfMode = zeros(1000,1);
for t = 1:numel(bases{2}.blocks)
    b = bases{2}.blocks{t}; blockOfMode(b.rows) = t; extra = (c2(b.f)+1):b.m;
    if b.real_mode, small = [small b.rows(extra)]; else, small = [small b.rows(extra) b.rows(b.m+extra)]; end %#ok<AGROW>
end
big = bigRows(bases); assert(numel(small) == 800 && numel(big) == 200);
[activeBlocks,~,groupIndex] = unique(blockOfMode(small));
wavenumbers = cellfun(@(b) b.f-1,bases{2}.blocks(activeBlocks));
groupMap = sparse(1:numel(small),groupIndex,1,numel(small),max(groupIndex));

%% Project training and validation into the shared rank-1000 basis
X = cell(1,23); FE = cell(1,23);
for i = [TRN HO]
    [x,FE{i}] = projRun(root,i,steps,bases,dop,batch,maxTr);
    X{i} = x{2};
    fprintf('Run %d projected (%d saves, %.0f s).\n',i,size(X{i},2),toc(T0));
end
assert(max(abs(X{1}(big,:)-L.Bs{L.cfg.ranks == 200,1}(:,1:size(X{1},2))),[],'all') < 1e-8, ...
    'The first 200 modes differ from Code 71.');
[S.m,S.s,S.pE] = stats(X(TRN));
U = cell(1,23); origins = cell(1,23);

for i = [TRN HO]
    U{i} = (X{i}-S.m)./S.s;
    if ismember(i,HO), origins{i} = 51:20:size(X{i},2)-H; end
end

%% Rebuild the unchanged Code 141 map; fit centered residual covariances
assert(isequal(small,frozen.small) && isequal(groupMap,frozen.groupMap), ...
    'The rebuilt basis has a different small-mode grouping.');
expected = load(fullfile(referenceDir,'choices_140.mat'),'choices','featureCounts','seedCounts');
assert(isequaln(reference,expected),'The Code 140 reference choices have changed.');
baselineL = loadFit(referenceDir,reference.choices,1,1);
model = repmat(struct('K',[],'rf',[],'adjustment',[],'factor',[]),1,NS);
for seed = 1:NS
    model(seed).K = loadFit(referenceDir,reference.choices,2,seed);
    model(seed).rf = rfMake(0.25,N,1:1000,S.pE,seed);
    model(seed).adjustment = groupMap*frozen.gates(:,frozen.bestIndex,seed);
    residuals = cell(1,numel(TRN));
    for j = 1:numel(TRN)
        i = TRN(j);
        starts = unique(round(linspace(1,size(U{i},2)-1,residualsPerRun)));
        one = rolloutForecast(model(seed).K,baselineL,model(seed).rf,U{i}(:,starts), ...
            small,model(seed).adjustment,1);
        predicted = reshape(one(small,1,:),numel(small),[]);
        residuals{j} = U{i}(small,starts+1)-predicted;
    end
    model(seed).factor = residualFactor([residuals{:}],groupMap);
    fprintf('Fit small-scale residual covariance for seed %d/%d (%.0f s).\n',seed,NS,toc(T0));
end
[trainingGroupEnergy,trainLag] = trainingDiagnostics(U(TRN),S,small,groupMap);

%% Select only on runs 8 and 9, using the unchanged point forecast
grid = [0 0.35 0.70 1.00 1.30];
validation = repmat(struct('shortSSE',[],'energy',NaN,'groupRatio',[],'lag',[]),1,numel(grid));
for q = 1:numel(grid)
    validation(q) = evaluateConfiguration(model,baselineL,U,X,origins,HO,S,small,groupMap, ...
        trainingGroupEnergy,freeSteps,members,grid(q));
    fprintf('Validation scale %.2f: ensemble h=5 SSE %.7g, energy ratio %.3f, lag 1/5 %s (%.0f s).\n', ...
        grid(q),sum(validation(q).shortSSE),validation(q).energy,mat2str(validation(q).lag,3),toc(T0));
end
baseSSE = sum(validation(1).shortSSE);
assert(isfinite(baseSSE) && baseSSE > 0,'Deterministic validation h=5 error is undefined.');
expectedSSE = frozen.validationSSE(frozen.bestIndex);
assert(abs(baseSSE-expectedSSE) <= 5e-6*expectedSSE,'Code 141 validation h=5 score did not reproduce.');
assert(isfinite(validation(1).energy),'Deterministic validation free-run energy is undefined.');
validationSkill = arrayfun(@(v) 1-sum(v.shortSSE)/baseSSE,validation);
criterion = inf(size(grid));
for q = 2:numel(grid)
    v = validation(q);
    if validationSkill(q) >= -0.01 && isfinite(v.energy) && ...
            abs(v.energy-1) < abs(validation(1).energy-1)
        criterion(q) = abs(log(max(v.energy,1e-8)))+ ...
            0.25*mean(abs(log(max(v.groupRatio,1e-8))));
    end
end
[best,chosen] = min(criterion);
if ~isfinite(best), chosen = 1; end
scale = grid(chosen);
save(choicesPath,'scale','chosen','grid','criterion','validation','validationSkill', ...
    'trainingGroupEnergy','trainLag','wavenumbers','freeSteps','members','-v7');
fprintf('Selected stochastic scale %.2f on validation (%.0f s).\n',scale,toc(T0));

%% Test once on the sealed run, with no changes to the deterministic point map
for i = TE
    [x,~] = projRun(root,i,[],bases,dop,batch,Inf);
    X{i} = x{2}; U{i} = (X{i}-S.m)./S.s; origins{i} = 51:20:size(X{i},2)-H;
    if ~dryRun, assert(size(X{i},2) == 5001 && numel(origins{i}) == 246,'Unexpected run 23 dimensions.'); end
    fprintf('Test run %d projected (%d saves, %d origins), %.0f s.\n', ...
        i,size(X{i},2),numel(origins{i}),toc(T0));
end
deterministic = evaluateConfiguration(model,baselineL,U,X,origins,TE,S,small,groupMap, ...
    trainingGroupEnergy,freeSteps,members,0);
if scale == 0
    stochastic = deterministic;
else
    stochastic = evaluateConfiguration(model,baselineL,U,X,origins,TE,S,small,groupMap, ...
        trainingGroupEnergy,freeSteps,members,scale);
end
skill = pairedSkill(stochastic.shortSSE,deterministic.shortSSE);
energyPass = isfinite(stochastic.energy) && ...
    stochastic.energy >= 0.8 && stochastic.energy <= 1.2 && ...
    abs(stochastic.energy-1) < abs(deterministic.energy-1);
skillPass = all(isfinite(skill)) && skill(2) >= -0.01;
if scale == 0
    conclusion = "no positive noise scale passed validation";
elseif energyPass && skillPass
    conclusion = "restored small-scale energy with noninferior ensemble-mean h=5 skill";
else
    conclusion = "did not meet both energy and h=5 skill criteria";
end
fprintf('Primary decision: %s.\n',conclusion);
fprintf('Free-run small-scale energy ratio (deterministic / stochastic): %.3f / %.3f.\n', ...
    deterministic.energy,stochastic.energy);
fprintf('Mean absolute wavenumber energy-ratio error (deterministic / stochastic): %.3f / %.3f.\n', ...
    mean(abs(deterministic.groupRatio-1)),mean(abs(stochastic.groupRatio-1)));
fprintf('Lag 1/5 autocorrelation (training / deterministic / stochastic): %s / %s / %s.\n', ...
    mat2str(trainLag,4),mat2str(deterministic.lag,4),mat2str(stochastic.lag,4));
fprintf('h=5 stochastic ensemble mean vs unchanged point forecast: %+.2f%% [%+.2f%%, %+.2f%%].\n',100*skill);
pending = fullfile(out,'pending_142_results.mat');
save(pending,'scale','deterministic','stochastic','skill','energyPass','skillPass','conclusion', ...
    'trainingGroupEnergy','trainLag','TE','small','groupMap','wavenumbers','-v7');
[moved,message] = movefile(pending,resultsPath);
assert(moved,'%s',message);
fprintf('Code 142 finished (%.0f s).\n',toc(T0));

function factor = residualFactor(residuals,groupMap)
% Center the sampled residuals and keep cross-mode covariance within each block.
centered = residuals-mean(residuals,2);
factor = zeros(size(centered,1));
for g = 1:size(groupMap,2)
    index = find(groupMap(:,g));
    z = centered(index,:);
    covariance = z*z'/(size(z,2)-1);
    variance = diag(covariance);
    covariance = 0.9*covariance+0.1*diag(variance);
    jitter = max(1e-12,1e-10*max(variance));
    factor(index,index) = chol(covariance+jitter*eye(numel(index)),'lower');
end
factor = sparse(factor);
end

function result = evaluateConfiguration(models,L,U,X,origins,runs,S,small,groupMap,referenceEnergy,H,members,scale)
result = struct('shortSSE',[],'energy',NaN,'groupRatio',[],'lag',[]);
energySum = zeros(numel(small),1); energyCount = 0; lagSums = zeros(2,3);
if scale == 0, members = 1; end
for i = runs
    no = numel(origins{i});
    shortMean = zeros(numel(small),no);
    starts = unique(min([1001 3001],size(U{i},2)));
    for seed = 1:numel(models)
        forecastModel = models(seed);
        if scale == 0
            Y = rolloutForecast(forecastModel.K,L,forecastModel.rf,U{i}(:,origins{i}), ...
                small,forecastModel.adjustment,5);
            shortMean = shortMean+reshape(Y(small,5,:),numel(small),[])/numel(models);
        else
            shortStream = RandStream('mt19937ar','Seed',142000+100*i+seed);
            for first = 1:32:no
                sel = first:min(first+31,no);
                T = noisySmallTrace(forecastModel,L,U{i}(:,origins{i}(sel)),small,5,members,scale,shortStream);
                final = reshape(T(:,5,:),numel(small),numel(sel),members);
                shortMean(:,sel) = shortMean(:,sel)+mean(final,3)/numel(models);
            end
        end
        for j = 1:numel(starts)
            initial = U{i}(:,starts(j));
            if scale == 0
                Y = rolloutForecast(forecastModel.K,L,forecastModel.rf,initial, ...
                    small,forecastModel.adjustment,H);
                T = Y(small,H/2+1:end,:);
            else
                longStream = RandStream('mt19937ar','Seed',242000+1000*i+10*j+seed);
                T = noisySmallTrace(forecastModel,L,initial,small,H,members,scale,longStream);
                T = T(:,H/2+1:end,:);
            end
            physical = S.m(small)+S.s(small).*T;
            energySum = energySum+reshape(sum(physical.^2,[2 3]),[],1);
            energyCount = energyCount+size(T,2)*size(T,3);
            lagSums = lagSums+lagTerms(T);
        end
    end
    truth = X{i}(small,origins{i}+5);
    E = sum((S.m(small)+S.s(small).*shortMean-truth).^2,1);
    E(~isfinite(E)) = Inf;
    result.shortSSE = [result.shortSSE E];
end
groupEnergy = groupMap'*(energySum/energyCount);
result.energy = sum(groupEnergy)/sum(referenceEnergy);
result.groupRatio = groupEnergy./referenceEnergy;
result.lag = lagRatios(lagSums);
end

function trace = noisySmallTrace(model,L,initial,small,H,members,scale,stream)
assert(mod(members,2) == 0,'Stochastic ensembles require antithetic pairs.');
Z = repmat(initial,1,members);
nb = size(initial,2); ns = numel(small);
trace = nan(ns,H,size(Z,2));
Lsmall = L(small,1:end-1);
bias = L(small,end);
for h = 1:H
    linear = Lsmall*Z+bias;
    Z = model.K*dictionary(Z,model.rf);
    Z(small,:) = Z(small,:)+model.adjustment.*(linear-Z(small,:));
    pairedNoise = model.factor*randn(stream,ns,nb*members/2);
    Z(small,:) = Z(small,:)+scale*[pairedNoise,-pairedNoise];
    if any(~isfinite(Z),'all'), break; end
    trace(:,h,:) = reshape(Z(small,:),ns,1,[]);
end
end

function [groupEnergy,trainingLag] = trainingDiagnostics(segs,S,small,groupMap)
energySum = zeros(numel(small),1); count = 0; lagSums = zeros(2,3);
for i = 1:numel(segs)
    z = segs{i}(small,:);
    energySum = energySum+sum((S.m(small)+S.s(small).*z).^2,2);
    count = count+size(z,2);
    lagSums = lagSums+lagTerms(z);
end
groupEnergy = groupMap'*(energySum/count);
assert(all(groupEnergy > 0),'A small-scale wavenumber block has zero training energy.');
trainingLag = lagRatios(lagSums);
end

function terms = lagTerms(T)
T = T-mean(T,2);
lags = [1 5]; terms = zeros(2,3);
for j = 1:numel(lags)
    h = lags(j);
    a = T(:,1:end-h,:); b = T(:,1+h:end,:);
    terms(j,:) = [sum(a.*b,'all') sum(a.^2,'all') sum(b.^2,'all')];
end
end

function ratios = lagRatios(terms)
ratios = (terms(:,1)./sqrt(terms(:,2).*terms(:,3)))';
end

function K = loadFit(referenceDir,choices,family,seed)
name = sprintf('family_%d_seed_%d_ridge_%d.mat',family,seed,choices(family).index);
fit = load(fullfile(referenceDir,'candidate_fits',name),'K');
K = fit.K;
end

function Y = rolloutForecast(K,L,rf,Z,small,adjustment,H)
Y = nan(size(Z,1),H,size(Z,2));
Lsmall = L(small,1:end-1);
Lbias = L(small,end);
for h = 1:H
    linearSmall = Lsmall*Z+Lbias;
    Z = K*dictionary(Z,rf);
    Z(small,:) = Z(small,:)+adjustment.*(linearSmall-Z(small,:));
    if any(~isfinite(Z),'all'), break; end
    Y(:,h,:) = reshape(Z,size(Z,1),1,[]);
end
end

function P = dictionary(Z,rf)
if isempty(rf.W), P = Z; else, P = [Z;rfFeat(Z,rf)]; end
P = [P;ones(1,size(Z,2))];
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
