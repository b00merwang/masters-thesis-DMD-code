% Code 141: train a full-rank forecast correction against five-step rollouts.
clear; clc;
root = fullfile(userpath,'drive_mirror');
addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))),'diablo_matlab'));
dryRun = strcmp(getenv('C141_DRY'),'1');
TRN = [1 2 10 11 12 13 14 15]; HO = [8 9];
if dryRun
    TE = [6 7]; maxTr = 600; freeSteps = 200; checkpoints = [2 4 6]; trainBatch = 12;
    out = fullfile(root,'long_141_dry');
    referenceDir = fullfile(root,'long_140_dry');
else
    TE = 22; maxTr = Inf; freeSteps = 2000; checkpoints = [16 32 48]; trainBatch = 64;
    out = fullfile(root,'long_141');
    referenceDir = fullfile(root,'long_140');
    assert(isfile(fullfile(root,'long_run_22','generation_complete.json')), ...
        'Run 22 generation has not been verified.');
end
if ~isfolder(out), mkdir(out); end
resultsPath = fullfile(out,'long_141_results.mat');
choicesPath = fullfile(out,'choices_141.mat');
assert(~isfile(resultsPath) && ~isfile(choicesPath), ...
    'An earlier Code 141 attempt exists. Preserve it before retrying.');
reference = load(fullfile(referenceDir,'choices_140.mat'), ...
    'choices','featureCounts','seedCounts');
NS = reference.seedCounts(2); N = reference.featureCounts(2);
if ~dryRun
    assert(NS == 5 && N == 20000 && reference.choices(1).ridge == 1e-3 ...
        && reference.choices(2).ridge == 1e-7,'Unexpected Code 140 baseline settings.');
end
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
[~,~,groupIndex] = unique(blockOfMode(small));
groupMap = sparse(1:numel(small),groupIndex,1,numel(small),max(groupIndex));


%% Project training and validation into the shared rank-1000 basis
X = cell(1,22); FE = cell(1,22);
for i = [TRN HO]
    [x,FE{i}] = projRun(root,i,steps,bases,dop,batch,maxTr);
    X{i} = x{2};
    fprintf('Run %d projected (%d saves, %.0f s).\n',i,size(X{i},2),toc(T0));
end
assert(max(abs(X{1}(big,:)-L.Bs{L.cfg.ranks == 200,1}(:,1:size(X{1},2))),[],'all') < 1e-8, ...
    'The first 200 modes differ from Code 71.');
[S.m,S.s,S.pE] = stats(X(TRN));
U = cell(1,22); origins = cell(1,22);
trainSmallEnergy = 0; nTrain = 0;
for i = [TRN HO]
    U{i} = (X{i}-S.m)./S.s;
    if ismember(i,TRN)
        trainSmallEnergy = trainSmallEnergy+sum(X{i}(small,:).^2,'all');
        nTrain = nTrain+size(X{i},2);
    else
        origins{i} = 51:20:size(X{i},2)-H;
    end
end
trainSmallEnergy = trainSmallEnergy/nTrain;





%% Train wavenumber-specific corrections and select an update count
baselineL = loadFit(referenceDir,reference.choices,1,1);
linearRf = rfMake(0.25,0,1:1000,S.pE,1);
groupCount = size(groupMap,2);
gates = zeros(groupCount,numel(checkpoints),NS);
validationLinear = cell(size(HO));
validationNonlinear = cell(size(HO));
validationRollout = cell(numel(HO),numel(checkpoints));
trainingOrigins = cell(1,numel(TRN));
for j = 1:numel(TRN)
    i = TRN(j);
    starts = 1:size(U{i},2)-5;
    trainingOrigins{j} = [i*ones(1,numel(starts));starts];
end
trainingOrigins = [trainingOrigins{:}];
for j = 1:numel(HO)
    i = HO(j);
    validationLinear{j} = forecast(baselineL,linearRf,U{i}(:,origins{i}),5);
    shape = size(validationLinear{j});
    validationNonlinear{j} = zeros(shape);
    for c = 1:numel(checkpoints), validationRollout{j,c} = zeros(shape); end
end
learningRate = 0.03; penalty = 1e-3;
for seed = 1:NS
    K = loadFit(referenceDir,reference.choices,2,seed);
    rf = rfMake(0.25,N,1:1000,S.pE,seed);
    stateWeights = (S.s(small).^2)/sum(S.s(small).^2);
    trainingRng = RandStream('mt19937ar','Seed',141+seed);
    g = zeros(groupCount,1); firstMoment = g; secondMoment = g;
    for iter = 1:checkpoints(end)
        picked = trainingOrigins(:,randi(trainingRng,size(trainingOrigins,2),[1 trainBatch]));
        initial = zeros(1000,trainBatch); target = zeros(numel(small),trainBatch);
        for run = unique(picked(1,:))
            mask = picked(1,:) == run;
            initial(:,mask) = U{run}(:,picked(2,mask));
            target(:,mask) = U{run}(small,picked(2,mask)+5);
        end
        [loss,grad] = rolloutLoss(K,baselineL,rf,initial,target,small,groupMap,g,stateWeights,penalty);
        assert(isfinite(loss) && all(isfinite(grad)),'Nonfinite rollout training loss or gradient.');
        grad = grad/max(1,norm(grad));
        firstMoment = 0.9*firstMoment+0.1*grad;
        secondMoment = 0.999*secondMoment+0.001*(grad.^2);
        direction = (firstMoment/(1-0.9^iter))./(sqrt(secondMoment/(1-0.999^iter))+1e-8);
        g = min(max(g-learningRate*direction,-0.5),1.5);
        c = find(checkpoints == iter,1);
        if ~isempty(c)
            gates(:,c,seed) = g;
            fprintf('Rollout seed %d/%d, update %d, training loss %.6g (%.0f s).\n', ...
                seed,NS,iter,loss,toc(T0));
        end
    end
    for j = 1:numel(HO)
        i = HO(j);
        initial = U{i}(:,origins{i});
        validationNonlinear{j} = validationNonlinear{j}+forecast(K,rf,initial,5)/NS;
        for c = 1:numel(checkpoints)
            Y = rolloutForecast(K,baselineL,rf,initial,small,groupMap*gates(:,c,seed),5);
            validationRollout{j,c} = validationRollout{j,c}+Y/NS;
        end
    end
end
baselineValidationSSE = zeros(1,2);
validationSSE = zeros(1,numel(checkpoints));
for j = 1:numel(HO)
    i = HO(j);
    E = smallErrors(validationLinear{j},X{i},origins{i},S,small);
    baselineValidationSSE(1) = baselineValidationSSE(1)+sum(E(5,:));
    E = smallErrors(validationNonlinear{j},X{i},origins{i},S,small);
    baselineValidationSSE(2) = baselineValidationSSE(2)+sum(E(5,:));
    for c = 1:numel(checkpoints)
        E = smallErrors(validationRollout{j,c},X{i},origins{i},S,small);
        validationSSE(c) = validationSSE(c)+sum(E(5,:));
    end
end
expectedValidationSSE = arrayfun(@(c) c.validationSSE(c.index),reference.choices);
assert(all(abs(baselineValidationSSE-expectedValidationSSE) <= 5e-6*expectedValidationSSE), ...
    'Code 140 baseline validation scores did not reproduce.');
[best,bestIndex] = min(validationSSE);
assert(isfinite(best),'No finite rollout checkpoint on validation.');
fprintf('Validation h=5 SSE: Code 140 baselines %s, rollout checkpoints %s. Chose %d updates.\n', ...
    mat2str(baselineValidationSSE,7),mat2str(validationSSE,7),checkpoints(bestIndex));
save(choicesPath,'gates','bestIndex','checkpoints','validationSSE','baselineValidationSSE', ...
    'small','groupMap','reference','-v7');

%% Open the held-out trajectory after model selection is complete
for i = TE
    [x,FE{i}] = projRun(root,i,[],bases,dop,batch,Inf);
    X{i} = x{2}; U{i} = (X{i}-S.m)./S.s; origins{i} = 51:20:size(X{i},2)-H;
    if ~dryRun
        assert(size(X{i},2) == 5001 && numel(origins{i}) == 246,'Unexpected run 22 dimensions.');
    end
    fprintf('Test run %d projected (%d saves, %d origins), %.0f s.\n', ...
        i,size(X{i},2),numel(origins{i}),toc(T0));
end
labels = ["Code 140 linear","Code 140 nonlinear","Code 141 rollout-trained"];
testMean = cell(3,numel(TE));
for j = 1:numel(TE)
    i = TE(j);
    testMean{1,j} = forecast(baselineL,linearRf,U{i}(:,origins{i}),H);
    testMean{2,j} = zeros(size(testMean{1,j}));
    testMean{3,j} = zeros(size(testMean{1,j}));
end
freeInitial = U{1}(:,min(1001,size(U{1},2)));
energyRatio = nan(1,3);
energyRatio(1) = smallEnergy(forecast(baselineL,linearRf,freeInitial,freeSteps), ...
    freeSteps,S,small)/trainSmallEnergy;
for seed = 1:NS
    K = loadFit(referenceDir,reference.choices,2,seed);
    rf = rfMake(0.25,N,1:1000,S.pE,seed);
    adjustment = groupMap*gates(:,bestIndex,seed);
    for j = 1:numel(TE)
        i = TE(j);
        initial = U{i}(:,origins{i});
        testMean{2,j} = testMean{2,j}+forecast(K,rf,initial,H)/NS;
        testMean{3,j} = testMean{3,j}+rolloutForecast(K,baselineL,rf,initial,small,adjustment,H)/NS;
    end
    if seed == 1
        energyRatio(2) = smallEnergy(forecast(K,rf,freeInitial,freeSteps), ...
            freeSteps,S,small)/trainSmallEnergy;
        energyRatio(3) = smallEnergy(rolloutForecast(K,baselineL,rf,freeInitial,small,adjustment,freeSteps), ...
            freeSteps,S,small)/trainSmallEnergy;
    end
    fprintf('Test forecast seed %d/%d, %.0f s.\n',seed,NS,toc(T0));
end
scores = repmat(struct('smallSSE',[],'q20',[]),1,3);
climatologySSE = [];
for j = 1:numel(TE)
    i = TE(j);
    for m = 1:3
        E = smallErrors(testMean{m,j},X{i},origins{i},S,small);
        scores(m).smallSSE = [scores(m).smallSSE E];
        scores(m).q20 = [scores(m).q20 fullFieldQ20(testMean{m,j},X{i},FE{i},origins{i},S)];
    end
    E = smallErrors(zeros(size(testMean{1,j})),X{i},origins{i},S,small);
    climatologySSE = [climatologySSE E]; %#ok<AGROW>
end
horizons = [1 2 5 10 20 40];
skill = nan(numel(horizons),2,3);
for j = 1:numel(horizons)
    h = horizons(j);
    for baseline = 1:2
        row = pairedSkill(scores(3).smallSSE(h,:),scores(baseline).smallSSE(h,:));
        skill(j,baseline,:) = row;
        fprintf('Small-scale h=%d rollout skill vs %s: %+.2f%% [%+.2f%%, %+.2f%%].\n', ...
            h,labels(baseline),100*row);
    end
    row = arrayfun(@(m) 1-sum(m.smallSSE(h,:))/sum(climatologySSE(h,:)),scores);
    fprintf('  Skill vs climatology (linear / nonlinear / rollout): %+.2f%% / %+.2f%% / %+.2f%%.\n',100*row);
end
primary = squeeze(skill(horizons == 5,:,:));
if all(primary(:,1) >= 0.01 & primary(:,2) > 0)
    decision = "rollout improves h=5 small-scale forecasts against both Code 140 models";
elseif any(~isfinite(primary),'all')
    decision = "nonfinite forecast or undefined baseline skill";
elseif any(primary(:,3) < 0)
    decision = "at least one Code 140 model is better at h=5";
else
    decision = "no clear h=5 improvement against both Code 140 models";
end
q20 = arrayfun(@(m) sqrt(mean(m.q20.^2)),scores);
fprintf('Primary decision: %s.\n',decision);
fprintf('Full-field Q20 (linear / nonlinear / rollout): %.5f / %.5f / %.5f.\n',q20);
fprintf('Free-run small-scale energy ratio (linear / nonlinear / rollout, seed 1): %.3f / %.3f / %.3f.\n',energyRatio);
pending = fullfile(out,'pending_141_results.mat');
save(pending,'TE','choicesPath','scores','climatologySSE','horizons','skill', ...
    'primary','decision','q20','energyRatio','labels','-v7');
[moved,message] = movefile(pending,resultsPath);
assert(moved,'%s',message);
fprintf('Code 141 finished (%.0f s).\n',toc(T0));

function K = loadFit(referenceDir,choices,family,seed)
name = sprintf('family_%d_seed_%d_ridge_%d.mat',family,seed,choices(family).index);
fit = load(fullfile(referenceDir,'candidate_fits',name),'K');
K = fit.K;
end

function [loss,gradient] = rolloutLoss(K,L,rf,Z,target,small,groupMap,g,weights,penalty)
% Differentiate the fifth-step loss through all five recursive updates.
r = size(Z,1);
featureColumns = r+1:size(K,2)-1;
Kstate = K(:,1:r); Kfeatures = K(:,featureColumns);
Lsmall = L(small,1:r); Lbias = L(small,end);
featureScale = sqrt(2/size(rf.W,1));
scaledGates = groupMap*g;
phases = cell(1,5); differences = cell(1,5);
for h = 1:5
    phases{h} = rf.W*(rf.pre.*Z)+rf.b;
    nonlinear = Kstate*Z+Kfeatures*(featureScale*cos(phases{h}))+K(:,end);
    linearSmall = Lsmall*Z+Lbias;
    differences{h} = linearSmall-nonlinear(small,:);
    Z = nonlinear;
    Z(small,:) = Z(small,:)+scaledGates.*differences{h};
end
errorAtFive = Z(small,:)-target;
loss = sum(weights.*mean(errorAtFive.^2,2))+penalty*mean(g.^2);
gradient = [];
if nargout < 2, return; end
adjoint = zeros(size(Z));
adjoint(small,:) = (2/size(Z,2))*weights.*errorAtFive;
gradient = (2*penalty/numel(g))*g;
for h = 5:-1:1
    smallAdjoint = adjoint(small,:);
    gradient = gradient+groupMap'*sum(smallAdjoint.*differences{h},2);
    if h == 1, break; end
    adjoint(small,:) = (1-scaledGates).*smallAdjoint;
    featureAdjoint = -featureScale*sin(phases{h}).*(Kfeatures'*adjoint);
    adjoint = Kstate'*adjoint+Lsmall'*(scaledGates.*smallAdjoint)+rf.pre.*(rf.W'*featureAdjoint);
end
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

function energy = smallEnergy(Y,freeSteps,S,small)
state = S.m(small)+S.s(small).*Y(small,freeSteps/2+1:end);
energy = mean(sum(state.^2,1));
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

function q = fullFieldQ20(Y,X,FE,origins,S)
q = zeros(1,numel(origins));
for j = 1:numel(origins)
    id = origins(j)+(1:20);
    T = X(:,id);
    F = S.m+S.s.*Y(:,1:20,j);
    q(j) = sqrt((sum((F-T).^2,'all')+sum(max(FE(id)-sum(T.^2,1),0)))/sum(FE(id)));
end
q(~isfinite(q)) = Inf;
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
