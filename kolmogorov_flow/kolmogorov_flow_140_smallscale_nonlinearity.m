% Code 140: matched rank-1000 linear and nonlinear forecasts.
clear; clc;
root = fullfile(userpath,'drive_mirror');
addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))),'diablo_matlab'));
dryRun = strcmp(getenv('C140_DRY'),'1');
TRN = [1 2 10 11 12 13 14 15]; HO = [8 9];
if dryRun
    TE = [6 7]; NS = 2; N = 600; maxTr = 600; freeSteps = 200;
    out = fullfile(root,'long_140_dry');
else
    TE = 21; NS = 5; N = 20000; maxTr = Inf; freeSteps = 2000;
    out = fullfile(root,'long_140');
    assert(isfile(fullfile(root,'long_run_21','generation_complete.json')), ...
        'Run 21 generation has not been verified.');
end
if ~isfolder(out), mkdir(out); end
resultsPath = fullfile(out,'long_140_results.mat');
assert(~isfile(resultsPath),'Code 140 results already exist.');
fitDir = fullfile(out,'candidate_fits');
assert(~isfolder(fitDir),'An earlier attempt exists. Preserve it before retrying.');
mkdir(fitDir);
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
c2 = bases{1}.counts; small = [];
for t = 1:numel(bases{2}.blocks)
    b = bases{2}.blocks{t}; extra = (c2(b.f)+1):b.m;
    if b.real_mode, small = [small b.rows(extra)]; else, small = [small b.rows(extra) b.rows(b.m+extra)]; end %#ok<AGROW>
end
big = bigRows(bases); assert(numel(small) == 800 && numel(big) == 200);


%% Project training and validation into the shared rank-1000 basis
X = cell(1,21); FE = cell(1,21);
for i = [TRN HO]
    [x,FE{i}] = projRun(root,i,steps,bases,dop,batch,maxTr);
    X{i} = x{2};
    fprintf('Run %d projected (%d saves, %.0f s).\n',i,size(X{i},2),toc(T0));
end
assert(max(abs(X{1}(big,:)-L.Bs{L.cfg.ranks == 200,1}(:,1:size(X{1},2))),[],'all') < 1e-8, ...
    'The first 200 modes differ from Code 71.');
[S.m,S.s,S.pE] = stats(X(TRN));
U = cell(1,21); origins = cell(1,21);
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


%% Fit and select both models using runs 8 and 9
modelLabels = ["linear","nonlinear"];
featureCounts = [0 N];
seedCounts = [1 NS];
ridgeGrid = [1e-7 1e-5 1e-3];
choices = repmat(struct('ridge',NaN,'validationSSE',[]),1,2);
for family = 1:2
    label = modelLabels(family);
    nSeeds = seedCounts(family);
    validationMean = cell(numel(HO),numel(ridgeGrid));
    for seed = 1:nSeeds
        rf = rfMake(0.25,featureCounts(family),1:1000,S.pE,seed);
        [G,A] = fitGram(U(TRN),rf);
        diagonal = 1:size(G,1)+1:numel(G);
        diagonal(end) = []; ridgeScale = mean(G(diagonal)); appliedRidge = 0;
        for candidate = 1:numel(ridgeGrid)
            ridge = ridgeGrid(candidate)*ridgeScale;
            G(diagonal) = G(diagonal)+(ridge-appliedRidge);
            appliedRidge = ridge;
            K = A/G;
            fitPath = candidatePath(fitDir,family,seed,candidate);
            save(fitPath,'K','-v7.3');
            for j = 1:numel(HO)
                i = HO(j);
                Y = forecast(K,rf,U{i}(:,origins{i}),5);
                if seed == 1, validationMean{j,candidate} = Y/nSeeds;
                else, validationMean{j,candidate} = validationMean{j,candidate}+Y/nSeeds; end
            end
        end
        clear G A K Y
        fprintf('%s validation fits, seed %d/%d (%.0f s).\n',label,seed,nSeeds,toc(T0));
    end
    validationSSE = zeros(1,numel(ridgeGrid));
    for candidate = 1:numel(ridgeGrid)
        for j = 1:numel(HO)
            i = HO(j);
            E = smallErrors(validationMean{j,candidate},X{i},origins{i},S,small);
            validationSSE(candidate) = validationSSE(candidate)+sum(E(5,:));
        end
    end
    [bestScore,best] = min(validationSSE);
    assert(isfinite(bestScore),'All %s candidates produced nonfinite validation forecasts.',label);
    choices(family).index = best;
    choices(family).ridge = ridgeGrid(best);
    choices(family).validationSSE = validationSSE;
    fprintf('%s validation h=5 SSE %s, ridge %g (%.0f s).\n', ...
        label,mat2str(validationSSE,6),ridgeGrid(best),toc(T0));
end
save(fullfile(out,'choices_140.mat'),'choices','ridgeGrid','modelLabels','featureCounts','seedCounts','-v7');

%% Open the held-out trajectory only after the settings have been saved
for i = TE
    [x,FE{i}] = projRun(root,i,[],bases,dop,batch,Inf);
    X{i} = x{2}; U{i} = (X{i}-S.m)./S.s; origins{i} = 51:20:size(X{i},2)-H;
    if ~dryRun
        assert(size(X{i},2) == 5001 && numel(origins{i}) == 246,'Unexpected run 21 dimensions.');
    end
    fprintf('Test run %d projected (%d saves, %d origins) (%.0f s).\n', ...
        i,size(X{i},2),numel(origins{i}),toc(T0));
end
scores = repmat(struct('smallSSE',[],'q20',[],'energyRatio',NaN),1,2);
for family = 1:2
    nSeeds = seedCounts(family);
    testMean = cell(size(TE));
    for seed = 1:nSeeds
        rf = rfMake(0.25,featureCounts(family),1:1000,S.pE,seed);
        fit = load(candidatePath(fitDir,family,seed,choices(family).index),'K');
        for j = 1:numel(TE)
            i = TE(j);
            Y = forecast(fit.K,rf,U{i}(:,origins{i}),H);
            if seed == 1, testMean{j} = Y/nSeeds; else, testMean{j} = testMean{j}+Y/nSeeds; end
        end
        if seed == 1
            free = forecast(fit.K,rf,U{1}(:,min(1001,size(U{1},2))),freeSteps);
            free = S.m+S.s.*free(:,freeSteps/2+1:end);
            scores(family).energyRatio = mean(sum(free(small,:).^2,1))/trainSmallEnergy;
        end
        fprintf('%s test forecast, seed %d/%d (%.0f s).\n',modelLabels(family),seed,nSeeds,toc(T0));
    end
    for j = 1:numel(TE)
        i = TE(j);
        e = smallErrors(testMean{j},X{i},origins{i},S,small);
        scores(family).smallSSE = [scores(family).smallSSE e];
        scores(family).q20 = [scores(family).q20 fullFieldQ20(testMean{j},X{i},FE{i},origins{i},S)];
    end
end
climatologySSE = [];
for i = TE
    y = zeros(1000,H,numel(origins{i}));
    climatologySSE = [climatologySSE smallErrors(y,X{i},origins{i},S,small)]; %#ok<AGROW>
end
horizons = [1 2 5 10 20 40];
skill = nan(numel(horizons),3);
for j = 1:numel(horizons)
    h = horizons(j);
    skill(j,:) = pairedSkill(scores(2).smallSSE(h,:),scores(1).smallSSE(h,:));
    fprintf('Small-scale h=%d nonlinear skill vs linear: %+.2f%% [%+.2f%%, %+.2f%%].\n',h,100*skill(j,:));
    fprintf('  Skill vs climatology: linear %+.2f%%, nonlinear %+.2f%%.\n',100*(1- ...
        [sum(scores(1).smallSSE(h,:)) sum(scores(2).smallSSE(h,:))]/sum(climatologySSE(h,:))));
end
primary = skill(horizons == 5,:);
if primary(1) >= 0.01 && primary(2) > 0
    decision = "nonlinear improves h=5 small-scale forecast";
elseif primary(3) < 0
    decision = "linear is better at h=5";
elseif any(~isfinite(primary))
    decision = "nonfinite forecast or undefined baseline skill";
else
    decision = "inconclusive at h=5";
end
q20 = sqrt([mean(scores(1).q20.^2),mean(scores(2).q20.^2)]);
fprintf('Primary decision: %s.\n',decision);
fprintf('Full-field Q20 (linear / nonlinear): %.5f / %.5f.\n',q20);
fprintf('Free-run small-scale energy ratio (linear / nonlinear, seed 1): %.3f / %.3f.\n', ...
    scores(1).energyRatio,scores(2).energyRatio);
save(resultsPath,'TE','choices','scores','horizons','skill','primary','decision','q20', ...
    'climatologySSE','modelLabels','-v7');
fprintf('Code 140 finished (%.0f s).\n',toc(T0));

function path = candidatePath(fitDir,family,seed,candidate)
path = fullfile(fitDir,sprintf('family_%d_seed_%d_ridge_%d.mat',family,seed,candidate));
end

function [G,A] = fitGram(segs,rf)
r = size(segs{1},1);
n = r+size(rf.W,1)+1;
G = zeros(n); A = zeros(r,n);
for i = 1:numel(segs)
    Z = segs{i};
    for first = 1:2000:size(Z,2)-1
        c = first:min(first+2000,size(Z,2));
        Z0 = Z(:,c(1:end-1));
        P = dictionary(Z0,rf);
        G = G+P*P';
        A = A+Z(:,c(2:end))*P';
    end
end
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
