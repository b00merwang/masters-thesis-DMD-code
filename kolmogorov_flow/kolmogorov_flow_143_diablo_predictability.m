% Code 143: paired DIABLO tests at identical retained POD coordinates.
clear; clc;
matlabRoot = fullfile(userpath,'drive_mirror');
addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))),'diablo_matlab'));
workDir = getenv('C143_WORK');
stage = getenv('C143_STAGE');
assert(isfolder(workDir),'Code 143 work directory is missing.');
cfg = diablo_config('case1'); dop = diablo_operators(cfg);
switch stage
    case 'prepare'
        prepareCases(matlabRoot,workDir,cfg,dop);
    case 'score'
        scoreCases(workDir,dop);
    otherwise
        error('Code 143 requires C143_STAGE prepare or score.');
end

function prepareCases(root,workDir,cfg,dop)
dryRun = strcmp(getenv('C143_DRY'),'1');
runs = [8 9];
anchors = [501 1201 1901 2601 3301 4001];
if dryRun, runs = 8; anchors = 501; end
amplitudes = [0 0.25 1];
caseNames = ["base_a","base_b","quarter_a","quarter_b","full_a","full_b"];
basisPath = fullfile(fileparts(workDir),'code143_basis.mat');
if ~isfile(basisPath)
    [basis,small] = buildBasis(root,dop);
    save(basisPath,'basis','small','-v7');
else
    B = load(basisPath,'basis','small');
    basis = B.basis; small = B.small;
end
assert(basis.r == 1000 && numel(small) == 800);
fprintf('Using the Code 142 rank-1000 POD basis and its 800 added modes.\n');
projectors = admissibleBases(basis,dop);
pairs = cell(numel(runs)*numel(anchors),1);
n = 0;
for run = runs
    steps = stepsOf(root,run);
    donorRun = 17-run; donorSteps = stepsOf(root,donorRun);
    for anchor = anchors
        n = n+1;
        base = readState(root,run,steps(anchor));
        donor = readState(root,donorRun,donorSteps(anchor));
        base = velocityFromOmega(base,dop);
        donor = velocityFromOmega(donor,dop);
        q0 = packVelocity(base,dop);
        c0 = projectQ(q0,basis);
        delta = omittedDirection(packVelocity(donor,dop),projectors,dop);
        omittedNorm = sqrt(max(0,sum(q0.^2)-sum(c0.^2)));
        assert(omittedNorm > 0 && norm(delta)>0,'No omitted-space perturbation available.');
        delta = delta*(omittedNorm/norm(delta));
        [u,w] = unpackDelta(delta,dop);
        omegaDelta = dop.dx.*w-dop.dz.*u;
        assert(abs(omegaDelta(dop.force_row,dop.force_column)) < 1e-11, ...
            'The perturbation changes the directly forced vorticity coefficient.');
        pairName = sprintf('run%02d_origin%04d',run,anchor);
        pairDir = fullfile(workDir,pairName);
        mkdir(pairDir);
        perturbation = zeros(3,2);
        for j = 1:numel(amplitudes)
            state = base;
            state.omega = base.omega+amplitudes(j)*omegaDelta;
            state = velocityFromOmega(state,dop);
            q = packVelocity(state,dop);
            retainedDrift = norm(projectQ(q,basis)-c0)/norm(c0);
            relativePerturbation = norm(q-q0)/omittedNorm;
            assert(retainedDrift <= 1e-10,'A restart changed the retained POD state.');
            assert(abs(relativePerturbation-amplitudes(j)) <= 1e-9, ...
                'Restart perturbation did not preserve its requested norm.');
            perturbation(j,:) = [retainedDrift,relativePerturbation];
            for which = 1:2
                caseName = caseNames(2*j-2+which);
                caseDir = fullfile(pairDir,caseName);
                mkdir(caseDir);
                startFile = fullfile(caseDir,'diablo.start');
                diablo_restart('write',startFile,state,cfg);
                storePhases(caseDir,run,anchor,which);
            end
        end
        if dryRun
            repeatDir = fullfile(pairDir,'repeat_a');
            mkdir(repeatDir);
            copyfile(fullfile(pairDir,'base_a','diablo.start'),repeatDir);
            copyfile(fullfile(pairDir,'base_a','code143_forcing.dat'),repeatDir);
        end
        pairs{n} = struct('name',pairName,'run',run,'anchor',anchor,'step',base.step, ...
            'perturbation',perturbation,'omittedNorm',omittedNorm);
        fprintf('%s: maximum retained drift %.3g; omitted norms %.3f and %.3f of base omitted RMS.\n', ...
            pairName,max(perturbation(:,1)),perturbation(2,2),perturbation(3,2));
    end
end
save(fullfile(workDir,'cases.mat'),'pairs','amplitudes','caseNames','dryRun','-v7');
fprintf('Code 143 restarts prepared (%d origins).\n',n);
end

function storePhases(caseDir,run,anchor,which)
seed = 14300000+run*100000+10*anchor+which;
stream = RandStream('mt19937ar','Seed',seed);
path = fullfile(caseDir,'code143_forcing.dat');
fid = fopen(path,'wt');
assert(fid >= 0,'Cannot write explicit forcing sequence.');
clean = onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid,'%.17g\n',rand(stream,500,1));
end

function scoreCases(workDir,dop)
B = load(fullfile(fileparts(workDir),'code143_basis.mat'),'basis','small');
C = load(fullfile(workDir,'cases.mat'));
basis = B.basis; small = B.small;
horizons = [1 2 5]; labels = ["forcingOnly","omittedFixedQuarter","omittedFixedFull", ...
    "bothQuarter","bothFull","forcingAtQuarter","forcingAtFull"];
spaces = ["extra800","all1000","fullVelocity"];
sse = zeros(numel(C.pairs),numel(horizons),numel(labels),numel(spaces));
persistence = zeros(numel(C.pairs),numel(horizons),numel(spaces));
for n = 1:numel(C.pairs)
    c = C.pairs{n}; pairDir = fullfile(workDir,c.name);
    q0 = packVelocity(velocityFromOmega(diablo_restart('read',fullfile(pairDir,'base_a','diablo.start')),dop),dop);
    p0 = projectQ(q0,basis);
    tape = zeros(500,numel(C.caseNames));
    for j = 1:numel(C.caseNames)
        caseDir = fullfile(pairDir,C.caseNames(j));
        tape(:,j) = checkedTape(caseDir);
        qStart = savedVelocity(caseDir,c.step,dop);
        assert(norm(projectQ(qStart,basis)-p0)/norm(p0) <= 1e-10, ...
            'DIABLO step zero changed the retained coefficients.');
    end
    assert(isequal(tape(:,1),tape(:,3),tape(:,5)) && isequal(tape(:,2),tape(:,4),tape(:,6)), ...
        'Fixed-forcing pairs did not receive identical phase draws.');
    assert(all(tape(:,1) ~= tape(:,2)),'Varied forcing did not use two distinct phase tapes.');
    if C.dryRun
        repeatDir = fullfile(pairDir,'repeat_a');
        assert(isequal(checkedTape(repeatDir),tape(:,1)),'Duplicate phase tape differs.');
    end
    for j = 1:numel(horizons)
        step = c.step+100*horizons(j);
        q = zeros(size(q0,1),numel(C.caseNames));
        for k = 1:numel(C.caseNames)
            q(:,k) = savedVelocity(fullfile(pairDir,C.caseNames(k)),step,dop);
        end
        if C.dryRun
            twin = savedVelocity(repeatDir,step,dop);
            assert(norm(q(:,1)-twin)/norm(q(:,1)) <= 1e-12, ...
                'Identical restart and phase tape did not reproduce the solver trajectory.');
        end
        p = projectQ(q,basis);
        sse(n,j,:,1) = pairedSeparations(p(small,:));
        sse(n,j,:,2) = pairedSeparations(p);
        sse(n,j,:,3) = pairedSeparations(q);
        persistence(n,j,1) = sum((p(small,1)-p0(small)).^2);
        persistence(n,j,2) = sum((p(:,1)-p0).^2);
        persistence(n,j,3) = sum((q(:,1)-q0).^2);
    end
    fprintf('%s passed initial-state and phase-tape checks.\n',c.name);
end
denominator = sum(persistence,1);
assert(all(denominator > 0,'all'),'Zero persistence denominator.');
ratio = sqrt(sum(sse,1)./reshape(denominator,1,numel(horizons),1,numel(spaces)));
for d = 1:numel(spaces)
    fprintf('\n%s: paired separation as %% of baseline persistence RMS.\n',spaces(d));
    for j = 1:numel(horizons)
        fprintf('h=%d: force %.3f | omitted fixed %.3f / %.3f | both %.3f / %.3f | force at perturbation %.3f / %.3f.\n', ...
            horizons(j),100*reshape(ratio(1,j,:,d),1,[]));
    end
end
assert(~isfile(fullfile(workDir,'code143_results.mat')),'Results already exist.');
save(fullfile(workDir,'code143_results.mat'),'sse','persistence','ratio','horizons','labels','spaces','C','-v7');
fprintf('Code 143 finished (%d origins).\n',numel(C.pairs));
end

function E = pairedSeparations(x)
d2 = @(i,j) sum((x(:,i)-x(:,j)).^2);
E = [d2(1,2), ...
    (d2(1,3)+d2(2,4))/2, (d2(1,5)+d2(2,6))/2, ...
    (d2(1,4)+d2(2,3))/2, (d2(1,6)+d2(2,5))/2, ...
    d2(3,4),d2(5,6)];
end

function phase = checkedTape(caseDir)
want = readPhaseLines(fullfile(caseDir,'code143_forcing.dat'));
phase = readPhaseLines(fullfile(caseDir,'code143_forcing_used.dat'));
assert(isequal(size(phase),[500 1]) && isequal(size(want),size(phase)) ...
    && all(isfinite(phase)) && max(abs(want-phase)) <= 1e-15, ...
    'DIABLO forcing trace did not match all 500 input draws.');
end

function phase = readPhaseLines(path)
% Parse one scalar per line for both MATLAB decimal and Fortran ES output.
lines = strtrim(readlines(path));
lines = lines(strlength(lines)>0);
phase = str2double(lines(:));
assert(numel(phase)==500 && all(isfinite(phase)),'Invalid forcing tape: %s.',path);
end

function s = readState(root,run,step)
s = diablo_restart('read',fullfile(root,sprintf('long_run_%d',run),sprintf('diablo.saved.%07d',step)));
end

function q = savedVelocity(folder,step,op)
s = diablo_restart('read',fullfile(folder,sprintf('diablo.saved.%07d',step)));
assert(s.step == step,'Unexpected DIABLO save step.');
q = packVelocity(s,op);
end

function s = velocityFromOmega(s,op)
psi = -s.omega.*op.inverse_k2;
s.u_hat = -op.dz.*psi;
s.w_hat = op.dx.*psi;
end

function q = packVelocity(s,op)
q = [reshape(diablo_transform('inverse',s.u_hat,op),[],1); ...
     reshape(diablo_transform('inverse',s.w_hat,op),[],1)];
end

function [u,w] = unpackDelta(q,op)
n = op.nx*op.nz;
u = diablo_transform('forward',reshape(q(1:n),op.nx,op.nz),op);
w = diablo_transform('forward',reshape(q(n+1:end),op.nx,op.nz),op);
end



function Q = admissibleBases(basis,op)
Q = cell(1,op.nkz+1);
for j = 1:numel(basis.blocks)
    b = basis.blocks{j};
    if b.f > numel(Q), continue; end
    V = physicalBlock(b.U,b.f-1,op);
    [U,S,~] = svd(V,'econ');
    Q{b.f} = U(:,diag(S)>1e-10);
end
end

function delta = omittedDirection(q,Q,op)
nx = op.nx; nz = op.nz;
F = fft(reshape(q,nx,nz,2),[],2)/sqrt(nz);
D = complex(zeros(size(F)));
for f = 1:numel(Q)
    slice = physicalBlock(reshape(F(:,f,:),2*nx,1),f-1,op);
    B = Q{f};
    if ~isempty(B), slice = slice-B*(B'*slice); end
    if f == 1, slice = real(slice); end
    D(:,f,:) = reshape(slice,nx,1,2);
    if f > 1, D(:,nz-f+2,:) = conj(D(:,f,:)); end
end
delta = reshape(real(ifft(D,[],2))*sqrt(nz),[],1);
end

function V = physicalBlock(V,kzIndex,op)
% Orthogonal projection onto admissible, unforced, divergence-free modes.
n = op.nx;
kxIndex = [0:n/2-1,-n/2:-1]';
kx = kxIndex*op.kx(2);
kz = kzIndex*op.kz(2);
radius = kx.^2+kz.^2;
radius(radius == 0) = 1;
u = fft(V(1:n,:),[],1);
w = fft(V(n+1:end,:),[],1);
parallel = (kx.*u+kz*w)./radius;
u = u-kx.*parallel;
w = w-kz*parallel;
exclude = abs(kxIndex)>op.nkx | (kxIndex==0 & kzIndex==0) | ...
    (kxIndex==op.force_row-1 & kzIndex==op.force_column-1);
u(exclude,:) = 0;
w(exclude,:) = 0;
V = [ifft(u,[],1);ifft(w,[],1)];
end


function [basis,small] = buildBasis(root,dop)
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','steps','cfg');
steps = L.steps; holdout = 1000;
ranks = [200 1000]; k = 256; nq = k/2+1; batch = 50; T0 = tic;
fw = 2*ones(nq,1); fw([1 end]) = 1;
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
basis = bases{2};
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
