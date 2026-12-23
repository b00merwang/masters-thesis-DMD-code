% POD-coordinate backup: projects every Kolmogorov run that has been read onto the rank-1000 Fourier x POD basis
% of Codes 135-156 (first 200 rows of each block = Code 71's rank-200 basis) and saves, per run, the coordinates X
% (1000 x n, double), the field energies FE (squared norm of each full field) and the solver steps. Sealed runs
% not yet read by their codes (29, 32, 33, 34) are skipped; their solver inputs are still copied. Each run's solver input
% files are copied too, and a SHA-256 manifest is written. Output: drive_mirror/pod_backup/.
clear; clc; maxNumCompThreads(2);
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc); out = fullfile(root,'pod_backup'); if ~isfolder(out), mkdir(out); end
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg'); steps = L.steps; holdout = 1000;
SKIP = [29 32 33 34]; k = 256; nq = k/2+1; fw = 2*ones(nq,1); fw([1 end]) = 1; batch = 50; T0 = tic; rks = [200 1000];
%% 1. Basis (as Codes 135-156)
pool = {steps{1}, steps{2}(1:end-holdout)}; Cov = cell(nq,1); for j = 1:nq, Cov{j} = complex(zeros(2*k)); end
for i = 1:2
    for first = 1:batch:numel(pool{i})
        Q = readQ(root,i,pool{i}(first:min(first+batch-1,end)),dop); F = fft(reshape(Q,k,k,2,[]),[],2)/sqrt(k);
        for j = 1:nq, f = reshape(F(:,j,:,:),2*k,[]); if fw(j) == 1, f = real(f); end, Cov{j} = Cov{j}+f*f'; end
    end
end
sv = cell(nq,1); vec = cell(nq,1);
for j = 1:nq, [Ev,Dg] = eig((Cov{j}+Cov{j}')/2,'vector'); [Dg,o] = sort(real(Dg),'descend'); keep = 1:min(1000,numel(Dg)); sv{j} = sqrt(max(Dg(keep),0)); vec{j} = Ev(:,o(keep)); end
clear Cov
B71 = L.bases{L.cfg.ranks == 200};
for t = 1:numel(B71.blocks), b = B71.blocks{t}; Rr = vec{b.f}(:,b.m+1:end); Rr = Rr-b.U*(b.U'*Rr); [Rr,~] = qr(Rr,0); vec{b.f} = [b.U Rr]; end
bases = cell(2,1);
for iR = 1:2
    counts = allocateRanks(sv,fw,rks(iR)); bl = {}; next = 1;
    for j = find(counts)', m = counts(j); wgt = 2-(fw(j) == 1); rows = next:next+wgt*m-1; next = rows(end)+1; bl{end+1} = struct('f',j,'rows',rows,'m',m,'real_mode',fw(j) == 1,'U',vec{j}(:,1:m)); end %#ok<SAGROW>
    bases{iR} = struct('r',rks(iR),'counts',counts,'blocks',{bl});
end
assert(isequal(bases{1}.counts,B71.counts),'rank-200 allocation differs from Code 71');
c2 = bases{1}.counts; small = [];
for t = 1:numel(bases{2}.blocks), b = bases{2}.blocks{t}; extra = (c2(b.f)+1):b.m; if b.real_mode, small = [small b.rows(extra)]; else, small = [small b.rows(extra) b.rows(b.m+extra)]; end, end %#ok<AGROW>
big = bigRows(bases); assert(numel(small) == 800 && numel(big) == 200);
save(fullfile(out,'pod_basis.mat'),'bases','big','small','-v7.3'); fprintf('basis saved (%.0f s)\n',toc(T0));
%% 2. Coordinates of every run
runs = []; d = dir(fullfile(root,'long_run_*')); for j = 1:numel(d), runs(end+1) = str2double(erase(d(j).name,'long_run_')); end %#ok<SAGROW>
runs = setdiff(sort(runs),SKIP);
for i = runs
    f = fullfile(out,sprintf('coords_run_%02d.mat',i)); if isfile(f), continue; end
    if i <= 4, s = steps{i}; else, s = stepsOf(root,i); end
    [X,FE] = projRun(root,i,steps,bases{2},dop,batch,Inf); save(f,'X','FE','s','-v7');
    fprintf('run %d: %d saves (%.0f s)\n',i,size(X,2),toc(T0));
end
%% 3. Solver inputs of all runs, checks, manifest
for i = sort([runs SKIP])
    src = fullfile(root,sprintf('long_run_%d',i)); dst = fullfile(out,'inputs',sprintf('run_%02d',i)); if ~isfolder(dst), mkdir(dst); end
    d = dir(src); d = d(~[d.isdir] & ~contains({d.name},'.saved.')); for j = 1:numel(d), copyfile(fullfile(src,d(j).name),dst); end
end
for i = runs
    S = load(fullfile(out,sprintf('coords_run_%02d.mat',i))); fr = sum(S.X.^2,1)./S.FE;
    assert(size(S.X,1) == 1000 && size(S.X,2) == numel(S.s) && all(isfinite(S.X(:))) && all(fr > 0 & fr <= 1+1e-9),'run %d coordinates fail the check',i);
    fprintf('run %d: %d saves, captured energy %.3f-%.3f\n',i,numel(S.s),min(fr),max(fr));
end
f = dir(fullfile(out,'**','*')); f = f(~[f.isdir]); fid = fopen(fullfile(out,'SHA256SUMS.txt'),'w'); tot = 0;
for j = 1:numel(f), g = fullfile(f(j).folder,f(j).name); if strcmp(f(j).name,'SHA256SUMS.txt'), continue; end
    [~,h] = system(sprintf('certutil -hashfile "%s" SHA256',g)); h = splitlines(h); fprintf(fid,'%s  %s\n',strtrim(h{2}),erase(g,[out filesep])); tot = tot+f(j).bytes; end
fclose(fid); fprintf('POD backup finished: %d runs, %d files, %.2f GB (%.0f s).\n',numel(runs),numel(f),tot/2^30,toc(T0));

function [Xc,fe] = projRun(root,i,steps,bas,dop,batch,maxTr)
if i <= 4 && ~isempty(steps), s = steps{i}; else, s = stepsOf(root,i); end
s = s(1:min(end,maxTr)); n = numel(s); Xc = zeros(1000,n); fe = zeros(1,n);
for f = 1:batch:n, c = f:min(f+batch-1,n); Q = readQ(root,i,s(c),dop); fe(c) = sum(Q.^2,1); Xc(:,c) = projectQ(Q,bas); end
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
