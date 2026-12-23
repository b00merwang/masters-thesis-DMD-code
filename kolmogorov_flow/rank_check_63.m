% rank_check_63: how much of the extended-record flow each rank keeps.
% Same Fourier/POD (dimension 2) construction as Code 63, fitting snapshots
% bin01000-bin03000 only; validation snapshots bin03001-bin03600 projected.
% Reports the discarded fraction and the largest block order (the window
% must have at least that many snapshot pairs for an exact block fit).
clear; clc;
root = fullfile(userpath,'drive_mirror'); folders = {fullfile(root,'diff'),fullfile(root,'diff_ext')};
bins = 1000:3600; nf = 2001; k = 256; nq = k/2+1; ranks = [50 100 150 200 300 400]; maxr = max(ranks);
fw = 2*ones(nq,1); fw([1 end]) = 1;
Cov = cell(nq,1); for j = 1:nq, Cov{j} = complex(zeros(2*k)); end
Ef = 0;
for first = 1:32:nf
    last = min(first+31,nf); Q = readBins(bins(first:last),folders,k); Ef = Ef+sum(Q(:).^2);
    F = fft(reshape(Q,k,k,2,[]),[],2)/sqrt(k);
    for j = 1:nq
        f = reshape(F(:,j,:,:),2*k,[]); if fw(j) == 1, f = real(f); end
        Cov{j} = Cov{j}+f*f';
    end
end
sv = cell(nq,1); vec = cell(nq,1);
for j = 1:nq
    [Ev,D] = eig((Cov{j}+Cov{j}')/2,'vector'); [D,o] = sort(real(D),'descend');
    keep = 1:min(maxr,numel(D)); sv{j} = sqrt(max(D(keep),0)); vec{j} = Ev(:,o(keep));
end
clear Cov
counts = zeros(nq,numel(ranks));
for i = 1:numel(ranks), counts(:,i) = allocateRanks(sv,fw,ranks(i)); end
fit_kept = zeros(1,numel(ranks)); Ev_kept = zeros(1,numel(ranks)); Etot = 0;
for i = 1:numel(ranks)
    for j = 1:nq, fit_kept(i) = fit_kept(i)+fw(j)*sum(sv{j}(1:counts(j,i)).^2); end
end
for first = nf+1:32:numel(bins)
    last = min(first+31,numel(bins)); Q = readBins(bins(first:last),folders,k); Etot = Etot+sum(Q(:).^2);
    F = fft(reshape(Q,k,k,2,[]),[],2)/sqrt(k);
    for j = 1:nq
        f = reshape(F(:,j,:,:),2*k,[]); if fw(j) == 1, f = real(f); end
        c = vec{j}'*f;
        for i = 1:numel(ranks)
            m = counts(j,i); if m > 0, Ev_kept(i) = Ev_kept(i)+fw(j)*sum(abs(c(1:m,:)).^2,'all'); end
        end
    end
end
rank_table = table(ranks(:),sqrt(1-fit_kept(:)/Ef),sqrt(1-Ev_kept(:)/Etot),sum(counts>0,1)',max(counts,[],1)', ...
    'VariableNames',{'rank','fitting_discarded','validation_discarded','wavenumber_blocks','largest_block_order'});
disp(rank_table); writetable(rank_table,fullfile(root,'extended_63','rank_check.csv'));
function Q = readBins(bins,folders,k)
Q = zeros(2*k*k,numel(bins)); bytes = 3*k*k*8;
for j = 1:numel(bins)
    name = sprintf('bin%05d',bins(j)); path = fullfile(folders{1},name);
    if ~isfile(path), path = fullfile(folders{2},name); end
    fid = fopen(path,'rb','ieee-le'); assert(fid >= 0,'Cannot open %s.',name);
    a = fread(fid,1,'uint32'); d = fread(fid,3*k*k,'double'); b = fread(fid,1,'uint32'); fclose(fid);
    assert(a == bytes && b == bytes && numel(d) == 3*k*k,'Bad record %s.',name);
    Q(:,j) = [d(1:k*k);d(2*k*k+1:end)];
end
assert(all(isfinite(Q(:))));
end

function counts = allocateRanks(s,weights,budget)
singles = zeros(0,2); pairs = zeros(0,2);
for j = 1:numel(s)
    keep = min(numel(s{j}),floor(budget/weights(j)));
    values = [s{j}(1:keep).^2,repmat(j,keep,1)];
    if weights(j) == 1, singles = [singles;values]; else, pairs = [pairs;values]; end %#ok<AGROW>
end
[~,order] = sort(singles(:,1),'descend'); singles = singles(order,:);
[~,order] = sort(pairs(:,1),'descend'); pairs = pairs(order,:);
e1 = [0;cumsum(singles(:,1))]; e2 = [0;2*cumsum(pairs(:,1))]; best = -Inf; chosen = [];
for n1 = 0:min(budget,size(singles,1))
    n2 = (budget-n1)/2;
    if n2 ~= floor(n2) || n2 > size(pairs,1), continue; end
    if e1(n1+1)+e2(n2+1) > best, best = e1(n1+1)+e2(n2+1); chosen = [singles(1:n1,2);pairs(1:n2,2)]; end
end
counts = accumarray(chosen,1,[numel(s),1]); assert(sum(weights.*counts) == budget);
end

