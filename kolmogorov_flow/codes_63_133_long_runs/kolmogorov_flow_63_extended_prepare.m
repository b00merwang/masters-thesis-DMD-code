% Code 63: prepare the extended Kolmogorov record (PROTOCOL_63_extended_prepare.md).
% Rank-50 Fourier/POD basis (dimension 2) from fitting snapshots only,
% shift-equivariant piDMD on 50-pair windows ending at every snapshot,
% and validation baselines. No forecasting model; the test block
% (bin03601-bin04500) is not read.
clear; clc;
root = fullfile(userpath,'drive_mirror');
folders = {fullfile(root,'diff'),fullfile(root,'diff_ext')};
out = fullfile(root,'extended_63'); if ~isfolder(out), mkdir(out); end

cfg.version = 1; cfg.protocol = 'PROTOCOL_63_extended_prepare.md';
cfg.bins = 1000:3600; cfg.n_fit = 2001; cfg.k = 256; cfg.r = 50; cfg.w = 50;
cfg.dimension = 2; cfg.batch = 32;
cfg.origins = 2001:20:2581; cfg.horizons = [1 5 10 20];
cfg.test_bins = 3601:4500; cfg.test_read = false;
n = numel(cfg.bins); k = cfg.k; nq = k/2+1; nf = cfg.n_fit; H = max(cfg.horizons);
assert(max(cfg.bins) < min(cfg.test_bins) && cfg.origins(end)+H <= n);

%% Pass 1: per-wavenumber covariance of the fitting snapshots
fweights = 2*ones(nq,1); fweights([1 end]) = 1;
Cov = cell(nq,1); for j = 1:nq, Cov{j} = complex(zeros(2*k)); end
energy = zeros(1,n); parseval = 0;
fprintf('Pass 1: covariance of %d fitting snapshots...\n',nf);
for first = 1:cfg.batch:nf
    last = min(first+cfg.batch-1,nf); Q = readBins(cfg.bins(first:last),folders,k);
    energy(first:last) = sum(Q.^2,1);
    F = fft(reshape(Q,k,k,2,[]),[],2)/sqrt(k); total = zeros(1,last-first+1);
    for j = 1:nq
        f = reshape(F(:,j,:,:),2*k,[]); if fweights(j) == 1, f = real(f); end
        Cov{j} = Cov{j}+f*f'; total = total+fweights(j)*sum(abs(f).^2,1);
    end
    parseval = max(parseval,norm(total-energy(first:last))/norm(energy(first:last)));
    if mod(last,320) < cfg.batch, fprintf('  %d of %d\n',last,nf); end
end
assert(parseval < 1e-9,'Parseval check failed.');

%% Rank allocation and basis
singular = cell(nq,1); vectors = cell(nq,1);
for j = 1:nq
    [Ev,D] = eig((Cov{j}+Cov{j}')/2,'vector'); [D,order] = sort(real(D),'descend');
    keep = 1:min(cfg.r,numel(D)); singular{j} = sqrt(max(D(keep),0)); vectors{j} = Ev(:,order(keep));
end
clear Cov Ev
counts = allocateRanks(singular,fweights,cfg.r);
blocks = {}; rows_next = 1; idx_next = 1; shift = zeros(cfg.r);
for j = find(counts)'
    m = counts(j); real_mode = fweights(j) == 1; wgt = 2-real_mode;
    rows = rows_next:rows_next+wgt*m-1; rows_next = rows(end)+1;
    nidx = wgt*m*m; indices = idx_next:idx_next+nidx-1; idx_next = indices(end)+1;
    phase = -2*pi*(j-1)/k;
    if real_mode, shift(rows,rows) = cos(phase)*eye(m);
    else, shift(rows,rows) = [cos(phase)*eye(m),-sin(phase)*eye(m);sin(phase)*eye(m),cos(phase)*eye(m)]; end
    U = vectors{j}(:,1:m); assert(norm(U'*U-eye(m),'fro') < 1e-8);
    blocks{end+1} = struct('frequency_index',j,'rows',rows,'m',m,'real_mode',real_mode, ...
        'indices',indices,'U',U); %#ok<SAGROW>
end
C.kind = "piDMD"; C.r = cfg.r; C.q = idx_next-1; C.blocks = blocks; C.shift = shift;
C.weights = zeros(C.q,1);
for t = 1:numel(blocks), C.weights(blocks{t}.indices) = 2-blocks{t}.real_mode; end
fprintf('Basis: %d wavenumber blocks, r = %d, q = %d operator coefficients.\n',numel(blocks),C.r,C.q);

%% Pass 2: coefficients of every snapshot; keep validation fields for persistence
fprintf('Pass 2: projecting %d snapshots...\n',n);
C.B = zeros(cfg.r,n); keepQ = cfg.origins(1):n; Qval = zeros(2*k*k,numel(keepQ));
for first = 1:cfg.batch:n
    last = min(first+cfg.batch-1,n); Q = readBins(cfg.bins(first:last),folders,k);
    energy(first:last) = sum(Q.^2,1);
    F = fft(reshape(Q,k,k,2,[]),[],2)/sqrt(k);
    for t = 1:numel(blocks)
        b = blocks{t}; f = reshape(F(:,b.frequency_index,:,:),2*k,[]);
        if b.real_mode, C.B(b.rows,first:last) = b.U'*real(f);
        else, c = b.U'*f; C.B(b.rows,first:last) = sqrt(2)*[real(c);imag(c)]; end
    end
    [in,at] = ismember(first:last,keepQ); Qval(:,at(in)) = Q(:,in);
    if mod(last,320) < cfg.batch, fprintf('  %d of %d\n',last,n); end
end
C.energy = energy; projection = max(energy-sum(C.B.^2,1),0);
fit = 1:nf; val = nf+1:n;
basis_table = table(1-sum(projection(fit))/sum(energy(fit)),sqrt(sum(projection(fit))/sum(energy(fit))), ...
    sqrt(sum(projection(val))/sum(energy(val))),max(sqrt(projection(val)./energy(val))), ...
    'VariableNames',{'fitting_energy_fraction','fitting_projection_error','validation_projection_error', ...
    'max_validation_projection_error'});

%% Operators on every 50-pair window
ends = cfg.w+1:n; C.window_pairs = cfg.w; C.operator_end_snapshots = ends;
C.coefficients = zeros(C.q,numel(ends)); C.spectra = complex(zeros(C.r,numel(ends)));
C.condition = zeros(1,numel(ends)); C.identified = zeros(1,numel(ends));
packing = 0; commut = 0; pinv_check = 0;
fprintf('Fitting %d windows...\n',numel(ends));
for i = 1:numel(ends)
    e = ends(i); [p,cond,ident] = fitWindowStates(C,C.B(:,e-cfg.w:e));
    C.coefficients(:,i) = p; C.condition(i) = cond; C.identified(i) = ident;
    C.spectra(:,i) = coefficientSpectrum(C,p); A = decode(C,p);
    packing = max(packing,abs(norm(A,'fro')-sqrt(sum(C.weights.*p.^2)))/max(1,norm(A,'fro')));
    commut = max(commut,norm(A*C.shift-C.shift*A,'fro')/max(1,norm(A,'fro')));
    if ismember(e,[ends(1) nf n]), pinv_check = max(pinv_check,relErr(A,pinvFit(C,C.B(:,e-cfg.w:e)))); end
end
assert(packing < 1e-10 && commut < 1e-10 && pinv_check < 1e-8,'Operator structure check failed.');
full_rank = all(C.identified == C.r);
col = @(e) find(ends == e);

%% Validation geometry and baselines
no = numel(cfg.origins); G.field_energy = zeros(1,H,no); G.projection_energy = G.field_energy;
G.persistence_energy = G.field_energy; G.unresolved_energy = G.field_energy;
V.P = zeros(C.q,H,no); V.B = zeros(C.r,H,no); V.spectra = complex(zeros(C.r,H,no));
for j = 1:no
    o = cfg.origins(j); t = o+(1:H); qo = Qval(:,o-keepQ(1)+1);
    for h = 1:H
        d = Qval(:,t(h)-keepQ(1)+1)-qo; G.persistence_energy(1,h,j) = sum(d.^2);
        G.unresolved_energy(1,h,j) = max(sum(d.^2)-sum((C.B(:,o)-C.B(:,t(h))).^2),0);
    end
    G.field_energy(1,:,j) = energy(t); G.projection_energy(1,:,j) = projection(t);
    V.P(:,:,j) = C.coefficients(:,col(o)+(1:H)); V.B(:,:,j) = C.B(:,t); V.spectra(:,:,j) = C.spectra(:,col(o)+(1:H));
end
clear Qval
C.geometry = G; V.geometry = G;
frozen_P = zeros(C.q,H,no);
for j = 1:no, frozen_P(:,:,j) = repmat(C.coefficients(:,col(cfg.origins(j))),1,H); end
frozen = scoreForecast(frozen_P,advance(C,frozen_P,cfg.origins),V,C,cfg);
measured = scoreForecast(V.P,advance(C,V.P,cfg.origins),V,C,cfg);
baseline_table = table(cfg.horizons(:),frozen(:,1),frozen(:,2),frozen(:,4),measured(:,4),frozen(:,6),frozen(:,7), ...
    'VariableNames',{'steps','frozen_operator_RMSE','frozen_spectrum_RMSE','frozen_Q','measured_operator_Q', ...
    'persistence_Q','projection_Q'});
check_table = table(parseval,packing,commut,pinv_check,full_rank,max(C.condition(ends <= nf)), ...
    max(C.condition(ends > nf)),'VariableNames',{'parseval','packing','shift_commutator','pinv_refit', ...
    'all_windows_full_rank','max_fitting_condition','max_validation_condition'});
disp(basis_table); disp(check_table); disp(baseline_table);
save(fullfile(out,'extended_63_prepared.mat'),'C','V','cfg','basis_table','check_table','baseline_table','-v7.3');
writetable(basis_table,fullfile(out,'basis_table.csv'));
writetable(check_table,fullfile(out,'check_table.csv'));
writetable(baseline_table,fullfile(out,'baseline_table.csv'));
fprintf('Code 63 finished. Results in %s\n',out);

% =============================================================== helpers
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

function [p,condition,identified] = fitWindowStates(C,Bw)
X = Bw(:,1:end-1); Y = Bw(:,2:end); p = zeros(C.q,1); condition = 0; identified = 0;
for j = 1:numel(C.blocks)
    b = C.blocks{j}; m = b.m;
    if b.real_mode, x = X(b.rows,:); y = Y(b.rows,:); wgt = 1;
    else
        x = (X(b.rows(1:m),:)+1i*X(b.rows(m+1:end),:))/sqrt(2);
        y = (Y(b.rows(1:m),:)+1i*Y(b.rows(m+1:end),:))/sqrt(2); wgt = 2;
    end
    [U,D,Vv] = svd(x,'econ'); sd = diag(D); keep = sd > max(size(x))*eps(max(sd));
    A = ((y*Vv(:,keep))./sd(keep)')*U(:,keep)'; identified = identified+wgt*sum(keep);
    if sum(keep) == size(x,1), condition = max(condition,sd(1)/sd(end)); else, condition = Inf; end
    if b.real_mode, p(b.indices) = real(A(:)); else, p(b.indices) = [real(A(:));imag(A(:))]; end
end
end

function A = pinvFit(C,Bw)
X = Bw(:,1:end-1); Y = Bw(:,2:end); A = zeros(C.r);
for j = 1:numel(C.blocks)
    b = C.blocks{j}; m = b.m;
    if b.real_mode, A(b.rows,b.rows) = real(Y(b.rows,:)*pinv(X(b.rows,:)));
    else
        x = (X(b.rows(1:m),:)+1i*X(b.rows(m+1:end),:))/sqrt(2);
        y = (Y(b.rows(1:m),:)+1i*Y(b.rows(m+1:end),:))/sqrt(2);
        a = y*pinv(x); A(b.rows,b.rows) = [real(a),-imag(a);imag(a),real(a)];
    end
end
end

function d = relErr(a,b)
d = norm(a(:)-b(:))/max(1,norm(b(:)));
end

function B = advance(C,P,origins)
H = size(P,2); no = size(P,3); B = NaN(C.r,H,no);
for j = 1:no
    state = C.B(:,origins(j));
    for h = 1:H
        if any(~isfinite(P(:,h,j))), break; end
        state = decode(C,P(:,h,j))*state; B(:,h,j) = state;
    end
end
end

% ----- unchanged scoring helpers from Codes 47/58 -----
function metrics = scoreForecast(P,B,V,C,cfg)
    H = size(V.P,2); no = size(V.P,3);
    prediction = reshape(P,C.q,[]); target = reshape(V.spectra,C.r,[]);
    errors = Inf(1,size(prediction,2)); last = []; roots = [];
    for j = 1:size(prediction,2)
        p = prediction(:,j);
        if any(~isfinite(p)), continue; end
        if ~isequal(p,last), roots = coefficientSpectrum(C,p); last = p; end
        if all(isfinite(roots)), errors(j) = matchCost(target(:,j),roots); end
    end
    errors = reshape(errors,1,H,no); G = V.geometry;
    metrics = Inf(numel(cfg.horizons),7);
    for j = 1:numel(cfg.horizons)
        h = cfg.horizons(j); difference = P(:,1:h,:)-V.P(:,1:h,:);
        if all(isfinite(difference(:)))
            metrics(j,1) = sqrt(sum(C.weights.*difference.^2,'all')/(C.r^2*h*no));
        end
        metrics(j,2) = sqrt(sum(errors(:,1:h,:),'all')/(C.r*h*no));
        field = B(:,1:h,:)-V.B(:,1:h,:);
        if all(isfinite(field(:)))
            metrics(j,3:7) = fieldMetrics(B(:,1:h,:),V.B(:,1:h,:), ...
                G.field_energy(:,1:h,:),G.projection_energy(:,1:h,:), ...
                G.unresolved_energy(:,1:h,:),G.persistence_energy(:,1:h,:));
        else
            energy = sum(G.field_energy(:,1:h,:),'all');
            metrics(j,6) = sqrt(sum(G.persistence_energy(:,1:h,:),'all')/energy);
            metrics(j,7) = sqrt(sum(G.projection_energy(:,1:h,:),'all')/energy);
        end
    end
end

function A = decode(C,p)
    A = zeros(C.r);
    for j = 1:numel(C.blocks)
        b = C.blocks{j}; m = b.m; values = p(b.indices);
        re = reshape(values(1:m*m),m,m);
        if b.real_mode, A(b.rows,b.rows) = re;
        else
            im = reshape(values(m*m+1:end),m,m);
            A(b.rows,b.rows) = [re,-im;im,re];
        end
    end
end

function e = coefficientSpectrum(C,p)
    e = complex(zeros(C.r,1)); next = 1;
    for j = 1:numel(C.blocks)
        b = C.blocks{j}; m = b.m; values = p(b.indices);
        A = reshape(values(1:m*m),m,m);
        if ~b.real_mode, A = A+1i*reshape(values(m*m+1:end),m,m); end
        roots = eig(A);
        if ~b.real_mode, roots = [roots;conj(roots)]; end
        e(next:next+numel(roots)-1) = roots; next = next+numel(roots);
    end
end

function values = fieldMetrics(prediction,truth,energy,projection,unresolved,persistence)
    difference = prediction-truth; e = norm(difference(:)); denominator = sqrt(sum(energy(:)));
    values = [e/max(norm(truth(:)),eps),hypot(e,sqrt(sum(projection(:))))/denominator, ...
        hypot(e,sqrt(sum(unresolved(:))))/denominator, ...
        sqrt(sum(persistence(:)))/denominator,sqrt(sum(projection(:)))/denominator];
end

function value = matchCost(a,b)
    scale = max([1;abs(a);abs(b)]); cost = abs(a/scale-b.'/scale).^2;
    order = minimumAssignment(cost); difference = scale*abs(a/scale-b(order)/scale);
    value = sum(difference.^2);
end

function assignment = minimumAssignment(cost)
    n = size(cost,1); u = zeros(n+1,1); v = u; matching = u; way = u;
    for row = 1:n
        matching(1) = row; column = 1; minimum = Inf(n+1,1); used = false(n+1,1);
        while true
            used(column) = true; current = matching(column);
            candidates = find(~used(2:end))+1;
            reduced = cost(current,candidates-1)'-u(current+1)-v(candidates);
            better = reduced < minimum(candidates); improved = candidates(better);
            minimum(improved) = reduced(better); way(improved) = column;
            [delta,index] = min(minimum(candidates)); next = candidates(index);
            active = find(used); u(matching(active)+1) = u(matching(active)+1)+delta;
            v(active) = v(active)-delta; minimum(~used) = minimum(~used)-delta;
            column = next; if matching(column) == 0, break; end
        end
        while column ~= 1
            previous = way(column); matching(column) = matching(previous); column = previous;
        end
    end
    assignment = zeros(n,1);
    for j = 2:n+1, assignment(matching(j)) = j-1; end
end
