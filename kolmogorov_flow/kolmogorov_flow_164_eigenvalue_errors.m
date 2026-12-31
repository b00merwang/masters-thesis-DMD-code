% Code 164: eigenvalue errors of the window operators on runs 3, 4 and 5 (PROTOCOL_164_eigenvalue_errors.md, committed before the run).
% No training. Set DRY164=1 for three starting times of run 3 (timing and checks of the code only).
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc); dry = strcmp(getenv('DRY164'),'1');
out = fullfile(root,'long_164'); if dry, out = fullfile(root,'long_164_dry'); end
if ~isfolder(out), mkdir(out); end
assert(dry || ~isfile(fullfile(out,'long_164_results.mat')),'Code 164 has already been run.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg'); M77 = load(fullfile(root,'long_77','long_77_models.mat'),'final','cfg','m0','bs');
ri = find(L.cfg.ranks == 200); bas = L.bases{ri}; C = makeC(bas); r = C.r; nets = M77.final{M77.cfg.ds == 5}; m0 = M77.m0; bs = M77.bs;
w = 50; H = 20; hz = [1 5 10 20]; d = 5; runs = [3 4 5]; if dry, runs = 3; end
names = ["Network for snapshots, then refit";"Feedback DMD";"Last operator kept";"Mean operator"]; K = numel(names);

%% Mean window operator of runs 1 and 2
pbar = zeros(C.q,1); nb = 0; skip = 1; if dry, skip = 500; end
for s = 1:2, B = L.Bs{ri,s}; for k = w+1:skip:size(B,2), pbar = pbar+fitPairs(C,B(:,k-w:k-1),B(:,k-w+1:k)); nb = nb+1; end, end
pbar = pbar/nb; Abar = decode(C,pbar); lbar = blockEig(C,pbar); fprintf('Mean operator of %d windows, spectral radius %.4f\n',nb,max(abs(vertcat(lbar{:}))));

T = table; R = struct;
for run = runs
    %% Saves, projection and energy
    tic; f = dir(fullfile(root,sprintf('long_run_%d',run),'diablo.saved.*')); sv = sort(cellfun(@(n) str2double(n(end-6:end)),{f.name}));
    if run <= 4, sv = L.steps{run}; else, sv = sv(251:end); end
    if dry, sv = sv(1:w+1+2*20+H); end
    B = zeros(r,numel(sv)); en = zeros(1,numel(sv));
    for first = 1:50:numel(sv)
        cols = first:min(first+49,numel(sv)); Q = readQ(root,run,sv(cols),dop); en(cols) = sum(Q.^2,1); F = fft(reshape(Q,256,256,2,[]),[],2)/sqrt(256);
        for t = 1:numel(bas.blocks)
            b = bas.blocks{t}; g = reshape(F(:,b.f,:,:),512,[]);
            if b.real_mode, B(b.rows,cols) = b.U'*real(g); else, c = b.U'*g; B(b.rows,cols) = sqrt(2)*[real(c);imag(c)]; end
        end
    end
    if run == 3, D = L.Bs{ri,3}(:,1:numel(sv)); fprintf('Projection check on run 3: relative difference %.1e\n',norm(B-D,'fro')/norm(D,'fro')); end
    pe = max(en-sum(B.^2,1),0); fprintf('Run %d: %d saves projected in %.0f s\n',run,numel(sv),toc); tic

    %% Forecasts
    org = w+1:20:size(B,2)-H; no = numel(org); opE = zeros(K,H,no); opN = zeros(H,no); eg = opE; eb = opE; err = opE; rho = zeros(K+1,H,no); bad = 0;
    for j = 1:no
        o = org(j); P = zeros(C.q,H,K); X = zeros(r,H,K); pm = zeros(C.q,H); for h = 1:H, pm(:,h) = fitPairs(C,B(:,o+h-w:o+h-1),B(:,o+h-w+1:o+h)); end
        U = (B(:,o-d+1:o)-m0)./bs; wk = B(:,o-w:o); x = B(:,o);                       % 1: network for snapshots, then refit
        for h = 1:H, u = U(:,end)+ensembleOut(nets,reshape(fliplr(U),[],1)); U = [U(:,2:end) u]; wk = [wk(:,2:end) m0+bs.*u]; P(:,h,1) = fitPairs(C,wk(:,1:end-1),wk(:,2:end)); x = decode(C,P(:,h,1))*x; X(:,h,1) = x; end
        wk = B(:,o-w:o); p0 = fitPairs(C,wk(:,1:end-1),wk(:,2:end)); A = decode(C,p0); x = B(:,o);   % 2: feedback DMD
        for h = 1:H, x = A*x; X(:,h,2) = x; wk = [wk(:,2:end) x]; P(:,h,2) = fitPairs(C,wk(:,1:end-1),wk(:,2:end)); A = decode(C,P(:,h,2)); end
        A = decode(C,p0); x = B(:,o); y = x; for h = 1:H, x = A*x; X(:,h,3) = x; P(:,h,3) = p0; y = Abar*y; X(:,h,4) = y; P(:,h,4) = pbar; end   % 3, 4
        assert(all(isfinite(P),'all') && all(isfinite(X),'all'),'A forecast is not finite.');
        l0 = blockEig(C,p0); opN(:,j) = sum(pm.^2,1)';
        for h = 1:H
            lm = blockEig(C,pm(:,h)); rho(K+1,h,j) = max(abs(vertcat(lm{:})));
            for k = 1:K
                if k <= 2, le = blockEig(C,P(:,h,k)); elseif k == 3, le = l0; else, le = lbar; end
                [eg(k,h,j),eb(k,h,j),ok] = pairCost(le,lm); bad = bad+~ok; rho(k,h,j) = max(abs(vertcat(le{:})));
                opE(k,h,j) = sum((P(:,h,k)-pm(:,h)).^2); err(k,h,j) = sum((X(:,h,k)-B(:,o+h)).^2);
            end
        end
        if mod(j,25) == 0 || dry, fprintf('  run %d, start %d of %d, %.0f s\n',run,j,no,toc); end
    end
    assert(bad == 0,'%d pairings failed.',bad);

    %% Scores
    ix = org'+(1:H); FE = en(ix)'; PE = pe(ix)'; S = zeros(K,4,4);
    for i = 1:4
        h = 1:hz(i); den = sum(opN(h,:),'all');
        for k = 1:K, S(k,i,:) = sqrt([sum(opE(k,h,:),'all')/den, sum(eg(k,h,:),'all')/(r*hz(i)*no), sum(eb(k,h,:),'all')/(r*hz(i)*no), (sum(err(k,h,:),'all')+sum(PE(h,:),'all'))/sum(FE(h,:),'all')]); end
    end
    t = table(repmat(run,K,1),names,repmat(no,K,1),'VariableNames',{'run','method','starts'}); v = ["operator_error_","eigenvalue_error_","eigenvalue_error_same_k_","flow_error_"];
    for m = 1:4, t = [t array2table(S(:,:,m),'VariableNames',v(m)+hz)]; end %#ok<AGROW>
    t.radius_1 = mean(rho(1:K,1,:),3); t.radius_20 = mean(rho(1:K,H,:),3); t.radius_later_1 = repmat(mean(rho(K+1,1,:),3),K,1); t.radius_later_20 = repmat(mean(rho(K+1,H,:),3),K,1); T = [T;t]; %#ok<AGROW>
    R.(sprintf('run%d',run)) = struct('opE',opE,'opN',opN,'eg',eg,'eb',eb,'err',err,'rho',rho,'org',org,'FE',FE,'PE',PE);
    for m = 1:4, fprintf('\nRun %d, %s1, 5, 10, 20\n',run,v(m)); for k = 1:K, fprintf('  %-36s %.6f %.6f %.6f %.6f\n',names(k),S(k,:,m)); end, end
    fprintf('Mean spectral radius of the later operators: %.4f at 1, %.4f at 20\n',t.radius_later_1(1),t.radius_later_20(1)); disp(t(:,{'method','radius_1','radius_20'}));
end
writetable(T,fullfile(out,'eigenvalue_table.csv')); save(fullfile(out,'long_164_results.mat'),'T','R','names','hz','nb','-v7'); fprintf('Code 164 finished. Results in %s\n',out);

% =============================================================== helpers
function e = blockEig(C,p)
% eigenvalues of each wavenumber block, with the conjugates for k > 0
e = cell(numel(C.blocks),1);
for j = 1:numel(C.blocks)
    b = C.blocks{j}; m = b.m; v = p(b.indices); A = reshape(v(1:m*m),m,m); if ~b.real_mode, A = A+1i*reshape(v(m*m+1:end),m,m); end
    e{j} = complex(eig(A)); if ~b.real_mode, e{j} = [e{j};conj(e{j})]; end
end
end

function [g,s,ok] = pairCost(a,b)
% smallest sum of squared distances between two sets of eigenvalues: g over all pairings, s if only the same wavenumber may be paired
[g,ok] = assign(vertcat(a{:}),vertcat(b{:})); s = 0;
for j = 1:numel(a), [c,o] = assign(a{j},b{j}); s = s+c; ok = ok && o; end
ok = ok && g <= s*(1+1e-9)+1e-12;
end

function [c,ok] = assign(a,b)
D = abs(a-b.').^2; M = matchpairs(D,1e3*(1+max(D,[],'all'))); c = sum(D(sub2ind(size(D),M(:,1),M(:,2)))); ok = size(M,1) == numel(a);
end

function C = makeC(bas)
C.r = bas.r; C.blocks = bas.blocks; next = 1;
for j = 1:numel(C.blocks), b = C.blocks{j}; n = (2-b.real_mode)*b.m^2; C.blocks{j}.indices = next:next+n-1; next = next+n; end
C.q = next-1;
end

function p = fitPairs(C,X,Y)
p = zeros(C.q,1);
for j = 1:numel(C.blocks)
    b = C.blocks{j}; m = b.m;
    if b.real_mode, x = X(b.rows,:); y = Y(b.rows,:);
    else
        x = (X(b.rows(1:m),:)+1i*X(b.rows(m+1:end),:))/sqrt(2);
        y = (Y(b.rows(1:m),:)+1i*Y(b.rows(m+1:end),:))/sqrt(2);
    end
    [Uu,D,Vv] = svd(x,'econ'); sd = diag(D); keep = sd > max(size(x))*eps(max(sd));
    A = ((y*Vv(:,keep))./sd(keep)')*Uu(:,keep)';
    if b.real_mode, p(b.indices) = real(A(:)); else, p(b.indices) = [real(A(:));imag(A(:))]; end
end
end

function A = decode(C,p)
A = zeros(C.r);
for j = 1:numel(C.blocks)
    b = C.blocks{j}; m = b.m; v = p(b.indices); re = reshape(v(1:m*m),m,m);
    if b.real_mode, A(b.rows,b.rows) = re;
    else, im = reshape(v(m*m+1:end),m,m); A(b.rows,b.rows) = [re,-im;im,re]; end
end
end

function v = ensembleOut(nets,x)
v = 0; dx = dlarray(x,"CB");
for s = 1:numel(nets), v = v+double(extractdata(forward(nets{s},dx))); end
v = v/numel(nets);
end

function Q = readQ(root,i,ts,op)
Q = zeros(2*256*256,numel(ts));
for j = 1:numel(ts)
    s = diablo_restart('read',fullfile(root,sprintf('long_run_%d',i),sprintf('diablo.saved.%07d',ts(j))));
    Q(:,j) = [reshape(diablo_transform('inverse',s.u_hat,op),[],1); reshape(diablo_transform('inverse',s.w_hat,op),[],1)];
end
end
