% Code 100: final test on run 5, a new independent run (PROTOCOL_100_run5_final_test.md, committed before run 5 existed).
% Launched once by run_pipeline_100.sh after the simulation stops. No training.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_100'); if ~isfolder(out), mkdir(out); end
assert(~isfile(fullfile(out,'long_100_results.mat')),'Code 100 has already been run.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','cfg');
M77 = load(fullfile(root,'long_77','long_77_models.mat'),'final','cfg','m0','bs'); M87 = load(fullfile(root,'long_87','long_87_models.mat'),'Ag');
M90 = load(fullfile(root,'long_90','long_90_models.mat'),'models'); M98 = load(fullfile(root,'long_98','long_98_models.mat'),'models','R','cf');
cfg.hz = [1 5 10 20]; cfg.origin_every = 20; cfg.w = 50; cfg.discard = 250; H = 20;
ri = find(L.cfg.ranks == 200); bas = L.bases{ri}; r = bas.r; C = makeC(bas); B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2};
m0 = M77.m0; bs = M77.bs; nets5 = M77.final{M77.cfg.ds == 5}; Ag = M87.Ag; mbar = mean([B1 B2],2);
R0.enc = @(X) (X-m0)./bs; R0.dec = @(U) m0+bs.*U; R0.nu = r; c0 = struct('const',0,'d',1);

%% Run 5 saves (first 250 discarded) and projection onto the Code 71 basis
f = dir(fullfile(root,'long_run_5','diablo.saved.*')); s5 = sort(cellfun(@(n) str2double(n(end-6:end)),{f.name}));
nall = numel(s5); s5 = s5(cfg.discard+1:end); assert(all(isfinite(s5)) && numel(s5) > 1000,'Run 5 too short.');
fprintf('Run 5: %d saves, %d kept after discarding %d\n',nall,numel(s5),cfg.discard);
B5 = zeros(r,numel(s5));
for first = 1:50:numel(s5)
    cols = first:min(first+49,numel(s5)); Q = readQ(root,5,s5(cols),dop);
    F = fft(reshape(Q,256,256,2,[]),[],2)/sqrt(256);
    for t = 1:numel(bas.blocks)
        b = bas.blocks{t}; fb = reshape(F(:,b.f,:,:),512,[]);
        if b.real_mode, B5(b.rows,cols) = b.U'*real(fb);
        else, c = b.U'*fb; B5(b.rows,cols) = sqrt(2)*[real(c);imag(c)]; end
    end
end
assert(all(isfinite(B5),'all'),'Run 5 projection not finite.');

%% Forecasts
origins = cfg.w+1:cfg.origin_every:size(B5,2)-H; no = numel(origins);
names = ["Koopman, multi-step loss (primary)";"Koopman, one-step loss (Code 90 B)";"Snapshot NN alone, d = 5";"Snapshot NN + refit, d = 5";"Global DMD";"Feedback DMD (Oakley)";"Frozen DMD";"Measured future operators";"Persistence"];
K = numel(names); err = zeros(K,H,no); dot_ = err; nf = err; nt = zeros(H,no); FE = zeros(H,no); PE = FE; PERS = FE;
opE = zeros(4,H,no); opN = zeros(H,no);
for j = 1:no
    o = origins(j); Q = readQ(root,5,s5(o:o+H),dop); e = sum(Q.^2,1);
    t = o+(1:H); X = B5(:,t); FE(:,j) = e(2:end); PE(:,j) = max(e(2:end)-sum(X.^2,1),0); PERS(:,j) = sum((Q(:,2:end)-Q(:,1)).^2,1);
    pmeas = zeros(C.q,H); for h = 1:H, pmeas(:,h) = fitPairs(C,B5(:,o+h-cfg.w:o+h-1),B5(:,o+h-cfg.w+1:o+h)); end
    opN(:,j) = sum(pmeas.^2,1)';
    XK = forecastConf(M98.models,M98.R,M98.cf,B5(:,o-M98.cf.d+1:o),H); XB = forecastConf(M90.models,R0,c0,B5(:,o),H);
    Uw = (B5(:,o-4:o)-m0)./bs; XN = zeros(r,H);
    for h = 1:H, u = Uw(:,end)+ensembleOut(nets5,lagVec(Uw)); Uw = [Uw(:,2:end) u]; XN(:,h) = m0+bs.*u; end
    Xr = zeros(r,H); pre = {XN,XK};                                   % refits on NN and Koopman forecasts
    for k = 1:2
        wk = B5(:,o-cfg.w:o); b = B5(:,o);
        for h = 1:H
            wk = [wk(:,2:end) pre{k}(:,h)]; p = fitPairs(C,wk(:,1:end-1),wk(:,2:end)); opE(k,h,j) = sum((p-pmeas(:,h)).^2);
            if k == 1, b = decode(C,p)*b; Xr(:,h) = b; end
        end
    end
    Xg = zeros(r,H); x = B5(:,o); for h = 1:H, x = Ag*x; Xg(:,h) = x; end
    wk = B5(:,o-cfg.w:o); p0 = fitPairs(C,wk(:,1:end-1),wk(:,2:end)); A0 = decode(C,p0); Af = A0; x = B5(:,o); x0 = x; Xf = zeros(r,H); Xz = Xf;
    for h = 1:H
        x = Af*x; Xf(:,h) = x; wk = [wk(:,2:end) x]; p = fitPairs(C,wk(:,1:end-1),wk(:,2:end)); Af = decode(C,p); opE(3,h,j) = sum((p-pmeas(:,h)).^2);
        x0 = A0*x0; Xz(:,h) = x0; opE(4,h,j) = sum((p0-pmeas(:,h)).^2);
    end
    Xm = zeros(r,H); x = B5(:,o); for h = 1:H, x = decode(C,pmeas(:,h))*x; Xm(:,h) = x; end
    Fc = {XK,XB,XN,Xr,Xg,Xf,Xz,Xm,repmat(B5(:,o),1,H)};
    for k = 1:K, err(k,:,j) = sum((Fc{k}-X).^2,1); dot_(k,:,j) = sum((Fc{k}-mbar).*(X-mbar),1); nf(k,:,j) = sum((Fc{k}-mbar).^2,1); end
    nt(:,j) = sum((X-mbar).^2,1);
    if mod(j,25) == 0, fprintf('  origin %d of %d\n',j,no); end
end

%% Scores
err(~isfinite(err)) = Inf; rows = zeros(K,numel(cfg.hz)); Eop = zeros(4,numel(cfg.hz));
for i = 1:numel(cfg.hz)
    h = 1:cfg.hz(i); den = sum(FE(h,:),'all');
    for k = 1:K-1, rows(k,i) = sqrt((sum(err(k,h,:),'all')+sum(PE(h,:),'all'))/den); end
    rows(K,i) = sqrt(sum(PERS(h,:),'all')/den);
    for k = 1:4, Eop(k,i) = sqrt(sum(opE(k,h,:),'all')/sum(opN(h,:),'all')); end
end
po = sqrt(sum(PERS,1)./sum(FE,1)); oq = zeros(K,no);
for k = 1:K-1, oq(k,:) = sqrt((squeeze(sum(err(k,:,:),2))'+sum(PE,1))./sum(FE,1)); end
oq(K,:) = po; wins = sum(oq < po,2); wins(K) = NaN;
A20 = arrayfun(@(k) sum(dot_(k,20,:))/sqrt(sum(nf(k,20,:))*sum(nt(20,:))),(1:K)'); M20 = arrayfun(@(k) sqrt(sum(nf(k,20,:))/sum(nt(20,:))),(1:K)');
test_table = addvars(array2table([rows wins A20 M20],'VariableNames',["standard_Q_"+cfg.hz,"origins_beating_persistence","ACC_20","amplitude_20"]),names,'Before',1,'NewVariableNames','forecast');
op_table = addvars(array2table(Eop,'VariableNames',"operator_error_"+cfg.hz),["Snapshot NN + refit";"Koopman (multi-step) + refit";"Feedback DMD (Oakley)";"Frozen DMD"],'Before',1,'NewVariableNames','method');
d = oq(3,:)-oq(1,:); rng(1); nb = ceil(no/5); bt = zeros(10000,1);
for b = 1:10000, s = randi(no-4,nb,1); ix = reshape((s+(0:4))',[],1); ix = ix(1:no); bt(b) = mean(d(ix))/mean(oq(3,ix)); end
c1 = rows(1,end) < rows(K,end) && wins(1) > no/2; rel = (rows(3,end)-rows(1,end))/rows(3,end); relB = (rows(3,end)-rows(2,end))/rows(3,end);
[~,bestop] = min(Eop(:,end));
disp(test_table); disp(op_table);
fprintf('%d run-5 origins.\n',no);
fprintf('Claim 1 (primary beats persistence): %d\n',c1);
fprintf('Claim 2 (primary vs NN): %.1f%% lower Q20, below NN at %d of %d origins; block-bootstrap 95%% interval of per-origin gain [%.1f%%, %.1f%%]\n',100*rel,sum(d > 0),no,100*prctile(bt,2.5),100*prctile(bt,97.5));
fprintf('Claim 3 (one-step Koopman vs NN): %.1f%%\n',100*relB);
fprintf('Claim 4 (lowest 20-step operator error): %s\n',op_table.method(bestop));
fprintf('Claim 5 (global DMD beats persistence at > half): %d (%d of %d)\n',wins(5) > no/2,wins(5),no);
save(fullfile(out,'long_100_results.mat'),'cfg','test_table','op_table','origins','oq','bt','-v7');
writetable(test_table,fullfile(out,'test_table.csv')); writetable(op_table,fullfile(out,'op_table.csv'));
fprintf('Code 100 finished. Results in %s\n',out);

function P = liftC(net,X,c)
F = double(extractdata(forward(net,dlarray(X,"CB"))));
if c, P = [X; ones(1,size(X,2)); F]; else, P = [X; F]; end
end

function Xh = forecastConf(models,R,cf,Bw,H)
% Bw: the last d POD states (oldest first); linear Koopman forecast read back to POD coordinates.
s0 = lagVec(R.enc(Bw)); U = 0;
for q = 1:numel(models)
    c = isfield(models{q},'const') && models{q}.const; p = liftC(models{q}.net,s0,c); Uq = zeros(R.nu,H);
    for h = 1:H, p = models{q}.K*p; Uq(:,h) = p(1:R.nu); end
    U = U+Uq/numel(models);
end
Xh = R.dec(U);
end

% =============================================================== helpers (Code 90)
function P = lift(net,X), P = [X; double(extractdata(forward(net,dlarray(X,"CB"))))]; end

function U = projected(models,u,H)
U = zeros(numel(u),H);
for h = 1:H
    v = 0; for s = 1:numel(models), z = models{s}.K*lift(models{s}.net,u); v = v+z(1:models{s}.r); end
    u = v/numel(models); U(:,h) = u;
    if ~all(isfinite(u)), U(:,h:end) = Inf; return; end
end
end

function U = unprojected(models,u,H)
U = zeros(numel(u),H); ps = cellfun(@(m) lift(m.net,u),models,'UniformOutput',false);
for h = 1:H
    v = 0; for s = 1:numel(models), ps{s} = models{s}.K*ps{s}; v = v+ps{s}(1:models{s}.r); end
    U(:,h) = v/numel(models);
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

function v = lagVec(Uw), v = reshape(fliplr(Uw),[],1); end

function C = makeC(bas)
C.r = bas.r; C.blocks = bas.blocks; next = 1;
for j = 1:numel(C.blocks)
    b = C.blocks{j}; n = (2-b.real_mode)*b.m^2;
    C.blocks{j}.indices = next:next+n-1; next = next+n;
end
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
