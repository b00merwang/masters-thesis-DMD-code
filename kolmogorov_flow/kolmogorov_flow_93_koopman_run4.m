% Code 93: run-4 test of the linear Koopman forecast (PROTOCOL_93_koopman_run4.md, committed before the run).
% Run once. Third look at run 4 (Codes 74, 89). No training.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_93'); if ~isfolder(out), mkdir(out); end
assert(~isfile(fullfile(out,'long_93_results.mat')),'Code 93 has already been run.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
M77 = load(fullfile(root,'long_77','long_77_models.mat'),'final','cfg','m0','bs');
M87 = load(fullfile(root,'long_87','long_87_models.mat'),'Ag'); M90 = load(fullfile(root,'long_90','long_90_models.mat'),'models');
cfg.hz = [1 5 10 20]; cfg.origin_every = 20; cfg.w = 50; H = 20;
ri = find(L.cfg.ranks == 200); bas = L.bases{ri}; r = bas.r;
B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2}; m0 = M77.m0; bs = M77.bs; nets5 = M77.final{M77.cfg.ds == 5}; models = M90.models; Ag = M87.Ag;
mbar = mean([B1 B2],2); Xa = [B1(:,1:end-1) B2(:,1:end-1)]-mbar; Ya = [B1(:,2:end) B2(:,2:end)]-mbar; gam = sum(Xa.*Ya,'all')/sum(Xa.^2,'all');

%% Project run 4 (as Codes 74 and 89)
s4 = L.steps{4}; B4 = zeros(r,numel(s4));
for first = 1:50:numel(s4)
    cols = first:min(first+49,numel(s4)); Q = readQ(root,4,s4(cols),dop);
    F = fft(reshape(Q,256,256,2,[]),[],2)/sqrt(256);
    for t = 1:numel(bas.blocks)
        b = bas.blocks{t}; f = reshape(F(:,b.f,:,:),512,[]);
        if b.real_mode, B4(b.rows,cols) = b.U'*real(f);
        else, c = b.U'*f; B4(b.rows,cols) = sqrt(2)*[real(c);imag(c)]; end
    end
end

%% Forecasts
origins = cfg.w+1:cfg.origin_every:size(B4,2)-H; no = numel(origins);
names = ["B: linear Koopman, ensemble (primary)";"B: linear Koopman, seed 1";"A: projected EDMD-DL";"Snapshot NN alone, d = 5";"Global DMD";"Damped persistence";"Persistence"];
K = numel(names); err = zeros(K,H,no); dot_ = err; nf = err; nt = zeros(H,no); FE = zeros(H,no); PE = FE; PERS = FE;
for j = 1:no
    o = origins(j); Q = readQ(root,4,s4(o:o+H),dop); e = sum(Q.^2,1);
    t = o+(1:H); X = B4(:,t); FE(:,j) = e(2:end); PE(:,j) = max(e(2:end)-sum(X.^2,1),0); PERS(:,j) = sum((Q(:,2:end)-Q(:,1)).^2,1);
    u0 = (B4(:,o)-m0)./bs; x0 = B4(:,o);
    Uw = (B4(:,o-4:o)-m0)./bs; Un = zeros(r,H);
    for h = 1:H, u = Uw(:,end)+ensembleOut(nets5,lagVec(Uw)); Uw = [Uw(:,2:end) u]; Un(:,h) = u; end
    Xg = zeros(r,H); x = x0; for h = 1:H, x = Ag*x; Xg(:,h) = x; end
    Fc = {m0+bs.*unprojected(models,u0,H), m0+bs.*unprojected(models(1),u0,H), m0+bs.*projected(models,u0,H), m0+bs.*Un, Xg, ...
        mbar+(gam.^(1:H)).*(x0-mbar), repmat(x0,1,H)};
    for k = 1:K, err(k,:,j) = sum((Fc{k}-X).^2,1); dot_(k,:,j) = sum((Fc{k}-mbar).*(X-mbar),1); nf(k,:,j) = sum((Fc{k}-mbar).^2,1); end
    nt(:,j) = sum((X-mbar).^2,1);
    if mod(j,25) == 0, fprintf('  origin %d of %d\n',j,no); end
end

%% Scores
rows = zeros(K,numel(cfg.hz));
for i = 1:numel(cfg.hz)
    h = 1:cfg.hz(i); den = sum(FE(h,:),'all');
    for k = 1:K-1, rows(k,i) = sqrt((sum(err(k,h,:),'all')+sum(PE(h,:),'all'))/den); end
    rows(K,i) = sqrt(sum(PERS(h,:),'all')/den);
end
po = sqrt(sum(PERS,1)./sum(FE,1)); oq = zeros(K,no);
for k = 1:K-1, oq(k,:) = sqrt((squeeze(sum(err(k,:,:),2))'+sum(PE,1))./sum(FE,1)); end
oq(K,:) = po; wins = sum(oq < po,2); wins(K) = NaN;
acc = @(k,h) sum(dot_(k,h,:))/sqrt(sum(nf(k,h,:))*sum(nt(h,:))); amp = @(k,h) sqrt(sum(nf(k,h,:))/sum(nt(h,:)));
A5 = arrayfun(@(k) acc(k,5),(1:K)'); A20 = arrayfun(@(k) acc(k,20),(1:K)'); M20 = arrayfun(@(k) amp(k,20),(1:K)');
test_table = addvars(array2table([rows wins A5 A20 M20],'VariableNames',["standard_Q_"+cfg.hz,"origins_beating_persistence","ACC_5","ACC_20","amplitude_20"]),names,'Before',1,'NewVariableNames','forecast');
disp(test_table); fprintf('%d run-4 origins. B ensemble below the snapshot NN at %d origins.\n',no,sum(oq(1,:) < oq(4,:)));
save(fullfile(out,'long_93_results.mat'),'cfg','gam','test_table','origins','oq','-v7'); writetable(test_table,fullfile(out,'test_table.csv'));
fprintf('Code 93 finished. Results in %s\n',out);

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
