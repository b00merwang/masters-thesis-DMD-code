% Code 74: untouched test on long run 4 (PROTOCOL_74_long_test.md, committed
% before any run-4 value was read). Run once. Loads the Code 72 and 73
% models unchanged; no training, refitting or selection.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_74'); if ~isfolder(out), mkdir(out); end
assert(~isfile(fullfile(out,'long_74_results.mat')),'Code 74 has already been run.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','steps','cfg');
M1 = load(fullfile(root,'long_72','long_72_model.mat')); M2 = load(fullfile(root,'long_73','long_73_model.mat'));
assert(M1.ch.rank == 200 && M2.ch.rank == 200 && string(M1.ch.model) == "linear" && string(M2.ch.model) == "NN");
cfg.w = 50; cfg.hz = [1 5 10 20]; cfg.origin_every = 20; H = max(cfg.hz);
bas = L.bases{L.cfg.ranks == 200}; C = makeC(bas); r = C.r; s4 = L.steps{4};
step1 = @(u1,u0) u1+M1.W*[ones(1,size(u1,2));u1];
step2 = @(u1,u0) u1+ensembleOut(M2.nets,[u1;u0]);

%% Project run 4 (first read of its values)
B4 = zeros(r,numel(s4)); E4 = zeros(1,numel(s4));
for first = 1:50:numel(s4)
    cols = first:min(first+49,numel(s4)); Q = readQ(root,4,s4(cols),dop); E4(cols) = sum(Q.^2,1);
    F = fft(reshape(Q,256,256,2,[]),[],2)/sqrt(256);
    for t = 1:numel(bas.blocks)
        b = bas.blocks{t}; f = reshape(F(:,b.f,:,:),512,[]);
        if b.real_mode, B4(b.rows,cols) = b.U'*real(f);
        else, c = b.U'*f; B4(b.rows,cols) = sqrt(2)*[real(c);imag(c)]; end
    end
end
fprintf('Run 4 projected: %d saves\n',numel(s4));

%% Forecasts
origins = cfg.w+1:cfg.origin_every:size(B4,2)-H; no = numel(origins);
names = ["Linear snapshot model + refit (primary)";"NN snapshot model + refit (second)"; ...
    "Repeat last + refit (untrained)";"Frozen DMD";"Measured future operators"];
K = numel(names); err = zeros(K,H,no); FE = zeros(H,no); PE = FE; PERS = FE;
models = {struct('step',step1,'m0',M1.m0,'bs',M1.bs), struct('step',step2,'m0',M2.m0,'bs',M2.bs)};
for j = 1:no
    o = origins(j); Q = readQ(root,4,s4(o:o+H),dop); e = sum(Q.^2,1);
    t = o+(1:H); FE(:,j) = e(2:end); PE(:,j) = max(e(2:end)-sum(B4(:,t).^2,1),0);
    PERS(:,j) = sum((Q(:,2:end)-Q(:,1)).^2,1);
    P = cell(K,1); win = B4(:,o-cfg.w:o);
    for k = 1:3
        wk = win; P{k} = zeros(C.q,H);
        if k <= 2, m = models{k}; u1 = (B4(:,o)-m.m0)./m.bs; u0 = (B4(:,o-1)-m.m0)./m.bs; end
        for h = 1:H
            if k <= 2, u2 = m.step(u1,u0); u0 = u1; u1 = u2; nb = m.m0+m.bs.*u1; else, nb = B4(:,o); end
            wk = [wk(:,2:end) nb]; P{k}(:,h) = fitWindow(C,wk);
        end
    end
    P{4} = repmat(fitWindow(C,win),1,H);
    P{5} = zeros(C.q,H); for h = 1:H, P{5}(:,h) = fitWindow(C,B4(:,o+h-cfg.w:o+h)); end
    for k = 1:K
        b = B4(:,o);
        for h = 1:H
            b = decode(C,P{k}(:,h))*b; err(k,h,j) = sum((b-B4(:,o+h)).^2);
            if ~isfinite(err(k,h,j)), err(k,h:end,j) = Inf; break; end
        end
    end
    if mod(j,25) == 0, fprintf('  origin %d of %d\n',j,no); end
end

%% Scores and pass rule
rows = zeros(K+2,numel(cfg.hz));
for i = 1:numel(cfg.hz)
    h = 1:cfg.hz(i); den = sum(FE(h,:),'all');
    for k = 1:K, rows(k,i) = sqrt((sum(err(k,h,:),'all')+sum(PE(h,:),'all'))/den); end
    rows(K+1,i) = sqrt(sum(PERS(h,:),'all')/den); rows(K+2,i) = sqrt(sum(PE(h,:),'all')/den);
end
oq = zeros(K,no); po = zeros(1,no);
for j = 1:no
    for k = 1:K, oq(k,j) = sqrt((sum(err(k,:,j))+sum(PE(:,j)))/sum(FE(:,j))); end
    po(j) = sqrt(sum(PERS(:,j))/sum(FE(:,j)));
end
wins = sum(oq < po,2);
test_table = array2table(rows,'VariableNames',"standard_Q_"+cfg.hz);
test_table = addvars(test_table,[names;"Persistence";"Projection floor"],'Before',1,'NewVariableNames','method');
test_table.origins_beating_persistence = [wins;NaN;NaN];
confirmed = (rows(1:2,end) < rows(K+1,end)) & (wins(1:2) > no/2);
disp(test_table);
fprintf('%d run-4 origins. Primary (linear) confirmed: %s. Second (NN) confirmed: %s.\n',no,string(confirmed(1)),string(confirmed(2)));
origin_table = array2table([s4(origins)' oq' po'],'VariableNames',{'origin_save_step','linear','nn','repeat_last','frozen','measured','persistence'});
save(fullfile(out,'long_74_results.mat'),'cfg','test_table','origin_table','confirmed','origins','-v7');
writetable(test_table,fullfile(out,'test_table.csv')); writetable(origin_table,fullfile(out,'origin_table.csv'));
fprintf('Code 74 finished. Results in %s\n',out);

% =============================================================== helpers
function C = makeC(bas)
C.r = bas.r; C.blocks = bas.blocks; next = 1;
for j = 1:numel(C.blocks)
    b = C.blocks{j}; n = (2-b.real_mode)*b.m^2; C.blocks{j}.indices = next:next+n-1; next = next+n;
end
C.q = next-1;
end

function p = fitWindow(C,Bw)
X = Bw(:,1:end-1); Y = Bw(:,2:end); p = zeros(C.q,1);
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
