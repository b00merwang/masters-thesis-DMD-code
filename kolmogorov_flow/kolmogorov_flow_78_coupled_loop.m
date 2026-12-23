% Code 78: coupled snapshot loop (DMD-advanced state fed back to the NN) versus the decoupled loop.
% Follows PROTOCOL_78_coupled_loop.md (committed before the run). Reuses the Code 77 networks; no training.
% Run 4 is not read.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_78'); if ~isfolder(out), mkdir(out); end
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
M = load(fullfile(root,'long_77','long_77_models.mat'),'final','cfg','dstar','m0','bs');
cfg.w = 50; cfg.hz = [1 5 10 20]; cfg.origin_every = 20; H = max(cfg.hz);
ds = unique([2 M.dstar]); fprintf('Code 77 chose d = %d; Code 78 runs d = %s\n',M.dstar,mat2str(ds));
ri = find(L.cfg.ranks == 200); C = makeC(L.bases{ri}); B3 = L.Bs{ri,3}; m0 = M.m0; bs = M.bs;
s3 = L.steps{3}; origins = cfg.w+1:cfg.origin_every:size(B3,2)-H; no = numel(origins);
nd = numel(ds); errC = zeros(nd,H,no); errD = errC; FE = zeros(H,no); PE = FE; PERS = FE;
for j = 1:no
    o = origins(j); Q = readQ(root,3,s3(o:o+H),dop); e = sum(Q.^2,1);
    t = o+(1:H); FE(:,j) = e(2:end); PE(:,j) = max(e(2:end)-sum(B3(:,t).^2,1),0);
    PERS(:,j) = sum((Q(:,2:end)-Q(:,1)).^2,1);
    for di = 1:nd
        d = ds(di); nets = M.final{M.cfg.ds == d};
        for mode = 1:2                                   % 1 coupled, 2 decoupled (Code 77 loop)
            Uw = (B3(:,o-d+1:o)-m0)./bs; wk = B3(:,o-cfg.w:o); b = B3(:,o);
            for h = 1:H
                u = Uw(:,end)+ensembleOut(nets,reshape(fliplr(Uw),[],1)); xhat = m0+bs.*u;
                wk = [wk(:,2:end) xhat]; b = decode(C,fitWindow(C,wk))*b;
                if mode == 1, Uw = [Uw(:,2:end) (b-m0)./bs]; errC(di,h,j) = sum((b-B3(:,o+h)).^2);
                else, Uw = [Uw(:,2:end) u]; errD(di,h,j) = sum((b-B3(:,o+h)).^2); end
                if ~isfinite(sum(b))
                    if mode == 1, errC(di,h:end,j) = Inf; else, errD(di,h:end,j) = Inf; end
                    break
                end
            end
        end
    end
    if mod(j,25) == 0, fprintf('  origin %d of %d\n',j,no); end
end
errC(~isfinite(errC)) = Inf; errD(~isfinite(errD)) = Inf;
Qof = @(err,h) sqrt((sum(err(:,h,:),[2 3])+sum(PE(h,:),'all'))./sum(FE(h,:),'all'));
rowsC = zeros(nd,numel(cfg.hz)); rowsD = rowsC; pers = zeros(1,numel(cfg.hz));
for i = 1:numel(cfg.hz)
    h = 1:cfg.hz(i); rowsC(:,i) = Qof(errC,h); rowsD(:,i) = Qof(errD,h);
    pers(i) = sqrt(sum(PERS(h,:),'all')/sum(FE(h,:),'all'));
end
po = sqrt(sum(PERS,1)./sum(FE,1)); wC = zeros(nd,1); wD = wC; wCD = wC;
for di = 1:nd
    qC = sqrt((squeeze(sum(errC(di,:,:),2))'+sum(PE,1))./sum(FE,1));
    qD = sqrt((squeeze(sum(errD(di,:,:),2))'+sum(PE,1))./sum(FE,1));
    wC(di) = sum(qC < po); wD(di) = sum(qD < po); wCD(di) = sum(qC < qD);
end
labels = [("Coupled (DMD state fed back), d = "+ds(:)); ("Decoupled (Code 77 loop), d = "+ds(:)); "Persistence"];
summary_table = array2table([rowsC; rowsD; pers],'VariableNames',"standard_Q_"+cfg.hz);
summary_table = addvars(summary_table,labels,'Before',1,'NewVariableNames','method');
summary_table.origins_beating_persistence = [wC; wD; NaN];
pair_table = table(ds(:),wCD,repmat(no,nd,1),'VariableNames',{'d','origins_coupled_below_decoupled','n_origins'});
disp(summary_table); disp(pair_table);
save(fullfile(out,'long_78_results.mat'),'cfg','ds','summary_table','pair_table','origins','-v7');
writetable(summary_table,fullfile(out,'summary_table.csv')); writetable(pair_table,fullfile(out,'pair_table.csv'));
fprintf('Code 78 finished (run-3 validation only). Results in %s\n',out);

% =============================================================== helpers
function C = makeC(bas)
C.r = bas.r; C.blocks = bas.blocks; next = 1;
for j = 1:numel(C.blocks)
    b = C.blocks{j}; n = (2-b.real_mode)*b.m^2;
    C.blocks{j}.indices = next:next+n-1; next = next+n;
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
