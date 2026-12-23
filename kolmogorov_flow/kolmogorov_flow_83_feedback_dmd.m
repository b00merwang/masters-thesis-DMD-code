% Code 83: Oakley's feedback DMD (refit from the DMD's own predictions, no learning) on run 3.
% Follows PROTOCOL_83_feedback_dmd.md (committed before the run). Run 4 is not read.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_83'); if ~isfolder(out), mkdir(out); end
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg');
cfg.w = 50; cfg.hz = [1 5 10 20]; cfg.origin_every = 20; H = max(cfg.hz);
ri = find(L.cfg.ranks == 200); C = makeC(L.bases{ri}); B3 = L.Bs{ri,3};
s3 = L.steps{3}; origins = cfg.w+1:cfg.origin_every:size(B3,2)-H; no = numel(origins);
err = zeros(2,H,no); opE = err; opN = zeros(H,no); FE = zeros(H,no); PE = FE; PERS = FE;
for j = 1:no
    o = origins(j); Q = readQ(root,3,s3(o:o+H),dop); e = sum(Q.^2,1);
    t = o+(1:H); FE(:,j) = e(2:end); PE(:,j) = max(e(2:end)-sum(B3(:,t).^2,1),0);
    PERS(:,j) = sum((Q(:,2:end)-Q(:,1)).^2,1);
    pmeas = zeros(C.q,H); for h = 1:H, pmeas(:,h) = fitWindow(C,B3(:,o+h-cfg.w:o+h)); end
    opN(:,j) = sum(pmeas.^2,1)';
    wk = B3(:,o-cfg.w:o); p0 = fitWindow(C,wk); A0 = decode(C,p0);
    % 1: feedback DMD
    p = p0; A = A0; x = B3(:,o);
    for h = 1:H
        x = A*x; err(1,h,j) = sum((x-B3(:,o+h)).^2);
        wk = [wk(:,2:end) x]; p = fitWindow(C,wk); A = decode(C,p); opE(1,h,j) = sum((p-pmeas(:,h)).^2);
        if ~isfinite(sum(x)), err(1,h:end,j) = Inf; opE(1,h:end,j) = Inf; break; end
    end
    % 2: frozen DMD
    x = B3(:,o);
    for h = 1:H
        x = A0*x; err(2,h,j) = sum((x-B3(:,o+h)).^2); opE(2,h,j) = sum((p0-pmeas(:,h)).^2);
    end
    if mod(j,25) == 0, fprintf('  origin %d of %d\n',j,no); end
end
nh = numel(cfg.hz); Qf = zeros(3,nh); Eop = zeros(2,nh);
for i = 1:nh
    h = 1:cfg.hz(i); den = sum(FE(h,:),'all');
    for k = 1:2
        Qf(k,i) = sqrt((sum(err(k,h,:),'all')+sum(PE(h,:),'all'))/den);
        Eop(k,i) = sqrt(sum(opE(k,h,:),'all')/sum(opN(h,:),'all'));
    end
    Qf(3,i) = sqrt(sum(PERS(h,:),'all')/den);
end
po = sqrt(sum(PERS,1)./sum(FE,1));
qk = @(k) sqrt((squeeze(sum(err(k,:,:),2))'+sum(PE,1))./sum(FE,1));
field_table = addvars(array2table(Qf,'VariableNames',"standard_Q_"+cfg.hz), ...
    ["Feedback DMD (Oakley)";"Frozen DMD";"Persistence"],'Before',1,'NewVariableNames','method');
field_table.origins_beating_persistence = [sum(qk(1) < po); sum(qk(2) < po); NaN];
op_table = addvars(array2table(Eop,'VariableNames',"operator_error_"+cfg.hz), ...
    ["Feedback DMD (Oakley)";"Frozen DMD"],'Before',1,'NewVariableNames','method');
fprintf('Feedback DMD below frozen DMD (20-step field Q) at %d of %d origins.\n',sum(qk(1) < qk(2)),no);
fprintf('References: snapshot NN alone d = 5 0.4405; NN + refit d = 5 0.4626 (operator error 0.6152 at 20 steps).\n');
disp(field_table); disp(op_table);
save(fullfile(out,'long_83_results.mat'),'cfg','field_table','op_table','origins','-v7');
writetable(field_table,fullfile(out,'field_table.csv')); writetable(op_table,fullfile(out,'operator_table.csv'));
fprintf('Code 83 finished (run-3 validation only). Results in %s\n',out);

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

function Q = readQ(root,i,ts,op)
Q = zeros(2*256*256,numel(ts));
for j = 1:numel(ts)
    s = diablo_restart('read',fullfile(root,sprintf('long_run_%d',i),sprintf('diablo.saved.%07d',ts(j))));
    Q(:,j) = [reshape(diablo_transform('inverse',s.u_hat,op),[],1); reshape(diablo_transform('inverse',s.w_hat,op),[],1)];
end
end
