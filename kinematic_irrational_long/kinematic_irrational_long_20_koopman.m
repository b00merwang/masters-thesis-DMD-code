% Code 20: linear Koopman model (EDMD-DL, KDL_oo) on the irrational flow.
% Follows PROTOCOL_20_koopman.md, committed before this script was run and
% before its test data existed. Run once.
clc; close all;
here = fileparts(mfilename('fullpath'));
out = fullfile(here,'koopman_20'); if ~isfolder(out), mkdir(out); end
assert(~isfile(fullfile(out,'kinematic_irrational_long_20_koopman_results.mat')),'Code 20 has already been run.');
D = readMat18(fullfile(here,'kinematic_irrational_long_02_dmd_results.mat'),'spatial_modes','B','w','last_fit_snapshot');
F = readMat18(fullfile(here,'kinematic_irrational_long_10_frozen_models.mat'),'flow','dt');
S19 = readMat18(fullfile(here,'snapshot_19','kinematic_irrational_long_19_snapshot_models.mat'),'nets','m0','bs');
w = D.w; P = D.spatial_modes; dt = F.dt; flow = F.flow; lfs = D.last_fit_snapshot;
H = 59; context = 29; horizons = [1 5 10 20 35 59];
cfg.nfeat = 20; cfg.hidden = [64 64 64]; cfg.lambda = 1; cfg.wd = 1e-6; cfg.lr_max = 1e-3; cfg.iterations = 3000; cfg.seeds = 1:5;

%% Training data (fitting snapshots only, same scaling as Code 19)
Bf = D.B(:,1:lfs); m0 = mean(Bf,2); bs = std(Bf,0,2); U = (Bf-m0)./bs; r = size(U,1);
assert(max(abs(m0-S19.m0)) < 1e-12 && max(abs(bs-S19.bs)) < 1e-12,'Scaling differs from Code 19.');
Xs = [U(:,2:end-1); U(:,1:end-2)]; Ys = [U(:,3:end); U(:,2:end-1)]; n = size(Xs,1);
models = cell(numel(cfg.seeds),1);
for s = 1:numel(cfg.seeds), models{s} = trainK(Xs,Ys,n,cfg,cfg.seeds(s)); end
Kd = [Ys; ones(1,size(Ys,2))]*pinv([Xs; ones(1,size(Xs,2))]);          % delay DMD with a constant
fprintf('Seed-1 K: max |lambda| = %.4f\n',max(abs(eig(models{1}.K))));
save(fullfile(out,'kinematic_irrational_long_20_koopman_models.mat'),'models','Kd','cfg','m0','bs','-v7');

%% Integrity check: Code 19 snapshot NN on t = 60-74
step19 = @(u1,u0) u1+ensembleOut19(S19.nets,[u1;u0]);
[~,~,Ao,Bo,Qo,oo] = makeData18(flow,P,(60:2:74)',H,context,w,dt);
mo = snapshotMetrics19(step19,m0,bs,Ao,Bo,Qo,oo,H,w,P); check = abs(mean(mo(:,3))-0.076639);
fprintf('Code 19 result reproduced: %.6f (difference %.1e)\n',mean(mo(:,3)),check); assert(check < 5e-6,'Code 19 result not reproduced.');

%% Fresh test
times = (80:2:94)';
[t_new,~,A_new,B_new,Q_new,o_new] = makeData18(flow,P,times,H,context,w,dt);
first_observed = t_new(o_new(1)-context); assert(first_observed > 75.18+1e-9,'Test data overlaps Code 19 data.');
fprintf('Fresh data: t = %.2f to %.2f; origins %s.\n',first_observed,t_new(end),mat2str(times'));
names = ["B: linear Koopman (KDL_oo), ensemble";"A: re-lifted (KDL_so), ensemble";"B + refit";"Delay DMD + constant";"Snapshot NN + refit (Code 19)";"Field persistence"];
no = numel(times); fe = zeros(numel(names),no); curve = zeros(numel(horizons),numel(names));
for q = 1:no
    o = o_new(q); QR = Q_new(:,o+1:o+H); s0 = [(B_new(:,o)-m0)./bs; (B_new(:,o-1)-m0)./bs];
    UB = 0; UA = 0;
    for s = 1:numel(models)
        p = lift(models{s}.net,s0); ss = s0; ub = zeros(r,H); ua = zeros(r,H);
        for h = 1:H
            p = models{s}.K*p; ub(:,h) = p(1:r);
            z = models{s}.K*lift(models{s}.net,ss); ss = z(1:n); ua(:,h) = ss(1:r);
        end
        UB = UB+ub/numel(models); UA = UA+ua/numel(models);
    end
    pd = [s0; 1]; ud = zeros(r,H); for h = 1:H, pd = Kd*pd; ud(:,h) = pd(1:r); end
    Bk = m0+bs.*UB; Ba = m0+bs.*UA; Bd = m0+bs.*ud;
    eBr = refitField(Bk,B_new,A_new,Q_new,o,H,w,P);                    % B + refit (the Code 19 refit rule)
    mN = snapshotMetrics19(step19,m0,bs,A_new,B_new,Q_new,o,H,w,P);
    fe(:,q) = [fieldErr(P,Bk,QR); fieldErr(P,Ba,QR); eBr; fieldErr(P,Bd,QR); mN(3); norm(repmat(Q_new(:,o),1,H)-QR,'fro')/norm(QR,'fro')];
    for jh = 1:numel(horizons)
        hh = 1:horizons(jh); Qh = QR(:,hh);
        curve(jh,:) = curve(jh,:)+[fieldErr(P,Bk(:,hh),Qh), fieldErr(P,Ba(:,hh),Qh), NaN, fieldErr(P,Bd(:,hh),Qh), NaN, norm(repmat(Q_new(:,o),1,numel(hh))-Qh,'fro')/norm(Qh,'fro')]/no;
    end
end
pers = fe(end,:); wins = sum(fe < pers,2); wins(end) = NaN;
c1 = mean(fe(1,:)) < mean(pers); c2 = wins(1) >= 6;
test_table = table(names,mean(fe,2),wins,'VariableNames',{'method','mean_relative_field_error','origins_beating_persistence'});
primary_table = table(mean(fe(1,:)),mean(pers),wins(1),c1,c2,c1 && c2,'VariableNames',{'koopman_B','persistence','wins','mean_below','at_least_6_of_8','confirmed'});
horizon_table = addvars(array2table(curve(:,[1 2 4 6]),'VariableNames',{'koopman_B','relifted_A','delay_DMD_const','persistence'}),horizons(:),'Before',1,'NewVariableNames','steps');
origin_table = array2table([times fe'],'VariableNames',[{'origin_time'},cellstr("m"+(1:numel(names)))]);
disp(primary_table); disp(test_table); disp(horizon_table); disp(origin_table);
save(fullfile(out,'kinematic_irrational_long_20_koopman_results.mat'),'cfg','primary_table','test_table','horizon_table','origin_table','first_observed','-v7');
writetable(test_table,fullfile(out,'test_table.csv')); writetable(horizon_table,fullfile(out,'horizon_table.csv'));
fprintf('Code 20 finished. Results in %s\n',out);

% =============================================================== Koopman model
function M = trainK(Xs,Ys,n,cfg,seed)
rng(seed); layers = featureInputLayer(n,Normalization="none");
for wd = cfg.hidden, layers = [layers; fullyConnectedLayer(wd); geluLayer]; end %#ok<AGROW>
layers = [layers; fullyConnectedLayer(cfg.nfeat)];
net = dlupdate(@double,dlnetwork(layers)); avg = []; avgsq = []; X = dlarray(Xs,"CB"); Y = dlarray(Ys,"CB");
for it = 1:cfg.iterations
    lr = oneCycle(it,cfg.iterations,cfg.lr_max); [loss,g] = dlfeval(@kLoss,net,X,Y,n,cfg); [net,avg,avgsq] = adamupdate(net,g,avg,avgsq,it,lr);
    if mod(it,1000) == 0, fprintf('  seed %d iteration %d loss %.4g\n',seed,it,double(extractdata(loss))); end
end
PX = lift(net,Xs); PY = lift(net,Ys); M.net = net; M.K = PY*pinv(PX);
end

function [loss,g] = kLoss(net,X,Y,n,cfg)
FX = stripdims(forward(net,X)); FY = stripdims(forward(net,Y)); X = stripdims(X); Y = stripdims(Y);
PX = [X; FX]; PY = [Y; FY]; K = PY*pinv(PX); Pr = K*PX;
e1 = sqrt(sum((Y-Pr(1:n,:)).^2,1))./(sqrt(sum(Y.^2,1))+1e-6);
e2 = sqrt(sum((FY-Pr(n+1:end,:)).^2,1))./(sqrt(sum(FY.^2,1))+1e-6);
loss = mean(e1)+cfg.lambda*mean(e2);
for q = 1:height(net.Learnables)
    if strcmp(net.Learnables.Parameter{q},'Weights'), loss = loss+0.5*cfg.wd*sum(net.Learnables.Value{q}.^2,'all'); end
end
g = dlgradient(loss,net.Learnables);
end

function lr = oneCycle(it,total,lmax)
w = round(0.3*total);
if it <= w, lr = lmax*(0.04+0.96*it/w); else, lr = max(lmax*0.5*(1+cos(pi*(it-w)/(total-w))),1e-6); end
end

function P = lift(net,X), P = [X; double(extractdata(forward(net,dlarray(X,"CB"))))]; end

function e = fieldErr(P,B,QR)
if all(isfinite(B),'all'), e = norm(P*B-QR,'fro')/norm(QR,'fro'); else, e = Inf; end
end

function e = refitField(Bk,B,A,Q,o,H,w,P)
% Append each forecast snapshot, refit the 2x2 window operator, advance the state with the refit operators (as Code 19).
idx = o-w; R = A(:,idx+1:idx+H); QR = Q(:,o+1:o+H); Bfull = B(:,1:o); Fd = zeros(4,H);
for h = 1:H, Bfull(:,o+h) = Bk(:,h); k = idx+h; Mx = Bfull(:,k+1:k+w)/Bfull(:,k:k+w-1); Fd(:,h) = Mx(:); end
m = metrics18(Fd,advance18(Fd,B(:,o)),R,QR,P); e = m(3);
end

% =============================================================== helpers (Code 19)
function [m,curves] = snapshotMetrics19(step,m0,bs,A,B,Q,origins,H,w,P,horizons)
% Predict snapshots with the NN (fed its own predictions), refit the window
% operator from each predicted snapshot, advance the state with those operators.
if nargin < 11, horizons = H; end
no = numel(origins); m = zeros(no,3); curves = zeros(numel(horizons),3);
for q = 1:no
    o = origins(q); idx = o-w; R = A(:,idx+1:idx+H); QR = Q(:,o+1:o+H);
    u1 = (B(:,o)-m0)./bs; u0 = (B(:,o-1)-m0)./bs; Bfull = B(:,1:o); Fd = zeros(4,H);
    for h = 1:H
        u2 = step(u1,u0); u0 = u1; u1 = u2; Bfull(:,o+h) = m0+bs.*u1;
        k = idx+h; Mx = Bfull(:,k+1:k+w)/Bfull(:,k:k+w-1); Fd(:,h) = Mx(:);
    end
    m(q,:) = metrics18(Fd,advance18(Fd,B(:,o)),R,QR,P);
    for jh = 1:numel(horizons)
        hh = horizons(jh); Fo = Fd(:,1:hh);
        curves(jh,:) = curves(jh,:)+metrics18(Fo,advance18(Fo,B(:,o)),R(:,1:hh),QR(:,1:hh),P)/no;
    end
end
end

function v = ensembleOut19(nets,x)
v = 0; dx = dlarray(x,"CB");
for s = 1:numel(nets), v = v+double(extractdata(forward(nets{s},dx))); end
v = v/numel(nets);
end

function [t,ticks,A,B,Q,origins] = makeData18(flow,P,origin_times,H,context,w,dt)
o_ticks = round(origin_times/dt); assert(all(abs(o_ticks*dt-origin_times) < 1e-9));
ticks = (min(o_ticks)-context):(max(o_ticks)+H); t = ticks*dt;
c1 = flow.A1*(cos(flow.omega1*t)+flow.phi1); c2 = flow.A2*(cos(flow.omega2*t)+flow.phi2);
Q = flow.g1*c1+flow.g2*c2; B = P'*Q;
n = numel(t)-w; A = zeros(4,n);
for k = 1:n
    X = B(:,k:k+w-1); Y = B(:,k+1:k+w);
    [U,S,V] = svd(X,'econ'); Al = U'*Y*V/S; M = U*Al*U'; A(:,k) = M(:);
end
origins = (o_ticks-ticks(1)+1)';
end

function b = advance18(Fo,b0)
b = zeros(2,size(Fo,2)); s = b0;
for k = 1:size(Fo,2), s = reshape(Fo(:,k),2,2)*s; b(:,k) = s; end
end

function m = metrics18(Fo,b,R,QR,P)
m = [Inf Inf Inf];
if all(isfinite(Fo(:)))
    m(1) = sqrt(mean((Fo-R).^2,'all')); total = 0;
    for h = 1:size(R,2)
        a = eig(reshape(Fo(:,h),2,2)); c = eig(reshape(R(:,h),2,2));
        total = total+min(sum(abs(a-c).^2),sum(abs(a-flipud(c)).^2));
    end
    m(2) = sqrt(total/(2*size(R,2)));
end
if all(isfinite(b(:))), m(3) = norm(P*b-QR,'fro')/norm(QR,'fro'); end
end

function S = readMat18(file,varargin)
temporary = [tempname '.mat']; [ok,message] = copyfile(file,temporary); assert(ok,message);
cleanup = onCleanup(@() delete(temporary));
info = whos('-file',temporary); keep = intersect(varargin,{info.name},'stable');
missing = setdiff(varargin,keep); assert(isempty(missing),'Missing in %s: %s',file,strjoin(missing,', '));
S = load(temporary,keep{:});
end
