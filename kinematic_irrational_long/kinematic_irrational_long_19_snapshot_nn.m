% Code 19: snapshot NN + exact refit on the irrational flow.
% Follows PROTOCOL_19_snapshot_nn.md, committed before this script was run
% and before its test data existed. Same snapshot model as Kolmogorov Code 73
% (input [u_t; u_{t-1}], width 256, 50 L-BFGS iterations, five seeds), trained
% on the fitting snapshots only. Run once.
clc; close all;
here = fileparts(mfilename('fullpath'));
out = fullfile(here,'snapshot_19'); if ~isfolder(out), mkdir(out); end
cfg.protocol_file = 'PROTOCOL_19_snapshot_nn.md';
assert(isfile(fullfile(here,cfg.protocol_file)),'The protocol file must be beside this script.');

D = readMat18(fullfile(here,'kinematic_irrational_long_02_dmd_results.mat'), ...
    'A_train','spatial_modes','B','w','history_length','n_fitting_operators','last_fit_snapshot');
E8 = readMat18(fullfile(here,'kinematic_irrational_long_08_recursive_training_results.mat'),'scales');
F = readMat18(fullfile(here,'kinematic_irrational_long_10_frozen_models.mat'),'models','flow','P','dt');
M = readMat18(fullfile(here,'state_17','kinematic_irrational_long_17_state_models.mat'),'models','completed','b_scale');
R18 = readMat18(fullfile(here,'confirm_18','kinematic_irrational_long_18_confirmatory_results.mat'),'metric','pers','names');
assert(all(M.completed(:)));
scales = E8.scales; w = D.w; p = D.history_length; P = D.spatial_modes; dt = F.dt; flow = F.flow;
models = M.models; b_scale = M.b_scale; names = R18.names; nm = numel(names);
nf = D.n_fitting_operators; Abar = mean(D.A_train(:,1:nf),2); lfs = D.last_fit_snapshot;
state_model = fitStateDelay18(D.B(:,1:lfs),5);
H = 59; context = 29; horizons = [1 5 10 20 35 59];

% ------------------------------------------------ snapshot NN (fitting data only)
cfg.width = 256; cfg.iterations = 50; cfg.seeds = 1:5; cfg.l2 = 1e-6;
Bf = D.B(:,1:lfs); m0 = mean(Bf,2); bs = std(Bf,0,2); U = (Bf-m0)./bs; r = size(U,1);
X0 = U(:,1:end-2); X1 = U(:,2:end-1); Y = U(:,3:end);
dX = dlarray([X1;X0],"CB"); dY = dlarray(Y-X1,"CB"); nets = cell(numel(cfg.seeds),1);
for s = 1:numel(cfg.seeds)
    rng(cfg.seeds(s));
    layers = [featureInputLayer(2*r,Normalization="none"); fullyConnectedLayer(cfg.width); tanhLayer
        fullyConnectedLayer(r,WeightsInitializer="zeros",BiasInitializer="zeros")];
    net = dlupdate(@double,dlnetwork(layers)); st = lbfgsState(HistorySize=20);
    lossf = @(model) dlfeval(@stepLoss19,model,dX,dY,cfg.l2);
    for it = 1:cfg.iterations
        [net,st] = lbfgsupdate(net,lossf,st,LineSearchMethod="strong-wolfe",MaxNumLineSearchIterations=40,NumLossFunctionOutputs=2);
        if string(st.LineSearchStatus) == "failed", break; end
    end
    nets{s} = net; fprintf('Seed %d trained (%d iterations, loss %.3g)\n',cfg.seeds(s),it,double(extractdata(st.Loss)));
end
step = @(u1,u0) u1+ensembleOut19(nets,[u1;u0]);
save(fullfile(out,'kinematic_irrational_long_19_snapshot_models.mat'),'nets','m0','bs','cfg','-v7');

% ------------------------------------------------ integrity check (Code 18 data)
old_times = (40:2:54)';
[~,~,Ao,Bo,Qo,oo] = makeData18(flow,P,old_times,H,context,w,dt);
[mo,po,~,~] = evaluate18(models,F.models(:,2),Ao,Bo,Qo,oo,H,horizons,p,w,scales,b_scale,P,Abar,state_model,nm);
ok = isfinite(R18.metric); check = max(abs(mo(ok)-R18.metric(ok))./max(1,abs(R18.metric(ok))));
check = max([check, max(abs(po-R18.pers))]);
fprintf('Code 18 metrics reproduced to %.2e (relative).\n',check); assert(check < 1e-10,'Code 18 results are not reproduced.');
snap_old = snapshotMetrics19(step,m0,bs,Ao,Bo,Qo,oo,H,w,P);

% ------------------------------------------------ fresh test (run once)
times = (60:2:74)';
[t_new,~,A_new,B_new,Q_new,o_new] = makeData18(flow,P,times,H,context,w,dt);
first_observed = t_new(o_new(1)-context);
assert(first_observed > 54+H*dt+1e-9,'Test data overlaps Code 18 data.');
fprintf('Fresh data: t = %.2f to %.2f; origins %s.\n',first_observed,t_new(end),mat2str(times'));
[metric,pers,~,~] = evaluate18(models,F.models(:,2),A_new,B_new,Q_new,o_new,H,horizons,p,w,scales,b_scale,P,Abar,state_model,nm);
[snap,snap_curves] = snapshotMetrics19(step,m0,bs,A_new,B_new,Q_new,o_new,H,w,P,horizons);

fe = snap(:,3); wins = sum(fe < pers);
c1 = mean(fe) < mean(pers); c2 = wins >= 6;
primary_table = table(mean(fe),mean(pers),wins,numel(times),c1,c2,c1 && c2,'VariableNames', ...
    {'snapshot_nn_field_error','persistence_field_error','origins_beating_persistence','n_origins', ...
    'mean_below_persistence','at_least_6_of_8','confirmed'});
test_table = summaryTable18(names,metric,pers,times);
snap_row = table("Snapshot NN + refit (Code 19)",mean(snap(:,1)),mean(snap(:,2)),mean(fe),wins, ...
    sum(fe < squeeze(metric(6,3,:))),'VariableNames',test_table.Properties.VariableNames);
test_table = [snap_row; test_table];
old_table = table(old_times,snap_old(:,3),squeeze(R18.metric(2,3,:)),R18.pers,'VariableNames', ...
    {'origin_time','snapshot_nn','state_input_nn_ensemble','persistence'});
origin_table = table(times,fe,squeeze(metric(2,3,:)),squeeze(metric(8,3,:)),pers,'VariableNames', ...
    {'origin_time','snapshot_nn','state_input_nn_ensemble','delay5_refit_reference','persistence'});
horizon_table = table(horizons(:),snap_curves(:,3),'VariableNames',{'steps','snapshot_nn_field_error'});

disp('Primary criterion (fresh origins t = 60-74):'); disp(primary_table);
disp(test_table); disp(origin_table); disp(horizon_table);
disp('Previously examined origins (Code 18, t = 40-54), reported separately:'); disp(old_table);
save(fullfile(out,'kinematic_irrational_long_19_snapshot_results.mat'),'cfg','primary_table','test_table', ...
    'origin_table','old_table','horizon_table','check','first_observed','-v7');
for n = {'primary_table','test_table','origin_table','old_table','horizon_table'}
    writetable(eval(n{1}),fullfile(out,[n{1} '.csv']));
end
fprintf('Code 19 finished. Results in %s\n',out);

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

function [loss,gradients] = stepLoss19(net,X,Y,l2)
loss = mean((forward(net,X)-Y).^2,'all');
for k = 1:height(net.Learnables)
    if strcmp(net.Learnables.Parameter{k},'Weights'), loss = loss+0.5*l2*sum(net.Learnables.Value{k}.^2,'all'); end
end
gradients = dlgradient(loss,net.Learnables);
end

% =============================================================== helpers
function f = features18(Zk,Bwin,b_scale)
f = [Zk; reshape(Bwin./b_scale,[],1)];
end

function next_Z = nextZ18(net,input,delta)
next_Z = input(1:4,:)+dlarray(delta,"CB").*forward(net,input);
end

function states = applyOperators18(A,previous)
states = [A(1,:).*previous(1,:)+A(3,:).*previous(2,:); A(2,:).*previous(1,:)+A(4,:).*previous(2,:)];
end

function [loss,gradients] = recursiveLoss18(net,input,Y,state,BY,scales,b_scale,R,l2)
mu = dlarray(scales.mu,"CB"); sigma = dlarray(scales.sigma,"CB"); delta = dlarray(scales.delta,"CB");
bs = dlarray(b_scale,"CB"); loss = 0;
for h = 1:R
    next_Z = nextZ18(net,input,scales.delta);
    operator_loss = mean(((next_Z-Y((h-1)*4+1:h*4,:))./delta).^2,'all');
    state = applyOperators18(mu+sigma.*next_Z,state);
    field_loss = mean((state-BY((h-1)*2+1:h*2,:)).^2,'all')/scales.field;
    loss = loss+(operator_loss+field_loss)/R;
    % Feed the predicted operator and predicted state back.
    input = [next_Z; input(7:end,:); state./bs];
end
for k = 1:height(net.Learnables)
    if strcmp(net.Learnables.Parameter{k},'Weights')
        loss = loss+0.5*l2*sum(net.Learnables.Value{k}.^2,'all');
    end
end
gradients = dlgradient(loss,net.Learnables);
end

function [operators,states] = forecast18(models,input,state,H,scales,b_scale)
n = size(input,2); operators = NaN(4,H,n); states = NaN(2,H,n);
for h = 1:H
    vals = zeros(4,n,numel(models)); dlI = dlarray(input,"CB");
    for j = 1:numel(models)
        vals(:,:,j) = double(extractdata(nextZ18(models{j},dlI,scales.delta)));
    end
    nz = mean(vals,3); Am = scales.mu+scales.sigma.*nz;
    state = applyOperators18(Am,state);
    operators(:,h,:) = reshape(Am,4,1,n); states(:,h,:) = reshape(state,2,1,n);
    input = [nz; input(7:end,:); state./b_scale];
end
end

function states = advanceStates18(operators,state)
H = size(operators,2); n = size(operators,3); states = zeros(2,H,n);
for h = 1:H
    state = applyOperators18(reshape(operators(:,h,:),4,n),state); states(:,h,:) = reshape(state,2,1,n);
end
end

function [score,field_error] = validationScore18(operators,states,V,scales)
if any(~isfinite(operators(:))) || any(~isfinite(states(:))), score = Inf; field_error = Inf; return; end
n = size(operators,3); scores = zeros(n,1); fields = zeros(n,1);
for q = 1:n
    d = (operators(:,:,q)-V.A(:,:,q))./(scales.sigma.*scales.delta);
    scores(q) = mean(d.^2,'all')+mean((states(:,:,q)-V.B(:,:,q)).^2,'all')/scales.field;
    fields(q) = norm(V.P*states(:,:,q)-V.Q(:,:,q),'fro')/norm(V.Q(:,:,q),'fro');
end
score = mean(scores); field_error = mean(fields);
end

function m = measureForecast18(operators,states,V)
values = zeros(size(operators,3),3);
for q = 1:size(operators,3)
    values(q,:) = metrics18(operators(:,:,q),states(:,:,q),V.A(:,:,q),V.Q(:,:,q),V.P);
end
m = mean(values,1);
end

function [metric,pers,curves,allA] = evaluate18(models,history_models,A,B,Q,origins,H,horizons,p,w,scales,b_scale,P,Abar,sm,nm)
no = numel(origins); metric = NaN(nm,3,no); curves = zeros(nm,numel(horizons),3); allA = cell(nm,no);
Zs = (A-scales.mu)./scales.sigma; pers = zeros(no,1);
for q = 1:no
    o = origins(q); idx = o-w; R = A(:,idx+1:idx+H); QR = Q(:,o+1:o+H);
    input = features18(Zs(:,idx),B(:,o-w:o),b_scale);
    seed_runs = cell(5,2);
    for c = 1:2
        for j = 1:5, [seed_runs{j,c},~] = forecast18(models(j,c),input,B(:,o),H,scales,b_scale); end
        [allA{2*c,q},~] = forecast18(models(:,c),input,B(:,o),H,scales,b_scale);
    end
    [allA{5,q},~] = historyNN18(history_models,A,B,o,H,p,w,scales);
    allA{6,q} = repmat(A(:,idx),1,H); allA{7,q} = repmat(Abar,1,H);
    path = stateForecast18(sm,B(:,o-4:o),H); Bfull = [B(:,1:o),path]; Fd = zeros(4,H);
    for h = 1:H, k = idx+h; M = Bfull(:,k+1:k+w)/Bfull(:,k:k+w-1); Fd(:,h) = M(:); end
    allA{8,q} = Fd; allA{9,q} = R;
    for k = [2 4:nm], metric(k,:,q) = metrics18(allA{k,q},advance18(allA{k,q},B(:,o)),R,QR,P); end
    for c = 1:2
        s = zeros(5,3);
        for j = 1:5, s(j,:) = metrics18(seed_runs{j,c},advance18(seed_runs{j,c},B(:,o)),R,QR,P); end
        metric(2*c-1,:,q) = mean(s,1);
    end
    pers(q) = norm(repmat(Q(:,o),1,H)-QR,'fro')/norm(QR,'fro');
    for jh = 1:numel(horizons)
        hh = horizons(jh);
        for k = 1:nm
            if any(k == [1 3])
                c = (k+1)/2; s = zeros(1,3);
                for j = 1:5
                    Fo = seed_runs{j,c}(:,1:hh); s = s+metrics18(Fo,advance18(Fo,B(:,o)),R(:,1:hh),QR(:,1:hh),P)/5;
                end
            else
                Fo = allA{k,q}(:,1:hh); s = metrics18(Fo,advance18(Fo,B(:,o)),R(:,1:hh),QR(:,1:hh),P);
            end
            curves(k,jh,:) = curves(k,jh,:)+reshape(s,1,1,3)/no;
        end
    end
end
end

function T = summaryTable18(names,metric,pers,times)
mm = mean(metric,3); wins = sum(squeeze(metric(:,3,:)) < pers',2);
beats_frozen = sum(squeeze(metric(:,3,:)) < squeeze(metric(6,3,:))',2);
T = table([names;"Field persistence"],[mm(:,1);NaN],[mm(:,2);NaN],[mm(:,3);mean(pers)], ...
    [wins;NaN],[beats_frozen;NaN],'VariableNames',{'method','operator_RMSE','spectrum_RMSE', ...
    'relative_field_error','origins_beating_persistence','origins_beating_frozen_field'});
T.Properties.Description = sprintf('Origins t = %s',mat2str(times'));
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

function [ops,states] = historyNN18(models,A,B,o,H,p,w,scales)
idx = o-w; Zh = (A(:,idx-p+1:idx)-scales.mu)./scales.sigma; history = Zh(:); state = B(:,o);
ops = NaN(4,H); states = NaN(2,H);
for h = 1:H
    vals = zeros(4,numel(models)); dlH = dlarray(history,"CB");
    for j = 1:numel(models)
        pp = size(history,1)/4;
        ch = (dlH(5:end,:)-dlH(1:end-4,:))./dlarray(repmat(scales.delta,pp-1,1),"CB");
        y = dlH(end-3:end,:)+dlarray(scales.delta,"CB").*forward(models{j},[dlH(end-3:end,:);ch]);
        vals(:,j) = double(extractdata(y));
    end
    nz = mean(vals,2); Am = scales.mu+scales.sigma.*nz;
    state = reshape(Am,2,2)*state; ops(:,h) = Am; states(:,h) = state;
    history = [history(5:end);nz];
end
end

function M = fitStateDelay18(B,d)
r = size(B,1); ends = 30:size(B,2)-1; index = (0:d-1)'+(ends-d+1);
X = reshape(B(:,index(:)),r*d,[]); Y = reshape(B(:,index(:)+1),r*d,[]);
[U,S,V] = svd(X,'econ'); s = diag(S); keep = sum(s > 1e-10*s(1));
M.U = U(:,1:keep); M.K = (M.U'*Y*V(:,1:keep))/S(1:keep,1:keep); M.r = r; M.rank = keep;
end

function path = stateForecast18(M,history,H)
z = M.U'*history(:); path = zeros(M.r,H);
for h = 1:H, z = M.K*z; full = M.U*z; path(:,h) = full(end-M.r+1:end); end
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

function v = scalar18(v)
if isa(v,'dlarray'), v = extractdata(v); end
v = double(v);
end

function S = readMat18(file,varargin)
temporary = [tempname '.mat']; [ok,message] = copyfile(file,temporary); assert(ok,message);
cleanup = onCleanup(@() delete(temporary));
info = whos('-file',temporary); keep = intersect(varargin,{info.name},'stable');
missing = setdiff(varargin,keep); assert(isempty(missing),'Missing in %s: %s',file,strjoin(missing,', '));
S = load(temporary,keep{:});
end
