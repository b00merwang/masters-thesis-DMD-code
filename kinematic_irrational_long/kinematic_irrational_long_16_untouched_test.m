% Code 16: untouched test of every irrational-flow forecaster.
% Follows PROTOCOL_16_fresh_test.md, committed (35353bc) before any test data
% existed. Nothing is refitted, retrained or selected here. The test runs
% once; every result is reported.
%
% Before scoring, the NN forecasting path is checked by reproducing Code 10's
% saved NN metrics at Code 10's previously explored origins.
clc;
here = fileparts(mfilename('fullpath'));
F = readMat16(fullfile(here,'kinematic_irrational_long_10_frozen_models.mat'), ...
    'models','scales','flow','P','p','w','dt','training_names');
D = readMat16(fullfile(here,'kinematic_irrational_long_02_dmd_results.mat'), ...
    'A_train','B','n_fitting_operators','last_fit_snapshot','spatial_modes');
C10 = readMat16(fullfile(here,'kinematic_irrational_long_10_fresh_test_results.mat'), ...
    'ensemble_metrics','seed_metrics','start_time');
H12 = readMat16(fullfile(here,'hankel_12','kinematic_irrational_long_12_operator_hankel_results.mat'),'selected');
L13 = readMat16(fullfile(here,'lando_13','kinematic_irrational_long_13_operator_lando_results.mat'),'selected');
L15 = readMat16(fullfile(here,'lando_15','kinematic_irrational_long_15_lando_changes_results.mat'),'selected');
E8 = readMat16(fullfile(here,'kinematic_irrational_long_08_recursive_training_results.mat'),'scales');

cfg.protocol_file = 'PROTOCOL_16_fresh_test.md';
cfg.protocol_commit = '35353bc';
cfg.origin_times = [20;22;24;26];
cfg.steps = 59;
cfg.context = 29;                          % snapshots needed before an origin
cfg.horizons = [1 5 10 20 35 59];
cfg.code10_last_time = 17.68;
cfg.training_performed = false; cfg.selection_performed = false;
assert(isfile(fullfile(here,cfg.protocol_file)),'The protocol file must be beside this script.');

scales = F.scales; P = F.P; p = F.p; w = F.w; dt = F.dt; flow = F.flow;
assert(p == 25 && w == 5 && abs(dt-0.02) < 1e-12);
assert(isequaln(P,D.spatial_modes),'Basis mismatch.');
assert(isequaln(scales.mu,E8.scales.mu) && isequaln(scales.sigma,E8.scales.sigma) ...
    && isequaln(scales.delta,E8.scales.delta),'NN and LANDO scales differ.');
nf = D.n_fitting_operators; Abar = mean(D.A_train(:,1:nf),2);
state_model = fitStateDelay16(D.B(:,1:D.last_fit_snapshot),5);
out = fullfile(here,'test_16'); if ~isfolder(out), mkdir(out); end

% ---------------- integrity check: reproduce Code 10 NN metrics exactly
[~,~,Aold,Bold,Qold,oold] = makeData16(flow,P,C10.start_time(:),cfg.steps,cfg.context,w,dt);
code10_difference = 0;
for c = 1:2
    [EA,EB] = nnForecast16(F.models(:,c),Aold,Bold,oold,cfg.steps,p,w,scales);
    for q = 1:numel(oold)
        o = oold(q); m = metrics16(EA(:,:,q),EB(:,:,q),Aold(:,o-w+1:o-w+cfg.steps), ...
            Qold(:,o+1:o+cfg.steps),P);
        code10_difference = max(code10_difference,max(abs(m-squeeze(C10.ensemble_metrics(q,:,c)))));
    end
end
fprintf('Code 10 NN ensemble metrics reproduced to %.2e.\n',code10_difference);
assert(code10_difference < 1e-10,'The NN forecasting path does not reproduce Code 10.');

% ---------------------------------------------------- untouched test data
[t_new,ticks,A_new,B_new,Q_new,origins] = makeData16(flow,P,cfg.origin_times,cfg.steps,cfg.context,w,dt);
H = cfg.steps; no = numel(origins);
first_observed = t_new(origins(1)-cfg.context);
assert(first_observed > cfg.code10_last_time+1e-9,'Test data overlaps earlier data.');
targets = origins(:)+(1:H); assert(numel(unique(targets(:))) == H*no,'Scored intervals overlap.');
fprintf('Untouched data: t = %.2f to %.2f; origins %s.\n',first_observed,t_new(end),mat2str(cfg.origin_times'));
Z_new = (A_new-scales.mu)./scales.sigma;

% ------------------------------------------------------------- forecasts
names = ["Frozen sliding-window DMD";"Fitting-mean operator";"One-step NN: mean of 5 seeds"; ...
    "One-step NN: ensemble";"Recursive-5 NN: mean of 5 seeds";"Recursive-5 NN: ensemble"; ...
    "Hankel-DMD, rank 2";"LANDO (Code 13)";"LANDO on changes (Code 15)";"Feedback DMD"; ...
    "Actual future operators (diagnostic)";"State-Hankel-derived operators (diagnostic)"];
nm = numel(names); metric = NaN(nm,3,no); curves = NaN(nm,numel(cfg.horizons),3);
allA = cell(nm,no);
for q = 1:no
    o = origins(q); idx = o-w; R = A_new(:,idx+1:idx+H);
    allA{1,q} = repmat(A_new(:,idx),1,H);
    allA{2,q} = repmat(Abar,1,H);
    allA{7,q} = hankelRollout16(H12.selected,A_new(:,idx-p+1:idx),H);
    allA{8,q} = landoRollout16(L13.selected,Z_new(:,idx-p+1:idx),H,scales,false);
    allA{9,q} = landoRollout16(L15.selected,Z_new(:,idx-p+1:idx),H,scales,true);
    allA{10,q} = feedback16(B_new(:,1:o),w,H);
    allA{11,q} = R;
    path = stateForecast16(state_model,B_new(:,o-4:o),H); Bfull = [B_new(:,1:o),path];
    Fd = zeros(4,H);
    for h = 1:H, k = idx+h; X = Bfull(:,k:k+w-1); Y = Bfull(:,k+1:k+w); M = Y/X; Fd(:,h) = M(:); end
    allA{12,q} = Fd;
end
seed_metrics = NaN(5,3,2,no);
for c = 1:2
    for j = 1:5
        [SA,SB] = nnForecast16(F.models(j,c),A_new,B_new,origins,H,p,w,scales);
        for q = 1:no
            o = origins(q); idx = o-w;
            seed_metrics(j,:,c,q) = metrics16(SA(:,:,q),SB(:,:,q),A_new(:,idx+1:idx+H),Q_new(:,o+1:o+H),P);
        end
    end
    [EA,~] = nnForecast16(F.models(:,c),A_new,B_new,origins,H,p,w,scales);
    for q = 1:no, allA{2+2*c,q} = EA(:,:,q); end
end
for k = [1 2 4 6 7 8 9 10 11 12]
    for q = 1:no
        o = origins(q); idx = o-w; Fk = allA{k,q};
        metric(k,:,q) = metrics16(Fk,advance16(Fk,B_new(:,o)),A_new(:,idx+1:idx+H),Q_new(:,o+1:o+H),P);
    end
end
for c = 1:2, metric(1+2*c,:,:) = mean(seed_metrics(:,:,c,:),1); end
persistence = zeros(no,1); state_field = zeros(no,1);
for q = 1:no
    o = origins(q); Rq = Q_new(:,o+1:o+H);
    persistence(q) = norm(repmat(Q_new(:,o),1,H)-Rq,'fro')/norm(Rq,'fro');
    path = stateForecast16(state_model,B_new(:,o-4:o),H);
    state_field(q) = norm(P*path-Rq,'fro')/norm(Rq,'fro');
end

% Cumulative horizons, averaged over origins (seed-mean rows use seed means).
for k = 1:nm
    for j = 1:numel(cfg.horizons)
        h = cfg.horizons(j); v = zeros(1,3);
        for q = 1:no
            o = origins(q); idx = o-w;
            if any(k == [3 5])
                c = (k-1)/2; s = zeros(1,3);
                for jj = 1:5
                    [SA,SB] = nnForecast16(F.models(jj,c),A_new,B_new,o,h,p,w,scales);
                    s = s+metrics16(SA,SB,A_new(:,idx+1:idx+h),Q_new(:,o+1:o+h),P)/5;
                end
                v = v+s/no;
            else
                Fk = allA{k,q}(:,1:h);
                v = v+metrics16(Fk,advance16(Fk,B_new(:,o)),A_new(:,idx+1:idx+h),Q_new(:,o+1:o+h),P)/no;
            end
        end
        curves(k,j,:) = v;
    end
end

% ---------------------------------------------------------------- tables
mean_metric = mean(metric,3);
wins = sum(squeeze(metric(:,3,:)) < persistence',2);
summary_table = table([names;"Field persistence";"Delay-5 state forecast (state reference)"], ...
    [mean_metric(:,1);NaN;NaN],[mean_metric(:,2);NaN;NaN], ...
    [mean_metric(:,3);mean(persistence);mean(state_field)], ...
    [wins;NaN;sum(state_field < persistence)], ...
    'VariableNames',{'method','operator_RMSE','spectrum_RMSE','relative_field_error','origins_beating_persistence'});
rows = []; rn = strings(0,1);
for k = 1:nm
    for q = 1:no
        rows(end+1,:) = [cfg.origin_times(q) squeeze(metric(k,:,q))]; rn(end+1,1) = names(k); %#ok<AGROW>
    end
end
for q = 1:no
    rows(end+1,:) = [cfg.origin_times(q) NaN NaN persistence(q)]; rn(end+1,1) = "Field persistence"; %#ok<AGROW>
end
origin_table = table(rn,rows(:,1),rows(:,2),rows(:,3),rows(:,4),'VariableNames', ...
    {'method','origin_time','operator_RMSE','spectrum_RMSE','relative_field_error'});
hn = repelem(names,numel(cfg.horizons)); hs = repmat(cfg.horizons(:),nm,1);
cv = reshape(permute(curves,[2 1 3]),[],3);
horizon_table = table(hn,hs,cv(:,1),cv(:,2),cv(:,3),'VariableNames', ...
    {'method','steps','operator_RMSE','spectrum_RMSE','relative_field_error'});

% ---------------------------------------------------------- verification
future = 0;
for q = 1:no
    o = origins(q); idx = o-w;
    Aalt = A_new; Aalt(:,idx+1:end) = Aalt(:,idx+1:end)+123; Zalt = (Aalt-scales.mu)./scales.sigma;
    Balt = B_new; Balt(:,o+1:end) = Balt(:,o+1:end)+123;
    future = max([future, norm(hankelRollout16(H12.selected,Aalt(:,idx-p+1:idx),H)-allA{7,q},'fro'), ...
        norm(landoRollout16(L13.selected,Zalt(:,idx-p+1:idx),H,scales,false)-allA{8,q},'fro'), ...
        norm(feedback16(Balt(:,1:o),w,H)-allA{10,q},'fro')]);
    % Compare like with like: single-origin forecasts with and without
    % altered future data. Batched and single-origin NN forecasts can differ
    % by rounding only; that difference is reported separately.
    [EA1,~] = nnForecast16(F.models(:,2),A_new,B_new,o,H,p,w,scales);
    [EA2,~] = nnForecast16(F.models(:,2),Aalt,Balt,o,H,p,w,scales);
    future = max(future,norm(EA2(:,:,1)-EA1(:,:,1),'fro'));
    batch_difference(q) = norm(EA1(:,:,1)-allA{6,q},'fro')/norm(allA{6,q},'fro'); %#ok<SAGROW>
end
verification_table = table(code10_difference,future,max(batch_difference),first_observed, ...
    numel(unique(targets(:))),'VariableNames',{'code10_nn_reproduction', ...
    'future_input_difference','nn_batch_vs_single_relative','first_observed_time','n_unique_targets'});
assert(max(batch_difference) < 1e-10,'Batched and single-origin NN forecasts disagree.');
assert(future == 0);

save(fullfile(out,'kinematic_irrational_long_16_untouched_test_results.mat'),'cfg','names', ...
    'metric','seed_metrics','persistence','state_field','summary_table','origin_table', ...
    'horizon_table','verification_table','t_new','ticks','allA','-v7');
for n = {'summary_table','origin_table','horizon_table','verification_table'}
    writetable(eval(n{1}),fullfile(out,[n{1} '.csv']));
end
disp(summary_table); disp(verification_table);
disp(horizon_table(ismember(horizon_table.steps,[20 59]),:));
fprintf('Untouched test complete. Results in %s\n',out);

% =============================================================== helpers
function [t,ticks,A,B,Q,origins] = makeData16(flow,P,origin_times,H,context,w,dt)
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

function [ops,states] = nnForecast16(models,A,B,origins,H,p,w,scales)
n = numel(origins); history = zeros(4*p,n); state = zeros(2,n);
for q = 1:n
    idx = origins(q)-w; Zh = (A(:,idx-p+1:idx)-scales.mu)./scales.sigma;
    history(:,q) = Zh(:); state(:,q) = B(:,origins(q));
end
ops = NaN(4,H,n); states = NaN(2,H,n);
for h = 1:H
    vals = zeros(4,n,numel(models)); dlH = dlarray(history,"CB");
    for j = 1:numel(models)
        vals(:,:,j) = double(extractdata(nextNormalized16(models{j},dlH,scales.delta)));
    end
    nz = mean(vals,3); Am = scales.mu+scales.sigma.*nz;
    state = [Am(1,:).*state(1,:)+Am(3,:).*state(2,:); Am(2,:).*state(1,:)+Am(4,:).*state(2,:)];
    ops(:,h,:) = reshape(Am,4,1,n); states(:,h,:) = reshape(state,2,1,n);
    history = [history(5:end,:);nz];
end
end

function next_Z = nextNormalized16(net,history,delta)
p = size(history,1)/4;
changes = (history(5:end,:)-history(1:end-4,:))./dlarray(repmat(delta,p-1,1),"CB");
next_Z = history(end-3:end,:)+dlarray(delta,"CB").*forward(net,[history(end-3:end,:);changes]);
end

function Fo = hankelRollout16(M,Ahist,H)
z = M.U'*Ahist(:); Fo = zeros(4,H);
for k = 1:H, z = M.K*z; full = M.U*z; Fo(:,k) = full(end-3:end); end
end

function Fo = landoRollout16(M,Zhist,H,scales,changes)
h = Zhist(:); Fo = zeros(4,H);
for k = 1:H
    y = M.W*kernel16(M.sXdic,M.xScl.*h,M.config);
    if changes, z = h(end-3:end)+scales.delta.*y; else, z = y; end
    Fo(:,k) = scales.mu+scales.sigma.*z; h = [h(5:end);z];
    if any(~isfinite(z)), Fo(:,k:end) = NaN; return; end
end
end

function K = kernel16(X1,X2,c)
switch c.family
    case "gaussian", K = exp(-max(sum(X1.^2,1)'+sum(X2.^2,1)-2*(X1'*X2),0)/(2*c.parameter^2));
    case "quadratic", G = X1'*X2; K = 1+G+c.parameter*G.^2;
    case "linear", K = X1'*X2;
end
end

function Fo = feedback16(Bobs,w,H)
states = Bobs; Fo = zeros(4,H);
for h = 1:H
    n = size(states,2); X = states(:,n-w:n-1); Y = states(:,n-w+1:n);
    Ak = Y/X; Fo(:,h) = Ak(:); states(:,n+1) = Ak*states(:,n);
end
end

function M = fitStateDelay16(B,d)
r = size(B,1); ends = 30:size(B,2)-1; index = (0:d-1)'+(ends-d+1);
X = reshape(B(:,index(:)),r*d,[]); Y = reshape(B(:,index(:)+1),r*d,[]);
[U,S,V] = svd(X,'econ'); s = diag(S); keep = sum(s > 1e-10*s(1));
M.U = U(:,1:keep); M.K = (M.U'*Y*V(:,1:keep))/S(1:keep,1:keep); M.r = r; M.rank = keep;
end

function path = stateForecast16(M,history,H)
z = M.U'*history(:); path = zeros(M.r,H);
for h = 1:H, z = M.K*z; full = M.U*z; path(:,h) = full(end-M.r+1:end); end
end

function b = advance16(Fo,b0)
b = zeros(2,size(Fo,2)); s = b0;
for k = 1:size(Fo,2), s = reshape(Fo(:,k),2,2)*s; b(:,k) = s; end
end

function m = metrics16(Fo,b,R,QR,P)
m = [Inf Inf Inf];
if all(isfinite(Fo(:)))
    m(1) = sqrt(mean((Fo-R).^2,'all'));
    total = 0;
    for h = 1:size(R,2)
        a = eig(reshape(Fo(:,h),2,2)); c = eig(reshape(R(:,h),2,2));
        total = total+min(sum(abs(a-c).^2),sum(abs(a-flipud(c)).^2));
    end
    m(2) = sqrt(total/(2*size(R,2)));
end
if all(isfinite(b(:))), m(3) = norm(P*b-QR,'fro')/norm(QR,'fro'); end
end

function S = readMat16(file,varargin)
temporary = [tempname '.mat']; [ok,message] = copyfile(file,temporary); assert(ok,message);
cleanup = onCleanup(@() delete(temporary));
info = whos('-file',temporary); keep = intersect(varargin,{info.name},'stable');
S = load(temporary,keep{:});
end
