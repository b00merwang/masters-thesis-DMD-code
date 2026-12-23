% Code 17: state-conditioned NN forecasts of the sliding-window operators.
% Follows PROTOCOL_17_state_conditioned.md, committed (e50f414) before this
% script was run and before its test data existed.
%
% The target is still the next operator. The only change from Code 8 is the
% network input: the current standardized operator plus the POD states of
% the current DMD window, instead of the 25-operator history. Predicted
% operators advance the state and predicted states are fed back.
%
% Part 1 trains (or reloads) the models and selects checkpoints on the
% Code 2 validation origins. Part 2 runs the pre-registered fresh test once.
clc; close all;
here = fileparts(mfilename('fullpath'));
out = fullfile(here,'state_17'); if ~isfolder(out), mkdir(out); end

cfg.protocol_file = 'PROTOCOL_17_state_conditioned.md';
cfg.protocol_commit = 'e50f414';
assert(isfile(fullfile(here,cfg.protocol_file)),'The protocol file must be beside this script.');

D = readMat17(fullfile(here,'kinematic_irrational_long_02_dmd_results.mat'), ...
    'A_train','B','Q','spatial_modes','t','dt','r','w','history_length', ...
    'n_fitting_operators','last_fit_snapshot','last_train_snapshot','validation_origins');
E8 = readMat17(fullfile(here,'kinematic_irrational_long_08_recursive_training_results.mat'), ...
    'scales','validation','origins','validation_summary_table','fit_origins');
F = readMat17(fullfile(here,'kinematic_irrational_long_10_frozen_models.mat'), ...
    'models','scales','flow','P','p','w','dt');
T16 = readMat17(fullfile(here,'test_16','kinematic_irrational_long_16_untouched_test_results.mat'), ...
    'metric','cfg');

assert(D.r == 2 && D.w == 5 && D.history_length == 25);
scales = E8.scales; w = D.w; p = D.history_length; dt = D.dt; P = D.spatial_modes;
assert(isequaln(P,F.P) && isequaln(scales.mu,F.scales.mu) && isequaln(scales.sigma,F.scales.sigma));
nf = D.n_fitting_operators; lfs = D.last_fit_snapshot; lts = D.last_train_snapshot;
A = D.A_train; B = D.B(:,1:lts); Q = D.Q(:,1:lts);
Z = (A-scales.mu)./scales.sigma;
assert(isequaln(scales.mu,mean(A(:,1:nf),2)),'Scales are not the fitting-operator scales.');

% State scale from fitting snapshots only.
b_scale = std(D.B(:,1:lfs),0,2);
nb = w+1;                                   % states in the current window
n_in = 4+2*nb;

% --------------------------------------------------------- Part 1: training
width = 64; seeds = (1:5)'; training_horizons = [1 5];
training_names = ["One-step";"Recursive-5"];
fitting_horizon = 5; validation_horizon = 20;
max_iterations = 600; validation_every = 10; patience = 100;
l2 = 1e-6; input_noise = 0.01;

n_sequences = nf-p-fitting_horizon+1;
X = zeros(n_in,n_sequences); Y = zeros(4*fitting_horizon,n_sequences);
B0 = zeros(2,n_sequences); BY = zeros(2*fitting_horizon,n_sequences);
fit_origins = zeros(1,n_sequences);
for k = 1:n_sequences
    origin = w+k+p-1; idx = origin-w;       % idx = k+p-1, as in Code 8
    assert(origin+fitting_horizon <= lfs);
    X(:,k) = features17(Z(:,idx),B(:,origin-w:origin),b_scale);
    targets = Z(:,idx+1:idx+fitting_horizon); Y(:,k) = targets(:);
    B0(:,k) = B(:,origin); states = B(:,origin+1:origin+fitting_horizon); BY(:,k) = states(:);
    fit_origins(k) = origin;
end
assert(isequal(fit_origins,E8.fit_origins),'Fitting sequences differ from Code 8.');

rng(100); noise = input_noise*randn(size(X));
dlX = dlarray([X,X+noise,X-noise],"CB"); dlY = dlarray(repmat(Y,1,3),"CB");
dlB0 = dlarray(repmat(B0,1,3),"CB"); dlBY = dlarray(repmat(BY,1,3),"CB");

% Validation: same origins and references as Code 8.
origins = D.validation_origins(:); assert(isequal(origins,E8.origins(:)));
V = E8.validation; no = numel(origins);
V.input = zeros(n_in,no);
for q = 1:no
    o = origins(q); V.input(:,q) = features17(Z(:,o-w),B(:,o-w:o),b_scale);
    assert(isequal(V.initial_state(:,q),B(:,o)));
end

frozen_A = repmat(reshape(A(:,origins-w),4,1,no),1,validation_horizon,1);
frozen_B = advanceStates17(frozen_A,V.initial_state);
[baseline_score,~] = validationScore17(frozen_A,frozen_B,V,scales);
frozen_metrics = measureForecast17(frozen_A,frozen_B,V);
diagnostic_metrics = measureForecast17(V.A,advanceStates17(V.A,V.initial_state),V);
pers = zeros(no,1);
for q = 1:no
    R = V.Q(:,:,q); pers(q) = norm(repmat(Q(:,origins(q)),1,validation_horizon)-R,'fro')/norm(R,'fro');
end
persistence_error = mean(pers);

model_file = fullfile(out,'kinematic_irrational_long_17_state_models.mat');
if isfile(model_file)
    M = load(model_file); assert(all(M.completed(:)),'Saved training is incomplete.');
    models = M.models; logs = M.logs; selected_iteration = M.selected_iteration;
    selected_score = M.selected_score; metrics = M.metrics;
    disp('Reloaded the trained Code 17 models; no retraining.');
else
    models = cell(5,2); logs = cell(5,2); completed = false(5,2);
    selected_iteration = zeros(5,2); selected_score = Inf(5,2); metrics = Inf(5,3,2);
    for c = 1:2
        Rh = training_horizons(c);
        for j = 1:5
            rng(seeds(j));
            layers = [featureInputLayer(n_in,Normalization="none")
                fullyConnectedLayer(width)
                tanhLayer
                fullyConnectedLayer(4,WeightsInitializer="zeros",BiasInitializer="zeros")];
            net = dlupdate(@double,dlnetwork(layers));
            best_net = net; best_score = baseline_score;
            values = [0,NaN,baseline_score,frozen_metrics(3)];
            state = lbfgsState(HistorySize=20);
            lossf = @(model) dlfeval(@recursiveLoss17,model,dlX,dlY,dlB0,dlBY,scales,b_scale,Rh,l2);
            fprintf('Training %s, seed %d...\n',training_names(c),seeds(j));
            for iteration = 1:max_iterations
                [net,state] = lbfgsupdate(net,lossf,state,LineSearchMethod="strong-wolfe", ...
                    MaxNumLineSearchIterations=40,NumLossFunctionOutputs=2);
                loss = scalar17(state.Loss); g = scalar17(state.GradientsNorm); s = scalar17(state.StepNorm);
                if any(~isfinite([loss,g,s])), disp('Nonfinite solver state; keeping the best earlier model.'); break; end
                stop = string(state.LineSearchStatus) == "failed" || g < 1e-9 || s < 1e-12;
                if iteration == 1 || mod(iteration,validation_every) == 0 || iteration == max_iterations || stop
                    [cA,cB] = forecast17({net},V.input,V.initial_state,validation_horizon,scales,b_scale);
                    [score,fe] = validationScore17(cA,cB,V,scales);
                    values(end+1,:) = [iteration,loss,score,fe]; %#ok<AGROW>
                    if isfinite(score) && score < best_score
                        best_net = net; best_score = score; selected_iteration(j,c) = iteration;
                    end
                    if iteration == 1 || mod(iteration,50) == 0
                        fprintf('  Iteration %d, score %.4g, field error %.4g\n',iteration,score,fe);
                    end
                end
                if stop, break; end
                if iteration-selected_iteration(j,c) >= patience
                    fprintf('  Stopped after %d iterations without validation improvement.\n',patience); break;
                end
            end
            models{j,c} = best_net; selected_score(j,c) = best_score; logs{j,c} = values;
            [bA,bB] = forecast17({best_net},V.input,V.initial_state,validation_horizon,scales,b_scale);
            metrics(j,:,c) = measureForecast17(bA,bB,V); completed(j,c) = true;
            save(model_file,'models','logs','completed','selected_iteration','selected_score', ...
                'metrics','seeds','training_names','training_horizons','b_scale','nb','n_in', ...
                'width','max_iterations','validation_every','patience','l2','input_noise','noise','cfg');
        end
    end
end

summary = NaN(8,3);
for c = 1:2
    [eA,eB] = forecast17(models(:,c),V.input,V.initial_state,validation_horizon,scales,b_scale);
    summary(2*c-1,:) = mean(metrics(:,:,c),1);
    summary(2*c,:) = measureForecast17(eA,eB,V);
end
summary(5,:) = E8.validation_summary_table{4,2:4};   % Code 8 Recursive-5 ensemble
summary(6,:) = frozen_metrics; summary(7,:) = [NaN NaN persistence_error]; summary(8,:) = diagnostic_metrics;
validation_names = ["State NN One-step: mean of 5 seeds";"State NN One-step: ensemble"; ...
    "State NN Recursive-5: mean of 5 seeds";"State NN Recursive-5: ensemble"; ...
    "Operator-history NN Recursive-5: ensemble (Code 8)";"Frozen DMD";"Field persistence"; ...
    "Actual operators (diagnostic)"];
validation_table = table(validation_names,summary(:,1),summary(:,2),summary(:,3), ...
    'VariableNames',{'method','operator_RMSE','spectrum_RMSE','relative_field_error'});
seed_table = table(repelem(training_names,5),repmat(seeds,2,1),selected_iteration(:),selected_score(:), ...
    reshape(metrics(:,1,:),[],1),reshape(metrics(:,2,:),[],1),reshape(metrics(:,3,:),[],1), ...
    'VariableNames',{'training','seed','selected_iteration','validation_score', ...
    'operator_RMSE','spectrum_RMSE','relative_field_error'});
disp('Validation (20 steps, Code 2 origins):'); disp(validation_table); disp(seed_table);

% ------------------------------------------------------ Part 2: fresh test
flow = F.flow; H = 59; context = 29; horizons = [1 5 10 20 35 59];
test_times = [30;32;34;36]; explored_times = T16.cfg.origin_times(:);
assert(isequal(explored_times,[20;22;24;26]));
state_model = fitStateDelay17(D.B(:,1:lfs),5);
Abar = mean(A(:,1:nf),2);

% Integrity check: reproduce Code 16's Recursive-5 ensemble at its origins.
[~,~,Ae,Be,Qe,oe] = makeData17(flow,P,explored_times,H,context,w,dt);
check = 0;
for q = 1:numel(oe)
    o = oe(q); idx = o-w;
    [EA,EB] = historyNN17(F.models(:,2),Ae,Be,o,H,p,w,scales);
    m = metrics17(EA,EB,Ae(:,idx+1:idx+H),Qe(:,o+1:o+H),P);
    check = max(check,max(abs(m-T16.metric(6,:,q))./max(1,abs(T16.metric(6,:,q)))));
end
fprintf('Code 16 operator-history ensemble reproduced to %.2e (relative).\n',check);
assert(check < 1e-10,'The operator-history NN path does not reproduce Code 16.');

names = ["State NN One-step: mean of 5 seeds";"State NN One-step: ensemble"; ...
    "State NN Recursive-5: mean of 5 seeds";"State NN Recursive-5: ensemble"; ...
    "Operator-history NN Recursive-5: ensemble (Code 10)";"Frozen sliding-window DMD"; ...
    "Fitting-mean operator";"Operators refitted from delay-5 state forecast (reference)"; ...
    "Actual future operators (diagnostic)"];
nm = numel(names);

[t_new,~,A_new,B_new,Q_new,o_new] = makeData17(flow,P,test_times,H,context,w,dt);
first_observed = t_new(o_new(1)-context);
assert(first_observed > max(explored_times)+H*dt+1e-9,'Test data overlaps Code 16 data.');
fprintf('Fresh test data: t = %.2f to %.2f; origins %s.\n',first_observed,t_new(end),mat2str(test_times'));

[test_metric,test_pers,test_curves,test_A] = evaluate17(models,F.models(:,2),A_new,B_new,Q_new,o_new, ...
    H,horizons,p,w,scales,b_scale,P,Abar,state_model,nm);
[exp_metric,exp_pers,~,~] = evaluate17(models,F.models(:,2),Ae,Be,Qe,oe, ...
    H,horizons,p,w,scales,b_scale,P,Abar,state_model,nm);

% Future-isolation check: altering data after each origin changes nothing.
future = 0;
for q = 1:numel(o_new)
    o = o_new(q); idx = o-w;
    Aalt = A_new; Aalt(:,idx+1:end) = Aalt(:,idx+1:end)+123;
    Balt = B_new; Balt(:,o+1:end) = Balt(:,o+1:end)+123;
    Za = (Aalt-scales.mu)./scales.sigma; Zn = (A_new-scales.mu)./scales.sigma;
    [a1,~] = forecast17(models(:,2),features17(Zn(:,idx),B_new(:,o-w:o),b_scale),B_new(:,o),H,scales,b_scale);
    [a2,~] = forecast17(models(:,2),features17(Za(:,idx),Balt(:,o-w:o),b_scale),Balt(:,o),H,scales,b_scale);
    future = max(future,norm(a1(:)-a2(:)));
end
assert(future == 0,'A forecast used data after its origin.');

test_table = summaryTable17(names,test_metric,test_pers,test_times);
explored_table = summaryTable17(names,exp_metric,exp_pers,explored_times);
rows = []; rn = strings(0,1);
for k = 1:nm
    for q = 1:numel(test_times)
        rows(end+1,:) = [test_times(q) squeeze(test_metric(k,:,q))]; rn(end+1,1) = names(k); %#ok<AGROW>
    end
end
for q = 1:numel(test_times)
    rows(end+1,:) = [test_times(q) NaN NaN test_pers(q)]; rn(end+1,1) = "Field persistence"; %#ok<AGROW>
end
origin_table = table(rn,rows(:,1),rows(:,2),rows(:,3),rows(:,4),'VariableNames', ...
    {'method','origin_time','operator_RMSE','spectrum_RMSE','relative_field_error'});
cv = reshape(permute(test_curves,[2 1 3]),[],3);
horizon_table = table(repelem(names,numel(horizons)),repmat(horizons(:),nm,1),cv(:,1),cv(:,2),cv(:,3), ...
    'VariableNames',{'method','steps','operator_RMSE','spectrum_RMSE','relative_field_error'});
verification_table = table(check,future,first_observed,'VariableNames', ...
    {'code16_history_nn_reproduction','future_input_difference','first_observed_time'});

disp('Fresh test (59 steps, origins t = 30, 32, 34, 36):'); disp(test_table);
disp('Previously explored Code 16 origins (t = 20-26), reported separately:'); disp(explored_table);
disp(horizon_table(ismember(horizon_table.steps,[5 20 59]),:)); disp(verification_table);

save(fullfile(out,'kinematic_irrational_long_17_state_conditioned_results.mat'),'cfg','names', ...
    'validation_table','seed_table','test_table','explored_table','origin_table','horizon_table', ...
    'verification_table','test_metric','test_pers','exp_metric','exp_pers','test_A','b_scale','-v7');
for n = {'validation_table','seed_table','test_table','explored_table','origin_table', ...
        'horizon_table','verification_table'}
    writetable(eval(n{1}),fullfile(out,[n{1} '.csv']));
end

% Figure: operator entries and field error at the first fresh origin.
o = o_new(1); idx = o-w; tt = t_new(o+1:o+H);
fig = figure('Theme','light','Position',[100 100 900 600]);
show = [4 5 6 9];
for e = 1:4
    subplot(3,2,e); hold on
    for k = show, plot(tt,test_A{k,1}(e,:)); end
    hold off; xlabel('Time'); ylabel(sprintf('A entry %d',e));
end
legend(names(show),'Location','southoutside');
subplot(3,1,3); hold on
for k = show
    b = advance17(test_A{k,1},B_new(:,o)); err = vecnorm(P*b-Q_new(:,o+1:o+H))./vecnorm(Q_new(:,o+1:o+H));
    plot(tt,err);
end
plot(tt,vecnorm(Q_new(:,o)-Q_new(:,o+1:o+H))./vecnorm(Q_new(:,o+1:o+H)),'k:');
hold off; xlabel('Time'); ylabel('Relative field error'); set(gca,'YScale','log');
exportgraphics(fig,fullfile(out,'fresh_origin_30.pdf'));
fprintf('Code 17 finished. Results in %s\n',out);

% =============================================================== helpers
function f = features17(Zk,Bwin,b_scale)
f = [Zk; reshape(Bwin./b_scale,[],1)];
end

function next_Z = nextZ17(net,input,delta)
next_Z = input(1:4,:)+dlarray(delta,"CB").*forward(net,input);
end

function states = applyOperators17(A,previous)
states = [A(1,:).*previous(1,:)+A(3,:).*previous(2,:); A(2,:).*previous(1,:)+A(4,:).*previous(2,:)];
end

function [loss,gradients] = recursiveLoss17(net,input,Y,state,BY,scales,b_scale,R,l2)
mu = dlarray(scales.mu,"CB"); sigma = dlarray(scales.sigma,"CB"); delta = dlarray(scales.delta,"CB");
bs = dlarray(b_scale,"CB"); loss = 0;
for h = 1:R
    next_Z = nextZ17(net,input,scales.delta);
    operator_loss = mean(((next_Z-Y((h-1)*4+1:h*4,:))./delta).^2,'all');
    state = applyOperators17(mu+sigma.*next_Z,state);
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

function [operators,states] = forecast17(models,input,state,H,scales,b_scale)
n = size(input,2); operators = NaN(4,H,n); states = NaN(2,H,n);
for h = 1:H
    vals = zeros(4,n,numel(models)); dlI = dlarray(input,"CB");
    for j = 1:numel(models)
        vals(:,:,j) = double(extractdata(nextZ17(models{j},dlI,scales.delta)));
    end
    nz = mean(vals,3); Am = scales.mu+scales.sigma.*nz;
    state = applyOperators17(Am,state);
    operators(:,h,:) = reshape(Am,4,1,n); states(:,h,:) = reshape(state,2,1,n);
    input = [nz; input(7:end,:); state./b_scale];
end
end

function states = advanceStates17(operators,state)
H = size(operators,2); n = size(operators,3); states = zeros(2,H,n);
for h = 1:H
    state = applyOperators17(reshape(operators(:,h,:),4,n),state); states(:,h,:) = reshape(state,2,1,n);
end
end

function [score,field_error] = validationScore17(operators,states,V,scales)
if any(~isfinite(operators(:))) || any(~isfinite(states(:))), score = Inf; field_error = Inf; return; end
n = size(operators,3); scores = zeros(n,1); fields = zeros(n,1);
for q = 1:n
    d = (operators(:,:,q)-V.A(:,:,q))./(scales.sigma.*scales.delta);
    scores(q) = mean(d.^2,'all')+mean((states(:,:,q)-V.B(:,:,q)).^2,'all')/scales.field;
    fields(q) = norm(V.P*states(:,:,q)-V.Q(:,:,q),'fro')/norm(V.Q(:,:,q),'fro');
end
score = mean(scores); field_error = mean(fields);
end

function m = measureForecast17(operators,states,V)
values = zeros(size(operators,3),3);
for q = 1:size(operators,3)
    values(q,:) = metrics17(operators(:,:,q),states(:,:,q),V.A(:,:,q),V.Q(:,:,q),V.P);
end
m = mean(values,1);
end

function [metric,pers,curves,allA] = evaluate17(models,history_models,A,B,Q,origins,H,horizons,p,w,scales,b_scale,P,Abar,sm,nm)
no = numel(origins); metric = NaN(nm,3,no); curves = zeros(nm,numel(horizons),3); allA = cell(nm,no);
Zs = (A-scales.mu)./scales.sigma; pers = zeros(no,1);
for q = 1:no
    o = origins(q); idx = o-w; R = A(:,idx+1:idx+H); QR = Q(:,o+1:o+H);
    input = features17(Zs(:,idx),B(:,o-w:o),b_scale);
    seed_runs = cell(5,2);
    for c = 1:2
        for j = 1:5, [seed_runs{j,c},~] = forecast17(models(j,c),input,B(:,o),H,scales,b_scale); end
        [allA{2*c,q},~] = forecast17(models(:,c),input,B(:,o),H,scales,b_scale);
    end
    [allA{5,q},~] = historyNN17(history_models,A,B,o,H,p,w,scales);
    allA{6,q} = repmat(A(:,idx),1,H); allA{7,q} = repmat(Abar,1,H);
    path = stateForecast17(sm,B(:,o-4:o),H); Bfull = [B(:,1:o),path]; Fd = zeros(4,H);
    for h = 1:H, k = idx+h; M = Bfull(:,k+1:k+w)/Bfull(:,k:k+w-1); Fd(:,h) = M(:); end
    allA{8,q} = Fd; allA{9,q} = R;
    for k = [2 4:nm], metric(k,:,q) = metrics17(allA{k,q},advance17(allA{k,q},B(:,o)),R,QR,P); end
    for c = 1:2
        s = zeros(5,3);
        for j = 1:5, s(j,:) = metrics17(seed_runs{j,c},advance17(seed_runs{j,c},B(:,o)),R,QR,P); end
        metric(2*c-1,:,q) = mean(s,1);
    end
    pers(q) = norm(repmat(Q(:,o),1,H)-QR,'fro')/norm(QR,'fro');
    for jh = 1:numel(horizons)
        hh = horizons(jh);
        for k = 1:nm
            if any(k == [1 3])
                c = (k+1)/2; s = zeros(1,3);
                for j = 1:5
                    Fo = seed_runs{j,c}(:,1:hh); s = s+metrics17(Fo,advance17(Fo,B(:,o)),R(:,1:hh),QR(:,1:hh),P)/5;
                end
            else
                Fo = allA{k,q}(:,1:hh); s = metrics17(Fo,advance17(Fo,B(:,o)),R(:,1:hh),QR(:,1:hh),P);
            end
            curves(k,jh,:) = curves(k,jh,:)+reshape(s,1,1,3)/no;
        end
    end
end
end

function T = summaryTable17(names,metric,pers,times)
mm = mean(metric,3); wins = sum(squeeze(metric(:,3,:)) < pers',2);
beats_frozen = sum(squeeze(metric(:,3,:)) < squeeze(metric(6,3,:))',2);
T = table([names;"Field persistence"],[mm(:,1);NaN],[mm(:,2);NaN],[mm(:,3);mean(pers)], ...
    [wins;NaN],[beats_frozen;NaN],'VariableNames',{'method','operator_RMSE','spectrum_RMSE', ...
    'relative_field_error','origins_beating_persistence','origins_beating_frozen_field'});
T.Properties.Description = sprintf('Origins t = %s',mat2str(times'));
end

function [t,ticks,A,B,Q,origins] = makeData17(flow,P,origin_times,H,context,w,dt)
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

function [ops,states] = historyNN17(models,A,B,o,H,p,w,scales)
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

function M = fitStateDelay17(B,d)
r = size(B,1); ends = 30:size(B,2)-1; index = (0:d-1)'+(ends-d+1);
X = reshape(B(:,index(:)),r*d,[]); Y = reshape(B(:,index(:)+1),r*d,[]);
[U,S,V] = svd(X,'econ'); s = diag(S); keep = sum(s > 1e-10*s(1));
M.U = U(:,1:keep); M.K = (M.U'*Y*V(:,1:keep))/S(1:keep,1:keep); M.r = r; M.rank = keep;
end

function path = stateForecast17(M,history,H)
z = M.U'*history(:); path = zeros(M.r,H);
for h = 1:H, z = M.K*z; full = M.U*z; path(:,h) = full(end-M.r+1:end); end
end

function b = advance17(Fo,b0)
b = zeros(2,size(Fo,2)); s = b0;
for k = 1:size(Fo,2), s = reshape(Fo(:,k),2,2)*s; b(:,k) = s; end
end

function m = metrics17(Fo,b,R,QR,P)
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

function v = scalar17(v)
if isa(v,'dlarray'), v = extractdata(v); end
v = double(v);
end

function S = readMat17(file,varargin)
temporary = [tempname '.mat']; [ok,message] = copyfile(file,temporary); assert(ok,message);
cleanup = onCleanup(@() delete(temporary));
info = whos('-file',temporary); keep = intersect(varargin,{info.name},'stable');
missing = setdiff(varargin,keep); assert(isempty(missing),'Missing in %s: %s',file,strjoin(missing,', '));
S = load(temporary,keep{:});
end
