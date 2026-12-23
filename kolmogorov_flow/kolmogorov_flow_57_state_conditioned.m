% Code 57: state-conditioned NN operator forecasts, Kolmogorov flow.
% Follows PROTOCOL_57_state_conditioned.md (committed 1fd00fe before this run).
% Validation record only: snapshots 1:400 were explored by Codes 42-56 and
% 401:501 were scored in Code 41, so nothing here is a confirmation.
%
% Case: Code 56 (exact piDMD, r = 50, 50-pair window, q = 246). Two matched
% arms differ only in the network input:
%   state arm:   current standardized coefficients + six latest POD states;
%   history arm: current standardized coefficients + four past scaled changes.
% One-step operator + flow loss, five seeds, checkpoints chosen by mean
% 20-step standard field error (frozen DMD eligible). Ensembles average the
% seeds' next standardized coefficients at each step.
clear; clc;
assert(exist('lbfgsupdate','file')~=0,'lbfgsupdate is required.');
base = pwd; if isfolder(thesis_drive_root()), base = thesis_drive_root(); end
root = fullfile(base,'kolmogorov_high_rank_results','pidmd_shift','rank_sweep_36', ...
    'selected_windows_37','coupling_42','window_audit_46');
case_file = fullfile(root,'window_050.mat');
assert(isfile(case_file),'Set THESIS_DRIVE_ROOT so that %s exists.',case_file);
S = load(case_file,'C'); C = S.C; clear S
R56 = load(fullfile(root,'operator_history_56','kolmogorov_flow_56_operator_history_results.mat'),'summary_table');

cfg.version = 1; cfg.protocol = 'PROTOCOL_57_state_conditioned.md'; cfg.protocol_commit = '1fd00fe';
cfg.window = 50; cfg.p = 5; cfg.n_states = 6; cfg.n_fit = 320;
cfg.fitting_targets = 206:320; cfg.validation_targets = 321:400;
cfg.origins = [320 340 360 380]; cfg.horizons = [1 5 10 20];
cfg.width = 8; cfg.seeds = 1:5; cfg.l2 = 1e-6; cfg.noise_seed = 100; cfg.input_noise = 0.01;
cfg.max_iterations = 600; cfg.validation_every = 10; cfg.patience = 100;
cfg.arms = ["State arm";"History arm"];
cfg.selection = 'Per seed: checkpoint with lowest mean 20-step standard field error; frozen eligible';
cfg.test_evaluated = false; cfg.previously_explored_record = true;
assert(C.window_pairs == 50 && C.r == 50 && C.q == 246 && string(C.kind) == "piDMD" ...
    && isequal(C.operator_end_snapshots,201:400));
out = fullfile(root,'state_conditioned_57'); if ~isfolder(out), mkdir(out); end
H = max(cfg.horizons); no = numel(cfg.origins); q = C.q; r = C.r;
col = @(e) arrayfun(@(x) find(C.operator_end_snapshots == x),e);
s = C.scales; Z = (C.coefficients-s.mu)./s.sigma;
fit = C.operator_end_snapshots <= cfg.n_fit;
assert(norm(s.mu-mean(C.coefficients(:,fit),2)) < 1e-10*max(1,norm(s.mu)),'Scales are not fitting-only.');
b_scale = std(C.B(:,1:cfg.n_fit),0,2);
wts = C.weights(:);

% Unit-coefficient operators: A(p)*b = J(b)*p.
Dstack = zeros(r,r,q);
for i = 1:q, e = zeros(q,1); e(i) = 1; Dstack(:,:,i) = decode(C,e); end
check_p = C.coefficients(:,end); check_b = C.B(:,399);
jacobian_check = relative(jac(Dstack,check_b)*check_p,decode(C,check_p)*check_b);
assert(jacobian_check < 1e-12,'Coefficient Jacobian is wrong.');

% Validation references (as Code 56).
V.P = zeros(q,H,no); V.B = zeros(r,H,no); V.spectra = zeros(r,H,no); V.geometry = C.geometry;
for j = 1:no
    o = cfg.origins(j); idx = col(o+(1:H));
    V.P(:,:,j) = C.coefficients(:,idx); V.B(:,:,j) = C.B(:,o+(1:H)); V.spectra(:,:,j) = C.spectra(:,idx);
end
frozen_P = zeros(q,H,no);
for j = 1:no, frozen_P(:,:,j) = repmat(C.coefficients(:,col(cfg.origins(j))),1,H); end
frozen = scoreForecast(frozen_P,advance(C,frozen_P,cfg.origins),V,C,cfg);
measured = scoreForecast(V.P,advance(C,V.P,cfg.origins),V,C,cfg);
assert(abs(frozen(end,4)-R56.summary_table.standard_Q(1)) < 1e-10,'Frozen DMD does not reproduce Code 56.');

% Fitting examples: target end snapshot e, inputs at end snapshot e-1.
targets = cfg.fitting_targets; N = numel(targets);
Xin = cell(2,1); Xin{1} = zeros(q+r*cfg.n_states,N); Xin{2} = zeros(5*q,N);
Yz = zeros(q,N); B0 = zeros(r,N); BY = zeros(r,N); J = zeros(r,q,N);
for n = 1:N
    e = targets(n); c = col(e-1); assert(e <= cfg.n_fit);
    Xin{1}(:,n) = stateInput(Z(:,c),C.B(:,e-cfg.n_states:e-1),b_scale);
    Xin{2}(:,n) = historyInput(Z(:,c-4:c),s.delta);
    Yz(:,n) = Z(:,col(e)); B0(:,n) = C.B(:,e-1); BY(:,n) = C.B(:,e); J(:,:,n) = jac(Dstack,B0(:,n));
end
% Flow-term balance from the frozen policy on clean fitting data (irrational Code 6 rule).
frozen_op = mean(wts.*((Z(:,col(targets-1))-Yz)./s.delta).^2,'all');
frozen_flow = mean((squeeze(pagemtimes(J,reshape(C.coefficients(:,col(targets-1)),q,1,N)))-BY).^2,'all');
field_scale = frozen_flow/frozen_op;

% Validation inputs.
VI = cell(2,1); VI{1} = zeros(size(Xin{1},1),no); VI{2} = zeros(size(Xin{2},1),no);
for j = 1:no
    o = cfg.origins(j); c = col(o);
    VI{1}(:,j) = stateInput(Z(:,c),C.B(:,o-cfg.n_states+1:o),b_scale);
    VI{2}(:,j) = historyInput(Z(:,c-4:c),s.delta);
end

model_file = fullfile(out,'kolmogorov_flow_57_models.mat');
if isfile(model_file)
    M = load(model_file); models = M.models; selected_iteration = M.selected_iteration;
    selected_score = M.selected_score; logs = M.logs; assert(all(M.completed(:)));
    disp('Reloaded trained Code 57 models; no retraining.');
else
    models = cell(5,2); logs = cell(5,2); completed = false(5,2);
    selected_iteration = zeros(5,2); selected_score = Inf(5,2);
    for a = 1:2
        rng(cfg.noise_seed); X = Xin{a}; noise = cfg.input_noise*randn(size(X));
        dlX = dlarray([X,X+noise,X-noise],"CB"); dlY = dlarray(repmat(Yz,1,3),"CB");
        dlJ = dlarray(repmat(J,1,1,3)); dlBY = dlarray(repmat(BY,1,3),"CB");
        for jseed = 1:5
            rng(cfg.seeds(jseed));
            layers = [featureInputLayer(size(X,1),Normalization="none")
                fullyConnectedLayer(cfg.width)
                tanhLayer
                fullyConnectedLayer(q,WeightsInitializer="zeros",BiasInitializer="zeros")];
            net = dlupdate(@double,dlnetwork(layers));
            best = net; best_score = frozen(end,4); values = [0 NaN frozen(end,4) frozen(end,2)];
            state = lbfgsState(HistorySize=20);
            lossf = @(model) dlfeval(@lossNN,model,dlX,dlY,dlJ,dlBY,s,wts,field_scale,cfg.l2);
            fprintf('Training %s, seed %d...\n',cfg.arms(a),cfg.seeds(jseed));
            for it = 1:cfg.max_iterations
                [net,state] = lbfgsupdate(net,lossf,state,LineSearchMethod="strong-wolfe", ...
                    MaxNumLineSearchIterations=40,NumLossFunctionOutputs=2);
                loss = sc(state.Loss); g = sc(state.GradientsNorm); st = sc(state.StepNorm);
                if any(~isfinite([loss g st])), disp('Nonfinite solver state; keeping best.'); break; end
                stop = string(state.LineSearchStatus) == "failed" || g < 1e-9 || st < 1e-12;
                if it == 1 || mod(it,cfg.validation_every) == 0 || it == cfg.max_iterations || stop
                    P = rollNN({net},a,VI{a},Z,C,cfg,s,b_scale);
                    m = scoreForecast(P,advance(C,P,cfg.origins),V,C,cfg);
                    values(end+1,:) = [it loss m(end,4) m(end,2)]; %#ok<AGROW>
                    if isfinite(m(end,4)) && m(end,4) < best_score
                        best = net; best_score = m(end,4); selected_iteration(jseed,a) = it;
                    end
                    if it == 1 || mod(it,50) == 0
                        fprintf('  Iteration %d: loss %.4g, 20-step standard Q %.4g, spectrum %.4g\n',it,loss,m(end,4),m(end,2));
                    end
                end
                if stop, break; end
                if it-selected_iteration(jseed,a) >= cfg.patience
                    fprintf('  Stopped after %d iterations without validation improvement.\n',cfg.patience); break;
                end
            end
            models{jseed,a} = best; selected_score(jseed,a) = best_score; logs{jseed,a} = values; completed(jseed,a) = true;
            save(model_file,'models','logs','completed','selected_iteration','selected_score','cfg','b_scale','field_scale');
        end
    end
end

% ------------------------------------------------------------- evaluation
names = strings(0,1); rows = zeros(0,7); per_origin = zeros(0,no); horizon_rows = zeros(0,4);
seed_rows = zeros(0,10);
for a = 1:2
    seed_metrics = zeros(5,7);
    for jseed = 1:5
        P = rollNN(models(jseed,a),a,VI{a},Z,C,cfg,s,b_scale);
        m = scoreForecast(P,advance(C,P,cfg.origins),V,C,cfg); seed_metrics(jseed,:) = m(end,:);
        seed_rows(end+1,:) = [a cfg.seeds(jseed) selected_iteration(jseed,a) m(end,:)]; %#ok<AGROW>
    end
    P = rollNN(models(:,a),a,VI{a},Z,C,cfg,s,b_scale); Bp = advance(C,P,cfg.origins);
    m = scoreForecast(P,Bp,V,C,cfg); ensemble_P{a} = P; %#ok<SAGROW>
    names(end+1:end+2,1) = [cfg.arms(a)+": ensemble of 5 seeds"; cfg.arms(a)+": mean of 5 seeds"];
    rows(end+1:end+2,:) = [m(end,:); mean(seed_metrics,1)];
    horizon_rows(end+1,:) = m(:,4)'; per_origin(end+1,:) = originQ(Bp,V); %#ok<AGROW>
end
names = [names; "Frozen DMD (exact piDMD, w = 50)"; "Measured future operators (diagnostic)"];
rows = [rows; frozen(end,:); measured(end,:)];
summary_table = array2table(rows,'VariableNames',{'operator_RMSE','spectrum_RMSE','relative_B_error', ...
    'standard_Q','preserved_Q','persistence_Q','projection_Q'});
summary_table = addvars(summary_table,names,'Before',1,'NewVariableNames','method');
summary_table.spectrum_gain_pct = 100*(1-summary_table.spectrum_RMSE/frozen(end,2));
pers_origin = originPersistence(V); frozen_origin = originQ(advance(C,frozen_P,cfg.origins),V);
origin_table = array2table([per_origin; frozen_origin; pers_origin],'VariableNames', ...
    "origin_"+string(cfg.origins));
origin_table = addvars(origin_table,[cfg.arms+": ensemble";"Frozen DMD";"Persistence"],'Before',1,'NewVariableNames','method');
origin_table.origins_beating_persistence = sum(origin_table{:,2:end} < pers_origin,2);
horizon_table = array2table([cfg.horizons(:) horizon_rows' frozen(:,4) measured(:,4) frozen(:,6) frozen(:,7)], ...
    'VariableNames',{'steps','state_ensemble_Q','history_ensemble_Q','frozen_Q','measured_operator_Q', ...
    'persistence_Q','projection_Q'});
seed_table = array2table(seed_rows(:,4:end),'VariableNames',{'operator_RMSE','spectrum_RMSE', ...
    'relative_B_error','standard_Q','preserved_Q','persistence_Q','projection_Q'});
seed_table = addvars(seed_table,cfg.arms(seed_rows(:,1)),seed_rows(:,2),seed_rows(:,3),'Before',1, ...
    'NewVariableNames',{'arm','seed','selected_iteration'});

% Rolling one-step on targets 321:400 with observed inputs.
rt = cfg.validation_targets; ncol = col(rt); roll_rows = zeros(3,7);
roll_rows(1,:) = rollingScore(C,C.coefficients(:,ncol-1),ncol);
for a = 1:2
    Pr = zeros(q,numel(rt));
    for n = 1:numel(rt)
        e = rt(n); c = col(e-1);
        if a == 1, x = stateInput(Z(:,c),C.B(:,e-cfg.n_states:e-1),b_scale); else, x = historyInput(Z(:,c-4:c),s.delta); end
        Pr(:,n) = s.mu+s.sigma.*ensembleStep(models(:,a),x,Z(:,c),s);
    end
    roll_rows(a+1,:) = rollingScore(C,Pr,ncol);
end
rolling_table = array2table(roll_rows(:,[1 2 4 5]),'VariableNames',{'operator_RMSE','spectrum_RMSE','standard_Q','preserved_Q'});
rolling_table = addvars(rolling_table,["Previous operator";cfg.arms+": ensemble"],'Before',1,'NewVariableNames','method');

% Future-isolation check.
future = 0;
for j = 1:no
    o = cfg.origins(j); Cc = C; after = C.operator_end_snapshots > o;
    Cc.coefficients(:,after) = 123; Cc.B(:,o+1:end) = 123; Zc = (Cc.coefficients-s.mu)./s.sigma;
    one = cfg; one.origins = o;
    for a = 1:2
        VIc = VI{a}(:,j);
        if a == 1, VIc = stateInput(Zc(:,col(o)),Cc.B(:,o-cfg.n_states+1:o),b_scale); end
        future = max(future,norm(reshape(rollNN(models(:,a),a,VIc,Zc,Cc,one,s,b_scale)-ensemble_P{a}(:,:,j),[],1)));
    end
end
verification_table = table(jacobian_check,future,field_scale,'VariableNames', ...
    {'jacobian_check','future_input_difference','field_scale'});
assert(future == 0,'A forecast used data after its origin.');

save(fullfile(out,'kolmogorov_flow_57_state_conditioned_results.mat'),'cfg','summary_table', ...
    'origin_table','horizon_table','seed_table','rolling_table','verification_table','ensemble_P','-v7');
for n = {'summary_table','origin_table','horizon_table','seed_table','rolling_table','verification_table'}
    writetable(eval(n{1}),fullfile(out,[n{1} '.csv']));
end
disp(summary_table); disp(origin_table); disp(horizon_table); disp(seed_table); disp(rolling_table); disp(verification_table);
fprintf('Code 57 finished (validation record only). Results in %s\n',out);

% =============================================================== helpers
function x = stateInput(z,Bw,b_scale)
x = [z; reshape(Bw./b_scale,[],1)];
end

function x = historyInput(Zh,delta)
x = [Zh(:,end); reshape(fliplr(diff(Zh,1,2))./delta,[],1)];
end

function Jb = jac(Dstack,b)
Jb = reshape(pagemtimes(Dstack,b),size(Dstack,1),size(Dstack,3));
end

function [loss,gradients] = lossNN(net,X,Y,J,BY,s,wts,field_scale,l2)
q = numel(s.mu); Xu = stripdims(X);
z = Xu(1:q,:)+s.delta.*stripdims(forward(net,X));
op = mean(wts.*((z-stripdims(Y))./s.delta).^2,'all');
p = s.mu+s.sigma.*z;
b = reshape(pagemtimes(J,reshape(p,q,1,[])),size(J,1),[]);
loss = op+mean((b-stripdims(BY)).^2,'all')/field_scale;
for k = 1:height(net.Learnables)
    if strcmp(net.Learnables.Parameter{k},'Weights')
        loss = loss+0.5*l2*sum(net.Learnables.Value{k}.^2,'all');
    end
end
gradients = dlgradient(loss,net.Learnables);
end

function z = ensembleStep(models,x,zlast,s)
vals = zeros(numel(zlast),size(x,2),numel(models)); dx = dlarray(x,"CB");
for j = 1:numel(models), vals(:,:,j) = double(extractdata(forward(models{j},dx))); end
z = x(1:numel(zlast),:)+s.delta.*mean(vals,3);
end

function P = rollNN(models,arm,X0,Z,C,cfg,s,b_scale)
H = max(cfg.horizons); no = numel(cfg.origins); P = NaN(C.q,H,no);
for j = 1:no
    o = cfg.origins(j); x = X0(:,j); state = C.B(:,o);
    if arm == 2, k = find(C.operator_end_snapshots == o); Zh = Z(:,k-4:k); end
    for h = 1:H
        z = ensembleStep(models,x,x(1:C.q),s);
        if any(~isfinite(z)), break; end
        p = s.mu+s.sigma.*z; P(:,h,j) = p; state = decode(C,p)*state;
        if arm == 1
            nb = (numel(x)-C.q)/C.r; Bw = reshape(x(C.q+1:end),C.r,nb).*b_scale;
            x = stateInput(z,[Bw(:,2:end) state],b_scale);
        else
            Zh = [Zh(:,2:end) z]; x = historyInput(Zh,s.delta);
        end
    end
end
end

function e = originQ(B,V)
G = V.geometry; no = size(B,3); e = zeros(1,no);
for j = 1:no
    d = B(:,:,j)-V.B(:,:,j);
    if all(isfinite(d(:)))
        e(j) = hypot(norm(d(:)),sqrt(sum(G.projection_energy(:,:,j),'all')))/sqrt(sum(G.field_energy(:,:,j),'all'));
    else, e(j) = Inf; end
end
end

function e = originPersistence(V)
G = V.geometry; no = size(V.B,3); e = zeros(1,no);
for j = 1:no, e(j) = sqrt(sum(G.persistence_energy(:,:,j),'all')/sum(G.field_energy(:,:,j),'all')); end
end

function v = sc(v)
if isa(v,'dlarray'), v = extractdata(v); end
v = double(v);
end

function B = advance(C,P,origins)
H = size(P,2); no = size(P,3); B = NaN(C.r,H,no);
for j = 1:no
    state = C.B(:,origins(j));
    for h = 1:H
        if any(~isfinite(P(:,h,j))), break; end
        state = decode(C,P(:,h,j))*state; B(:,h,j) = state;
    end
end
end

function row = rollingScore(C,Pr,cols)
G = C.geometry; targets = C.operator_end_snapshots(cols); n = numel(cols);
op = 0; sp = 0; b = zeros(C.r,n);
for j = 1:n
    d = Pr(:,j)-C.coefficients(:,cols(j)); op = op+sum(C.weights.*d.^2);
    sp = sp+matchCost(C.spectra(:,cols(j)),coefficientSpectrum(C,Pr(:,j)));
    b(:,j) = decode(C,Pr(:,j))*C.B(:,targets(j)-1);
end
row = [sqrt(op/(C.r^2*n)),sqrt(sp/(C.r*n)),fieldMetrics(b,C.B(:,targets),G.rolling_field_energy, ...
    G.rolling_projection_energy,G.rolling_unresolved_energy,G.rolling_persistence_energy)];
end

function d = relative(a,b)
d = norm(a(:)-b(:))/max(1,norm(b(:)));
end

% ----- unchanged scoring helpers from Code 47 -----
function metrics = scoreForecast(P,B,V,C,cfg)
    H = size(V.P,2); no = size(V.P,3);
    prediction = reshape(P,C.q,[]); target = reshape(V.spectra,C.r,[]);
    errors = Inf(1,size(prediction,2)); last = []; roots = [];
    for j = 1:size(prediction,2)
        p = prediction(:,j);
        if any(~isfinite(p)), continue; end
        if ~isequal(p,last), roots = coefficientSpectrum(C,p); last = p; end
        if all(isfinite(roots)), errors(j) = matchCost(target(:,j),roots); end
    end
    errors = reshape(errors,1,H,no); G = V.geometry;
    metrics = Inf(numel(cfg.horizons),7);
    for j = 1:numel(cfg.horizons)
        h = cfg.horizons(j); difference = P(:,1:h,:)-V.P(:,1:h,:);
        if all(isfinite(difference(:)))
            metrics(j,1) = sqrt(sum(C.weights.*difference.^2,'all')/(C.r^2*h*no));
        end
        metrics(j,2) = sqrt(sum(errors(:,1:h,:),'all')/(C.r*h*no));
        field = B(:,1:h,:)-V.B(:,1:h,:);
        if all(isfinite(field(:)))
            metrics(j,3:7) = fieldMetrics(B(:,1:h,:),V.B(:,1:h,:), ...
                G.field_energy(:,1:h,:),G.projection_energy(:,1:h,:), ...
                G.unresolved_energy(:,1:h,:),G.persistence_energy(:,1:h,:));
        else
            energy = sum(G.field_energy(:,1:h,:),'all');
            metrics(j,6) = sqrt(sum(G.persistence_energy(:,1:h,:),'all')/energy);
            metrics(j,7) = sqrt(sum(G.projection_energy(:,1:h,:),'all')/energy);
        end
    end
end

function A = decode(C,p)
    if C.kind == "ordinary", A = reshape(p,C.r,C.r); return; end
    A = zeros(C.r);
    for j = 1:numel(C.blocks)
        b = C.blocks{j}; m = b.m; values = p(b.indices);
        re = reshape(values(1:m*m),m,m);
        if b.real_mode, A(b.rows,b.rows) = re;
        else
            im = reshape(values(m*m+1:end),m,m);
            A(b.rows,b.rows) = [re,-im;im,re];
        end
    end
end

function e = coefficientSpectrum(C,p)
    if C.kind == "ordinary", e = eig(reshape(p,C.r,C.r)); return; end
    e = complex(zeros(C.r,1)); next = 1;
    for j = 1:numel(C.blocks)
        b = C.blocks{j}; m = b.m; values = p(b.indices);
        A = reshape(values(1:m*m),m,m);
        if ~b.real_mode, A = A+1i*reshape(values(m*m+1:end),m,m); end
        roots = eig(A);
        if ~b.real_mode, roots = [roots;conj(roots)]; end
        e(next:next+numel(roots)-1) = roots; next = next+numel(roots);
    end
end

function values = fieldMetrics(prediction,truth,energy,projection,unresolved,persistence)
    difference = prediction-truth; e = norm(difference(:)); denominator = sqrt(sum(energy(:)));
    values = [e/max(norm(truth(:)),eps),hypot(e,sqrt(sum(projection(:))))/denominator, ...
        hypot(e,sqrt(sum(unresolved(:))))/denominator, ...
        sqrt(sum(persistence(:)))/denominator,sqrt(sum(projection(:)))/denominator];
end

function value = matchCost(a,b)
    scale = max([1;abs(a);abs(b)]); cost = abs(a/scale-b.'/scale).^2;
    order = minimumAssignment(cost); difference = scale*abs(a/scale-b(order)/scale);
    value = sum(difference.^2);
end

function assignment = minimumAssignment(cost)
    n = size(cost,1); u = zeros(n+1,1); v = u; matching = u; way = u;
    for row = 1:n
        matching(1) = row; column = 1; minimum = Inf(n+1,1); used = false(n+1,1);
        while true
            used(column) = true; current = matching(column);
            candidates = find(~used(2:end))+1;
            reduced = cost(current,candidates-1)'-u(current+1)-v(candidates);
            better = reduced < minimum(candidates); improved = candidates(better);
            minimum(improved) = reduced(better); way(improved) = column;
            [delta,index] = min(minimum(candidates)); next = candidates(index);
            active = find(used); u(matching(active)+1) = u(matching(active)+1)+delta;
            v(active) = v(active)-delta; minimum(~used) = minimum(~used)-delta;
            column = next; if matching(column) == 0, break; end
        end
        while column ~= 1
            previous = way(column); matching(column) = matching(previous); column = previous;
        end
    end
    assignment = zeros(n,1);
    for j = 2:n+1, assignment(matching(j)) = j-1; end
end
