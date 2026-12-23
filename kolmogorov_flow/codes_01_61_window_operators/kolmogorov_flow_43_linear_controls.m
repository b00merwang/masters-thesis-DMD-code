% Code 43: independent versus within-block linear operator predictors.
% Uses Code 42 data. Validation selection only. No NN or test evaluation.
clear; clc;
make_plots = true;
base = pwd;
if isfolder(thesis_drive_root()), base = thesis_drive_root(); end
source = fullfile(base,'kolmogorov_high_rank_results','pidmd_shift', ...
    'rank_sweep_36','selected_windows_37','coupling_42','coupling_prepared.mat');
source = locateFile(source,'Select coupling_prepared.mat from Code 42');
S = load(source,'cfg','C','D','verification_table');
cfg = S.cfg; C = S.C; D = S.D;
assert(C.r==50 && C.q==246 && C.dimension==2 && string(C.kind)=="piDMD");
assert(cfg.w==200 && cfg.p==5 && cfg.n_fit==320 && cfg.n_development==400);
assert(isequal(D.fit.target_snapshot,206:320) ...
    && isequal(D.rolling.target_snapshot,321:400) ...
    && isequal(D.autonomous.target_snapshot(:)',321:400));
assert(S.verification_table.future_data_input_difference==0);
cfg.linear_version = 1;
cfg.linear_loss = 'Weighted standardized increment MSE plus weighted ridge per output';
cfg.linear_penalty = 'Mean of weighted squared slopes; intercepts unpenalized';
cfg.linear_selection = '20-step spectrum; ties prefer frozen, then stronger ridge';
cfg.test_evaluated = false;
out = fullfile(fileparts(source),'linear_43');
if ~isfolder(out), mkdir(out); end
info = dir(source); source_stamp = [info.bytes info.datenum];

% Clean and plus/minus perturbed histories. Recompute their correction targets.
q = C.q; p = cfg.p; N = size(D.fit.history,3);
signs = D.fit.augmentation_signs;
F = zeros(q,p,N*numel(signs)); Y = zeros(q,N*numel(signs));
for j = 1:numel(signs)
    rows = (j-1)*N+(1:N);
    history = D.fit.history+signs(j)*D.fit.history_noise;
    F(:,:,rows) = features(history,C.scales.delta);
    last = reshape(history(:,end,:),q,N);
    Y(:,rows) = (D.fit.target_z-last)./C.scales.delta;
end
assert(N==115 && size(Y,2)==345 && all(isfinite(Y(:))));
assert(relative(F(:,:,1:N),D.fit.features)<1e-12);
assert(relative(Y(:,1:N),D.fit.target_increment)<1e-12);
fprintf('115 clean fitting times; 345 augmented examples.\n');
fprintf('Fitting uses only targets 206:320. Validation uses 321:400.\n');
fprintf('Ridge penalties are selected by autonomous 20-step spectrum error.\n');

% Validation labels and field geometry are kept outside prediction functions.
H = max(cfg.horizons); no = numel(cfg.origins);
V.P = D.autonomous.target_coefficients;
V.B = D.autonomous.target_state;
V.spectra = reshape(C.spectra(:,D.autonomous.target_snapshot(:)-cfg.w),C.r,H,no);
V.geometry = C.geometry;
O = V;
names = {'field_energy','projection_energy','unresolved_energy','persistence_energy'};
for j = 1:numel(names)
    O.geometry.(names{j}) = reshape(C.geometry.(['rolling_' names{j}]),1,H,no);
end

models = {struct('family',"Frozen DMD",'lambda',NaN,'groups',{{}}, ...
    'W',{{}},'b',{{}},'parameters',0,'normal_equation_error',0)};
independent_groups = arrayfun(@(j) j,(1:q)','UniformOutput',false);
for family = 1:2
    if family==1
        groups = independent_groups; label = "Independent ridge";
    else
        groups = D.groups; label = "Within-block ridge";
    end
    for lambda = cfg.ridge_candidates
        fprintf('Fitting %s, lambda = %.4g...\n',label,lambda);
        model = fitRidge(F,Y,groups,lambda);
        model.family = label;
        models{end+1} = model; %#ok<SAGROW>
    end
end

nm = numel(models);
autonomous = cell(nm,1); rolling = cell(nm,1);
forecasts = cell(nm,1); fitting = zeros(nm,3);
history_radius = zeros(nm,1); first_step_difference = zeros(nm,1);
for k = 1:nm
    model = models{k};
    fprintf('Scoring %d of %d: %s, lambda %.4g...\n', ...
        k,nm,model.family,model.lambda);
    [P,B] = linearRollout(model,D.autonomous.history, ...
        D.autonomous.initial_state,C,cfg);
    autonomous{k} = scoreForecast(P,B,V,C,cfg);
    forecasts{k} = struct('P',P,'B',B);
    [Pr,Br] = observedForecast(model,D.rolling.history, ...
        C.B(:,D.rolling.origin_snapshot),C);
    rows = 1:H:size(Pr,2);
    first_step_difference(k) = max([ ...
        relative(reshape(P(:,1,:),q,no),Pr(:,rows)), ...
        relative(reshape(B(:,1,:),C.r,no),Br(:,rows))]);
    R = scoreForecast(reshape(Pr,q,H,no),reshape(Br,C.r,H,no),O,C,cfg);
    rolling{k} = R(end,:);
    [Pf,~] = predictLinear(model,D.fit.history,C.scales);
    e = Pf-D.fit.raw_target;
    clean = (Pf-D.fit.raw_target)./(C.scales.sigma.*C.scales.delta);
    residual = corrections(model,F)-Y;
    fitting(k,:) = [sqrt(sum(C.weights.*e.^2,'all')/(C.r^2*N)), ...
        sqrt(sum(C.weights.*clean.^2,'all')/(sum(C.weights)*N)), ...
        sqrt(sum(C.weights.*residual.^2,'all')/(sum(C.weights)*size(Y,2)))];
    history_radius(k) = predictorRadius(model,C.scales,cfg.p);
end
baseline_reproduction_difference = max([ ...
    relative(autonomous{1},C.frozen),relative(rolling{1},C.rolling_previous)]);
max_first_step_difference = max(first_step_difference);
max_normal_equation_error = max(cellfun(@(m) m.normal_equation_error,models));
assert(baseline_reproduction_difference<1e-8,'Code 37 baseline reproduction failed.');
assert(max_first_step_difference<1e-10,'Rolling and autonomous first steps differ.');
assert(max_normal_equation_error<1e-8,'Ridge normal equations failed.');

family = strings(nm,1); lambda = NaN(nm,1); parameters = zeros(nm,1);
for k=1:nm
    family(k)=models{k}.family;
    lambda(k)=models{k}.lambda;
    parameters(k)=models{k}.parameters;
end
model_id = (1:nm)';
auto = cell2mat(cellfun(@(m) m(end,:),autonomous,'UniformOutput',false));
roll = vertcat(rolling{:});
candidate_table = table(model_id,family,lambda,parameters, ...
    fitting(:,1),fitting(:,2),fitting(:,3),history_radius, ...
    auto(:,1),auto(:,2),auto(:,4),auto(:,5), ...
    'VariableNames',{'model_id','family','lambda','parameters', ...
    'fit_operator_RMSE','fit_scaled_change_RMSE','augmented_scaled_change_RMSE', ...
    'predictor_history_radius','autonomous_operator_RMSE','autonomous_spectrum_RMSE', ...
    'autonomous_standard_error_Q','autonomous_preserved_error_Q'});
rolling_table = table(model_id,family,lambda,roll(:,1),roll(:,2),roll(:,4),roll(:,5), ...
    'VariableNames',{'model_id','family','lambda','operator_RMSE', ...
    'spectrum_RMSE','standard_error_Q','preserved_error_Q'});

% Frozen is eligible in each comparison. No selection uses rolling or field errors.
labels = ["Independent ridge";"Within-block ridge"];
selected_indices = zeros(2,1);
for j=1:2
    eligible = [1;find(family==labels(j))];
    selected_indices(j) = selectModel(eligible,auto(:,2),lambda);
end
overall_selected_index = selectModel((1:nm)',auto(:,2),lambda);
selected_table = candidate_table(selected_indices,:);
selected_table = addvars(selected_table,labels,'Before',1,'NewVariableNames','comparison');
chosen = unique([1;selected_indices],'stable');
horizon_table = table;
for k=chosen'
    T = array2table([cfg.horizons(:),autonomous{k}], ...
        'VariableNames',{'steps','operator_RMSE','spectrum_RMSE','error_B', ...
        'standard_error_Q','preserved_error_Q','persistence_error_Q','projection_error_Q'});
    T = addvars(T,repmat(k,height(T),1),repmat(family(k),height(T),1), ...
        repmat(lambda(k),height(T),1),'Before',1, ...
        'NewVariableNames',{'model_id','family','lambda'});
    if isempty(horizon_table), horizon_table=T; else, horizon_table=[horizon_table;T]; end %#ok<AGROW>
end
verification_table = table(baseline_reproduction_difference, ...
    max_first_step_difference,max_normal_equation_error);
disp(candidate_table)
disp(rolling_table)
disp(selected_table)
disp(horizon_table)
disp(verification_table)
fprintf('Overall validation choice: %s, lambda %.4g.\n', ...
    family(overall_selected_index),lambda(overall_selected_index));
save(fullfile(out,'linear_controls.mat'),'cfg','source','source_stamp','models', ...
    'C','forecasts','autonomous','rolling','candidate_table','rolling_table', ...
    'selected_table','selected_indices','overall_selected_index','horizon_table', ...
    'verification_table','-v7.3');
writetable(candidate_table,fullfile(out,'candidates.csv'));
writetable(rolling_table,fullfile(out,'rolling.csv'));
writetable(selected_table,fullfile(out,'selected.csv'));
writetable(horizon_table,fullfile(out,'horizons.csv'));
writetable(verification_table,fullfile(out,'verification.csv'));
fprintf('Saved linear controls in %s\n',out);
fprintf('Code 43 finished. Linear models only; validation selection; no test scoring.\n');
fprintf('The history-map radius describes the coefficient predictor, not the flow operator.\n');

if make_plots
    figure('Color','w','Name','Code 43 linear coupling controls', ...
        'Position',[60 100 1450 430]);
    columns=[2 4 5];
    titles={'Matched spectrum RMSE','Standard full-field error', ...
        'Residual-preserved full-field error'};
    for panel=1:3
        subplot(1,3,panel); hold on
        for k=chosen'
            label=char(family(k));
            if k>1, label=sprintf('%s, lambda %.3g',label,lambda(k)); end
            plot(cfg.horizons,autonomous{k}(:,columns(panel)),'o-','DisplayName',label);
        end
        if panel>1
            plot(cfg.horizons,C.frozen(:,6),'k:','DisplayName','Field persistence');
        end
        xlabel('Forecast steps'); ylabel(titles{panel});
        grid on; legend('Location','best');
    end
    drawnow
end

function F = features(history,delta)
F = cat(2,history(:,end,:),diff(history,1,2)./reshape(delta,[],1,1));
end

function model = fitRidge(F,Y,groups,lambda)
model.groups=groups; model.W=cell(size(groups)); model.b=cell(size(groups));
model.lambda=lambda; model.parameters=0; model.normal_equation_error=0;
N=size(Y,2);
for j=1:numel(groups)
    idx=groups{j}; d=numel(idx);
    X=reshape(F(idx,:,:),[],N); target=Y(idx,:);
    xm=mean(X,2); ym=mean(target,2);
    X=X-xm; target=target-ym;
    gram=(X*X')/N; gram=(gram+gram')/2+lambda*eye(size(gram));
    rhs=(target*X')/N;
    W=rhs/gram;
    model.W{j}=W; model.b{j}=ym-W*xm;
    model.parameters=model.parameters+numel(W)+d;
    model.normal_equation_error=max(model.normal_equation_error, ...
        norm(W*gram-rhs,'fro')/max(1,norm(rhs,'fro')));
end
end

function Y = corrections(model,F)
Y=zeros(size(F,1),size(F,3));
for j=1:numel(model.groups)
    idx=model.groups{j}; X=reshape(F(idx,:,:),[],size(F,3));
    Y(idx,:)=model.W{j}*X+model.b{j};
end
end

function [P,Znext] = predictLinear(model,history,s)
F=features(history,s.delta);
last=reshape(history(:,end,:),numel(s.mu),[]);
Znext=last+s.delta.*corrections(model,F);
P=s.mu+s.sigma.*Znext;
end

function [P,B] = linearRollout(model,history,state,C,cfg)
H=max(cfg.horizons); no=size(state,2);
P=NaN(C.q,H,no); B=NaN(C.r,H,no);
for h=1:H
    [a,z]=predictLinear(model,history,C.scales);
    if any(~isfinite(a(:))) || any(~isfinite(z(:))), break; end
    P(:,h,:)=reshape(a,C.q,1,no);
    for j=1:no
        if all(isfinite(state(:,j)))
            state(:,j)=decode(C,a(:,j))*state(:,j);
        else
            state(:,j)=NaN;
        end
    end
    B(:,h,:)=reshape(state,C.r,1,no);
    history=cat(2,history(:,2:end,:),reshape(z,C.q,1,no));
end
end

function [P,B] = observedForecast(model,history,initial,C)
[P,~]=predictLinear(model,history,C.scales);
B=zeros(size(initial));
for j=1:size(P,2), B(:,j)=decode(C,P(:,j))*initial(:,j); end
end

function radius = predictorRadius(model,s,p)
radius=1;
if isempty(model.groups), return; end
radius=0;
for j=1:numel(model.groups)
    idx=model.groups{j}; d=numel(idx); local=s.delta(idx);
    transform=zeros(d*p); transform(1:d,end-d+1:end)=eye(d);
    for h=1:p-1
        rows=h*d+(1:d);
        transform(rows,(h-1)*d+(1:d))=-diag(1./local);
        transform(rows,h*d+(1:d))=diag(1./local);
    end
    last=zeros(d,d*p); last(:,end-d+1:end)=eye(d);
    last=last+diag(local)*model.W{j}*transform;
    companion=[zeros(d*(p-1),d),eye(d*(p-1));last];
    radius=max(radius,max(abs(eig(companion))));
end
end

function best = selectModel(indices,scores,lambda)
other=indices(indices~=1);
[~,order]=sort(lambda(other),'descend');
indices=[1;other(order)]; best=1;
for j=indices(:)'
    if isfinite(scores(j)) && scores(j)<scores(best)-1e-12*max(1,abs(scores(best)))
        best=j;
    end
end
end

function d = relative(a,b)
d=norm(a(:)-b(:))/max(1,norm(b(:)));
end

function path = locateFile(path,message)
if isfile(path), return; end
[name,folder]=uigetfile('*.mat',message);
assert(~isequal(name,0),'No file selected.'); path=fullfile(folder,name);
end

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

