% Code 47: independent ridge predictors for windows 20, 50, and 200.
% Reuses Code 46 cases. Common targets, histories, noise, and ridge grid.
% Select only a predictor within each window. No NN or test evaluation.
clear; clc;
make_plots=true;
base=pwd;
if isfolder(thesis_drive_root()), base=thesis_drive_root(); end
source=fullfile(base,'kolmogorov_high_rank_results','pidmd_shift', ...
    'rank_sweep_36','selected_windows_37','coupling_42', ...
    'window_audit_46','window_audit.mat');
source=locateFile(source,'Select window_audit.mat from Code 46');
A46=load(source,'cfg','case_files','source_stamp');
file43=fullfile(fileparts(fileparts(source)),'linear_43','linear_controls.mat');
file43=locateFile(file43,'Select linear_controls.mat from Code 43');
L43=load(file43,'cfg','C','models','autonomous','rolling','source_stamp');
assert(isequal(A46.source_stamp,L43.source_stamp), ...
    'Codes 43 and 46 must use the same Code 42 preparation.');
cfg.version=1; cfg.windows=[20 50 200];
cfg.p=5; cfg.q=246; cfg.r=50;
cfg.n_fit=320; cfg.n_development=400;
cfg.operator_end_snapshots=201:400;
cfg.fitting_targets=206:320; cfg.validation_targets=321:400;
cfg.origins=[320 340 360 380]; cfg.horizons=[1 5 10 20];
cfg.ridge_candidates=[1e-4 1e-2 1 100];
cfg.history_noise=0.01; cfg.noise_seed=100; cfg.signs=[0 1 -1];
cfg.selection='Within each window: 20-step spectrum; frozen eligible; stronger ridge wins ties';
cfg.inputs='Past normalized coefficients and scaled past differences only';
cfg.penalty='Per-output mean squared correction error plus lambda times squared slopes; bias unpenalized';
cfg.window_selection='None; spectral targets differ between window lengths';
cfg.test_evaluated=false; cfg.previously_explored_record=true;
assert(isequal(cfg.operator_end_snapshots,A46.cfg.operator_end_snapshots) ...
    && isequal(cfg.origins,A46.cfg.origins) && isequal(cfg.horizons,A46.cfg.horizons));
assert(cfg.p==L43.cfg.p && cfg.history_noise==L43.cfg.history_noise ...
    && cfg.noise_seed==L43.cfg.noise_seed ...
    && isequal(cfg.ridge_candidates,L43.cfg.ridge_candidates));
[found,case_ids]=ismember(cfg.windows,A46.cfg.windows); assert(all(found));
out=fullfile(fileparts(source),'linear_47');
if ~isfolder(out), mkdir(out); end
old_rng=rng; rng(cfg.noise_seed,'twister');
noise=cfg.history_noise*randn(cfg.q,cfg.p,numel(cfg.fitting_targets)); rng(old_rng);
info=dir(file43); reference_stamp=[info.bytes info.datenum];
result_files=cell(numel(cfg.windows),1); results=cell(size(result_files));
reference_difference=zeros(1,3);
fprintf('3 windows; frozen plus 4 independent ridge predictors per window.\n');
fprintf('115 clean fitting times and 345 fixed augmented examples per window.\n');
fprintf('Same normalized-history noise; each window retains its fitting-only scales.\n');
fprintf('Only within-window validation selection. No window is selected.\n');

for wi=1:numel(cfg.windows)
    w=cfg.windows(wi);
    case_file=A46.case_files{case_ids(wi)};
    if ~isfile(case_file), case_file=fullfile(fileparts(source),sprintf('window_%03d.mat',w)); end
    case_file=locateFile(case_file,sprintf('Select window_%03d.mat from Code 46',w));
    S=load(case_file,'C','saved_cfg'); C=S.C;
    assert(isequaln(S.saved_cfg,A46.cfg) && C.window_pairs==w ...
        && C.r==cfg.r && C.q==cfg.q && string(C.kind)=="piDMD" ...
        && C.full_rank_all_windows && isequal(C.operator_end_snapshots,cfg.operator_end_snapshots));
    info=dir(case_file); source_stamps=[info.bytes info.datenum;reference_stamp];
    result_files{wi}=fullfile(out,sprintf('window_%03d_linear.mat',w));
    reuse=false;
    if isfile(result_files{wi})
        S=load(result_files{wi},'R');
        reuse=S.R.finished && isequaln(S.R.cfg,cfg) ...
            && isequal(S.R.source_stamps,source_stamps);
        assert(reuse,'Cached inputs or settings changed. Use a new output folder.');
    end
    if reuse
        R=S.R;
        fprintf('Reusing completed window %d.\n',w);
    else
        [D,scale_difference]=prepareData(C,cfg,noise);
        [F,Y]=augmentedData(D,C.scales,cfg.signs);
        assert(size(F,3)==345 && size(Y,2)==345);
        H=max(cfg.horizons); no=numel(cfg.origins);
        V.P=D.autonomous.target_coefficients; V.B=D.autonomous.target_state;
        V.spectra=reshape(C.spectra(:,columns(C,D.autonomous.target_snapshot(:))),C.r,H,no);
        V.geometry=C.geometry; O=V;
        for name={'field_energy','projection_energy','unresolved_energy','persistence_energy'}
            O.geometry.(name{1})=reshape(C.geometry.(['rolling_' name{1}]),1,H,no);
        end
        % Poison later values, leaving the declared fitting scales unchanged.
        changed=C; changed.coefficients(:,C.operator_end_snapshots>cfg.n_fit)=123;
        [Dc,~]=prepareData(changed,cfg,noise);
        future_input_difference=max(relative(Dc.fit.features,D.fit.features), ...
            relative(Dc.fit.target_increment,D.fit.target_increment));
        for j=1:no
            changed=C; changed.coefficients(:,C.operator_end_snapshots>cfg.origins(j))=123;
            z=(changed.coefficients-changed.scales.mu)./changed.scales.sigma;
            e=examples(z,columns(C,cfg.origins(j)+1),cfg.p,C.scales.delta);
            future_input_difference=max(future_input_difference, ...
                relative(e.history,D.autonomous.history(:,:,j)));
        end
        assert(scale_difference<1e-12 && future_input_difference==0);
        models={struct('family',"Frozen DMD",'lambda',NaN,'groups',{{}}, ...
            'W',{{}},'b',{{}},'parameters',0,'normal_equation_error',0)};
        groups=arrayfun(@(j) j,(1:C.q)','UniformOutput',false);
        for lambda=cfg.ridge_candidates
            model=fitRidge(F,Y,groups,lambda); model.family="Independent ridge";
            assert(model.parameters==1476); models{end+1}=model;
        end
        nm=numel(models); autonomous=cell(nm,1); rolling=cell(nm,1);
        forecasts=cell(nm,1); fitting=zeros(nm,3); radius=zeros(nm,1);
        first_step_difference=0; future_prediction_difference=0;
        for k=1:nm
            model=models{k};
            fprintf('Window %d: scoring %s, lambda %.4g...\n',w,model.family,model.lambda);
            [P,B]=linearRollout(model,D.autonomous.history,D.autonomous.initial_state,C,cfg);
            autonomous{k}=scoreForecast(P,B,V,C,cfg);
            forecasts{k}=struct('P',P,'B',B);
            [Pr,Br]=observedForecast(model,D.rolling.history, ...
                C.B(:,D.rolling.origin_snapshot),C);
            steps=1:H:size(Pr,2);
            first_step_difference=max([first_step_difference, ...
                relative(reshape(P(:,1,:),C.q,no),Pr(:,steps)), ...
                relative(reshape(B(:,1,:),C.r,no),Br(:,steps))]);
            m=scoreForecast(reshape(Pr,C.q,H,no),reshape(Br,C.r,H,no),O,C,cfg);
            rolling{k}=m(end,:);
            [Pf,~]=predictLinear(model,D.fit.history,C.scales);
            e=Pf-D.fit.raw_target; clean=e./(C.scales.sigma.*C.scales.delta);
            residual=corrections(model,F)-Y; N=numel(cfg.fitting_targets);
            fitting(k,:)=[sqrt(sum(C.weights.*e.^2,'all')/(C.r^2*N)), ...
                sqrt(sum(C.weights.*clean.^2,'all')/(sum(C.weights)*N)), ...
                sqrt(sum(C.weights.*residual.^2,'all')/(sum(C.weights)*size(Y,2)))];
            radius(k)=predictorRadius(model,C.scales,cfg.p);
            if k==2
                masked=C; masked.coefficients(:)=NaN; masked.B(:)=NaN;
                masked.spectra(:)=NaN; masked.geometry=struct;
                [Pm,Bm]=linearRollout(model,D.autonomous.history,D.autonomous.initial_state,masked,cfg);
                future_prediction_difference=double(~isequaln(Pm,P) || ~isequaln(Bm,B));
            end
        end
        baseline_difference=max(relative(autonomous{1},C.frozen), ...
            relative(rolling{1},C.rolling_previous));
        normal_error=max(cellfun(@(x) x.normal_equation_error,models));
        assert(baseline_difference<1e-8 && first_step_difference<1e-9 ...
            && normal_error<1e-8 && future_prediction_difference==0);
        scores=cellfun(@(x) x(end,2),autonomous);
        lambdas=cellfun(@(x) x.lambda,models);
        selected_index=selectModel((1:nm)',scores,lambdas);
        R=struct('finished',true,'cfg',cfg,'C',C,'D',D,'case_file',case_file, ...
            'source_stamps',source_stamps,'models',{models},'autonomous',{autonomous}, ...
            'rolling',{rolling},'forecasts',{forecasts},'fitting',fitting,'radius',radius, ...
            'selected_index',selected_index,'verification', ...
            [scale_difference,baseline_difference,first_step_difference,normal_error, ...
            future_input_difference,future_prediction_difference]);
        save(result_files{wi},'R','-v7.3');
    end
    if w==200
        assert(relative(C.coefficients,L43.C.coefficients)<1e-12);
        for k=1:numel(R.models)
            if k==1, index=1;
            else
                index=find(cellfun(@(x) x.family=="Independent ridge" ...
                    && x.lambda==R.models{k}.lambda,L43.models));
                assert(isscalar(index));
            end
            for j=1:numel(R.models{k}.W)
                reference_difference(1)=max([reference_difference(1), ...
                    relative(R.models{k}.W{j},L43.models{index}.W{j}), ...
                    relative(R.models{k}.b{j},L43.models{index}.b{j})]);
            end
            reference_difference(2)=max(reference_difference(2), ...
                relative(R.autonomous{k},L43.autonomous{index}));
            reference_difference(3)=max(reference_difference(3), ...
                relative(R.rolling{k},L43.rolling{index}));
        end
        assert(all(reference_difference<1e-8),'Code 43 control was not reproduced.');
    end
    results{wi}=R;
end

% Pool each window's same four origins. These are deterministic ridge fits.
candidate_rows=zeros(15,11); rolling_rows=zeros(15,8); fit_rows=zeros(15,6);
family=strings(15,1); selected_rows=zeros(3,1); check_rows=zeros(3,7);
baseline_rows=zeros(3,9);
horizon_rows=zeros(60,11); selected_horizon_rows=[]; row=0; hr=0;
for wi=1:numel(cfg.windows)
    R=results{wi}; w=cfg.windows(wi); C=R.C;
    for k=1:numel(R.models)
        row=row+1; model=R.models{k}; a=R.autonomous{k}(end,:); b=R.rolling{k};
        family(row)=model.family;
        auto_gain=100*(1-a(2)/C.frozen(end,2));
        rolling_gain=100*(1-b(2)/C.rolling_previous(2));
        candidate_rows(row,:)=[w,k,model.lambda,model.parameters,R.fitting(k,1), ...
            R.radius(k),a(1:2),auto_gain,a(4:5)];
        rolling_rows(row,:)=[w,k,model.lambda,b(1:2),rolling_gain,b(4:5)];
        fit_rows(row,:)=[w,k,model.lambda,R.fitting(k,:)];
        for h=1:numel(cfg.horizons)
            hr=hr+1; m=R.autonomous{k}(h,:);
            horizon_rows(hr,:)=[w,k,model.lambda,cfg.horizons(h),m(1:2), ...
                C.frozen(h,2),m(4:5),m(6:7)];
            if k==R.selected_index, selected_horizon_rows(end+1)=hr; end
        end
        if k==R.selected_index, selected_rows(wi)=row; end
    end
    check_rows(wi,:)=[w,R.verification];
    baseline_rows(wi,:)=[w,C.frozen(end,1:2),C.frozen(end,4:7),C.diagnostic(end,4:5)];
end
candidate_table=array2table(candidate_rows,'VariableNames',{'window_pairs','model_id','lambda', ...
    'parameters','fit_operator_RMSE','predictor_history_radius','autonomous_operator_RMSE', ...
    'autonomous_spectrum_RMSE','autonomous_spectrum_improvement_pct', ...
    'autonomous_standard_Q','autonomous_preserved_Q'});
candidate_table=addvars(candidate_table,family,'After','model_id');
rolling_table=array2table(rolling_rows,'VariableNames',{'window_pairs','model_id','lambda', ...
    'operator_RMSE','spectrum_RMSE','spectrum_improvement_pct','standard_Q','preserved_Q'});
rolling_table=addvars(rolling_table,family,'After','model_id');
fit_table=array2table(fit_rows,'VariableNames',{'window_pairs','model_id','lambda', ...
    'fit_operator_RMSE','fit_scaled_change_RMSE','augmented_scaled_change_RMSE'});
selected_table=candidate_table(selected_rows,:);
horizon_table=array2table(horizon_rows,'VariableNames',{'window_pairs','model_id','lambda','steps', ...
    'operator_RMSE','spectrum_RMSE','frozen_spectrum_RMSE','standard_Q','preserved_Q', ...
    'persistence_Q','projection_Q'});
selected_horizon_table=horizon_table(selected_horizon_rows,:);
verification_table=array2table(check_rows,'VariableNames',{'window_pairs','scale_difference', ...
    'baseline_difference','first_step_difference','normal_equation_error', ...
    'future_input_difference','future_prediction_difference'});
baseline_table=array2table(baseline_rows,'VariableNames',{'window_pairs','frozen_operator_RMSE', ...
    'frozen_spectrum_RMSE','frozen_standard_Q','frozen_preserved_Q','persistence_Q','projection_Q', ...
    'measured_operator_standard_Q','measured_operator_preserved_Q'});
reference_table=array2table(reference_difference,'VariableNames',{'max_code43_weight_difference', ...
    'max_code43_autonomous_difference','max_code43_rolling_difference'});
disp(baseline_table)
disp(candidate_table)
disp(rolling_table)
disp(selected_table)
disp(verification_table)
disp(reference_table)
save(fullfile(out,'linear_window_controls.mat'),'cfg','source','file43','result_files', ...
    'candidate_table','rolling_table','fit_table','selected_table','horizon_table', ...
    'selected_horizon_table','verification_table','baseline_table','reference_table','-v7.3');
for name={'candidate_table','rolling_table','fit_table','selected_table','horizon_table', ...
        'selected_horizon_table','verification_table','baseline_table','reference_table'}
    writetable(eval(name{1}),fullfile(out,[name{1} '.csv']));
end
fprintf('Saved Code 47 results in %s\n',out);
fprintf('Positive improvement percentages mean lower RMSE than the corresponding baseline.\n');
fprintf('Selection is within each window, using only autonomous validation spectrum error.\n');
fprintf('No window was selected. Raw spectral errors have different targets across windows.\n');
fprintf('The history-map radius describes the coefficient predictor, not the flow operator.\n');
fprintf('Code 47 finished. Linear fits only; no NN training or test scoring.\n');

if make_plots
    colors=lines(3);
    f=figure('Visible','off','Color','w','Position',[40 70 1450 460]);
    tiles=tiledlayout(f,1,3,'TileSpacing','compact');
    for wi=1:3
        ax=nexttile(tiles); hold(ax,'on'); R=results{wi};
        auto=zeros(4,1); roll=auto;
        for k=2:5
            auto(k-1)=R.autonomous{k}(end,2)/R.C.frozen(end,2);
            roll(k-1)=R.rolling{k}(2)/R.C.rolling_previous(2);
        end
        semilogx(ax,cfg.ridge_candidates,auto,'o-','DisplayName','Autonomous 20-step');
        semilogx(ax,cfg.ridge_candidates,roll,'s--','DisplayName','Rolling one-step');
        set(ax,'XScale','log'); yline(ax,1,'k:','DisplayName','Own baseline');
        xlabel(ax,'Ridge penalty'); ylabel(ax,'Spectral RMSE / corresponding baseline');
        title(ax,sprintf('w = %d',cfg.windows(wi))); grid(ax,'on'); legend(ax,'Location','best');
    end
    saveNative(f,out,1);
    f=figure('Visible','off','Color','w','Position',[40 70 1250 470]);
    tiles=tiledlayout(f,1,2,'TileSpacing','compact');
    for panel=1:2
        ax=nexttile(tiles); hold(ax,'on');
        for wi=1:3
            R=results{wi}; k=R.selected_index;
            plot(ax,cfg.horizons,R.autonomous{k}(:,3+panel),'o-', ...
                'Color',colors(wi,:),'DisplayName',sprintf('w=%d selected: %s',cfg.windows(wi),R.models{k}.family));
            plot(ax,cfg.horizons,R.C.frozen(:,3+panel),'--','Color',colors(wi,:), ...
                'DisplayName',sprintf('w=%d frozen',cfg.windows(wi)));
        end
        plot(ax,cfg.horizons,R.C.frozen(:,6),'k:','DisplayName','Field persistence');
        if panel==1, ylabel(ax,'Standard full-field error');
        else, ylabel(ax,'Preserved-residual field error'); end
        xlabel(ax,'Forecast prefix (steps)'); grid(ax,'on'); legend(ax,'Location','best');
    end
    saveNative(f,out,2);
    f=figure('Visible','off','Color','w','Position',[40 70 950 500]);
    ax=axes('Parent',f); hold(ax,'on');
    for wi=1:3
        R=results{wi}; k=R.selected_index;
        plot(ax,cfg.horizons,R.autonomous{k}(:,2)./R.C.frozen(:,2),'o-', ...
            'Color',colors(wi,:),'DisplayName',sprintf('w=%d selected: %s',cfg.windows(wi),R.models{k}.family));
    end
    yline(ax,1,'k:','DisplayName','Own frozen-DMD baseline');
    xlabel(ax,'Forecast prefix (steps)'); ylabel(ax,'Spectral RMSE / own frozen-DMD baseline');
    grid(ax,'on'); legend(ax,'Location','best'); saveNative(f,out,3);
end

function [D,difference]=prepareData(C,cfg,noise)
fit=columns(C,201:320); a=C.coefficients(:,fit);
mu=mean(a,2); sigma=max(std(a,0,2),1e-6); zfit=(a-mu)./sigma;
delta=max(std(diff(zfit,1,2),0,2),1e-3);
difference=max([relative(mu,C.scales.mu),relative(sigma,C.scales.sigma),relative(delta,C.scales.delta)]);
z=(C.coefficients-C.scales.mu)./C.scales.sigma;
D.fit=examples(z,columns(C,cfg.fitting_targets),cfg.p,C.scales.delta);
D.fit.raw_target=C.coefficients(:,columns(C,cfg.fitting_targets));
D.fit.history_noise=noise; D.fit.augmentation_signs=cfg.signs;
D.fit.target_snapshot=cfg.fitting_targets; D.fit.origin_snapshot=cfg.fitting_targets-1;
D.rolling=examples(z,columns(C,cfg.validation_targets),cfg.p,C.scales.delta);
D.rolling.target_snapshot=cfg.validation_targets; D.rolling.origin_snapshot=cfg.validation_targets-1;
initial=examples(z,columns(C,cfg.origins+1),cfg.p,C.scales.delta);
H=max(cfg.horizons); no=numel(cfg.origins);
D.autonomous.history=initial.history; D.autonomous.features=initial.features;
D.autonomous.initial_state=C.B(:,cfg.origins);
D.autonomous.origin_snapshot=cfg.origins;
D.autonomous.target_snapshot=(1:H)'+cfg.origins;
indices=columns(C,D.autonomous.target_snapshot(:));
D.autonomous.target_coefficients=reshape(C.coefficients(:,indices),C.q,H,no);
D.autonomous.target_state=reshape(C.B(:,D.autonomous.target_snapshot(:)),C.r,H,no);
D.window_pairs=C.window_pairs;
assert(isequal(D.autonomous.target_snapshot(:)',cfg.validation_targets));
end

function index=columns(C,snapshots)
[found,index]=ismember(snapshots,C.operator_end_snapshots);
assert(all(found(:)),'Requested operator snapshot is unavailable.');
end

function [F,Y]=augmentedData(D,s,signs)
q=size(D.fit.history,1); p=size(D.fit.history,2); N=size(D.fit.history,3);
F=zeros(q,p,N*numel(signs)); Y=zeros(q,N*numel(signs));
for j=1:numel(signs)
    rows=(j-1)*N+(1:N); history=D.fit.history+signs(j)*D.fit.history_noise;
    F(:,:,rows)=features(history,s.delta);
    Y(:,rows)=(D.fit.target_z-reshape(history(:,end,:),q,N))./s.delta;
end
assert(relative(F(:,:,1:N),D.fit.features)<1e-12 ...
    && relative(Y(:,1:N),D.fit.target_increment)<1e-12);
end

function E = examples(Z,targets,p,delta)
q = size(Z,1); N = numel(targets);
E.history = zeros(q,p,N);
for j = 1:N
    E.history(:,:,j) = Z(:,targets(j)-p:targets(j)-1);
end
E.features = cat(2,E.history(:,end,:), ...
    diff(E.history,1,2)./reshape(delta,q,1,1));
E.target_z = Z(:,targets);
last = reshape(E.history(:,end,:),q,N);
E.target_increment = (E.target_z-last)./delta;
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

function saveNative(f,folder,index)
prefix=fullfile(folder, ...
    sprintf('kolmogorov_flow_47_linear_windows__figure_%02d',index));
drawnow;
savefig(f,[prefix '.fig']);
for format={'pdf','png'}
    g=[];
    try
        % Each export uses its own hidden copy of the saved MATLAB figure.
        g=openfig([prefix '.fig'],'new','invisible');
        set(g,'Units','inches'); position=get(g,'Position');
        set(g,'PaperUnits','inches','PaperPosition',[0 0 position(3:4)], ...
            'PaperSize',position(3:4));
        drawnow;
        if strcmp(format{1},'pdf')
            print(g,[prefix '.pdf'],'-dpdf','-painters');
        else
            print(g,[prefix '.png'],'-dpng','-r180');
        end
        fprintf('Saved %s.%s\n',prefix,format{1});
    catch ME
        warning('Code47:PlotExport','Could not export %s: %s',format{1},ME.message);
    end
    if isgraphics(g,'figure'), close(g); end
end
if isgraphics(f,'figure'), set(f,'Visible','on'); end
end
