% Code 48: same shared 57-parameter NN, shorter piDMD windows.
% 20 new fits: windows 20/50 x two L2 values x five paired seeds.
% Window 200 is read from Code 44. Validation only. No test evaluation.
clear; clc;
make_plots=true;
assert(exist('lbfgsupdate','file')~=0,'lbfgsupdate is required.');
base=pwd;
if isfolder(thesis_drive_root()), base=thesis_drive_root(); end
source47=fullfile(base,'kolmogorov_high_rank_results','pidmd_shift', ...
    'rank_sweep_36','selected_windows_37','coupling_42', ...
    'window_audit_46','linear_47','linear_window_controls.mat');
source47=locateFile(source47,'Select linear_window_controls.mat from Code 47');
P47=load(source47,'cfg','result_files');
root42=fileparts(fileparts(fileparts(source47)));
file44=locateFile(fullfile(root42,'nn_44','neural_comparison.mat'), ...
    'Select neural_comparison.mat from Code 44');
P44=load(file44,'cfg','C','layouts','run_files','source','source_stamps','selected_table');
file42=fullfile(root42,'coupling_prepared.mat');
if ~isfile(file42), file42=P44.source; end
file42=locateFile(file42,'Select coupling_prepared.mat from Code 42');
P42=load(file42,'D');
L=P44.layouts{1};
assert(L.model==1 && L.parameters==57 && L.q==246 && L.p==5 ...
    && L.width==8 && numel(L.parts)==1 && L.parts{1}.mode=="shared");
cfg.version=1; cfg.windows=[20 50 200]; cfg.training_windows=[20 50];
cfg.p=5; cfg.width=8; cfg.parameters=57; cfg.r=50; cfg.q=246;
cfg.architecture='Shared scalar NN across operator coefficients';
cfg.seeds=1:5; cfg.l2_candidates=[1e-6 1e-4]; cfg.budgets=[0 1 10 20 40 80];
cfg.origins=[320 340 360 380]; cfg.horizons=[1 5 10 20];
cfg.fitting_targets=206:320; cfg.validation_targets=321:400;
cfg.noise_seed=100; cfg.history_noise=0.01; cfg.signs=[0 1 -1];
cfg.loss=P44.cfg.training_loss; cfg.penalty=P44.cfg.penalty;
cfg.optimizer=P44.cfg.optimizer; cfg.feedback=P44.cfg.feedback;
cfg.selection='One L2 and budget per window; mean 20-step spectral RMSE over five seeds';
cfg.ties='Frozen, earlier budget, stronger L2';
cfg.window_selection='None; compare gains to each window own baselines';
cfg.test_evaluated=false; cfg.previously_explored_record=true;
assert(isequal(cfg.windows,P47.cfg.windows) && cfg.p==P47.cfg.p ...
    && cfg.noise_seed==P47.cfg.noise_seed && cfg.history_noise==P47.cfg.history_noise ...
    && isequal(cfg.origins,P47.cfg.origins) && isequal(cfg.horizons,P47.cfg.horizons));
assert(isequal(cfg.seeds,P44.cfg.seeds) && isequal(cfg.budgets,P44.cfg.budgets) ...
    && isequal(cfg.l2_candidates,P44.cfg.l2_candidates) && cfg.width==P44.cfg.width);
out=fullfile(fileparts(fileparts(source47)),'nn_48');
if ~isfolder(out), mkdir(out); end
nw=3; nl=2; ns=5; nb=numel(cfg.budgets); nh=numel(cfg.horizons);
data=cell(nw,1); data_files=cell(nw,1); stamps=zeros(nw,2);
V=cell(nw,1); O=cell(nw,1); F=cell(nw,1); Y=cell(nw,1);
checks=zeros(nw,4); run_files=cell(nw,nl,ns);

% Reuse the exact prepared examples and scales from Code 47.
for wi=1:nw
    data_files{wi}=P47.result_files{wi};
    if ~isfile(data_files{wi})
        data_files{wi}=fullfile(fileparts(source47), ...
            sprintf('window_%03d_linear.mat',cfg.windows(wi)));
    end
    data_files{wi}=locateFile(data_files{wi},'Select the matching Code 47 window result');
    S=load(data_files{wi},'R'); data{wi}=S.R; R=S.R;
    info=dir(data_files{wi}); stamps(wi,:)=[info.bytes info.datenum];
    C=R.C; D=R.D;
    assert(R.finished && isequaln(R.cfg,P47.cfg) && C.window_pairs==cfg.windows(wi) ...
        && C.r==cfg.r && C.q==cfg.q && string(C.kind)=="piDMD" ...
        && C.dimension==2 && all(R.verification([5 6])==0));
    assert(isequaln(C.B,data{1}.C.B) && isequaln(C.blocks,data{1}.C.blocks) ...
        && isequaln(C.weights,data{1}.C.weights) && isequaln(C.shift,data{1}.C.shift) ...
        && isequaln(C.geometry,data{1}.C.geometry),'Spatial coordinates changed.');
    assert(isequal(D.fit.target_snapshot,cfg.fitting_targets) ...
        && isequal(D.rolling.target_snapshot,cfg.validation_targets) ...
        && isequal(D.autonomous.target_snapshot(:)',cfg.validation_targets));
    assert(isequal(D.fit.augmentation_signs,cfg.signs) ...
        && isequal(D.fit.history_noise,data{1}.D.fit.history_noise));
    [F{wi},Y{wi}]=augmentedData(D,C.scales,cfg.signs);
    [V{wi},O{wi}]=validationData(C,D,cfg);
    assert(size(F{wi},3)==345 && size(Y{wi},2)==345);
    t=initialize(L,1);
    [P,B]=nnRollout(t,L,D.autonomous.history,D.autonomous.initial_state,C,cfg);
    m=scoreForecast(P,B,V{wi},C,cfg);
    r=rollingMetrics(t,L,D,C,cfg,O{wi});
    checks(wi,1)=max(relative(m,C.frozen),relative(r,C.rolling_previous));
    checks(wi,2)=norm(network(t,F{wi},L),'fro');
    probe=t; probe(L.parts{1}.index{4})=0.001;
    [P,B]=nnRollout(probe,L,D.autonomous.history,D.autonomous.initial_state,C,cfg);
    masked=C; masked.coefficients(:)=NaN; masked.B(:)=NaN;
    masked.spectra(:)=NaN; masked.geometry=struct;
    [Pm,Bm]=nnRollout(probe,L,D.autonomous.history,D.autonomous.initial_state,masked,cfg);
    checks(wi,3)=double(~isequaln(Pm,P) || ~isequaln(Bm,B));
end
assert(all(checks(:,1)<1e-8) && all(checks(:,2:3)==0,'all'));
reference_data_difference=preparedDifference(data{3}.D,P42.D);
reference_data_difference=max([reference_data_difference, ...
    relative(data{3}.C.coefficients,P44.C.coefficients), ...
    relative(data{3}.C.B,P44.C.B),relative(data{3}.C.spectra,P44.C.spectra), ...
    relative(data{3}.C.weights,P44.C.weights)]);
assert(reference_data_difference<1e-12 ...
    && isequaln(data{3}.C.geometry,P44.C.geometry),'Code 44 control data differ.');
gradient_check_table=checkSharedGradient(L);
disp(gradient_check_table)

% Validate and reuse all ten original shared-NN runs. Never overwrite them.
control_runs=cell(nl,ns); objective_difference=0; control_metric_difference=0;
initial_weight_difference=0;
for ell=1:nl
    for s=1:ns
        path=P44.run_files{1,ell,s};
        if ~isfile(path)
            path=fullfile(fileparts(file44),sprintf('model_1_penalty_%d_seed_%d.mat',ell,cfg.seeds(s)));
        end
        S=load(path,'run'); run=S.run;
        assert(run.finished && isequaln(run.cfg,P44.cfg) ...
            && isequal(run.source_stamps,P44.source_stamps) ...
            && run.lambda==cfg.l2_candidates(ell) && run.seed==cfg.seeds(s));
        initial_weight_difference=max(initial_weight_difference, ...
            relative(run.initial_theta,initialize(L,cfg.seeds(s))));
        for b=1:nb
            cp=run.checkpoints{b}; assert(cp.budget==cfg.budgets(b));
            value=nnLoss(cp.theta,F{3},Y{3},data{3}.C.weights,L,run.lambda);
            objective_difference=max(objective_difference,relative(value,cp.objective));
        end
        C=data{3}.C; D=data{3}.D; cp=run.checkpoints{end};
        [P,B]=nnRollout(cp.theta,L,D.autonomous.history,D.autonomous.initial_state,C,cfg);
        m=scoreForecast(P,B,V{3},C,cfg);
        r=rollingMetrics(cp.theta,L,D,C,cfg,O{3});
        control_metric_difference=max([control_metric_difference, ...
            relative(m,cp.metrics),relative(r,run.final_rolling)]);
        control_runs{ell,s}=run; run_files{3,ell,s}=path;
        fprintf('Checked existing 200-pair NN: lambda %.1g, seed %d.\n',run.lambda,run.seed);
    end
end
assert(initial_weight_difference==0 && objective_difference<1e-10 ...
    && control_metric_difference<1e-8,'Code 44 control verification failed.');
fprintf('\n20 new runs: windows 20/50, two L2 values, five paired seeds.\n');
fprintf('The same 57 parameters, operator loss, optimizer, noise, and budgets as Code 44.\n');
fprintf('Completed runs are reused. Unfinished runs restart from their original seed.\n');

for wi=1:2
    C=data{wi}.C; D=data{wi}.D; w=cfg.windows(wi);
    for ell=1:nl
        lambda=cfg.l2_candidates(ell);
        loss_function=@(t) nnLoss(t,F{wi},Y{wi},C.weights,L,lambda);
        for s=1:ns
            seed=cfg.seeds(s);
            path=fullfile(out,sprintf('window_%03d_penalty_%d_seed_%d.mat',w,ell,seed));
            run_files{wi,ell,s}=path;
            if isfile(path)
                old=load(path,'run');
                assert(isequaln(old.run.cfg,cfg) && isequaln(old.run.layout,L) ...
                    && isequal(old.run.data_stamp,stamps(wi,:)));
                if old.run.finished
                    fprintf('Reusing window %d, lambda %.1g, seed %d.\n',w,lambda,seed);
                    continue
                end
            end
            t=initialize(L,seed); solver=lbfgsState(HistorySize=20);
            run=struct('cfg',cfg,'layout',L,'window_pairs',w,'lambda',lambda, ...
                'seed',seed,'data_stamp',stamps(wi,:),'initial_theta',t, ...
                'finished',false,'checkpoints',{cell(nb,1)});
            updates=0; stopped=false; status="active";
            fprintf('\nTraining w=%d, lambda %.1g, seed %d...\n',w,lambda,seed);
            for b=1:nb
                budget=cfg.budgets(b);
                while updates<budget && ~stopped
                    [candidate,next_solver]=lbfgsupdate(t,loss_function,solver, ...
                        LineSearchMethod="strong-wolfe",MaxNumLineSearchIterations=40);
                    diagnostic=[double(next_solver.Loss),double(next_solver.GradientsNorm),double(next_solver.StepNorm)];
                    if any(~isfinite(diagnostic)) || any(~isfinite(candidate(:)))
                        stopped=true; status="nonfinite solver result"; break
                    end
                    if string(next_solver.LineSearchStatus)=="failed"
                        stopped=true; status="line search failed"; break
                    end
                    t=candidate; solver=next_solver; updates=updates+1;
                    if updates==1 || mod(updates,10)==0
                        fprintf('  Completed %d updates.\n',updates);
                    end
                    if diagnostic(2)<1e-9 || diagnostic(3)<1e-12
                        stopped=true; status="converged";
                    end
                end
                metrics=C.frozen;
                if updates>0
                    [P,B]=nnRollout(t,L,D.autonomous.history,D.autonomous.initial_state,C,cfg);
                    metrics=scoreForecast(P,B,V{wi},C,cfg);
                end
                [Pf,~]=predictNext(t,L,D.fit.history,C.scales);
                e=Pf-D.fit.raw_target; scaled=e./(C.scales.sigma.*C.scales.delta);
                cp=struct('theta',t,'budget',budget,'actual_updates',updates,'status',status, ...
                    'objective',loss_function(t),'fit_operator_RMSE', ...
                    sqrt(sum(C.weights.*e.^2,'all')/(C.r^2*115)), ...
                    'fit_scaled_change_RMSE',sqrt(sum(C.weights.*scaled.^2,'all')/(sum(C.weights)*115)), ...
                    'metrics',metrics);
                run.checkpoints{b}=cp; save(path,'run','-v7.3');
                fprintf('  Budget %d, updates %d: spectrum %.6g, standard field %.6g.\n', ...
                    budget,updates,metrics(end,2),metrics(end,4));
            end
            run.final_rolling=rollingMetrics(t,L,D,C,cfg,O{wi});
            run.finished=true; save(path,'run','-v7.3');
        end
    end
end

% Collect all five seeds without discarding unsuccessful forecasts.
A=zeros(nh,7,nw,nl,ns,nb); fit=zeros(nw,nl,ns,nb);
scaled=fit; actual_updates=fit; objectives=fit;
final_rolling=zeros(nw,nl,ns,7);
for wi=1:nw
    for ell=1:nl
        for s=1:ns
            if wi==3, run=control_runs{ell,s};
            else
                S=load(run_files{wi,ell,s},'run'); run=S.run;
                assert(run.finished && isequaln(run.cfg,cfg) ...
                    && isequal(run.data_stamp,stamps(wi,:)));
            end
            initial_weight_difference=max(initial_weight_difference, ...
                relative(run.initial_theta,initialize(L,cfg.seeds(s))));
            final_rolling(wi,ell,s,:)=reshape(run.final_rolling,1,1,1,7);
            for b=1:nb
                cp=run.checkpoints{b}; A(:,:,wi,ell,s,b)=cp.metrics;
                fit(wi,ell,s,b)=cp.fit_operator_RMSE;
                scaled(wi,ell,s,b)=cp.fit_scaled_change_RMSE;
                actual_updates(wi,ell,s,b)=cp.actual_updates;
                objectives(wi,ell,s,b)=cp.objective;
            end
        end
    end
end
assert(initial_weight_difference==0);
rows=zeros(nw*nl*nb,16); row=0;
for wi=1:nw
    for ell=1:nl
        for b=1:nb
            row=row+1; m=reshape(A(end,:,wi,ell,:,b),7,ns)';
            rows(row,:)=[cfg.windows(wi),ell,b,cfg.l2_candidates(ell),cfg.budgets(b),57, ...
                mean(actual_updates(wi,ell,:,b),'all'),mean(fit(wi,ell,:,b),'all'), ...
                mean(m(:,1)),mean(m(:,2)),std(m(:,2)), ...
                100*(1-mean(m(:,2))/data{wi}.C.frozen(end,2)), ...
                mean(m(:,4)),mean(m(:,5)),sum(actual_updates(wi,ell,:,b)>0,'all'),wi==3];
        end
    end
end
candidate_table=array2table(rows,'VariableNames',{'window_pairs','penalty_id','budget_id','lambda', ...
    'budget','parameters','mean_updates','fit_operator_RMSE','operator_RMSE','spectrum_RMSE', ...
    'std_spectrum_RMSE','spectrum_improvement_pct','standard_Q','preserved_Q','n_trained','reused_code44'});
candidate_table.reused_code44=logical(candidate_table.reused_code44);
selected_rows=zeros(nw,1); final_rows=zeros(nw,1);
for wi=1:nw
    eligible=find(candidate_table.window_pairs==cfg.windows(wi));
    [~,order]=sortrows([candidate_table.budget(eligible),-candidate_table.lambda(eligible)],[1 2]);
    eligible=eligible(order); best=eligible(1);
    for j=eligible(:)'
        if isfinite(candidate_table.spectrum_RMSE(j)) ...
                && candidate_table.spectrum_RMSE(j)<candidate_table.spectrum_RMSE(best)-1e-12
            best=j;
        end
    end
    selected_rows(wi)=best;
    final_rows(wi)=find(candidate_table.window_pairs==cfg.windows(wi) ...
        & candidate_table.penalty_id==candidate_table.penalty_id(best) ...
        & candidate_table.budget==cfg.budgets(end));
end
selected_table=candidate_table(selected_rows,:);
final_budget_table=candidate_table(final_rows,:);
old_selected=P44.selected_table(P44.selected_table.model_id==1,:);
assert(isscalar(old_selected.budget) && selected_table.budget(3)==old_selected.budget ...
    && selected_table.lambda(3)==old_selected.lambda,'Code 44 selection differs.');
selected_metrics=zeros(nh,7,nw,ns); selected_rolling=zeros(nw,ns,7);
seed_rows=zeros(nw*ns,11); row=0;
for wi=1:nw
    C=data{wi}.C; D=data{wi}.D;
    ell=selected_table.penalty_id(wi); b=selected_table.budget_id(wi);
    for s=1:ns
        if wi==3, run=control_runs{ell,s};
        else, S=load(run_files{wi,ell,s},'run'); run=S.run; end
        cp=run.checkpoints{b}; selected_metrics(:,:,wi,s)=cp.metrics;
        if b==nb, rolling=run.final_rolling;
        elseif cp.actual_updates==0, rolling=C.rolling_previous;
        else, rolling=rollingMetrics(cp.theta,L,D,C,cfg,O{wi}); end
        selected_rolling(wi,s,:)=reshape(rolling,1,1,7);
        [P,B]=nnRollout(cp.theta,L,D.autonomous.history,D.autonomous.initial_state,C,cfg);
        [Pr,Br]=rollingForecast(cp.theta,L,D.rolling.history,C.B(:,D.rolling.origin_snapshot),C);
        checks(wi,4)=max(checks(wi,4),firstDifference(P,B,Pr,Br,C,max(cfg.horizons)));
        row=row+1; m=cp.metrics(end,:);
        seed_rows(row,:)=[cfg.windows(wi),cfg.seeds(s),run.lambda,cp.budget,cp.actual_updates, ...
            m(1:2),m(4:5),rolling(2),rolling(4)];
    end
end
assert(all(checks(:,4)<1e-9));
selected_seed_table=array2table(seed_rows,'VariableNames',{'window_pairs','seed','lambda','budget', ...
    'updates','operator_RMSE','spectrum_RMSE','standard_Q','preserved_Q','rolling_spectrum_RMSE','rolling_standard_Q'});
comparison=zeros(nw,10); rolling_rows=zeros(nw,8); final_rolling_rows=zeros(nw*nl,10);
horizon_rows=zeros(nw*nh,12); row=0; fr=0;
for wi=1:nw
    C=data{wi}.C; ridge=data{wi}.autonomous{data{wi}.selected_index};
    m=reshape(selected_metrics(end,:,wi,:),7,ns)';
    comparison(wi,:)=[cfg.windows(wi),selected_table.budget(wi),mean(m(:,2)), ...
        C.frozen(end,2),ridge(end,2),mean(m(:,4)),C.frozen(end,4),ridge(end,4), ...
        C.frozen(end,6),C.diagnostic(end,4)];
    mr=reshape(selected_rolling(wi,:,:),ns,7);
    rolling_rows(wi,:)=[cfg.windows(wi),mean(mr(:,1)),mean(mr(:,2)),std(mr(:,2)), ...
        100*(1-mean(mr(:,2))/C.rolling_previous(2)),mean(mr(:,4)),mean(mr(:,5)),C.rolling_previous(2)];
    for ell=1:nl
        fr=fr+1; mr=reshape(final_rolling(wi,ell,:,:),ns,7);
        final_rolling_rows(fr,:)=[cfg.windows(wi),cfg.l2_candidates(ell),cfg.budgets(end), ...
            mean(actual_updates(wi,ell,:,end),'all'),mean(mr(:,1)),mean(mr(:,2)),std(mr(:,2)), ...
            100*(1-mean(mr(:,2))/C.rolling_previous(2)),mean(mr(:,4)),mean(mr(:,5))];
    end
    for h=1:nh
        row=row+1; m=reshape(selected_metrics(h,:,wi,:),7,ns)';
        horizon_rows(row,:)=[cfg.windows(wi),cfg.horizons(h),mean(m(:,1)),mean(m(:,2)),std(m(:,2)), ...
            C.frozen(h,2),ridge(h,2),mean(m(:,4)),mean(m(:,5)),std(m(:,5)), ...
            C.frozen(h,6),sum(m(:,2)<C.frozen(h,2)-1e-12)];
    end
end
comparison_table=array2table(comparison,'VariableNames',{'window_pairs','NN_budget','NN_spectrum_RMSE', ...
    'frozen_spectrum_RMSE','ridge_policy_spectrum_RMSE','NN_standard_Q','frozen_standard_Q', ...
    'ridge_policy_standard_Q','persistence_Q','measured_operator_standard_Q'});
rolling_table=array2table(rolling_rows,'VariableNames',{'window_pairs','operator_RMSE','spectrum_RMSE', ...
    'std_spectrum_RMSE','spectrum_improvement_pct','standard_Q','preserved_Q','previous_spectrum_RMSE'});
final_rolling_table=array2table(final_rolling_rows,'VariableNames',{'window_pairs','lambda','budget', ...
    'mean_updates','operator_RMSE','spectrum_RMSE','std_spectrum_RMSE', ...
    'spectrum_improvement_pct','standard_Q','preserved_Q'});
horizon_table=array2table(horizon_rows,'VariableNames',{'window_pairs','steps','operator_RMSE', ...
    'spectrum_RMSE','std_spectrum_RMSE','frozen_spectrum_RMSE','ridge_policy_spectrum_RMSE', ...
    'standard_Q','preserved_Q','std_preserved_Q','persistence_Q','n_better_frozen_spectrum'});
verification_table=array2table([cfg.windows(:),checks],'VariableNames',{'window_pairs', ...
    'baseline_difference','initial_output_norm','future_prediction_difference','first_step_difference'});
reference_table=table(reference_data_difference,initial_weight_difference,objective_difference,control_metric_difference);
disp(selected_table)
disp(comparison_table)
disp(final_budget_table)
disp(rolling_table)
disp(final_rolling_table)
disp(verification_table)
disp(reference_table)
save(fullfile(out,'short_window_NN_comparison.mat'),'cfg','L','source47','file44','file42', ...
    'data_files','stamps','run_files','gradient_check_table','candidate_table','selected_table', ...
    'comparison_table','final_budget_table','selected_seed_table','rolling_table','final_rolling_table', ...
    'horizon_table','verification_table','reference_table','A','fit','scaled','actual_updates', ...
    'objectives','final_rolling','selected_metrics','selected_rolling','-v7.3');
for name={'gradient_check_table','candidate_table','selected_table','comparison_table','final_budget_table', ...
        'selected_seed_table','rolling_table','final_rolling_table','horizon_table','verification_table','reference_table'}
    writetable(eval(name{1}),fullfile(out,[name{1} '.csv']));
end
fprintf('\nSaved Code 48 results in %s\n',out);
fprintf('Exactly 20 new fits; the 200-pair NN control was reused.\n');
fprintf('Means are errors across all five seeds, not operator ensembles.\n');
fprintf('Budget zero is frozen DMD. Final-budget controls are also reported.\n');
fprintf('No window was selected. Validation only; no fresh test scoring.\n');

if make_plots
    colors=lines(nw);
    f=figure('Visible','off','Color','w','Position',[40 70 1450 460]);
    tiles=tiledlayout(f,1,nw,'TileSpacing','compact');
    for wi=1:nw
        ax=nexttile(tiles); hold(ax,'on');
        for ell=1:nl
            values=zeros(nb,ns);
            for b=1:nb, values(b,:)=reshape(A(end,2,wi,ell,:,b),1,ns); end
            values=values/data{wi}.C.frozen(end,2);
            errorbar(ax,cfg.budgets(:),mean(values,2),std(values,0,2),'o-', ...
                'DisplayName',sprintf('lambda %.1g',cfg.l2_candidates(ell)));
        end
        yline(ax,1,'k:','DisplayName','Frozen DMD');
        title(ax,sprintf('w=%d',cfg.windows(wi))); xlabel(ax,'Update budget');
        ylabel(ax,'Spectrum RMSE / own frozen baseline'); grid(ax,'on'); legend(ax,'Location','best');
    end
    saveNative(f,out,1);
    f=figure('Visible','off','Color','w','Position',[40 70 1450 470]);
    tiles=tiledlayout(f,1,3,'TileSpacing','compact');
    for panel=1:3
        ax=nexttile(tiles); hold(ax,'on');
        for wi=1:nw
            C=data{wi}.C; col=2; if panel>1, col=panel+2; end
            values=reshape(selected_metrics(:,col,wi,:),nh,ns);
            if panel==1, values=values./C.frozen(:,2); end
            label=sprintf('w=%d, NN budget %d',cfg.windows(wi),selected_table.budget(wi));
            if selected_table.budget(wi)==0, label=sprintf('w=%d, frozen retained',cfg.windows(wi)); end
            errorbar(ax,cfg.horizons(:),mean(values,2),std(values,0,2),'o-', ...
                'Color',colors(wi,:),'DisplayName',label);
            if panel>1
                plot(ax,cfg.horizons,C.frozen(:,col),'--','Color',colors(wi,:), ...
                    'DisplayName',sprintf('w=%d frozen',cfg.windows(wi)));
            end
        end
        if panel==1
            yline(ax,1,'k:','DisplayName','Own frozen baseline'); ylabel(ax,'Spectrum RMSE / own frozen baseline');
        else
            plot(ax,cfg.horizons,C.frozen(:,6),'k:','DisplayName','Field persistence');
            if panel==2, ylabel(ax,'Standard full-field error'); else, ylabel(ax,'Preserved-residual field error'); end
        end
        xlabel(ax,'Forecast prefix (steps)'); grid(ax,'on'); legend(ax,'Location','best');
    end
    saveNative(f,out,2);
    f=figure('Visible','off','Color','w','Position',[40 70 1150 470]);
    tiles=tiledlayout(f,1,2,'TileSpacing','compact');
    for panel=1:2
        ax=nexttile(tiles); hold(ax,'on');
        for ell=1:nl
            m=zeros(nw,ns);
            for wi=1:nw
                if panel==1
                    m(wi,:)=reshape(final_rolling(wi,ell,:,2),1,ns)/data{wi}.C.rolling_previous(2);
                else
                    m(wi,:)=reshape(A(end,2,wi,ell,:,end),1,ns)/data{wi}.C.frozen(end,2);
                end
            end
            errorbar(ax,(1:nw)'+0.05*(ell-1.5),mean(m,2),std(m,0,2),'o-', ...
                'DisplayName',sprintf('lambda %.1g',cfg.l2_candidates(ell)));
        end
        yline(ax,1,'k:','DisplayName','Own baseline');
        xticks(ax,1:nw); xticklabels(ax,"w="+string(cfg.windows));
        if panel==1, title(ax,'Rolling one-step, budget 80'); else, title(ax,'Autonomous 20-step, budget 80'); end
        ylabel(ax,'Spectrum RMSE / corresponding baseline'); grid(ax,'on'); legend(ax,'Location','best');
    end
    saveNative(f,out,3);
end

function [V,O]=validationData(C,D,cfg)
H=max(cfg.horizons); no=numel(cfg.origins);
V.P=D.autonomous.target_coefficients; V.B=D.autonomous.target_state;
[found,index]=ismember(D.autonomous.target_snapshot(:),C.operator_end_snapshots); assert(all(found));
V.spectra=reshape(C.spectra(:,index),C.r,H,no); V.geometry=C.geometry; O=V;
for name={'field_energy','projection_energy','unresolved_energy','persistence_energy'}
    O.geometry.(name{1})=reshape(C.geometry.(['rolling_' name{1}]),1,H,no);
end
end

function value=preparedDifference(A,B)
value=0;
for name={'history','features','history_noise','target_z','target_increment','raw_target'}
    value=max(value,relative(A.fit.(name{1}),B.fit.(name{1})));
end
for name={'history','features','target_z'}
    value=max(value,relative(A.rolling.(name{1}),B.rolling.(name{1})));
end
for name={'history','features','initial_state','target_coefficients','target_state','target_snapshot'}
    value=max(value,relative(A.autonomous.(name{1}),B.autonomous.(name{1})));
end
end

function m=rollingMetrics(t,L,D,C,cfg,O)
H=max(cfg.horizons); no=numel(cfg.origins);
[P,B]=rollingForecast(t,L,D.rolling.history,C.B(:,D.rolling.origin_snapshot),C);
value=scoreForecast(reshape(P,C.q,H,no),reshape(B,C.r,H,no),O,C,cfg); m=value(end,:);
end

function T=checkSharedGradient(L)
old=rng; rng(4800,'twister'); L.q=3; L.parts{1}.idx=(1:3)';
F=randn(3,L.p,7); Y=randn(3,7); weights=[1;2;2];
t=0.08*randn(L.parameters,1); [~,g]=nnLoss(t,F,Y,weights,L,0.01);
finite=zeros(size(t)); h=1e-6;
for j=1:numel(t)
    plus=t; minus=t; plus(j)=plus(j)+h; minus(j)=minus(j)-h;
    finite(j)=(nnLoss(plus,F,Y,weights,L,0.01)-nnLoss(minus,F,Y,weights,L,0.01))/(2*h);
end
gradient_relative_error=norm(g-finite)/max(1,norm(g)+norm(finite));
assert(gradient_relative_error<1e-6,'Shared-NN gradient check failed.');
T=table(gradient_relative_error); rng(old);
end

function t=initialize(L,seed)
old=rng; rng(seed,'twister');
W=sqrt(6/(L.p+L.width))*(2*rand(L.width,L.p)-1);
t=zeros(L.parameters,1);
for j=1:numel(L.parts)
    part=L.parts{j};
    if part.mode=="shared", value=W;
    elseif part.mode=="independent", value=repmat(W,1,1,L.q);
    else
        rng(seed+100000+j,'twister');
        value=sqrt(6/(size(W,1)+L.p*numel(part.idx)))*(2*rand(part.shapes{1})-1);
    end
    t(part.index{1})=value(:);
end
rng(old);
end

function [Y,cache]=network(t,F,L)
N=size(F,3); Y=zeros(L.q,N); cache=cell(numel(L.parts),1);
for j=1:numel(L.parts)
    part=L.parts{j}; [W,b,V,c]=unpack(t,part);
    if part.mode=="shared"
        X=reshape(permute(F,[2 1 3]),L.p,[]); H=tanh(W*X+b);
        Y=Y+reshape(V*H+c,L.q,N);
    elseif part.mode=="independent"
        X=permute(F,[2 3 1]); H=tanh(pagemtimes(W,X)+b);
        value=pagemtimes(V,H)+c;
        Y=Y+reshape(permute(value,[3 2 1]),L.q,N);
    else
        X=reshape(F(part.idx,:,:),[],N); H=tanh(W*X+b);
        Y(part.idx,:)=Y(part.idx,:)+V*H+c;
    end
    if nargout>1, cache{j}={X,H}; end
end
end

function [loss,g]=nnLoss(t,F,Y,weights,L,lambda)
if nargout>1, [prediction,cache]=network(t,F,L);
else, prediction=network(t,F,L); end
residual=prediction-Y; denominator=size(Y,2)*sum(weights);
loss=sum(weights.*residual.^2,'all')/denominator ...
    +0.5*lambda*sum(t(L.weight_mask).^2);
if nargout<2, return; end
gout=2*weights.*residual/denominator; g=zeros(size(t));
for j=1:numel(L.parts)
    part=L.parts{j}; [W,~,V,~]=unpack(t,part); X=cache{j}{1}; H=cache{j}{2};
    if part.mode=="independent"
        G=permute(reshape(gout,L.q,[],1),[3 2 1]);
        dh=pagemtimes(permute(V,[2 1 3]),G).*(1-H.^2);
        values={pagemtimes(dh,permute(X,[2 1 3])),sum(dh,2), ...
            pagemtimes(G,permute(H,[2 1 3])),sum(G,2)};
    else
        if part.mode=="shared", G=reshape(gout,1,[]); else, G=gout(part.idx,:); end
        dh=(V'*G).*(1-H.^2);
        values={dh*X',sum(dh,2),G*H',sum(G,2)};
    end
    for b=1:4, g(part.index{b})=values{b}(:); end
end
g(L.weight_mask)=g(L.weight_mask)+lambda*t(L.weight_mask);
end

function [W,b,V,c]=unpack(t,part)
W=reshape(t(part.index{1}),part.shapes{1}); b=reshape(t(part.index{2}),part.shapes{2});
V=reshape(t(part.index{3}),part.shapes{3}); c=reshape(t(part.index{4}),part.shapes{4});
end

function F=features(history,delta)
F=cat(2,history(:,end,:),diff(history,1,2)./reshape(delta,[],1,1));
end

function [P,z]=predictNext(t,L,history,s)
F=features(history,s.delta);
z=reshape(history(:,end,:),L.q,[])+s.delta.*network(t,F,L);
P=s.mu+s.sigma.*z;
end

function [P,B]=nnRollout(t,L,history,state,C,cfg)
H=max(cfg.horizons); no=size(state,2); P=NaN(C.q,H,no); B=NaN(C.r,H,no);
for h=1:H
    [a,z]=predictNext(t,L,history,C.scales);
    if any(~isfinite(a(:))) || any(~isfinite(z(:))), break; end
    P(:,h,:)=reshape(a,C.q,1,no);
    for j=1:no
        if all(isfinite(state(:,j))), state(:,j)=decode(C,a(:,j))*state(:,j);
        else, state(:,j)=NaN; end
    end
    B(:,h,:)=reshape(state,C.r,1,no);
    history=cat(2,history(:,2:end,:),reshape(z,C.q,1,no));
end
end

function [P,B]=rollingForecast(t,L,history,state,C)
P=predictNext(t,L,history,C.scales); B=NaN(size(state));
for j=1:size(P,2)
    if all(isfinite(P(:,j))), B(:,j)=decode(C,P(:,j))*state(:,j); end
end
end

function d=firstDifference(P,B,Pr,Br,C,H)
no=size(P,3); index=1:H:size(Pr,2);
d=max(relative(reshape(P(:,1,:),C.q,no),Pr(:,index)), ...
    relative(reshape(B(:,1,:),C.r,no),Br(:,index)));
end

function d=relative(a,b)
if ~isequal(size(a),size(b)) || any(~isfinite(a(:))) || any(~isfinite(b(:)))
    d=Inf;
else
    d=norm(a(:)-b(:))/max(1,norm(b(:)));
end
end

function path=locateFile(path,message)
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

function saveNative(f,folder,index)
prefix=fullfile(folder, ...
    sprintf('kolmogorov_flow_48_short_window_nn__figure_%02d',index));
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
        warning('Code48:PlotExport','Could not export %s: %s',format{1},ME.message);
    end
    if isgraphics(g,'figure'), close(g); end
end
if isgraphics(f,'figure'), set(f,'Visible','on'); end
end
