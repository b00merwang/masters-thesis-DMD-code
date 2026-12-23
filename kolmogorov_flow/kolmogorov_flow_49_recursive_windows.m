% Code 49: matched reset versus Recursive-5 training at windows 20 and 50.
% 40 fits: two windows x two training methods x two L2 values x five seeds.
% Same 57-parameter shared NN and piDMD structure. Validation only.
clear; clc;
make_plots=true;
assert(exist('lbfgsupdate','file')~=0,'lbfgsupdate is required.');
base=pwd;
if isfolder(thesis_drive_root()), base=thesis_drive_root(); end
source48=fullfile(base,'kolmogorov_high_rank_results','pidmd_shift', ...
    'rank_sweep_36','selected_windows_37','coupling_42','window_audit_46', ...
    'nn_48','short_window_NN_comparison.mat');
source48=locateFile(source48,'Select short_window_NN_comparison.mat from Code 48');
P48=load(source48,'cfg','L','data_files','stamps','final_budget_table');
L=P48.L;
assert(L.model==1 && L.parameters==57 && L.p==5 && L.width==8 ...
    && L.q==246 && numel(L.parts)==1 && L.parts{1}.mode=="shared");
cfg.version=1; cfg.windows=[20 50]; cfg.training_names=["One-step reset";"Recursive-5"];
cfg.p=5; cfg.width=8; cfg.parameters=57; cfg.r=50; cfg.q=246; cfg.K=5;
cfg.seeds=1:5; cfg.l2_candidates=[1e-6 1e-4]; cfg.budgets=[0 1 10 20 40 80];
cfg.origins=[320 340 360 380]; cfg.horizons=[1 5 10 20];
cfg.fitting_targets=206:320; cfg.validation_targets=321:400;
cfg.noise_seed=100; cfg.history_noise=0.01; cfg.signs=[0 1 -1]; cfg.chunk=65536;
cfg.loss='Mean weighted squared normalized operator-level error divided by increment scale';
cfg.penalty=P48.cfg.penalty; cfg.optimizer=P48.cfg.optimizer;
cfg.augmentation='Same clean/plus/minus initial histories; no new noise within sequences';
cfg.selection='One L2 and budget per window and method, mean 20-step spectrum RMSE over all seeds';
cfg.ties='Frozen, earlier budget, stronger L2';
cfg.test_evaluated=false; cfg.previously_explored_record=true;
assert(isequal(cfg.windows,P48.cfg.training_windows) ...
    && isequal(cfg.seeds,P48.cfg.seeds) && isequal(cfg.budgets,P48.cfg.budgets) ...
    && isequal(cfg.l2_candidates,P48.cfg.l2_candidates) ...
    && isequal(cfg.origins,P48.cfg.origins) && isequal(cfg.horizons,P48.cfg.horizons));
out=fullfile(fileparts(fileparts(source48)),'nn_49');
if ~isfolder(out), mkdir(out); end
nw=2; nt=2; nl=2; ns=5; nb=numel(cfg.budgets); nh=numel(cfg.horizons);
data=cell(nw,1); data_files=cell(nw,1); stamps=zeros(nw,2);
Q=cell(nw,1); V=cell(nw,1); O=cell(nw,1); checks=zeros(nw,4);
run_files=cell(nw,nt,nl,ns); initial_weight_difference=0;
gradient_check_table=checkSequenceGradient(cfg,L);
disp(gradient_check_table)

for wi=1:nw
    data_files{wi}=P48.data_files{wi};
    if ~isfile(data_files{wi})
        data_files{wi}=fullfile(fileparts(fileparts(source48)), ...
            'linear_47',sprintf('window_%03d_linear.mat',cfg.windows(wi)));
    end
    data_files{wi}=locateFile(data_files{wi},'Select the matching Code 47 window result');
    info=dir(data_files{wi}); stamps(wi,:)=[info.bytes info.datenum];
    assert(isequal(stamps(wi,:),P48.stamps(wi,:)),'Code 48 input file changed.');
    S=load(data_files{wi},'R'); data{wi}=S.R; C=S.R.C; D=S.R.D;
    assert(S.R.finished && C.window_pairs==cfg.windows(wi) ...
        && C.r==cfg.r && C.q==cfg.q && string(C.kind)=="piDMD" && C.dimension==2);
    assert(isequal(D.fit.target_snapshot,cfg.fitting_targets) ...
        && isequal(D.rolling.target_snapshot,cfg.validation_targets) ...
        && isequal(D.autonomous.target_snapshot(:)',cfg.validation_targets) ...
        && isequal(D.fit.augmentation_signs,cfg.signs));
    assert(isequaln(C.B,data{1}.C.B) && isequaln(C.blocks,data{1}.C.blocks) ...
        && isequaln(C.weights,data{1}.C.weights) && isequaln(C.shift,data{1}.C.shift) ...
        && isequaln(C.geometry,data{1}.C.geometry) ...
        && isequaln(D.fit.history_noise,data{1}.D.fit.history_noise));
    Q{wi}=sequenceData(C,D,cfg);
    [V{wi},O{wi}]=validationData(C,D,cfg);
    t=initialize(L,1);
    [P,B]=nnRollout(t,L,D.autonomous.history,D.autonomous.initial_state,C,cfg);
    m=scoreForecast(P,B,V{wi},C,cfg);
    r=rollingMetrics(t,L,D,C,cfg,O{wi});
    checks(wi,1)=max(relative(m,C.frozen),relative(r,C.rolling_previous));
    checks(wi,2)=norm(network(t,zeros(C.q,cfg.p,1),L));
    probe=t; probe(L.parts{1}.index{4})=0.001;
    [P,B]=nnRollout(probe,L,D.autonomous.history,D.autonomous.initial_state,C,cfg);
    masked=C; masked.coefficients(:)=NaN; masked.B(:)=NaN;
    masked.spectra(:)=NaN; masked.geometry=struct;
    [Pm,Bm]=nnRollout(probe,L,D.autonomous.history,D.autonomous.initial_state,masked,cfg);
    checks(wi,3)=double(~isequaln(P,Pm) || ~isequaln(B,Bm));
end
assert(all(checks(:,1)<1e-8) && all(checks(:,2:3)==0,'all'));
protocol_table=table(cfg.windows(:),repmat(111,nw,1),repmat(333,nw,1), ...
    repmat(555,nw,1),repmat(115,nw,1),repmat(206,nw,1),repmat(320,nw,1), ...
    'VariableNames',{'window_pairs','clean_sequences','augmented_sequences', ...
    'clean_target_pairs','unique_target_times','first_target','last_target'});
disp(protocol_table)
fprintf('40 fits: two windows, reset/Recursive-5, two L2 values, five paired seeds.\n');
fprintf('Both methods use identical initial histories, noise, targets and initialization.\n');
fprintf('Reset training appends measured operators; Recursive-5 appends predictions.\n');
fprintf('Targets repeat in overlapping sequences. Scales and piDMD blocks stay fixed.\n');
fprintf('The reset control is refitted: Code 48 used a different target weighting and noise schedule.\n');
fprintf('Budget zero is frozen DMD. No field or spectral loss enters training.\n');

for wi=1:nw
    C=data{wi}.C; D=data{wi}.D;
    for mode=1:nt
        for ell=1:nl
            lambda=cfg.l2_candidates(ell);
            loss_function=@(t) sequenceLoss(t,Q{wi},mode==2,cfg,lambda);
            for s=1:ns
                seed=cfg.seeds(s);
                path=fullfile(out,sprintf('window_%03d_training_%d_penalty_%d_seed_%d.mat', ...
                    cfg.windows(wi),mode,ell,seed));
                run_files{wi,mode,ell,s}=path;
                if isfile(path)
                    old=load(path,'run');
                    assert(isequaln(old.run.cfg,cfg) && isequaln(old.run.layout,L) ...
                        && isequal(old.run.data_stamp,stamps(wi,:)));
                    if old.run.finished
                        fprintf('Reusing w=%d, %s, lambda %.1g, seed %d.\n', ...
                            cfg.windows(wi),cfg.training_names(mode),lambda,seed);
                        continue
                    end
                end
                t=initialize(L,seed); solver=lbfgsState(HistorySize=20);
                run=struct('cfg',cfg,'layout',L,'window_pairs',cfg.windows(wi), ...
                    'training_id',mode,'lambda',lambda,'seed',seed,'data_stamp',stamps(wi,:), ...
                    'initial_theta',t,'finished',false,'checkpoints',{cell(nb,1)});
                updates=0; stopped=false; status="active";
                fprintf('\nTraining w=%d, %s, lambda %.1g, seed %d...\n', ...
                    cfg.windows(wi),cfg.training_names(mode),lambda,seed);
                for b=1:nb
                    budget=cfg.budgets(b);
                    while updates<budget && ~stopped
                        [candidate,next_solver]=lbfgsupdate(t,loss_function,solver, ...
                            LineSearchMethod="strong-wolfe",MaxNumLineSearchIterations=40);
                        diagnostics=[double(next_solver.Loss),double(next_solver.GradientsNorm), ...
                            double(next_solver.StepNorm)];
                        if any(~isfinite(diagnostics)) || any(~isfinite(candidate(:)))
                            stopped=true; status="nonfinite solver result"; break
                        end
                        if string(next_solver.LineSearchStatus)=="failed"
                            stopped=true; status="line search failed"; break
                        end
                        t=candidate; solver=next_solver; updates=updates+1;
                        if updates==1 || mod(updates,10)==0
                            fprintf('  Completed %d updates.\n',updates);
                        end
                        if diagnostics(2)<1e-9 || diagnostics(3)<1e-12
                            stopped=true; status="converged";
                        end
                    end
                    metrics=C.frozen;
                    if updates>0
                        [P,B]=nnRollout(t,L,D.autonomous.history,D.autonomous.initial_state,C,cfg);
                        metrics=scoreForecast(P,B,V{wi},C,cfg);
                    end
                    e=predictNext(t,L,D.fit.history,C.scales)-D.fit.raw_target;
                    cp=struct('theta',t,'budget',budget,'actual_updates',updates,'status',status, ...
                        'objective',loss_function(t),'fit_operator_RMSE', ...
                        sqrt(sum(C.weights.*e.^2,'all')/(C.r^2*115)),'metrics',metrics);
                    run.checkpoints{b}=cp; save(path,'run','-v7.3');
                    fprintf('  Budget %d, updates %d: spectrum %.6g, standard field %.6g.\n', ...
                        budget,updates,metrics(end,2),metrics(end,4));
                end
                run.final_rolling=rollingMetrics(t,L,D,C,cfg,O{wi});
                run.finished=true; save(path,'run','-v7.3');
            end
        end
    end
end

A=zeros(nh,7,nw,nt,nl,ns,nb);
objectives=zeros(nw,nt,nl,ns,nb); actual_updates=objectives;
fit=objectives; final_rolling=zeros(nw,nt,nl,ns,7);
for wi=1:nw
    for mode=1:nt
        for ell=1:nl
            for s=1:ns
                S=load(run_files{wi,mode,ell,s},'run'); run=S.run;
                assert(run.finished && isequaln(run.cfg,cfg) ...
                    && isequal(run.data_stamp,stamps(wi,:)));
                initial_weight_difference=max(initial_weight_difference, ...
                    relative(run.initial_theta,initialize(L,cfg.seeds(s))));
                final_rolling(wi,mode,ell,s,:)=reshape(run.final_rolling,1,1,1,1,7);
                for b=1:nb
                    cp=run.checkpoints{b}; A(:,:,wi,mode,ell,s,b)=cp.metrics;
                    objectives(wi,mode,ell,s,b)=cp.objective;
                    actual_updates(wi,mode,ell,s,b)=cp.actual_updates;
                    fit(wi,mode,ell,s,b)=cp.fit_operator_RMSE;
                end
            end
        end
    end
end
assert(initial_weight_difference==0);
rows=zeros(nw*nt*nl*nb,17); row=0;
for wi=1:nw
    for mode=1:nt
        for ell=1:nl
            for b=1:nb
                row=row+1; m=reshape(A(end,:,wi,mode,ell,:,b),7,ns)';
                rows(row,:)=[cfg.windows(wi),mode,ell,b,cfg.l2_candidates(ell),cfg.budgets(b), ...
                    mean(actual_updates(wi,mode,ell,:,b),'all'), ...
                    mean(objectives(wi,mode,ell,:,b),'all'),mean(fit(wi,mode,ell,:,b),'all'), ...
                    mean(m(:,1)),mean(m(:,2)),std(m(:,2)), ...
                    100*(1-mean(m(:,2))/data{wi}.C.frozen(end,2)),mean(m(:,4)),mean(m(:,5)), ...
                    std(m(:,5)),sum(actual_updates(wi,mode,ell,:,b)>0,'all')];
            end
        end
    end
end
candidate_table=array2table(rows,'VariableNames',{'window_pairs','training_id','penalty_id', ...
    'budget_id','lambda','budget','mean_updates','objective','fit_one_step_operator_RMSE', ...
    'operator_RMSE','spectrum_RMSE','std_spectrum_RMSE','spectrum_improvement_pct', ...
    'standard_Q','preserved_Q','std_preserved_Q','n_trained'});
candidate_table.training=cfg.training_names(candidate_table.training_id);
selected_rows=zeros(nw,nt); final_rows=selected_rows;
for wi=1:nw
    for mode=1:nt
        eligible=find(candidate_table.window_pairs==cfg.windows(wi) ...
            & candidate_table.training_id==mode);
        [~,order]=sortrows([candidate_table.budget(eligible),-candidate_table.lambda(eligible)],[1 2]);
        eligible=eligible(order); best=eligible(1);
        for j=eligible(:)'
            if isfinite(candidate_table.spectrum_RMSE(j)) ...
                    && candidate_table.spectrum_RMSE(j)<candidate_table.spectrum_RMSE(best)-1e-12
                best=j;
            end
        end
        selected_rows(wi,mode)=best;
        final_rows(wi,mode)=find(candidate_table.window_pairs==cfg.windows(wi) ...
            & candidate_table.training_id==mode ...
            & candidate_table.penalty_id==candidate_table.penalty_id(best) ...
            & candidate_table.budget==cfg.budgets(end));
    end
end
selected_table=candidate_table(selected_rows(:),:);
final_budget_table=candidate_table(final_rows(:),:);
final_all_table=candidate_table(candidate_table.budget==cfg.budgets(end),:);
selected_metrics=zeros(nh,7,nw,nt,ns); selected_rolling=zeros(nw,nt,ns,7);
seed_rows=zeros(nw*nt*ns,11); row=0;
for wi=1:nw
    C=data{wi}.C; D=data{wi}.D;
    for mode=1:nt
        selected=candidate_table(selected_rows(wi,mode),:);
        ell=selected.penalty_id; b=selected.budget_id;
        for s=1:ns
            S=load(run_files{wi,mode,ell,s},'run'); run=S.run; cp=run.checkpoints{b};
            selected_metrics(:,:,wi,mode,s)=cp.metrics;
            if b==nb, rolling=run.final_rolling;
            elseif cp.actual_updates==0, rolling=C.rolling_previous;
            else, rolling=rollingMetrics(cp.theta,L,D,C,cfg,O{wi}); end
            selected_rolling(wi,mode,s,:)=reshape(rolling,1,1,1,7);
            [P,B]=nnRollout(cp.theta,L,D.autonomous.history,D.autonomous.initial_state,C,cfg);
            [Pr,Br]=rollingForecast(cp.theta,L,D.rolling.history,C.B(:,D.rolling.origin_snapshot),C);
            checks(wi,4)=max(checks(wi,4),firstDifference(P,B,Pr,Br,C,max(cfg.horizons)));
            row=row+1; m=cp.metrics(end,:);
            seed_rows(row,:)=[cfg.windows(wi),mode,cfg.seeds(s),run.lambda,cp.budget, ...
                cp.actual_updates,m(1:2),m(4:5),rolling(2)];
        end
    end
end
assert(all(checks(:,4)<1e-9));
selected_seed_table=array2table(seed_rows,'VariableNames',{'window_pairs','training_id','seed', ...
    'lambda','budget','updates','operator_RMSE','spectrum_RMSE','standard_Q','preserved_Q', ...
    'rolling_spectrum_RMSE'});
selected_seed_table.training=cfg.training_names(selected_seed_table.training_id);
rows=zeros(nw*nt*nl,10); row=0;
for wi=1:nw
    for mode=1:nt
        for ell=1:nl
            row=row+1; m=reshape(final_rolling(wi,mode,ell,:,:),ns,7);
            rows(row,:)=[cfg.windows(wi),mode,cfg.l2_candidates(ell),cfg.budgets(end), ...
                mean(actual_updates(wi,mode,ell,:,end),'all'),mean(m(:,1)),mean(m(:,2)), ...
                100*(1-mean(m(:,2))/data{wi}.C.rolling_previous(2)),mean(m(:,4)),mean(m(:,5))];
        end
    end
end
final_rolling_table=array2table(rows,'VariableNames',{'window_pairs','training_id','lambda','budget', ...
    'mean_updates','operator_RMSE','spectrum_RMSE','spectrum_improvement_pct','standard_Q','preserved_Q'});
final_rolling_table.training=cfg.training_names(final_rolling_table.training_id);
rows=zeros(nw*nt*nh,12); row=0;
for wi=1:nw
    C=data{wi}.C;
    for mode=1:nt
        for h=1:nh
            row=row+1; m=reshape(selected_metrics(h,:,wi,mode,:),7,ns)';
            rows(row,:)=[cfg.windows(wi),mode,cfg.horizons(h),mean(m(:,1)),mean(m(:,2)), ...
                std(m(:,2)),C.frozen(h,2),mean(m(:,4)),mean(m(:,5)),C.frozen(h,4:6)];
        end
    end
end
horizon_table=array2table(rows,'VariableNames',{'window_pairs','training_id','steps','operator_RMSE', ...
    'spectrum_RMSE','std_spectrum_RMSE','frozen_spectrum_RMSE','standard_Q','preserved_Q', ...
    'frozen_standard_Q','frozen_preserved_Q','persistence_Q'});
horizon_table.training=cfg.training_names(horizon_table.training_id);
rows=zeros(nw,6);
for wi=1:nw
    C=data{wi}.C;
    rows(wi,:)=[cfg.windows(wi),C.frozen(end,2),C.frozen(end,4:6),C.diagnostic(end,4)];
end
baseline_table=array2table(rows,'VariableNames',{'window_pairs','spectrum_RMSE','standard_Q', ...
    'preserved_Q','persistence_Q','measured_operator_standard_Q'});
verification_table=array2table([cfg.windows(:),checks],'VariableNames',{'window_pairs', ...
    'baseline_difference','initial_output_norm','future_prediction_difference','first_step_difference'});
reference_table=table(initial_weight_difference);
code48_reference_table=P48.final_budget_table(ismember(P48.final_budget_table.window_pairs,cfg.windows),:);
disp(selected_table)
disp(final_all_table)
disp(final_rolling_table)
disp(baseline_table)
disp(verification_table)
disp(reference_table)
save(fullfile(out,'recursive_window_comparison.mat'),'cfg','L','source48','data_files','stamps', ...
    'run_files','protocol_table','gradient_check_table','candidate_table','selected_table', ...
    'final_budget_table','final_all_table','selected_seed_table','final_rolling_table', ...
    'horizon_table','baseline_table','verification_table','reference_table','code48_reference_table', ...
    'A','objectives','fit','actual_updates','final_rolling','selected_metrics','selected_rolling','-v7.3');
for name={'protocol_table','gradient_check_table','candidate_table','selected_table','final_budget_table', ...
        'final_all_table','selected_seed_table','final_rolling_table','horizon_table','baseline_table', ...
        'verification_table','reference_table','code48_reference_table'}
    writetable(eval(name{1}),fullfile(out,[name{1} '.csv']));
end
fprintf('\nSaved Code 49 results in %s\n',out);
fprintf('Reset and Recursive-5 use matched sequences; Code 48 is a historical reference.\n');
fprintf('All five seeds remain in each mean. Budget zero is frozen DMD.\n');
fprintf('No window was selected. Validation only; no test evaluation.\n');

if make_plots
    styles={'o-','s-'};
    f=figure('Visible','off','Color','w','Position',[40 70 1250 470]);
    tiles=tiledlayout(f,1,nw,'TileSpacing','compact');
    for wi=1:nw
        ax=nexttile(tiles); hold(ax,'on');
        for mode=1:nt
            for ell=1:nl
                values=zeros(nb,ns);
                for b=1:nb, values(b,:)=reshape(A(end,2,wi,mode,ell,:,b),1,ns); end
                values=values/data{wi}.C.frozen(end,2);
                errorbar(ax,cfg.budgets(:),mean(values,2),std(values,0,2),styles{mode}, ...
                    'DisplayName',sprintf('%s, lambda %.1g',cfg.training_names(mode),cfg.l2_candidates(ell)));
            end
        end
        yline(ax,1,'k:','DisplayName','Frozen DMD');
        title(ax,sprintf('w=%d',cfg.windows(wi))); xlabel(ax,'Update budget');
        ylabel(ax,'20-step spectrum RMSE / own frozen baseline'); grid(ax,'on'); legend(ax,'Location','best');
    end
    saveNative(f,out,1);
    f=figure('Visible','off','Color','w','Position',[40 70 1250 790]);
    tiles=tiledlayout(f,2,nw,'TileSpacing','compact');
    for panel=1:2
        for wi=1:nw
            ax=nexttile(tiles); hold(ax,'on'); C=data{wi}.C;
            for mode=1:nt
                selected=candidate_table(selected_rows(wi,mode),:);
                values=reshape(selected_metrics(:,2,wi,mode,:),nh,ns)./C.frozen(:,2);
                if panel==2, values=reshape(selected_metrics(:,4,wi,mode,:),nh,ns); end
                label=sprintf('%s, budget %d',cfg.training_names(mode),selected.budget);
                if selected.budget==0, label=sprintf('%s: frozen retained',cfg.training_names(mode)); end
                errorbar(ax,cfg.horizons(:),mean(values,2),std(values,0,2),styles{mode},'DisplayName',label);
            end
            if panel==1
                yline(ax,1,'k:','DisplayName','Frozen DMD'); ylabel(ax,'Spectrum RMSE / own frozen baseline');
            else
                plot(ax,cfg.horizons,C.frozen(:,4),'k--','DisplayName','Frozen DMD');
                plot(ax,cfg.horizons,C.frozen(:,6),'k:','DisplayName','Field persistence');
                ylabel(ax,'Standard full-field error');
            end
            title(ax,sprintf('w=%d, selected policies',cfg.windows(wi)));
            xlabel(ax,'Forecast prefix (steps)'); grid(ax,'on'); legend(ax,'Location','best');
        end
    end
    saveNative(f,out,2);
    f=figure('Visible','off','Color','w','Position',[40 70 1250 470]);
    tiles=tiledlayout(f,1,nw,'TileSpacing','compact');
    for wi=1:nw
        ax=nexttile(tiles); hold(ax,'on'); C=data{wi}.C;
        for mode=1:nt
            for ell=1:nl
                e=reshape(A(end,2,wi,mode,ell,:,end),1,ns);
                field=reshape(A(end,4,wi,mode,ell,:,end),1,ns);
                plot(ax,e/C.frozen(end,2),field,styles{mode}(1), ...
                    'DisplayName',sprintf('%s, lambda %.1g',cfg.training_names(mode),cfg.l2_candidates(ell)));
            end
        end
        plot(ax,1,C.frozen(end,4),'kx','MarkerSize',10,'DisplayName','Frozen DMD');
        yline(ax,C.frozen(end,6),'k:','DisplayName','Field persistence');
        title(ax,sprintf('w=%d, all seeds at budget 80',cfg.windows(wi)));
        xlabel(ax,'20-step spectrum RMSE / own frozen baseline'); ylabel(ax,'Standard full-field error');
        grid(ax,'on'); legend(ax,'Location','best');
    end
    saveNative(f,out,3);
end

function Q=sequenceData(C,D,cfg)
n=numel(D.fit.target_snapshot)-cfg.K+1; q=C.q;
assert(n==111 && isequal(D.fit.origin_snapshot(1:n),205:315));
targets=(0:cfg.K-1)'+D.fit.target_snapshot(1:n);
assert(isequal(unique(targets(:))',cfg.fitting_targets) && max(targets(:))==320);
[found,index]=ismember(targets(:),C.operator_end_snapshots); assert(all(found));
Z=(C.coefficients-C.scales.mu)./C.scales.sigma;
Q.history=reshape(permute(D.fit.history(:,:,1:n),[2 1 3]),cfg.p,[]);
Q.noise=reshape(permute(D.fit.history_noise(:,:,1:n),[2 1 3]),cfg.p,[]);
truth=reshape(Z(:,index),q,cfg.K,n);
Q.target=reshape(permute(truth,[2 1 3]),cfg.K,[]);
Q.delta=C.scales.delta; Q.weights=C.weights;
assert(size(Q.history,2)==q*n && all(isfinite(Q.target(:))));
end

function T=checkSequenceGradient(cfg,L)
old=rng; rng(4900,'twister'); t=0.08*randn(cfg.parameters,1);
D.history=randn(cfg.p,21); D.noise=0.01*randn(cfg.p,21);
D.target=randn(cfg.K,21); D.weights=[1;2;2]; D.delta=[0.3;0.7;1.2];
small=cfg; small.chunk=7; result=zeros(2,3); lambda=0.01;
for mode=1:2
    [a,g]=sequenceLoss(t,D,mode==2,small,lambda);
    [b,full]=sequenceLoss(t,D,mode==2,cfg,lambda);
    numerical=zeros(size(t)); step=1e-6;
    for j=1:numel(t)
        plus=t; minus=t; plus(j)=plus(j)+step; minus(j)=minus(j)-step;
        numerical(j)=(sequenceLoss(plus,D,mode==2,small,lambda) ...
            -sequenceLoss(minus,D,mode==2,small,lambda))/(2*step);
    end
    result(mode,:)=[norm(g-numerical)/max(1,norm(g)+norm(numerical)), ...
        abs(a-b),norm(g-full)];
end
assert(all(result(:,1)<1e-6) && all(result(:,2:3)<1e-10,'all'));
D.target=D.target(1,:);
[a,g]=sequenceLoss(t,D,false,small,lambda);
[b,f]=sequenceLoss(t,D,true,small,lambda);
single_step_policy_difference=max(abs(a-b),norm(g-f));
L.q=3; L.parts{1}.idx=(1:3)';
F=zeros(3,cfg.p,21); Y=zeros(3,21); signs=cfg.signs;
for j=1:3
    history=D.history+signs(j)*D.noise;
    h=permute(reshape(history,cfg.p,3,7),[2 1 3]);
    rows=(j-1)*7+(1:7); F(:,:,rows)=features(h,D.delta);
    truth=reshape(D.target,3,7);
    Y(:,rows)=(truth-reshape(h(:,end,:),3,7))./D.delta;
end
[v,grad]=nnLoss(t,F,Y,D.weights,L,lambda);
single_step_reference_difference=max(abs(a-v),norm(g-grad));
assert(single_step_policy_difference<1e-10 && single_step_reference_difference<1e-10);
T=array2table(result,'VariableNames',{'gradient_relative_error', ...
    'chunk_loss_difference','chunk_gradient_difference'});
T.training=cfg.training_names;
T.single_step_policy_difference=repmat(single_step_policy_difference,2,1);
T.single_step_reference_difference=repmat(single_step_reference_difference,2,1);
rng(old);
end

function [loss,g] = sequenceLoss(t,D,recursive,cfg,lambda)
    [W,b,V,c] = sequenceUnpack(t,cfg);
    q = numel(D.weights); N = size(D.history,2); K = size(D.target,1);
    denominator = 3*(N/q)*sum(D.weights)*K;
    signs = [0 1 -1]; loss = 0;
    gW = zeros(size(W)); gb = zeros(size(b)); gV = zeros(size(V)); gc = 0;
    for first = 1:cfg.chunk:3*N
        index = first:min(first+cfg.chunk-1,3*N);
        base = mod(index-1,N)+1; coefficient = mod(base-1,q)+1;
        sign = signs(floor((index-1)/N)+1);
        state = D.history(:,base)+D.noise(:,base).*sign;
        delta = reshape(D.delta(coefficient),1,[]);
        weight = reshape(D.weights(coefficient),1,[]);
        truth = D.target(:,base); n = numel(index);
        features = zeros(cfg.p,n,K); hidden = zeros(cfg.width,n,K); errors = zeros(K,n);
        for h = 1:K
            F = [state(end,:);diff(state,1,1)./delta];
            A = tanh(W*F+b);
            prediction = state(end,:)+delta.*(V*A+c);
            e = (prediction-truth(h,:))./delta;
            loss = loss+sum(weight.*e.^2)/denominator;
            features(:,:,h) = F; hidden(:,:,h) = A; errors(h,:) = e;
            next = prediction;
            if ~recursive, next = truth(h,:); end
            state = [state(2:end,:);next];
        end
        carry = zeros(cfg.p,n);
        for h = K:-1:1
            gz = (2/denominator)*weight.*errors(h,:)./delta;
            if recursive, gz = gz+carry(end,:); end
            gout = delta.*gz;
            A = hidden(:,:,h); F = features(:,:,h);
            dh = (V'*gout).*(1-A.^2);
            gW = gW+dh*F'; gb = gb+sum(dh,2);
            gV = gV+gout*A'; gc = gc+sum(gout);
            if recursive
                df = W'*dh;
                next_carry = [zeros(1,n);carry(1:end-1,:)];
                next_carry(end,:) = next_carry(end,:)+gz+df(1,:);
                differences = df(2:end,:)./delta;
                next_carry(1:end-1,:) = next_carry(1:end-1,:)-differences;
                next_carry(2:end,:) = next_carry(2:end,:)+differences;
                carry = next_carry;
            end
        end
    end
    loss = loss+0.5*lambda*(sum(W.^2,'all')+sum(V.^2,'all'));
    g = [reshape(gW+lambda*W,[],1);gb;reshape(gV+lambda*V,[],1);gc];
end

function [W,b,V,c] = sequenceUnpack(t,cfg)
    n = cfg.p*cfg.width; m = cfg.width;
    W = reshape(t(1:n),m,cfg.p); b = t(n+(1:m));
    V = reshape(t(n+m+(1:m)),1,m); c = t(end);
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

function m=rollingMetrics(t,L,D,C,cfg,O)
H=max(cfg.horizons); no=numel(cfg.origins);
[P,B]=rollingForecast(t,L,D.rolling.history,C.B(:,D.rolling.origin_snapshot),C);
value=scoreForecast(reshape(P,C.q,H,no),reshape(B,C.r,H,no),O,C,cfg); m=value(end,:);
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

function saveNative(f,folder,index)
prefix=fullfile(folder, ...
    sprintf('kolmogorov_flow_49_recursive_windows__figure_%02d',index));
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
        warning('Code49:PlotExport','Could not export %s: %s',format{1},ME.message);
    end
    if isgraphics(g,'figure'), close(g); end
end
if isgraphics(f,'figure'), set(f,'Visible','on'); end
end
