% Code 54: matched operator-only versus operator-plus-flow NN training.
% Ten fits. Rank 50, window 200, 57 parameters, Recursive-5 in both arms.
% Fitting labels: 206:320. Validation: 321:400. No test scoring.
% PDFs use file I/O only. No MATLAB graphics objects are created.
% Preserve any last completed run left by an earlier interrupted summary.
if exist('run','var')==1 && isstruct(run) && isscalar(run) ...
        && isfield(run,'checkpoints') && isfield(run,'training_id')
    memory_run54=run;
end
clc;
allow_training=false; % Completed-run recovery first. No automatic refitting.
assert(exist('lbfgsupdate','file')~=0,'Deep Learning Toolbox lbfgsupdate is required.');
base=pwd; if isfolder(thesis_drive_root()), base=thesis_drive_root(); end
root=fullfile(base,'kolmogorov_high_rank_results','pidmd_shift', ...
    'rank_sweep_36','selected_windows_37','coupling_42');
source=fullfile(root,'flow_loss_53','flow_loss_prepared.mat');
assert(isfile(source),'Run Code 53 first. Missing: %s',source);
S=load(source); C=S.C; D=S.D; Q=S.Q; normalizers=S.normalizers;
cfg=S.cfg; cfg.experiment=54; cfg.training_performed=true;
cfg.previously_explored_record=true; cfg.selection_tolerance=1e-12;
info=dir(source); source_stamp=[info.bytes info.datenum];
assert(cfg.parameters==57 && cfg.r==50 && cfg.q==246 && cfg.w==200 ...
    && cfg.p==5 && cfg.K==5 && cfg.width==8 && cfg.lambda==1e-4 ...
    && isequal(cfg.flow_fractions,[0 0.5]) && isequal(cfg.seeds,1:5) ...
    && isequal(cfg.budgets,[0 1 10 20 40 80]) ...
    && isequal(cfg.origins,[320 340 360 380]) ...
    && isequal(cfg.horizons,[1 5 10 20]) ...
    && size(Q.history,3)==333 && max(Q.target_snapshot(:))==320);
assert(all(S.gradient_check_table.gradient_relative_error<1e-5) ...
    && all(S.gradient_check_table.chunk_loss_difference<1e-9) ...
    && all(S.gradient_check_table.chunk_gradient_difference<1e-9) ...
    && all(table2array(S.verification_table)<1e-8,'all'), ...
    'Code 53 verification did not pass.');
out=fullfile(root,'flow_loss_54'); if ~isfolder(out), mkdir(out); end
[V,O]=validationData(C,D,cfg);
t0=initializeNN(cfg,1);
[P,B]=rollNN(t0,D.autonomous.history,D.autonomous.initial_state,C,cfg,20);
baseline_metrics=scoreForecast(P,B,V,C,cfg);
baseline_origin=originErrors(B,V.B,C.geometry);
G=C.geometry;
persistence_origin=zeros(4,1);
for j=1:4
    persistence_origin(j)=sqrt(sum(G.persistence_energy(:,:,j),'all') ...
        /sum(G.field_energy(:,:,j),'all'));
end
baseline_rolling=rollingScore(t0,C,D,O,cfg);
baseline_difference=max( ...
    relative(baseline_metrics(end,[4 2]), ...
    [S.baseline_table.standard_Q(1),S.baseline_table.spectrum_RMSE(1)]), ...
    relative(baseline_metrics(end,6),S.baseline_table.standard_Q(3)));
assert(baseline_difference<1e-8);
fprintf('Ten fits: two losses x five paired seeds. No hyperparameter grid.\n');
fprintf('Both arms use predicted operators and states for five fitting steps.\n');
fprintf('Validation selects one common budget per arm by STANDARD field error.\n');
fprintf('Finished runs are reused. Unfinished runs restart from their original initialization.\n');
run_files=cell(2,5); run_cache=cell(2,5); nb=numel(cfg.budgets);
for arm=1:2
    fraction=cfg.flow_fractions(arm);
    loss_function=@(t) lossNN(t,Q,C,cfg,fraction,normalizers,cfg.lambda);
    for s=1:5
        seed=cfg.seeds(s);
        path=fullfile(out,sprintf('loss_%d_seed_%d.mat',arm,seed));
        run_files{arm,s}=path;
        memory_match=false;
        if exist('memory_run54','var')==1 && isstruct(memory_run54) ...
                && isscalar(memory_run54) && all(isfield(memory_run54, ...
                {'cfg','source_stamp','training_id','seed','finished'}))
            memory_match=memory_run54.finished && memory_run54.training_id==arm ...
                && memory_run54.seed==seed && isequaln(memory_run54.cfg,cfg) ...
                && isequal(memory_run54.source_stamp,source_stamp);
        end
        if memory_match, existing=memory_run54;
        else, existing=readRun(path,cfg,source_stamp,arm,seed); end
        if ~isempty(existing)
            if existing.finished
                run_cache{arm,s}=existing;
                fprintf('Reusing %s, seed %d.\n',cfg.training_names(arm),seed);
                continue
            end
        end
        assert(allow_training, ...
            ['No complete readable run at %s. Training is disabled. ' ...
             'Recover the checkpoint before enabling any refit.'],path);
        t=initializeNN(cfg,seed); initial_theta=t;
        solver=lbfgsState(HistorySize=20);
        run=struct('cfg',cfg,'source_stamp',source_stamp,'training_id',arm, ...
            'seed',seed,'initial_theta',initial_theta,'finished',false, ...
            'checkpoints',{cell(nb,1)});
        updates=0; stopped=false; status="active";
        fprintf('\nTraining %s, seed %d...\n',cfg.training_names(arm),seed);
        for b=1:nb
            budget=cfg.budgets(b);
            while updates<budget && ~stopped
                [candidate,next_solver]=lbfgsupdate(t,loss_function,solver, ...
                    LineSearchMethod="strong-wolfe",MaxNumLineSearchIterations=40);
                diagnostics=[double(next_solver.Loss), ...
                    double(next_solver.GradientsNorm),double(next_solver.StepNorm)];
                if any(~isfinite(diagnostics)) || any(~isfinite(candidate(:)))
                    stopped=true; status="nonfinite solver result"; break
                end
                if string(next_solver.LineSearchStatus)=="failed"
                    stopped=true; status="line search failed"; break
                end
                t=candidate; solver=next_solver; updates=updates+1;
                if updates==1 || mod(updates,5)==0
                    fprintf('  Completed %d updates.\n',updates);
                end
                if diagnostics(2)<1e-9 || diagnostics(3)<1e-12
                    stopped=true; status="converged";
                end
            end
            fprintf('  Scoring budget %d, updates %d...\n',budget,updates);
            if updates==0
                metrics=baseline_metrics; origins=baseline_origin;
            else
                [P,B]=rollNN(t,D.autonomous.history,D.autonomous.initial_state,C,cfg,20);
                metrics=scoreForecast(P,B,V,C,cfg);
                origins=originErrors(B,V.B,C.geometry);
            end
            [objective,~,parts]=loss_function(t);
            normalized_parts=parts./normalizers;
            cp=struct('theta',t,'budget',budget,'actual_updates',updates, ...
                'status',status,'objective',objective,'normalized_losses',normalized_parts, ...
                'metrics',metrics,'origin_standard_Q',origins);
            run.checkpoints{b}=cp; saveRun(path,run);
            fprintf('  Budget %d: standard Q %.6g, spectrum %.6g (%s).\n', ...
                budget,metrics(end,4),metrics(end,2),char(status));
        end
        fprintf('  Scoring final rolling one-step forecasts...\n');
        run.final_rolling=rollingScore(t,C,D,O,cfg);
        run.finished=true; saveRun(path,run); run_cache{arm,s}=run;
    end
end

% Retain all checkpoints and all seeds. Never omit unstable forecasts.
A=zeros(4,7,5,2,nb); origin_A=zeros(4,5,2,nb);
objectives=zeros(5,2,nb); losses=zeros(2,5,2,nb); updates_A=objectives;
final_rolling=zeros(5,7,2); initial_weight_difference=0;
run_status_table=table(strings(10,1),zeros(10,1),zeros(10,1),strings(10,1), ...
    'VariableNames',{'training','seed','updates','status'});
for arm=1:2
    for s=1:5
        run=run_cache{arm,s};
        assert(run.finished && isequaln(run.cfg,cfg) ...
            && isequal(run.source_stamp,source_stamp));
        initial_weight_difference=max(initial_weight_difference, ...
            relative(run.initial_theta,initializeNN(cfg,cfg.seeds(s))));
        if arm==2
            initial_weight_difference=max(initial_weight_difference, ...
                relative(run.initial_theta,run_cache{1,s}.initial_theta));
        end
        final_rolling(s,:,arm)=run.final_rolling;
        last=run.checkpoints{end};
        k=(arm-1)*5+s;
        run_status_table.training(k)=cfg.training_names(arm);
        run_status_table.seed(k)=cfg.seeds(s);
        run_status_table.updates(k)=last.actual_updates;
        run_status_table.status(k)=last.status;
        for b=1:nb
            cp=run.checkpoints{b}; A(:,:,s,arm,b)=cp.metrics;
            origin_A(:,s,arm,b)=cp.origin_standard_Q;
            objectives(s,arm,b)=cp.objective;
            losses(:,s,arm,b)=cp.normalized_losses(:);
            updates_A(s,arm,b)=cp.actual_updates;
        end
    end
end
rows=zeros(2*nb,20); row=0;
for arm=1:2
    for b=1:nb
        row=row+1; m=reshape(A(end,:,:,arm,b),7,5)';
        origins=mean(origin_A(:,:,arm,b),2);
        wins=sum(origins<persistence_origin-cfg.selection_tolerance);
        field=mean(m(:,4)); spectrum=mean(m(:,2));
        rows(row,:)=[arm,b,cfg.budgets(b),mean(updates_A(:,arm,b)), ...
            mean(objectives(:,arm,b)),mean(losses(1,:,arm,b),'all'), ...
            mean(losses(2,:,arm,b),'all'),mean(m(:,1)),spectrum,std(m(:,2)), ...
            field,std(m(:,4)),mean(m(:,5)),wins, ...
            100*(1-field/cfg.goal_baseline_Q), ...
            100*(1-spectrum/baseline_metrics(end,2)), ...
            sum(m(:,4)<cfg.goal_baseline_Q-cfg.selection_tolerance), ...
            field<=cfg.field_error_goal && wins>=cfg.required_origin_wins, ...
            spectrum<=0.9*baseline_metrics(end,2),sum(updates_A(:,arm,b)>0)];
    end
end
candidate_table=array2table(rows,'VariableNames',{'training_id','budget_id', ...
    'budget','mean_updates','objective','normalized_operator_loss', ...
    'normalized_flow_loss','operator_RMSE','spectrum_RMSE','std_spectrum_RMSE', ...
    'standard_Q','std_standard_Q','preserved_Q','origin_wins', ...
    'field_gain_pct','spectrum_gain_pct','n_seeds_better_persistence', ...
    'field_goal_met','spectrum_goal_met','n_trained'});
candidate_table.training=cfg.training_names(candidate_table.training_id);
selected_rows=zeros(2,1);
for arm=1:2
    eligible=find(candidate_table.training_id==arm); best=eligible(1);
    for j=eligible(:)'
        if isfinite(candidate_table.standard_Q(j)) ...
                && candidate_table.standard_Q(j) ...
                <candidate_table.standard_Q(best)-cfg.selection_tolerance
            best=j;
        end
    end
    selected_rows(arm)=best;
end
selected_table=candidate_table(selected_rows,:);
selected_table.retained_policy=repmat("NN",2,1);
selected_table.retained_policy(selected_table.budget==0)="Frozen exact piDMD";
final_budget_table=candidate_table(candidate_table.budget==cfg.budgets(end),:);

selected_metrics=zeros(4,7,5,2); selected_rolling=zeros(5,7,2);
seed_rows=zeros(10,10); first_step_difference=0; field_reproduction_difference=0;
row=0;
for arm=1:2
    b=selected_table.budget_id(arm);
    for s=1:5
        cp=run_cache{arm,s}.checkpoints{b};
        selected_metrics(:,:,s,arm)=cp.metrics;
        [P,B]=rollNN(cp.theta,D.autonomous.history,D.autonomous.initial_state,C,cfg,20);
        [rolling,Pr,Br]=rollingScore(cp.theta,C,D,O,cfg);
        selected_rolling(s,:,arm)=rolling;
        first_step_difference=max(first_step_difference, ...
            max(relative(reshape(P(:,1,:),C.q,4),Pr(:,1:20:80)), ...
            relative(reshape(B(:,1,:),C.r,4),Br(:,1:20:80))));
        fields=fieldMetrics(B,V.B,G.field_energy,G.projection_energy, ...
            G.unresolved_energy,G.persistence_energy);
        field_reproduction_difference=max(field_reproduction_difference, ...
            relative(fields,cp.metrics(end,3:7)));
        row=row+1;
        seed_rows(row,:)=[arm,cfg.seeds(s),cp.budget,cp.actual_updates, ...
            cp.metrics(end,[1 2 4 5]),rolling([2 4])];
    end
end
selected_seed_table=array2table(seed_rows,'VariableNames',{'training_id','seed', ...
    'budget','updates','operator_RMSE','spectrum_RMSE','standard_Q', ...
    'preserved_Q','rolling_spectrum_RMSE','rolling_standard_Q'});
selected_seed_table.training=cfg.training_names(selected_seed_table.training_id);
rows=zeros(8,11); origins_rows=zeros(8,7); row=0;
for arm=1:2
    b=selected_table.budget_id(arm);
    for j=1:4
        row=row+1; m=reshape(selected_metrics(j,:,:,arm),7,5)';
        rows(row,:)=[arm,cfg.horizons(j),mean(m(:,1)),mean(m(:,2)), ...
            std(m(:,2)),mean(m(:,4)),std(m(:,4)),mean(m(:,5)), ...
            baseline_metrics(j,[2 4 6])];
        v=reshape(origin_A(j,:,arm,b),5,1);
        origins_rows(row,:)=[arm,cfg.origins(j),mean(v),std(v), ...
            baseline_origin(j),persistence_origin(j), ...
            mean(v)<persistence_origin(j)-cfg.selection_tolerance];
    end
end
horizon_table=array2table(rows,'VariableNames',{'training_id','steps','operator_RMSE', ...
    'spectrum_RMSE','std_spectrum_RMSE','standard_Q','std_standard_Q', ...
    'preserved_Q','frozen_spectrum_RMSE','frozen_standard_Q','persistence_Q'});
horizon_table.training=cfg.training_names(horizon_table.training_id);
origin_table=array2table(origins_rows,'VariableNames',{'training_id','origin_snapshot', ...
    'standard_Q','std_standard_Q','frozen_standard_Q','persistence_Q','beats_persistence'});
origin_table.training=cfg.training_names(origin_table.training_id);
rows=zeros(4,9); row=0;
for mode=1:2
    for arm=1:2
        row=row+1; m=selected_rolling(:,:,arm); budget=selected_table.budget(arm);
        if mode==2, m=final_rolling(:,:,arm); budget=cfg.budgets(end); end
        rows(row,:)=[arm,mode,budget,mean(m(:,1)),mean(m(:,2)), ...
            100*(1-mean(m(:,2))/baseline_rolling(2)), ...
            mean(m(:,4)),mean(m(:,5)),std(m(:,4))];
    end
end
rolling_table=array2table(rows,'VariableNames',{'training_id','setting_id','budget', ...
    'operator_RMSE','spectrum_RMSE','spectrum_gain_pct','standard_Q', ...
    'preserved_Q','std_standard_Q'});
rolling_table.training=cfg.training_names(rolling_table.training_id);
settings=["Selected";"Final budget"];
rolling_table.setting=settings(rolling_table.setting_id);
baseline_table=S.baseline_table;
verification_table=table(baseline_difference,initial_weight_difference, ...
    first_step_difference,field_reproduction_difference);
assert(all(table2array(verification_table)<1e-8,'all'));
protocol_table=S.protocol_table; loss_scale_table=S.loss_scale_table;
gradient_check_table=S.gradient_check_table;
save(fullfile(out,'flow_loss_comparison.mat'),'cfg','source','source_stamp', ...
    'run_files','normalizers','protocol_table','loss_scale_table','gradient_check_table', ...
    'candidate_table','selected_table','final_budget_table','selected_seed_table', ...
    'horizon_table','origin_table','rolling_table','run_status_table','baseline_table','baseline_metrics', ...
    'baseline_rolling','verification_table','A','origin_A','objectives','losses', ...
    'updates_A','selected_metrics','selected_rolling','final_rolling','-v7.3');
for name={'candidate_table','selected_table','final_budget_table','selected_seed_table', ...
        'horizon_table','origin_table','rolling_table','run_status_table','baseline_table','verification_table'}
    writetable(eval(name{1}),fullfile(out,[name{1} '.csv']));
end
disp(selected_table(:,{'training','budget','mean_updates','retained_policy', ...
    'standard_Q','spectrum_RMSE','field_gain_pct','origin_wins','field_goal_met'}))
disp(final_budget_table(:,{'training','budget','standard_Q','spectrum_RMSE', ...
    'normalized_operator_loss','normalized_flow_loss'}))
disp(baseline_table)
disp(origin_table)
disp(run_status_table)
disp(verification_table)
fprintf('Saved numerical results in %s\n',out);
fprintf('All five seeds enter each mean. These are not ensemble forecasts.\n');
fprintf('Origin wins compare mean seed errors against persistence at each origin.\n');
fprintf('Spectra use fitted exact-piDMD references, not known true dynamics.\n');
fprintf('One budget per loss was selected using validation STANDARD field error.\n');
fprintf('Original field goal: %.6g and at least %d origin wins.\n', ...
    cfg.field_error_goal,cfg.required_origin_wins);
if ~any(selected_table.field_goal_met)
    fprintf('The stated field goal was not met. Consolidate this battery before adding experiments.\n');
else
    fprintf('A validation screening goal was met. Freeze choices before any fresh confirmation.\n');
end
try
    exportPDFs(out,cfg,candidate_table,horizon_table,origin_table);
catch ME
    warning('Code54:PDF','Numerical results are saved. PDF export failed: %s',ME.message);
end
fprintf('Code 54 finished. Validation selection only. No test evaluation.\n');

function saveRun(path,run)
% Keep a second copy. Read back BOTH writes before reporting success.
% Small NN records do not need HDF5/Version 7.3.
backup=[path '.checkpoint.mat'];
save(backup,'run','-v7'); verifyRunWrite(backup,run);
save(path,'run','-v7'); verifyRunWrite(path,run);
end

function verifyRunWrite(path,expected)
S=load(path,'-mat','run');
assert(isfield(S,'run') && isequaln(S.run,expected), ...
    'Code54:CheckpointVerification','Checkpoint read-back failed: %s',path);
end

function record=readRun(path,cfg,stamp,arm,seed)
record=[]; candidates={path,[path '.checkpoint.mat'],[path '.partial.mat']};
errors={}; found=false;
for j=1:numel(candidates)
    file=candidates{j};
    if ~isfile(file), continue; end
    found=true;
    for local_copy=[false true]
        local_file='';
        try
            if local_copy
                local_file=[tempname '.mat'];
                [ok,message]=copyfile(file,local_file); assert(ok,message);
                S=load(local_file,'-mat','run');
            else
                S=load(file,'-mat','run');
            end
            if ~isempty(local_file) && isfile(local_file), delete(local_file); end
            assert(isfield(S,'run') && isstruct(S.run) && isscalar(S.run), ...
                'Missing scalar run record.');
            R=S.run;
            assert(isequaln(R.cfg,cfg) && isequal(R.source_stamp,stamp), ...
                'Checkpoint settings or prepared data changed.');
            assert(R.training_id==arm && R.seed==seed,'Checkpoint identity changed.');
            assert(iscell(R.checkpoints) && numel(R.checkpoints)==numel(cfg.budgets));
            if R.finished
                assert(all(~cellfun(@isempty,R.checkpoints)) ...
                    && isequal(size(R.final_rolling),[1 7]));
                for b=1:numel(cfg.budgets)
                    cp=R.checkpoints{b};
                    assert(cp.budget==cfg.budgets(b) && numel(cp.theta)==cfg.parameters ...
                        && isequal(size(cp.metrics),[4 7]));
                end
            end
            if isempty(record) || double(R.finished)>double(record.finished) ...
                    || (R.finished==record.finished ...
                    && sum(~cellfun(@isempty,R.checkpoints)) ...
                    >sum(~cellfun(@isempty,record.checkpoints)))
                record=R;
            end
            break
        catch ME
            if ~isempty(local_file) && isfile(local_file), delete(local_file); end
            errors{end+1}=sprintf('%s: %s',file,ME.message); %#ok<AGROW>
        end
    end
end
if found && isempty(record)
    error('Code54:UnreadableCheckpoint', ...
        'Existing checkpoints could not be read. No refit was started.\n%s', ...
        strjoin(errors,newline));
end
end

function [m,Pr,Br]=rollingScore(t,C,D,O,cfg)
[P,B]=rollNN(t,D.rolling.history,C.B(:,D.rolling.origin_snapshot),C,cfg,1);
Pr=reshape(P,C.q,80); Br=reshape(B,C.r,80);
M=scoreForecast(reshape(Pr,C.q,20,4),reshape(Br,C.r,20,4),O,C,cfg);
m=M(end,:);
end

function values=originErrors(B,truth,G)
values=Inf(size(B,3),1);
for j=1:numel(values)
    d=B(:,:,j)-truth(:,:,j);
    if all(isfinite(d(:)))
        values(j)=sqrt((sum(d.^2,'all')+sum(G.projection_energy(:,:,j),'all')) ...
            /sum(G.field_energy(:,:,j),'all'));
    end
end
end

function exportPDFs(out,cfg,T,H,O)
folder=fullfile(fileparts(out),'Code54_Overleaf_Figures');
if isfolder(thesis_drive_root()), folder=fullfile(thesis_drive_root(),'Code54_Overleaf_Figures'); end
if ~isfolder(folder), mkdir(folder); end
names=cell(4,1);
for j=1:4, names{j}=sprintf('kolmogorov_flow_54_flow_loss__figure_%02d.pdf',j); end
labels=arrayfun(@num2str,cfg.budgets,'UniformOutput',false);
Y=[T.standard_Q(T.training_id==1)';T.standard_Q(T.training_id==2)'; ...
    repmat(cfg.goal_baseline_Q,1,numel(cfg.budgets))];
pdfChart54(fullfile(folder,names{1}),cfg.budgets,Y,labels, ...
    {'Operator only','Operator + flow','Persistence'}, ...
    'Autonomous field error: five-seed means','Update budget', ...
    '20-step standard full-field error',[true true false]);
labels=arrayfun(@num2str,cfg.horizons,'UniformOutput',false);
Y=[H.standard_Q(H.training_id==1)';H.standard_Q(H.training_id==2)'; ...
    H.persistence_Q(H.training_id==1)'];
pdfChart54(fullfile(folder,names{2}),cfg.horizons,Y,labels, ...
    {'Operator only','Operator + flow','Persistence'}, ...
    'Selected budgets: autonomous field error','Forecast prefix (steps)', ...
    'Standard full-field error',[true true false]);
Y=[H.spectrum_RMSE(H.training_id==1)';H.spectrum_RMSE(H.training_id==2)'; ...
    H.frozen_spectrum_RMSE(H.training_id==1)'];
pdfChart54(fullfile(folder,names{3}),cfg.horizons,Y,labels, ...
    {'Operator only','Operator + flow','Frozen exact piDMD'}, ...
    'Selected budgets: spectral error','Forecast prefix (steps)', ...
    'RMSE against fixed piDMD spectra',[true true false]);
labels=arrayfun(@num2str,cfg.origins,'UniformOutput',false);
Y=[O.standard_Q(O.training_id==1)';O.standard_Q(O.training_id==2)'; ...
    O.persistence_Q(O.training_id==1)'];
pdfChart54(fullfile(folder,names{4}),cfg.origins,Y,labels, ...
    {'Operator only','Operator + flow','Persistence'}, ...
    'Selected budgets: each validation origin','Origin snapshot', ...
    '20-step standard full-field error',[true true true]);
zip_file=fullfile(folder,'overleaf_plots_54.zip'); zip(zip_file,names,folder);
report=table((1:4)',names,true(4,1), ...
    'VariableNames',{'figure_index','filename','success'});
writetable(report,fullfile(folder,'plot_export_log.csv'));
fprintf('Four PDFs and ZIP saved in %s\n',folder);
fprintf('PDFs are custom charts written by MATLAB file I/O, without graphics objects.\n');
end
function t=initializeNN(cfg,seed)
old=rng; rng(seed,'twister');
W=sqrt(6/(cfg.p+cfg.width))*(2*rand(cfg.width,cfg.p)-1);
t=[W(:);zeros(2*cfg.width+1,1)]; rng(old);
assert(numel(t)==cfg.parameters);
end
function [W,b,V,c]=unpackNN(t,cfg)
n=cfg.p*cfg.width; m=cfg.width;
W=reshape(t(1:n),m,cfg.p); b=t(n+(1:m));
V=reshape(t(n+m+(1:m)),1,m); c=t(end);
end
function [loss,g,parts]=lossNN(t,Q,C,cfg,fraction,normalizers,lambda)
% Reverse differentiation through operator history AND predicted flow state.
[W,b,V,c]=unpackNN(t,cfg);
q=C.q; r=C.r; N=size(Q.history,3); K=size(Q.target_z,2);
denA=K*N*sum(C.weights); denB=r*K*N;
a=(1-fraction)/normalizers(1); beta=fraction/normalizers(2);
gW=zeros(size(W)); gb=zeros(size(b)); gV=zeros(size(V)); gc=0; parts=[0 0];
for first=1:cfg.chunk_sequences:N
    index=first:min(first+cfg.chunk_sequences-1,N); n=numel(index); nq=q*n;
    history=reshape(permute(Q.history(:,:,index),[2 1 3]),cfg.p,nq);
    delta=repmat(C.scales.delta(:)',1,n); weights=repmat(C.weights(:)',1,n);
    features=zeros(cfg.p,nq,K); hidden=zeros(cfg.width,nq,K); errors=zeros(1,nq,K);
    matrices=zeros(r,r,n,K); states=zeros(r,n,K+1); state_errors=zeros(r,n,K);
    states(:,:,1)=Q.initial_state(:,index);
    for h=1:K
        F=[history(end,:);diff(history,1,1)./delta];
        hidden(:,:,h)=tanh(W*F+b); features(:,:,h)=F;
        z=history(end,:)+delta.*(V*hidden(:,:,h)+c);
        e=(z-reshape(Q.target_z(:,h,index),1,nq))./delta; errors(:,:,h)=e;
        p=C.scales.mu+C.scales.sigma.*reshape(z,q,n);
        A=reshape(C.decoder*p,r,r,n); matrices(:,:,:,h)=A;
        next=reshape(pagemtimes(A,reshape(states(:,:,h),r,1,n)),r,n);
        states(:,:,h+1)=next;
        state_errors(:,:,h)=next-reshape(Q.target_state(:,h,index),r,n);
        parts=parts+[sum(weights.*e.^2)/denA,sum(state_errors(:,:,h).^2,'all')/denB];
        history=[history(2:end,:);z];
    end
    carry_history=zeros(cfg.p,nq); carry_state=zeros(r,n);
    for h=K:-1:1
        ds=carry_state+(2*beta/denB)*state_errors(:,:,h);
        matrix_gradient=pagemtimes(reshape(ds,r,1,n),reshape(states(:,:,h),1,r,n));
        dp=C.decoder'*reshape(matrix_gradient,r*r,n);
        carry_state=reshape(pagemtimes(permute(matrices(:,:,:,h),[2 1 3]), ...
            reshape(ds,r,1,n)),r,n);
        dz=(2*a/denA)*weights.*errors(:,:,h)./delta ...
            +reshape(C.scales.sigma.*dp,1,nq)+carry_history(end,:);
        dout=delta.*dz; A=hidden(:,:,h); F=features(:,:,h);
        dh=(V'*dout).*(1-A.^2);
        gW=gW+dh*F'; gb=gb+sum(dh,2); gV=gV+dout*A'; gc=gc+sum(dout);
        df=W'*dh;
        previous=[zeros(1,nq);carry_history(1:end-1,:)];
        previous(end,:)=previous(end,:)+dz+df(1,:);
        differences=df(2:end,:)./delta;
        previous(1:end-1,:)=previous(1:end-1,:)-differences;
        previous(2:end,:)=previous(2:end,:)+differences;
        carry_history=previous;
    end
end
loss=a*parts(1)+beta*parts(2)+0.5*lambda*(sum(W.^2,'all')+sum(V.^2,'all'));
g=[reshape(gW+lambda*W,[],1);gb;reshape(gV+lambda*V,[],1);gc];
end
function [P,B]=rollNN(t,history,state,C,cfg,H)
[W,b,V,c]=unpackNN(t,cfg); n=size(history,3); q=C.q; r=C.r;
P=zeros(q,H,n); B=zeros(r,H,n);
delta=repmat(C.scales.delta(:)',1,n);
for h=1:H
    flat=reshape(permute(history,[2 1 3]),cfg.p,q*n);
    F=[flat(end,:);diff(flat,1,1)./delta];
    z=reshape(flat(end,:)+delta.*(V*tanh(W*F+b)+c),q,n);
    p=C.scales.mu+C.scales.sigma.*z;
    A=reshape(C.decoder*p,r,r,n);
    state=reshape(pagemtimes(A,reshape(state,r,1,n)),r,n);
    P(:,h,:)=reshape(p,q,1,n); B(:,h,:)=reshape(state,r,1,n);
    history=cat(2,history(:,2:end,:),reshape(z,q,1,n));
end
end
function values = fieldMetrics(prediction,truth,energy,projection,unresolved,persistence)
    difference = prediction-truth; e = norm(difference(:)); denominator = sqrt(sum(energy(:)));
    values = [e/max(norm(truth(:)),eps),hypot(e,sqrt(sum(projection(:))))/denominator, ...
        hypot(e,sqrt(sum(unresolved(:))))/denominator, ...
        sqrt(sum(persistence(:)))/denominator,sqrt(sum(projection(:)))/denominator];
end
function d=relative(a,b)
if ~isequal(size(a),size(b)) || any(~isfinite(a(:))) || any(~isfinite(b(:)))
    d=Inf;
else
    d=norm(a(:)-b(:))/max(1,norm(b(:)));
end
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
function pdfChart54(path,x,Y,ticklabels,legends,title_text,xlabel_text,ylabel_text,markers)
% Small vector-chart writer. All coordinates are in PDF points.
W=780; H=460; L=86; bottom=86; width=650; height=278;
x=x(:)';
assert(size(Y,2)==numel(x) && numel(ticklabels)==numel(x));
valid=Y(isfinite(Y));
assert(~isempty(valid) && all(valid>=0),'Expected finite nonnegative error data.');
maximum=max(valid); if maximum==0, maximum=1; end
raw=maximum/5; magnitude=10^floor(log10(raw));
steps=[1 2 2.5 5 10]*magnitude;
step=steps(find(steps>=raw,1));
top=ceil(1.05*maximum/step)*step;
padding=max((max(x)-min(x))*0.06,0.25);
xmin=min(x)-padding; xmax=max(x)+padding;
px=L+(x-xmin)/(xmax-xmin)*width;
colors=[0.08 0.32 0.66;0.85 0.32 0.10;0.13 0.52 0.28];
styles={'[] 0 d','[6 3] 0 d','[2 3] 0 d'};
c=sprintf('1 1 1 rg 0 0 %g %g re f\n',W,H);
c=[c,pdfText54(W/2,423,title_text,15,'center',false)];
for value=0:step:top
    py=bottom+value/top*height;
    c=[c,sprintf('0.88 0.88 0.88 RG 0.5 w [] 0 d %.3f %.3f m %.3f %.3f l S\n', ...
        L,py,L+width,py),pdfText54(L-10,py-3,sprintf('%.3g',value),10,'right',false)]; %#ok<AGROW>
end
c=[c,sprintf('0 0 0 RG 0.8 w [] 0 d %g %g %g %g re S\n',L,bottom,width,height)];
for k=1:numel(x)
    c=[c,sprintf('%.3f %g m %.3f %g l S\n',px(k),bottom,px(k),bottom-4), ...
        pdfText54(px(k),bottom-20,ticklabels{k},10,'center',false)]; %#ok<AGROW>
end
for series=1:size(Y,1)
    color=colors(mod(series-1,size(colors,1))+1,:);
    c=[c,sprintf('%.3f %.3f %.3f RG %.3f %.3f %.3f rg 1.6 w %s\n', ...
        color(1),color(2),color(3),color(1),color(2),color(3), ...
        styles{mod(series-1,numel(styles))+1})]; %#ok<AGROW>
    active=false;
    for k=1:numel(x)
        if ~isfinite(Y(series,k))
            if active, c=[c,sprintf('S\n')]; end %#ok<AGROW>
            active=false; continue
        end
        py=bottom+Y(series,k)/top*height;
        operation='l'; if ~active, operation='m'; end
        c=[c,sprintf('%.3f %.3f %s\n',px(k),py,operation)]; %#ok<AGROW>
        active=true;
    end
    if active, c=[c,sprintf('S\n')]; end %#ok<AGROW>
    if markers(series)
        for k=1:numel(x)
            if isfinite(Y(series,k))
                py=bottom+Y(series,k)/top*height;
                c=[c,sprintf('%.3f %.3f %.3f rg %.3f %.3f 4 4 re f\n', ...
                    color(1),color(2),color(3),px(k)-2,py-2)]; %#ok<AGROW>
                if series==1 && numel(x)<=4
                    c=[c,pdfText54(px(k),py+9,sprintf('%.5g',Y(series,k)), ...
                        9,'center',false)]; %#ok<AGROW>
                end
            end
        end
    end
end
c=[c,pdfText54(L+width/2,42,xlabel_text,11,'center',false), ...
    pdfText54(24,bottom+height/2,ylabel_text,11,'center',true)];
for series=1:numel(legends)
    lx=L+(series-1)*width/numel(legends);
    color=colors(mod(series-1,size(colors,1))+1,:);
    c=[c,sprintf('%.3f %.3f %.3f RG 1.6 w %s %.3f 18 m %.3f 18 l S\n', ...
        color(1),color(2),color(3), ...
        styles{mod(series-1,numel(styles))+1},lx,lx+23), ...
        pdfText54(lx+29,15,legends{series},9,'left',false)]; %#ok<AGROW>
end
writePdf54(path,c,W,H);
fprintf('Saved %s\n',path);
end
function command=pdfText54(x,y,value,size,align,rotate)
value=char(string(value));
value=strrep(strrep(value,char(10),' '),char(13),' ');
% Helvetica width estimate is used only to position labels.
offset=0;
if strcmp(align,'center'), offset=-0.25*size*numel(value); end
if strcmp(align,'right'), offset=-0.50*size*numel(value); end
value=strrep(value,'\','\\');
value=strrep(value,'(','\('); value=strrep(value,')','\)');
if rotate
    matrix=sprintf('0 1 -1 0 %.3f %.3f',x,y+offset);
else
    matrix=sprintf('1 0 0 1 %.3f %.3f',x+offset,y);
end
command=sprintf('0 0 0 rg BT /F1 %g Tf %s Tm (%s) Tj ET\n',size,matrix,value);
end
function writePdf54(path,content,W,H)
% One-page PDF with a standard Helvetica font and an exact byte-offset xref.
objects={ ...
    '<< /Type /Catalog /Pages 2 0 R >>'; ...
    '<< /Type /Pages /Kids [3 0 R] /Count 1 >>'; ...
    sprintf(['<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %g %g] ' ...
        '/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>'],W,H); ...
    '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>'; ...
    sprintf('<< /Length %d >>\nstream\n%sendstream',numel(uint8(content)),content)};
temporary=[path '.partial'];
fid=fopen(temporary,'wb'); assert(fid>=0,'Could not open PDF output file.');
cleanup=onCleanup(@()fclose(fid));
fwrite(fid,uint8(sprintf('%%PDF-1.4\n')),'uint8');
offsets=zeros(numel(objects),1);
for k=1:numel(objects)
    offsets(k)=ftell(fid);
    fwrite(fid,uint8(sprintf('%d 0 obj\n%s\nendobj\n',k,objects{k})),'uint8');
end
start=ftell(fid);
fwrite(fid,uint8(sprintf('xref\n0 %d\n0000000000 65535 f \n',numel(objects)+1)),'uint8');
for k=1:numel(offsets)
    fwrite(fid,uint8(sprintf('%010d 00000 n \n',offsets(k))),'uint8');
end
fwrite(fid,uint8(sprintf(['trailer\n<< /Size %d /Root 1 0 R >>\n' ...
    'startxref\n%d\n%%%%EOF\n'],numel(objects)+1,start)),'uint8');
[message,error_number]=ferror(fid); assert(error_number==0,message);
clear cleanup
[ok,message]=movefile(temporary,path,'f'); assert(ok,message);
end
