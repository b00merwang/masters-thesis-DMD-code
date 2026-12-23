% Code 44: shared, independent, and within-block coupled NNs.
% Code 42 data and Code 43 linear controls. Validation only.
% No physical metadata enter NN features. All errors are means across seeds.
clear; clc;
make_plots = true;
assert(exist('lbfgsupdate','file')~=0 ...
    && (exist('pagemtimes','file')~=0 || exist('pagemtimes','builtin')~=0), ...
    'MATLAB with lbfgsupdate and pagemtimes is required.');
base=pwd;
if isfolder(thesis_drive_root()), base=thesis_drive_root(); end
source=fullfile(base,'kolmogorov_high_rank_results','pidmd_shift', ...
    'rank_sweep_36','selected_windows_37','coupling_42','coupling_prepared.mat');
source=locateFile(source,'Select coupling_prepared.mat from Code 42');
S=load(source,'cfg','C','D','verification_table');
cfg=S.cfg; C=S.C; D=S.D;
assert(C.r==50 && C.q==246 && C.dimension==2 && string(C.kind)=="piDMD");
assert(cfg.w==200 && cfg.p==5 && cfg.width==8 && cfg.n_fit==320);
assert(isequal(cfg.seeds,1:5) && isequal(cfg.budgets,[0 1 10 20 40 80]));
assert(isequal(D.fit.target_snapshot,206:320) ...
    && isequal(D.rolling.target_snapshot,321:400) ...
    && isequal(D.autonomous.target_snapshot(:)',321:400));
assert(S.verification_table.future_data_input_difference==0);
linear_source=fullfile(fileparts(source),'linear_43','linear_controls.mat');
linear_source=locateFile(linear_source,'Select linear_controls.mat from Code 43');
L43=load(linear_source,'C','source_stamp','candidate_table','rolling_table');
info=dir(source); source_stamps=[info.bytes info.datenum];
assert(isequal(L43.source_stamp,source_stamps) && isequaln(L43.C,C), ...
    'Code 43 must use this exact Code 42 preparation.');
info=dir(linear_source); source_stamps=[source_stamps;info.bytes info.datenum];
cfg.nn44_version=1;
cfg.architectures=["Shared scalar NN";"Independent scalar NNs"; ...
    "Scalar NN plus block correction"];
cfg.l2_candidates=[1e-6 1e-4];
cfg.training_loss='Weighted mean squared scaled correction error';
cfg.penalty='0.5*lambda*sum of squared W and V entries; biases excluded';
cfg.nn_selection='Mean 20-step autonomous spectrum RMSE over all five seeds';
cfg.tie_rule='Budget zero, earlier budget, then stronger penalty';
cfg.optimizer='L-BFGS, history 20, strong-wolfe, at most 40 line-search iterations';
cfg.feedback='One-step fitting on observed histories; autonomous validation';
cfg.test_evaluated=false;
out=fullfile(fileparts(source),'nn_44');
if ~isfolder(out), mkdir(out); end
protocol_file=fullfile(out,'protocol.mat');
if isfile(protocol_file)
    old=load(protocol_file,'cfg','source_stamps');
    assert(isequaln(old.cfg,cfg) && isequal(old.source_stamps,source_stamps), ...
        'Settings or inputs changed. Use a new output folder.');
else
    save(protocol_file,'cfg','source','linear_source','source_stamps');
end

% Fixed clean / plus-noise / minus-noise examples, with adjusted targets.
q=C.q; p=cfg.p; N=size(D.fit.history,3); signs=D.fit.augmentation_signs;
F=zeros(q,p,N*numel(signs)); Y=zeros(q,N*numel(signs));
for j=1:numel(signs)
    index=(j-1)*N+(1:N);
    history=D.fit.history+signs(j)*D.fit.history_noise;
    F(:,:,index)=features(history,C.scales.delta);
    Y(:,index)=(D.fit.target_z-reshape(history(:,end,:),q,N))./C.scales.delta;
end
assert(N==115 && size(Y,2)==345 && all(isfinite(F(:))) && all(isfinite(Y(:))));
assert(relative(F(:,:,1:N),D.fit.features)<1e-12 ...
    && relative(Y(:,1:N),D.fit.target_increment)<1e-12);
H=max(cfg.horizons); no=numel(cfg.origins); nh=numel(cfg.horizons);
V.P=D.autonomous.target_coefficients; V.B=D.autonomous.target_state;
V.spectra=reshape(C.spectra(:,D.autonomous.target_snapshot(:)-cfg.w),C.r,H,no);
V.geometry=C.geometry; O=V;
names={'field_energy','projection_energy','unresolved_energy','persistence_energy'};
for j=1:numel(names)
    O.geometry.(names{j})=reshape(C.geometry.(['rolling_' names{j}]),1,H,no);
end
na=3; nl=numel(cfg.l2_candidates); ns=numel(cfg.seeds); nb=numel(cfg.budgets);
layouts=cell(na,1); parameters=zeros(na,1);
for a=1:na
    layouts{a}=makeLayout(a,q,p,cfg.width,D.groups);
    parameters(a)=layouts{a}.parameters;
end
assert(isequal(parameters,[57;14022;12167]));
architecture_table=table(cfg.architectures,parameters, ...
    'VariableNames',{'architecture','parameters'});
gradient_check_table=checkGradients;
disp(architecture_table)
disp(gradient_check_table)

% Each architecture starts at the same frozen prediction function.
baseline_difference=0; initialization_difference=0; first_step_difference=0;
for a=1:na
    t=initialize(layouts{a},cfg.seeds(1));
    [P,B]=nnRollout(t,layouts{a},D.autonomous.history,D.autonomous.initial_state,C,cfg);
    M=scoreForecast(P,B,V,C,cfg);
    [Pr,Br]=rollingForecast(t,layouts{a},D.rolling.history, ...
        C.B(:,D.rolling.origin_snapshot),C);
    R=scoreForecast(reshape(Pr,q,H,no),reshape(Br,C.r,H,no),O,C,cfg);
    baseline_difference=max([baseline_difference,relative(M,C.frozen), ...
        relative(R(end,:),C.rolling_previous)]);
    initialization_difference=max(initialization_difference,norm(network(t,F,layouts{a}),'fro'));
    first_step_difference=max(first_step_difference,firstDifference(P,B,Pr,Br,C,H));
end
assert(baseline_difference<1e-8 && initialization_difference==0 ...
    && first_step_difference<1e-10,'Initial policy reproduction failed.');
% Future labels cannot alter prediction, including nonzero NN corrections.
L=layouts{3}; probe=initialize(L,cfg.seeds(1));
for j=1:numel(L.parts), probe(L.parts{j}.index{4})=0.001; end
[P,B]=nnRollout(probe,L,D.autonomous.history,D.autonomous.initial_state,C,cfg);
masked=C; masked.coefficients(:)=NaN; masked.B(:)=NaN;
masked.spectra(:)=NaN; masked.geometry=struct;
[Pm,Bm]=nnRollout(probe,L,D.autonomous.history,D.autonomous.initial_state,masked,cfg);
future_label_prediction_difference=max(relative(Pm,P),relative(Bm,B));
assert(future_label_prediction_difference==0,'Future labels entered prediction.');
clear masked Pm Bm probe

fprintf('30 runs: three architectures, two L2 penalties, five paired seeds.\n');
fprintf('115 clean fitting times; 345 fixed augmented examples.\n');
fprintf('Operator correction loss only. Biases are unpenalized.\n');
fprintf('One lambda and checkpoint per architecture, chosen across all five seeds.\n');
fprintf('Budget zero is frozen DMD. Completed runs are reused.\n');
fprintf('An interrupted, unfinished run restarts from its original seed.\n');

run_files=cell(na,nl,ns);
for a=1:na
    L=layouts{a};
    for ell=1:nl
        lambda=cfg.l2_candidates(ell);
        loss_function=@(t) nnLoss(t,F,Y,C.weights,L,lambda);
        for s=1:ns
            seed=cfg.seeds(s);
            path=fullfile(out,sprintf('model_%d_penalty_%d_seed_%d.mat',a,ell,seed));
            run_files{a,ell,s}=path;
            if isfile(path)
                old=load(path,'run');
                assert(isequaln(old.run.cfg,cfg) && isequal(old.run.source_stamps,source_stamps));
                if old.run.finished
                    fprintf('Reusing %s, lambda %.1g, seed %d.\n',cfg.architectures(a),lambda,seed);
                    continue
                end
            end
            t=initialize(L,seed); solver=lbfgsState(HistorySize=20);
            run=struct('cfg',cfg,'source_stamps',source_stamps,'architecture_id',a, ...
                'lambda',lambda,'seed',seed,'initial_theta',t,'finished',false, ...
                'checkpoints',{cell(nb,1)});
            updates=0; stopped=false; status="active";
            fprintf('\nTraining %s, lambda %.1g, seed %d...\n',cfg.architectures(a),lambda,seed);
            for b=1:nb
                budget=cfg.budgets(b);
                while updates<budget && ~stopped
                    [candidate,next_solver]=lbfgsupdate(t,loss_function,solver, ...
                        LineSearchMethod="strong-wolfe",MaxNumLineSearchIterations=40);
                    d=[double(next_solver.Loss),double(next_solver.GradientsNorm),double(next_solver.StepNorm)];
                    if any(~isfinite(d)) || any(~isfinite(candidate(:)))
                        stopped=true; status="nonfinite solver result"; break
                    end
                    if string(next_solver.LineSearchStatus)=="failed"
                        stopped=true; status="line search failed"; break
                    end
                    t=candidate; solver=next_solver; updates=updates+1;
                    if updates==1 || mod(updates,10)==0
                        fprintf('  Completed %d updates.\n',updates);
                    end
                    if d(2)<1e-9 || d(3)<1e-12
                        stopped=true; status="converged";
                    end
                end
                metrics=C.frozen;
                if updates>0
                    [P,B]=nnRollout(t,L,D.autonomous.history,D.autonomous.initial_state,C,cfg);
                    metrics=scoreForecast(P,B,V,C,cfg);
                end
                [Pf,~]=predictNext(t,L,D.fit.history,C.scales);
                e=Pf-D.fit.raw_target;
                scaled=e./(C.scales.sigma.*C.scales.delta);
                cp=struct('theta',t,'budget',budget,'actual_updates',updates,'status',status, ...
                    'objective',loss_function(t),'fit_operator_RMSE', ...
                    sqrt(sum(C.weights.*e.^2,'all')/(C.r^2*N)), ...
                    'fit_scaled_change_RMSE',sqrt(sum(C.weights.*scaled.^2,'all')/(sum(C.weights)*N)), ...
                    'metrics',metrics);
                run.checkpoints{b}=cp;
                save(path,'run','-v7.3');
                fprintf('  Budget %d, updates %d: spectrum %.6g, preserved field %.6g.\n', ...
                    budget,updates,metrics(end,2),metrics(end,5));
            end
            if updates==0
                run.final_rolling=C.rolling_previous;
            else
                [Pr,Br]=rollingForecast(t,L,D.rolling.history,C.B(:,D.rolling.origin_snapshot),C);
                R=scoreForecast(reshape(Pr,q,H,no),reshape(Br,C.r,H,no),O,C,cfg);
                run.final_rolling=R(end,:);
            end
            run.finished=true;
            save(path,'run','-v7.3');
        end
    end
end

% Collect all budgets. The same setting must be used for all five seeds.
A=zeros(nh,7,na,nl,ns,nb); fit=zeros(na,nl,ns,nb);
scaled=fit; objectives=fit; actual=fit; final_rolling=zeros(na,nl,ns,7);
for a=1:na
    for ell=1:nl
        for s=1:ns
            S=load(run_files{a,ell,s},'run'); R=S.run;
            assert(R.finished && isequaln(R.cfg,cfg) && isequal(R.source_stamps,source_stamps));
            assert(isequal(R.initial_theta,initialize(layouts{a},cfg.seeds(s))));
            final_rolling(a,ell,s,:)=reshape(R.final_rolling,1,1,1,7);
            for b=1:nb
                cp=R.checkpoints{b}; A(:,:,a,ell,s,b)=cp.metrics;
                fit(a,ell,s,b)=cp.fit_operator_RMSE;
                scaled(a,ell,s,b)=cp.fit_scaled_change_RMSE;
                objectives(a,ell,s,b)=cp.objective; actual(a,ell,s,b)=cp.actual_updates;
            end
        end
    end
end
rows=zeros(na*nl*nb,13); k=0;
for a=1:na
    for ell=1:nl
        for b=1:nb
            k=k+1; m=reshape(A(end,:,a,ell,:,b),7,ns)';
            rows(k,:)=[a,ell,b,cfg.l2_candidates(ell),cfg.budgets(b),parameters(a), ...
                mean(actual(a,ell,:,b),'all'),mean(fit(a,ell,:,b),'all'), ...
                mean(scaled(a,ell,:,b),'all'),mean(m(:,1)),mean(m(:,2)),std(m(:,2)),mean(m(:,5))];
        end
    end
end
candidate_table=array2table(rows,'VariableNames',{'model_id','penalty_id','budget_id', ...
    'lambda','budget','parameters','mean_updates','fit_operator_RMSE', ...
    'fit_scaled_change_RMSE','operator_RMSE','spectrum_RMSE','std_spectrum_RMSE','preserved_error_Q'});
candidate_table=addvars(candidate_table,cfg.architectures(candidate_table.model_id), ...
    'Before',1,'NewVariableNames','architecture');
selected_rows=zeros(na,1); final_rows=zeros(na,1);
for a=1:na
    index=find(candidate_table.model_id==a);
    % Ties prefer lower budgets and then the larger lambda.
    key=[candidate_table.budget(index),-candidate_table.lambda(index)];
    [~,order]=sortrows(key,[1 2]); index=index(order); best=index(1);
    for j=index(:)'
        score=candidate_table.spectrum_RMSE(j);
        if isfinite(score) && score<candidate_table.spectrum_RMSE(best)-1e-12
            best=j;
        end
    end
    selected_rows(a)=best;
    final_rows(a)=find(candidate_table.model_id==a ...
        & candidate_table.penalty_id==candidate_table.penalty_id(best) ...
        & candidate_table.budget==cfg.budgets(end));
end
selected_table=candidate_table(selected_rows,:);
final_budget_table=candidate_table(final_rows,:);
selected_metrics=zeros(nh,7,na,ns); selected_rolling=zeros(na,ns,7);
seed_rows=zeros(na*ns,12); k=0;
for a=1:na
    ell=selected_table.penalty_id(a); b=selected_table.budget_id(a); L=layouts{a};
    for s=1:ns
        S=load(run_files{a,ell,s},'run'); R=S.run; cp=R.checkpoints{b};
        selected_metrics(:,:,a,s)=cp.metrics;
        if b==nb
            rolling=R.final_rolling;
        elseif cp.actual_updates==0
            rolling=C.rolling_previous;
        else
            [Pr,Br]=rollingForecast(cp.theta,L,D.rolling.history,C.B(:,D.rolling.origin_snapshot),C);
            temp=scoreForecast(reshape(Pr,q,H,no),reshape(Br,C.r,H,no),O,C,cfg);
            rolling=temp(end,:);
        end
        selected_rolling(a,s,:)=reshape(rolling,1,1,7);
        [P,B]=nnRollout(cp.theta,L,D.autonomous.history,D.autonomous.initial_state,C,cfg);
        [Pr,Br]=rollingForecast(cp.theta,L,D.rolling.history,C.B(:,D.rolling.origin_snapshot),C);
        first_step_difference=max(first_step_difference,firstDifference(P,B,Pr,Br,C,H));
        k=k+1; m=cp.metrics(end,:);
        seed_rows(k,:)=[a,cfg.seeds(s),cp.budget,cp.actual_updates,R.lambda, ...
            m(1:2),m(4:5),rolling(1:2),rolling(5)];
    end
end
selected_seed_table=array2table(seed_rows,'VariableNames',{'model_id','seed','budget','updates','lambda', ...
    'operator_RMSE','spectrum_RMSE','standard_error_Q','preserved_error_Q', ...
    'rolling_operator_RMSE','rolling_spectrum_RMSE','rolling_preserved_error_Q'});
selected_seed_table=addvars(selected_seed_table,cfg.architectures(selected_seed_table.model_id), ...
    'Before',1,'NewVariableNames','architecture');
horizon_rows=zeros(na*nh,12); rolling_rows=zeros(na,8); k=0;
for a=1:na
    for h=1:nh
        m=reshape(selected_metrics(h,:,a,:),7,ns)'; k=k+1;
        horizon_rows(k,:)=[a,cfg.horizons(h),mean(m(:,1)),mean(m(:,2)),std(m(:,2)), ...
            mean(m(:,4)),mean(m(:,5)),std(m(:,5)), ...
            sum(m(:,2)<C.frozen(h,2)-1e-12),sum(m(:,5)<C.frozen(h,5)-1e-12), ...
            sum(m(:,5)<C.frozen(h,6)-1e-12),sum(actual(a,selected_table.penalty_id(a),:,selected_table.budget_id(a))>0,'all')];
    end
    m=reshape(selected_rolling(a,:,:),ns,7);
    rolling_rows(a,:)=[a,mean(m(:,1)),mean(m(:,2)),std(m(:,2)),mean(m(:,4)),mean(m(:,5)), ...
        sum(m(:,2)<C.rolling_previous(2)-1e-12),sum(m(:,5)<C.rolling_previous(5)-1e-12)];
end
horizon_table=array2table(horizon_rows,'VariableNames',{'model_id','steps','operator_RMSE', ...
    'spectrum_RMSE','std_spectrum_RMSE','standard_error_Q','preserved_error_Q','std_preserved_error_Q', ...
    'n_better_frozen_spectrum','n_better_frozen_preserved','n_better_persistence_preserved','n_trained'});
horizon_table=addvars(horizon_table,cfg.architectures(horizon_table.model_id), ...
    'Before',1,'NewVariableNames','architecture');
rolling_table=array2table(rolling_rows,'VariableNames',{'model_id','operator_RMSE', ...
    'spectrum_RMSE','std_spectrum_RMSE','standard_error_Q','preserved_error_Q', ...
    'n_better_previous_spectrum','n_better_previous_preserved'});
rolling_table=addvars(rolling_table,cfg.architectures,'Before',1,'NewVariableNames','architecture');
final_rolling_rows=zeros(na*nl,10); k=0;
for a=1:na
    for ell=1:nl
        k=k+1; m=reshape(final_rolling(a,ell,:,:),ns,7);
        final_rolling_rows(k,:)=[a,cfg.l2_candidates(ell),cfg.budgets(end), ...
            mean(actual(a,ell,:,end),'all'),mean(m(:,1)),mean(m(:,2)),std(m(:,2)), ...
            mean(m(:,4)),mean(m(:,5)),std(m(:,5))];
    end
end
final_rolling_table=array2table(final_rolling_rows,'VariableNames',{'model_id','lambda','budget', ...
    'mean_updates','operator_RMSE','spectrum_RMSE','std_spectrum_RMSE', ...
    'standard_error_Q','preserved_error_Q','std_preserved_error_Q'});
final_rolling_table=addvars(final_rolling_table,cfg.architectures(final_rolling_table.model_id), ...
    'Before',1,'NewVariableNames','architecture');
linear_reference_table=L43.candidate_table(:,{'family','lambda','autonomous_spectrum_RMSE', ...
    'autonomous_standard_error_Q','autonomous_preserved_error_Q'});
verification_table=table(baseline_difference,initialization_difference, ...
    first_step_difference,future_label_prediction_difference);
assert(first_step_difference<1e-10);
disp(candidate_table)
disp(selected_table)
disp(final_budget_table)
disp(rolling_table)
disp(final_rolling_table)
disp(horizon_table)
disp(linear_reference_table)
disp(verification_table)
save(fullfile(out,'neural_comparison.mat'),'cfg','source','linear_source','source_stamps', ...
    'C','layouts','run_files','architecture_table','gradient_check_table','candidate_table', ...
    'selected_table','final_budget_table','selected_seed_table','rolling_table','final_rolling_table','horizon_table', ...
    'linear_reference_table','verification_table','A','fit','scaled','objectives','actual', ...
    'selected_metrics','selected_rolling','final_rolling','-v7.3');
for name={'architecture_table','gradient_check_table','candidate_table','selected_table', ...
        'final_budget_table','selected_seed_table','rolling_table','final_rolling_table','horizon_table', ...
        'linear_reference_table','verification_table'}
    writetable(eval(name{1}),fullfile(out,[name{1} '.csv']));
end
fprintf('\nSaved Code 44 results in %s\n',out);
fprintf('Budget zero is frozen DMD, not a trained network.\n');
fprintf('Means are means of seed errors, not operator ensembles.\n');
fprintf('Final-budget autonomous controls use each selected lambda.\n');
fprintf('Validation selection only. This record was explored previously. No test scoring.\n');

if make_plots
    colors=lines(na);
    f=figure('Color','w','Name','Code 44 checkpoints','Position',[60 100 1100 430]);
    for panel=1:2
        subplot(1,2,panel); hold on
        for a=1:na
            ell=selected_table.penalty_id(a); values=zeros(nb,1);
            for b=1:nb
                if panel==1, values(b)=mean(A(end,2,a,ell,:,b),'all');
                else, values(b)=mean(fit(a,ell,:,b),'all'); end
            end
            plot(cfg.budgets,values,'o-','Color',colors(a,:),'DisplayName',char(cfg.architectures(a)));
        end
        if panel==1
            yline(C.frozen(end,2),'k--','DisplayName','Frozen DMD'); ylabel('20-step spectrum RMSE');
        else
            ylabel('Clean fitting operator RMSE');
        end
        xlabel('Update budget'); grid on; legend('Location','best');
    end
    savePlot(f,out,1);
    f=figure('Color','w','Name','Code 44 selected horizons','Position',[60 100 1450 430]);
    cols=[2 4 5]; titles={'Spectrum RMSE','Standard field error','Preserved-residual field error'};
    for panel=1:3
        subplot(1,3,panel); hold on
        for a=1:na
            m=reshape(selected_metrics(:,cols(panel),a,:),nh,ns);
            errorbar(cfg.horizons,mean(m,2),std(m,0,2),'o-', ...
                'Color',colors(a,:),'DisplayName',char(cfg.architectures(a)));
        end
        plot(cfg.horizons,C.frozen(:,cols(panel)),'k--','DisplayName','Frozen DMD');
        if panel>1, plot(cfg.horizons,C.frozen(:,6),'k:','DisplayName','Field persistence'); end
        xlabel('Forecast steps'); ylabel(titles{panel}); grid on; legend('Location','best');
    end
    savePlot(f,out,2);
end

function L=makeLayout(model,q,p,width,groups)
L.model=model; L.q=q; L.p=p; L.width=width; L.parts={}; cursor=0;
if model==2
    modes="independent"; indices={(1:q)'};
else
    modes="shared"; indices={(1:q)'};
    if model==3
        modes=[modes;repmat("group",numel(groups),1)]; indices=[indices;groups(:)];
    end
end
L.weight_mask=false(0,1);
for j=1:numel(modes)
    part.mode=modes(j); part.idx=indices{j}; d=numel(part.idx);
    if part.mode=="independent"
        shapes={[width p q],[width 1 q],[1 width q],[1 1 q]};
    elseif part.mode=="shared"
        shapes={[width p],[width 1],[1 width],[1 1]};
    else
        shapes={[width p*d],[width 1],[d width],[d 1]};
    end
    part.shapes=shapes; part.index=cell(1,4);
    for b=1:4
        n=prod(shapes{b}); part.index{b}=cursor+(1:n); cursor=cursor+n;
        L.weight_mask(part.index{b},1)=(b==1 || b==3);
    end
    L.parts{j,1}=part;
end
L.parameters=cursor;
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

function T=checkGradients
old=rng; rng(4400,'twister');
q=6; p=3; width=4; groups={(1:2)';(3:6)'};
F=randn(q,p,7); Y=randn(q,7); weights=[1;1;2;2;2;2];
result=zeros(3,2); layouts=cell(3,1); epsilon=1e-6;
for a=1:3
    L=makeLayout(a,q,p,width,groups); layouts{a}=L;
    t=0.08*randn(L.parameters,1); [~,g]=nnLoss(t,F,Y,weights,L,0.01);
    numerical=zeros(size(t));
    for j=1:numel(t)
        plus=t; minus=t; plus(j)=plus(j)+epsilon; minus(j)=minus(j)-epsilon;
        numerical(j)=(nnLoss(plus,F,Y,weights,L,0.01)-nnLoss(minus,F,Y,weights,L,0.01))/(2*epsilon);
    end
    result(a,1)=norm(g-numerical)/max(1,norm(g)+norm(numerical));
    % The batched independent evaluation must equal explicit scalar networks.
    if a==2
        part=L.parts{1}; [W,b,V,c]=unpack(t,part); reference=zeros(q,size(Y,2));
        for k=1:q
            X=reshape(F(k,:,:),p,[]);
            reference(k,:)=V(:,:,k)*tanh(W(:,:,k)*X+b(:,:,k))+c(:,:,k);
        end
        result(a,2)=relative(network(t,F,L),reference);
    end
end
% All architectures contain the same shared scalar prediction function.
reference_t=initialize(layouts{1},19); part=layouts{1}.parts{1};
reference_t(part.index{3})=0.03*randn(width,1); reference_t(part.index{4})=0.02;
[W,b,V,c]=unpack(reference_t,part); reference=network(reference_t,F,layouts{1});
for a=2:3
    L=layouts{a}; t=initialize(L,19); part=L.parts{1};
    if a==2, values={repmat(W,1,1,q),repmat(b,1,1,q),repmat(V,1,1,q),repmat(c,1,1,q)};
    else, values={W,b,V,c}; end
    for j=1:4, t(part.index{j})=values{j}(:); end
    result(a,2)=max(result(a,2),relative(network(t,F,L),reference));
end
% Changing block 2 cannot affect block 1, including the shared scalar path.
L=layouts{3}; t=0.1*randn(L.parameters,1); altered=F; altered(3:6,:,:)=altered(3:6,:,:)+1;
x=network(t,F,L); y=network(t,altered,L);
assert(relative(x(1:2,:),y(1:2,:))<1e-12,'Cross-block feature leakage.');
assert(all(result(:,1)<1e-6) && all(result(:,2)<1e-12),'NN gradient or nesting check failed.');
T=array2table(result,'VariableNames',{'gradient_relative_error','forward_or_nesting_difference'});
T=addvars(T,["Shared scalar NN";"Independent scalar NNs";"Scalar NN plus block correction"], ...
    'Before',1,'NewVariableNames','architecture'); rng(old);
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

function savePlot(f,out,index)
name=fullfile(out,sprintf('kolmogorov_flow_44_neural_coupling__figure_%02d',index));
savefig(f,[name '.fig']); exportgraphics(f,[name '.pdf'],'ContentType','vector');
exportgraphics(f,[name '.png'],'Resolution',180); drawnow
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

