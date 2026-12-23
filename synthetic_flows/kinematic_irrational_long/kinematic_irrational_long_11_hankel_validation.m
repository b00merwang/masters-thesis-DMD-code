% Code 11: delay-coordinate DMD on the existing irrational-flow record.
% Fitting and validation only. No NN training or test scoring.
% Reference: Arbabi & Mezic (2017), doi:10.1137/17M1125236.
% This is a POD-history forecasting adaptation, not a copy of their code.
clc;
name='kinematic_irrational_long_02_dmd_results.mat';
source=locate11(name,fileparts(mfilename('fullpath')));
assert(~isempty(source),'Put this script beside %s, then run it.',name);
source_info=dir(source);
S=readMat11(source,'B','Q','spatial_modes','A_train','t','dt','r','w', ...
    'history_length','last_fit_snapshot','last_train_snapshot','validation_origins');
nf=S.last_fit_snapshot; nv=S.last_train_snapshot;
B=S.B(:,1:nv); Q=S.Q(:,1:nv); P=S.spatial_modes;
A=S.A_train; t=S.t(1:nv); dt=S.dt;
cfg.version=1; cfg.delays=[1 5 15 30]; cfg.svd_relative_tolerance=1e-10;
cfg.selection_tolerance=1e-12; cfg.origins=S.validation_origins(:);
cfg.steps=nv-cfg.origins; cfg.fit_last=nf; cfg.validation_last=nv;
cfg.spatial_rank=S.r; cfg.window_pairs=S.w;
cfg.first_fit_target=max(cfg.delays)+1;
cfg.selection='Mean full-rollout validation field error; shorter history wins ties';
cfg.inputs='Observed POD histories only; predicted latent states after each origin';
cfg.rank_rule='Fitting Hankel singular values above 1e-10 times the largest';
cfg.test_evaluated=false; cfg.nn_training_performed=false;
assert(S.r==2 && S.w==5 && max(cfg.delays)<=S.w+S.history_length);
assert(isequal(cfg.steps,[42;32;21]) && abs(t(nf)-8.76)<1e-10 ...
    && abs(t(nv)-9.60)<1e-10 && abs(dt-0.02)<1e-12);
assert(isequal(size(P),[size(Q,1),2]) && all(isfinite(B(:))));
assert(relative11(P'*Q,B)<1e-12);
clear S
out=fullfile(fileparts(source),'hankel_11');
if ~isfolder(out), mkdir(out); end
ends=max(cfg.delays):nf-1;
nc=numel(cfg.delays); no=numel(cfg.origins);
models=cell(nc,1); prediction=cell(nc,no);
fit_rows=zeros(nc,9); origin_rows=zeros(nc*no,7);
errors=Inf(nc,no); frozen_error=zeros(no,1); persistence_error=zeros(no,1);
frozen_prediction=cell(no,1); baseline_rows=zeros(no,4);
future_input_difference=0; first_step_difference=0;
fprintf('Fitting snapshots 1:%d. Validation targets %d:%d.\n',nf,nf+1,nv);
fprintf('All delay models use the same %d fitting target times, %d:%d.\n', ...
    numel(ends),cfg.first_fit_target,nf);
fprintf('Delay 1 is the ordinary DMD control. No mean subtraction or eigenvalue clipping.\n');

% Only the fitting prefix is passed into the model-fitting function.
for k=1:nc
    M=fitDelay11(B(:,1:nf),cfg.delays(k),ends,cfg.svd_relative_tolerance);
    models{k}=M;
    fit_rows(k,:)=[M.delay,M.input_size,M.rank,numel(ends),M.condition, ...
        M.fit_error,M.solve_difference,M.shift_error,max(abs(eig(M.K)))];
    fprintf('Fitted delay %d: %d retained dimensions, fit error %.3g.\n', ...
        M.delay,M.rank,M.fit_error);
end

% Each origin gets its own observed history. No observations enter its rollout.
for q=1:no
    o=cfg.origins(q); H=cfg.steps(q); truth=Q(:,o+1:o+H);
    F=reshape(A(:,o-cfg.window_pairs),2,2);
    b=B(:,o); path=zeros(2,H);
    for h=1:H, b=F*b; path(:,h)=b; end
    frozen_prediction{q}=path;
    frozen_error(q)=relative11(P*path,truth);
    persistence_error(q)=relative11(repmat(Q(:,o),1,H),truth);
    baseline_rows(q,:)=[t(o),H,frozen_error(q),persistence_error(q)];
    for k=1:nc
        M=models{k}; history=B(:,o-M.delay+1:o);
        path=forecast11(M,history,H); prediction{k,q}=path;
        errors(k,q)=relative11(P*path,truth);
        row=(k-1)*no+q;
        origin_rows(row,:)=[M.delay,t(o),H,errors(k,q), ...
            frozen_error(q),persistence_error(q),relative11(P*(P'*truth),truth)];
        z=M.U'*history(:);
        direct=M.U(end-1:end,:)*(M.K*z);
        first_step_difference=max(first_step_difference,relative11(path(:,1),direct));
        altered=B; altered(:,o+1:end)=altered(:,o+1:end)+123;
        changed=forecast11(M,altered(:,o-M.delay+1:o),H);
        future_input_difference=max(future_input_difference,relative11(path,changed));
    end
end
fit_table=array2table(fit_rows,'VariableNames',{'delay_snapshots','input_dimensions', ...
    'retained_rank','fitting_pairs','retained_condition','fit_relative_error', ...
    'independent_solve_difference','delay_shift_error','spectral_radius'});
origin_table=array2table(origin_rows,'VariableNames',{'delay_snapshots','start_time', ...
    'steps','field_error','frozen_field_error','persistence_field_error','projection_error'});
baseline_table=array2table(baseline_rows,'VariableNames',{'start_time','steps', ...
    'frozen_field_error','persistence_field_error'});
candidate_table=table(cfg.delays(:),fit_table.retained_rank,mean(errors,2),max(errors,[],2), ...
    'VariableNames',{'delay_snapshots','retained_rank','mean_field_error','worst_origin_error'});
best=1;
for k=2:nc
    if candidate_table.mean_field_error(k) ...
            <candidate_table.mean_field_error(best)-cfg.selection_tolerance
        best=k;
    end
end
selected_model=models{best}; selected_table=candidate_table(best,:);
method="Hankel-DMD, delay "+string(cfg.delays(:)); method(1)="Ordinary DMD, delay 1";
comparison_table=table([method;"Frozen sliding-window DMD";"Field persistence"], ...
    [candidate_table.mean_field_error;mean(frozen_error);mean(persistence_error)], ...
    'VariableNames',{'method','mean_field_error'});

% Optional: import saved Code 9 field scores after reproducing its controls.
nn_file=locate11('kinematic_irrational_long_09_full_validation_results.mat',fileparts(source));
nn_check=NaN; imported_nn_table=table;
if ~isempty(nn_file)
    N=readMat11(nn_file,'origins','steps','dt','reference_Q','validation_summary_table');
    assert(isequal(N.origins(:),cfg.origins) && isequal(N.steps(:),cfg.steps) ...
        && abs(N.dt-dt)<1e-12,'Code 9 uses a different validation protocol.');
    for q=1:no
        o=cfg.origins(q);
        assert(relative11(N.reference_Q{q},Q(:,o+1:o+cfg.steps(q)))<1e-12);
    end
    T=N.validation_summary_table;
    f=find(T.method=="Frozen DMD"); p=find(T.method=="Field persistence");
    assert(isscalar(f) && isscalar(p));
    nn_check=relative11([T.relative_field_error(f);T.relative_field_error(p)], ...
        [mean(frozen_error);mean(persistence_error)]);
    assert(nn_check<1e-10,'The saved Code 9 field baselines do not reproduce.');
    imported_nn_table=T(contains(T.method,"NN mean") | contains(T.method,"ensemble"),:);
    comparison_table=[comparison_table;table(imported_nn_table.method, ...
        imported_nn_table.relative_field_error, ...
        'VariableNames',{'method','mean_field_error'})];
else
    fprintf('Code 9 results not found. NN scores were not imported.\n');
end
verification_table=table(max(fit_table.independent_solve_difference), ...
    future_input_difference,first_step_difference,nn_check, ...
    'VariableNames',{'independent_solve_difference','future_input_difference', ...
    'first_step_difference','code9_baseline_difference'});
assert(verification_table.independent_solve_difference<1e-7 ...
    && future_input_difference==0 && first_step_difference<1e-12);
info=dir(source);
assert(isequal([info.bytes info.datenum],[source_info.bytes source_info.datenum]));
result_file=fullfile(out,'kinematic_irrational_long_11_hankel_results.mat');
save(result_file,'cfg','source','source_info','nn_file','models','selected_model', ...
    'fit_table','candidate_table','selected_table','origin_table','baseline_table', ...
    'comparison_table','imported_nn_table','verification_table','prediction', ...
    'frozen_prediction','errors','P','dt','-v7');
R=readMat11(result_file,'candidate_table','selected_model');
assert(isequaln(R.candidate_table,candidate_table) && isequaln(R.selected_model,selected_model));
for name={'fit_table','candidate_table','selected_table','origin_table','baseline_table', ...
        'comparison_table','imported_nn_table','verification_table'}
    T=eval(name{1});
    if width(T)>0, writetable(T,fullfile(out,[name{1} '.csv'])); end
end
disp(fit_table)
disp(candidate_table)
disp(selected_table)
disp(comparison_table)
disp(verification_table)
fprintf('Saved %s\n',result_file);
fprintf('Errors are averaged over the same 42-, 32- and 21-step origin rollouts as Code 9.\n');
fprintf('Delay-model eigenvalues describe a different operator from the 2-by-2 sliding DMD.\n');
fprintf('No analytical frequencies or time values entered model fitting or prediction.\n');
fprintf('Code 11 finished. Validation only. No NN training, test scoring or graphics.\n');

function M=fitDelay11(B,d,ends,tolerance)
r=size(B,1); index=(0:d-1)'+(ends-d+1);
X=reshape(B(:,index(:)),r*d,[]);
Y=reshape(B(:,index(:)+1),r*d,[]);
[U,S,V]=svd(X,'econ'); s=diag(S); keep=sum(s>tolerance*s(1));
assert(keep>=1 && all(isfinite(s)));
U=U(:,1:keep); V=V(:,1:keep); S=S(1:keep,1:keep);
K=(U'*Y*V)/S;
independent=(U'*Y)/(U'*X);
M.delay=d; M.input_size=r*d; M.rank=keep; M.U=U; M.K=K;
M.condition=s(1)/s(keep); M.singular_values=s;
M.fit_error=relative11(U*K*(U'*X),Y);
M.solve_difference=relative11(K,independent);
M.shift_error=NaN;
if d>1
    M.shift_error=relative11(U(1:end-r,:)*K,U(r+1:end,:));
end
end

function path=forecast11(M,history,H)
r=size(history,1); assert(numel(history)==M.input_size);
state=M.U'*history(:); output=M.U(end-r+1:end,:);
path=zeros(r,H);
for h=1:H
    state=M.K*state; path(:,h)=output*state;
end
end

function e=relative11(a,b)
assert(isequal(size(a),size(b)));
if any(~isfinite(a(:))), e=Inf; else
    e=norm(a(:)-b(:))/max(norm(b(:)),realmin);
end
end

function S=readMat11(file,varargin)
temporary=[tempname '.mat'];
[ok,message]=copyfile(file,temporary); assert(ok,message);
cleanup=onCleanup(@()delete(temporary));
S=load(temporary,varargin{:});
end

function path=locate11(name,folder)
candidates={fullfile(folder,name),fullfile(pwd,name), ...
    fullfile(thesis_drive_root(),'kinematic_irrational_long',name), ...
    fullfile(thesis_drive_root(),name)};
path='';
for k=1:numel(candidates)
    if isfile(candidates{k}), path=candidates{k}; return; end
end
end
