% Code 53: prepare and verify a matched operator/flow-loss NN comparison.
% Rank 50, exact existing piDMD class, window 200, 57 NN parameters.
% Both future training arms use five predicted steps and the same data.
% Preparation only: no optimization, model selection, plots or test scoring.
clear; clc;
assert(exist('pagemtimes','file')~=0 || exist('pagemtimes','builtin')~=0, ...
    'pagemtimes is required.');
base=pwd; if isfolder(thesis_drive_root()), base=thesis_drive_root(); end
root=fullfile(base,'kolmogorov_high_rank_results','pidmd_shift', ...
    'rank_sweep_36','selected_windows_37','coupling_42');
sources={fullfile(root,'coupling_prepared.mat'), ...
    fullfile(root,'window_audit_46','window_200.mat'), ...
    fullfile(root,'window_audit_46','soft_shift_52','soft_shift_comparison.mat')};
source_stamps=zeros(3,2);
for j=1:3
    assert(isfile(sources{j}),'Missing saved input: %s',sources{j});
    info=dir(sources{j}); source_stamps(j,:)=[info.bytes info.datenum];
end
S=load(sources{1},'C','D','cfg'); C=S.C; D=S.D; old_cfg=S.cfg;
R=load(sources{2},'C'); C0=R.C;
S52=load(sources{3},'cfg','benchmark_table','selected_table');
cfg.version=1; cfg.r=50; cfg.q=246; cfg.w=200; cfg.p=5; cfg.K=5;
cfg.width=8; cfg.parameters=57; cfg.seeds=1:5;
cfg.budgets=[0 1 10 20 40 80]; cfg.lambda=1e-4;
cfg.flow_fractions=[0 0.5]; cfg.training_names=["Operator only";"Operator + flow"];
cfg.chunk_sequences=24; cfg.signs=[0 1 -1];
cfg.origins=[320 340 360 380]; cfg.horizons=[1 5 10 20];
cfg.n_fit=320; cfg.fitting_targets=206:320; cfg.validation_targets=321:400;
cfg.noise_seed=100; cfg.history_noise=0.01;
cfg.inputs='Latest normalized operator coefficient and four past scaled differences';
cfg.flow_labels='Measured POD states enter the training loss, not the NN inputs';
cfg.loss='(1-f)*operator_MSE/operator_baseline + f*POD_state_MSE/state_baseline + L2';
cfg.loss_scales='Fixed once using augmented fitting sequences and the frozen policy';
cfg.penalty='0.5*lambda*(||W||_F^2+||V||_F^2), excluding biases';
cfg.selection='One budget per arm, mean 20-step standard field error over five seeds';
cfg.ties='Frozen policy and earlier budget win numerical ties';
cfg.optimizer='L-BFGS, history 20, strong-wolfe, maximum 40 line-search iterations';
cfg.field_error_goal=S52.benchmark_table.field_error_goal;
cfg.required_origin_wins=S52.benchmark_table.required_origin_wins;
cfg.goal_baseline_policy=S52.benchmark_table.baseline_policy;
cfg.goal_baseline_Q=S52.benchmark_table.strong_existing_baseline_Q;
cfg.soft_reference_beta=S52.selected_table.beta;
cfg.test_evaluated=false; cfg.training_performed=false;
assert(C.r==cfg.r && C.q==cfg.q && string(C.kind)=="piDMD" && C.dimension==2 ...
    && old_cfg.w==cfg.w && old_cfg.p==cfg.p && old_cfg.K==cfg.K ...
    && old_cfg.width==cfg.width && old_cfg.noise_seed==cfg.noise_seed ...
    && old_cfg.history_noise==cfg.history_noise && isequal(size(C.B),[50 400]));
assert(isequal(C.operator_end_snapshots,201:400) ...
    && isequal(D.fit.target_snapshot,cfg.fitting_targets) ...
    && isequal(D.autonomous.target_snapshot(:)',cfg.validation_targets) ...
    && isequal(S52.cfg.origins,cfg.origins) && S52.cfg.w==cfg.w);
% Geometry is compared field by field because relative() accepts arrays.
reference_difference=max(relative(C.coefficients,C0.coefficients),relative(C.B,C0.B));
for name={'field_energy','projection_energy','unresolved_energy','persistence_energy'}
    reference_difference=max(reference_difference, ...
        relative(C.geometry.(name{1}),C0.geometry.(name{1})));
end
assert(reference_difference<1e-8,'The fixed Code 42/46 case changed.');
out=fullfile(root,'flow_loss_53'); if ~isfolder(out), mkdir(out); end
prepared_file=fullfile(out,'flow_loss_prepared.mat');
if isfile(prepared_file)
    previous=load(prepared_file,'cfg','source_stamps','protocol_table', ...
        'loss_scale_table','baseline_table','gradient_check_table','verification_table');
    assert(isequaln(previous.cfg,cfg) && isequal(previous.source_stamps,source_stamps), ...
        'Cached settings or inputs changed. Preserve the old results and use a new folder.');
    disp(previous.protocol_table)
    disp(previous.loss_scale_table)
    disp(previous.baseline_table)
    disp(previous.gradient_check_table)
    disp(previous.verification_table)
    fprintf('Reusing verified preparation: %s\n',prepared_file);
    return
end

% Retain the original fitting-only normalization.
fit=C.operator_end_snapshots<=cfg.n_fit;
mu=mean(C.coefficients(:,fit),2);
sigma=max(std(C.coefficients(:,fit),0,2),1e-6);
zfit=(C.coefficients(:,fit)-mu)./sigma;
delta=max(std(diff(zfit,1,2),0,2),1e-3);
scale_difference=max([relative(mu,C.scales.mu),relative(sigma,C.scales.sigma), ...
    relative(delta,C.scales.delta)]);
assert(scale_difference<1e-12);

% Exact sparse decoder: vec(A)=decoder*p. Its transpose is the adjoint.
C.decoder=sparse(C.r*C.r,C.q);
for j=1:C.q
    unit=zeros(C.q,1); unit(j)=1; A=decode(C,unit);
    C.decoder(:,j)=sparse(A(:));
end
decoder_identity=norm(C.decoder'*C.decoder-spdiags(C.weights,0,C.q,C.q),'fro');
assert(decoder_identity<1e-12);

% Same 111 clean sequences and clean/plus/minus history noise as Code 42.
n=size(D.sequence.history,3); assert(n==111);
Q.history=zeros(C.q,cfg.p,n*3);
for a=1:3
    index=(a-1)*n+(1:n);
    Q.history(:,:,index)=D.sequence.history+cfg.signs(a)*D.sequence.history_noise;
end
Q.target_z=repmat(D.sequence.target_z,1,1,3);
Q.initial_state=repmat(C.B(:,D.sequence.origin_snapshot),1,3);
Q.target_state=repmat(reshape(C.B(:,D.sequence.target_snapshot(:)), ...
    C.r,cfg.K,n),1,1,3);
Q.origin_snapshot=repmat(D.sequence.origin_snapshot,1,3);
Q.target_snapshot=repmat(D.sequence.target_snapshot,1,3);
assert(isequal(unique(Q.target_snapshot(:))',cfg.fitting_targets) ...
    && max(Q.target_snapshot(:))==320 && size(Q.history,3)==333);
Z=(C.coefficients-C.scales.mu)./C.scales.sigma;
history_difference=0; target_difference=0;
for j=1:n
    o=D.sequence.origin_snapshot(j); column=o-cfg.w;
    history_difference=max(history_difference, ...
        relative(Q.history(:,:,j),Z(:,column-cfg.p+1:column)));
    target_difference=max(target_difference, ...
        relative(Q.target_z(:,:,j),Z(:,column+(1:cfg.K))));
end
assert(history_difference<1e-12 && target_difference<1e-12);

% Equal initial data-loss scale in both arms, using fitting data only.
t0=initializeNN(cfg,1);
[~,~,normalizers]=lossNN(t0,Q,C,cfg,0,[1 1],0);
assert(all(isfinite(normalizers)) && all(normalizers>1e-15));
initial_data_loss=zeros(2,1);
for arm=1:2
    initial_data_loss(arm)=lossNN(t0,Q,C,cfg,cfg.flow_fractions(arm),normalizers,0);
end
assert(max(abs(initial_data_loss-1))<1e-10);
gradient_check_table=checkFlowGradient(Q,C,cfg,normalizers);

% At zero correction the NN must reproduce the old frozen forecast.
H=max(cfg.horizons); no=numel(cfg.origins);
[P,B]=rollNN(t0,D.autonomous.history,D.autonomous.initial_state,C,cfg,H);
origin_columns=cfg.origins-cfg.w;
expected_P=repmat(reshape(C.coefficients(:,origin_columns),C.q,1,no),1,H,1);
initial_operator_difference=relative(P,expected_P);
G=C.geometry; baseline=zeros(numel(cfg.horizons),5);
for j=1:numel(cfg.horizons)
    h=cfg.horizons(j);
    baseline(j,:)=fieldMetrics(B(:,1:h,:),D.autonomous.target_state(:,1:h,:), ...
        G.field_energy(:,1:h,:),G.projection_energy(:,1:h,:), ...
        G.unresolved_energy(:,1:h,:),G.persistence_energy(:,1:h,:));
end
baseline_field_difference=relative(baseline,C0.frozen(:,3:7));
old=rng; rng(5301,'twister'); probe=t0+0.01*randn(size(t0)); rng(old);
[P,B]=rollNN(probe,D.autonomous.history,D.autonomous.initial_state,C,cfg,H);
masked=C; masked.B(:)=NaN; masked.coefficients(:)=NaN;
masked.spectra(:)=NaN; masked.geometry=struct;
[Pm,Bm]=rollNN(probe,D.autonomous.history,D.autonomous.initial_state,masked,cfg,H);
future_prediction_difference=max(relative(P,Pm),relative(B,Bm));
[Ps,~]=rollNN(probe,D.autonomous.history,2*D.autonomous.initial_state,C,cfg,H);
state_input_operator_difference=relative(P,Ps);
assert(initial_operator_difference<1e-10 && baseline_field_difference<1e-8 ...
    && future_prediction_difference==0 && state_input_operator_difference==0);

protocol_table=table([n;n*3],[n*cfg.K;n*3*cfg.K],[115;115], ...
    'VariableNames',{'sequences','target_pairs','unique_target_times'}, ...
    'RowNames',{'Clean fitting','Augmented fitting'});
loss_scale_table=table(normalizers(1),normalizers(2),initial_data_loss(1),initial_data_loss(2), ...
    'VariableNames',{'operator_baseline_MSE','POD_state_baseline_MSE', ...
    'initial_operator_data_loss','initial_joint_data_loss'});
method=["Frozen exact piDMD";"Frozen soft shift";"Field persistence"];
standard_Q=[C0.frozen(end,4);S52.selected_table.standard_Q;C0.frozen(end,6)];
spectrum_RMSE=[C0.frozen(end,2);S52.selected_table.reference_spectrum_RMSE;NaN];
baseline_table=table(method,standard_Q,spectrum_RMSE);
verification_table=table(reference_difference,scale_difference,decoder_identity, ...
    history_difference,target_difference,initial_operator_difference, ...
    baseline_field_difference,future_prediction_difference,state_input_operator_difference);
save(prepared_file,'cfg','C','D','Q','normalizers','sources','source_stamps', ...
    'protocol_table','loss_scale_table','baseline_table','gradient_check_table', ...
    'verification_table','-v7.3');
for name={'protocol_table','loss_scale_table','baseline_table','gradient_check_table','verification_table'}
    writetable(eval(name{1}),fullfile(out,[name{1} '.csv']));
end
disp(protocol_table)
disp(loss_scale_table)
disp(baseline_table)
disp(gradient_check_table)
disp(verification_table)
fprintf('Saved preparation: %s\n',prepared_file);
fprintf('Next comparison: two losses x five seeds, 57 parameters, at most 80 updates.\n');
fprintf('Both arms feed back predictions for five fitting steps.\n');
fprintf('NN inputs are past operators only. Flow states supply supervised loss labels.\n');
fprintf('Repeated target pairs are correlated, not independent observations.\n');
fprintf('Original field goal: %.6g, with %d origin wins against %s.\n', ...
    cfg.field_error_goal,cfg.required_origin_wins,char(cfg.goal_baseline_policy));
fprintf('Code 53 finished. Preparation and gradient checks only. No training or test scoring.\n');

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

function T=checkFlowGradient(Q,C,cfg,normalizers)
index=[1 111 112 333];
small.history=Q.history(:,:,index); small.target_z=Q.target_z(:,:,index);
small.initial_state=Q.initial_state(:,index); small.target_state=Q.target_state(:,:,index);
old=rng; rng(5300,'twister'); t=initializeNN(cfg,7)+0.02*randn(cfg.parameters,1); rng(old);
fractions=[0 0.5 1]; values=zeros(3,3); lambda=0.01;
one=cfg; one.chunk_sequences=1;
for arm=1:3
    fprintf('Checking all 57 gradients, flow fraction %.1f...\n',fractions(arm));
    [v,g]=lossNN(t,small,C,cfg,fractions(arm),normalizers,lambda);
    [v1,g1]=lossNN(t,small,C,one,fractions(arm),normalizers,lambda);
    numerical=zeros(size(t)); step=1e-6;
    for j=1:numel(t)
        plus=t; minus=t; plus(j)=plus(j)+step; minus(j)=minus(j)-step;
        numerical(j)=(lossNN(plus,small,C,cfg,fractions(arm),normalizers,lambda) ...
            -lossNN(minus,small,C,cfg,fractions(arm),normalizers,lambda))/(2*step);
    end
    values(arm,:)=[norm(g-numerical)/max(1,norm(g)+norm(numerical)), ...
        abs(v-v1),norm(g-g1)/max(1,norm(g))];
end
assert(all(values(:,1)<1e-5) && all(values(:,2:3)<1e-9,'all'), ...
    'New flow-loss gradient or chunking check failed.');
T=array2table(values,'VariableNames',{'gradient_relative_error', ...
    'chunk_loss_difference','chunk_gradient_difference'});
T.check=["Operator only";"Operator + flow";"Flow only (gradient check)"];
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
