% Code 51: regularize the piDMD fits, not the NN predictor.
% Two windows, six fixed strengths. Rank/basis/blocks and fields stay fixed.
% Spectral errors use the original unregularized Code 46 targets.
% Validation only. No NN training or test scoring.
clear; clc;
make_plots=true;
base=pwd;
if isfolder(thesis_drive_root()), base=thesis_drive_root(); end
source=fullfile(base,'kolmogorov_high_rank_results','pidmd_shift', ...
    'rank_sweep_36','selected_windows_37','coupling_42', ...
    'window_audit_46','window_audit.mat');
source=locateFile(source,'Select window_audit.mat from Code 46');
M=load(source,'cfg','case_files');
cfg.version=1; cfg.windows=[20 50]; cfg.alphas=[0 1e-8 1e-6 1e-4 1e-2 1];
cfg.r=50; cfg.q=246; cfg.n_fit=320; cfg.operator_end_snapshots=201:400;
cfg.origins=[320 340 360 380]; cfg.horizons=[1 5 10 20];
cfg.validation_targets=321:400; cfg.field_improvement_goal=0.10;
cfg.spectrum_improvement_goal=0.10; cfg.minimum_origin_wins=3;
cfg.penalty='For each block: ||Y-A*X||_F^2 + tau*||A||_F^2';
cfg.tau='alpha*||X||_F^2/block_order, using only that window';
cfg.selection='Per window: minimum pooled 20-step standard field error; weaker penalty wins ties';
cfg.spectral_reference='Fixed unregularized operators and spectra from Code 46';
cfg.window_selection='None'; cfg.test_evaluated=false;
cfg.benchmark_note='Practical goals, not statistical significance; fresh testing still required';
assert(isequal(cfg.origins,M.cfg.origins) && isequal(cfg.horizons,M.cfg.horizons) ...
    && isequal(cfg.operator_end_snapshots,M.cfg.operator_end_snapshots));
[found,case_ids]=ismember(cfg.windows,M.cfg.windows); assert(all(found));
out=fullfile(fileparts(source),'regularized_51');
if ~isfolder(out), mkdir(out); end
nw=numel(cfg.windows); na=numel(cfg.alphas); nh=numel(cfg.horizons); H=max(cfg.horizons);
references=cell(nw,1); results=cell(nw,na); result_files=cell(nw,na);
case_files=cell(nw,1); stamps=zeros(nw,2); checks=zeros(nw,2);
benchmark=zeros(nw,6); baseline_names=strings(nw,1);
fprintf('12 DMD cases: windows 20/50, six fixed regularization strengths.\n');
fprintf('Each regularized block remains inside the existing piDMD structure.\n');
fprintf('Future spectra are scored against the fixed unregularized reference.\n');
fprintf('No NN training. Measured-future paths are diagnostic only.\n');

for wi=1:nw
    w=cfg.windows(wi); case_files{wi}=M.case_files{case_ids(wi)};
    if ~isfile(case_files{wi})
        case_files{wi}=fullfile(fileparts(source),sprintf('window_%03d.mat',w));
    end
    case_files{wi}=locateFile(case_files{wi},sprintf('Select window_%03d.mat from Code 46',w));
    S=load(case_files{wi},'C','saved_cfg'); C0=S.C; references{wi}=C0;
    assert(isequaln(S.saved_cfg,M.cfg) && C0.window_pairs==w ...
        && C0.r==50 && C0.q==246 && C0.dimension==2 && string(C0.kind)=="piDMD" ...
        && C0.full_rank_all_windows && isequal(C0.operator_end_snapshots,cfg.operator_end_snapshots));
    assert(isequaln(C0.B,references{1}.B) && isequaln(C0.blocks,references{1}.blocks) ...
        && isequaln(C0.geometry,references{1}.geometry));
    info=dir(case_files{wi}); stamps(wi,:)=[info.bytes info.datenum];
    [V,O,p0,b0]=evaluationData(C0,cfg);
    [P,B]=repeatForecast(p0,b0,C0,H);
    base_metrics=scoreForecast(P,B,V,C0,cfg);
    origin_frozen=originField(B,V);
    G=C0.geometry;
    origin_persistence=reshape(sqrt(sum(G.persistence_energy,2)./sum(G.field_energy,2)),[],1);
    strong=min(C0.frozen(end,4),C0.frozen(end,6));
    baseline_names(wi)="Unregularized frozen DMD";
    base_origins=origin_frozen;
    if C0.frozen(end,6)<=C0.frozen(end,4)
        baseline_names(wi)="Field persistence"; base_origins=origin_persistence;
    end
    benchmark(wi,:)=[w,strong,(1-cfg.field_improvement_goal)*strong, ...
        C0.frozen(end,2),(1-cfg.spectrum_improvement_goal)*C0.frozen(end,2),cfg.minimum_origin_wins];
    checks(wi,1)=relative(base_metrics,C0.frozen);
    assert(checks(wi,1)<1e-8);

    for ai=1:na
        alpha=cfg.alphas(ai);
        path=fullfile(out,sprintf('window_%03d_strength_%d.mat',w,ai));
        result_files{wi,ai}=path;
        if isfile(path)
            old=load(path,'R'); R=old.R;
            assert(R.finished && isequaln(R.cfg,cfg) && isequal(R.source_stamp,stamps(wi,:)) ...
                && R.window_pairs==w && R.alpha==alpha,'Cached settings or input changed.');
            fprintf('Reusing window %d, alpha %.1g.\n',w,alpha);
        else
            C=struct;
            for name={'kind','r','q','dimension','B','blocks','weights','shift','geometry', ...
                    'window_pairs','operator_end_snapshots','fit_targets'}
                C.(name{1})=C0.(name{1});
            end
            C.alpha=alpha; n=numel(C.operator_end_snapshots);
            C.coefficients=zeros(C.q,n); C.spectra=complex(zeros(C.r,n));
            raw_condition=zeros(1,n); augmented_condition=raw_condition; fit_error=raw_condition;
            normal_error=0; packing_error=0; shift_error=0; pinv_error=0; spectrum_error=0;
            fprintf('\nFitting w=%d, alpha %.1g...\n',w,alpha);
            for j=1:n
                endpoint=C.operator_end_snapshots(j);
                [p,c,a,e,ne,independent]=fitRegularized(C,endpoint-w,endpoint,alpha, ...
                    ismember(endpoint,[201 320 400]));
                C.coefficients(:,j)=p; C.spectra(:,j)=coefficientSpectrum(C,p);
                raw_condition(j)=c; augmented_condition(j)=a; fit_error(j)=e;
                normal_error=max(normal_error,ne); pinv_error=max(pinv_error,independent);
                A=decode(C,p);
                packing_error=max(packing_error, ...
                    abs(norm(A,'fro')-sqrt(sum(C.weights.*p.^2)))/max(1,norm(A,'fro')));
                shift_error=max(shift_error,norm(A*C.shift-C.shift*A,'fro')/max(1,norm(A,'fro')));
                if ismember(endpoint,[201 320 400])
                    spectrum_error=max(spectrum_error,sqrt(matchCost(eig(A),C.spectra(:,j))/C.r));
                end
            end
            assert(normal_error<1e-8 && pinv_error<1e-8 && packing_error<1e-10 ...
                && shift_error<1e-10 && spectrum_error<1e-6);
            fit=C.operator_end_snapshots<=cfg.n_fit;
            C.scales.mu=mean(C.coefficients(:,fit),2);
            C.scales.sigma=max(std(C.coefficients(:,fit),0,2),1e-6);
            z=(C.coefficients(:,fit)-C.scales.mu)./C.scales.sigma;
            C.scales.delta=max(std(diff(z,1,2),0,2),1e-3);
            [~,origin_index]=ismember(cfg.origins,C.operator_end_snapshots);
            p_origin=C.coefficients(:,origin_index);
            [P,B]=repeatForecast(p_origin,b0,C,H);
            forecast_metrics=scoreForecast(P,B,V,C,cfg);
            [~,previous_index]=ismember(cfg.validation_targets-1,C.operator_end_snapshots);
            Pr=C.coefficients(:,previous_index);
            Br=observedStates(Pr,C0.B(:,cfg.validation_targets-1),C);
            m=scoreForecast(reshape(Pr,C.q,H,[]),reshape(Br,C.r,H,[]),O,C,cfg);
            rolling_metrics=m(end,:);
            first_step_difference=max(relative(reshape(P(:,1,:),C.q,[]),Pr(:,1:H:end)), ...
                relative(reshape(B(:,1,:),C.r,[]),Br(:,1:H:end)));
            masked=C; masked.coefficients(:)=NaN; masked.B(:)=NaN;
            masked.spectra(:)=NaN; masked.geometry=struct;
            [Pm,Bm]=repeatForecast(p_origin,b0,masked,H);
            future_prediction_difference=double(~isequaln(P,Pm) || ~isequaln(B,Bm));
            [~,index]=ismember(V.target_snapshot(:),C.operator_end_snapshots);
            Pd=reshape(C.coefficients(:,index),C.q,H,[]);
            Bd=propagate(Pd,b0,C);
            diagnostic_metrics=scoreForecast(Pd,Bd,V,C,cfg);
            origin_error=originField(B,V);
            origin_spectrum=originSpectrum(P,V,C);
            R=struct('cfg',cfg,'window_pairs',w,'alpha',alpha,'source_stamp',stamps(wi,:), ...
                'C',C,'forecast_metrics',forecast_metrics,'rolling_metrics',rolling_metrics, ...
                'diagnostic_metrics',diagnostic_metrics,'origin_error',origin_error, ...
                'origin_spectrum',origin_spectrum,'baseline_origin_error',base_origins, ...
                'origin_frozen_error',origin_frozen,'origin_persistence_error',origin_persistence, ...
                'raw_condition',raw_condition,'augmented_condition',augmented_condition, ...
                'fit_error',fit_error,'verification',[normal_error,pinv_error,packing_error, ...
                shift_error,spectrum_error,first_step_difference,future_prediction_difference], ...
                'finished',true);
            assert(first_step_difference<1e-9 && future_prediction_difference==0);
            if alpha==0
                assert(relative(C.coefficients,C0.coefficients)<1e-8 ...
                    && relative(forecast_metrics,C0.frozen)<1e-8 ...
                    && relative(rolling_metrics,C0.rolling_previous)<1e-8 ...
                    && relative(diagnostic_metrics,C0.diagnostic)<1e-8, ...
                    'Zero regularization did not reproduce Code 46.');
            end
            save(path,'R','-v7.3');
        end
        results{wi,ai}=R;
        if alpha==0
            checks(wi,2)=max([relative(R.C.coefficients,C0.coefficients), ...
                relative(R.forecast_metrics,C0.frozen),relative(R.rolling_metrics,C0.rolling_previous), ...
                relative(R.diagnostic_metrics,C0.diagnostic)]);
        end
    end
end
assert(all(checks(:)<1e-8));

forecast_rows=zeros(nw*na,12); rolling_rows=zeros(nw*na,7);
diagnostic_rows=zeros(nw*na,7); numeric_rows=zeros(nw*na,12);
origin_rows=zeros(nw*na*numel(cfg.origins),7); horizon_rows=zeros(nw*na*nh,9);
selected_index=ones(nw,1); row=0; oo=0; hh=0;
for wi=1:nw
    best=1;
    for ai=1:na
        R=results{wi,ai}; C0=references{wi}; f=R.forecast_metrics(end,:);
        row=row+1; wins=sum(R.origin_error<R.baseline_origin_error-1e-12);
        field_gain=100*(1-f(4)/benchmark(wi,2));
        spectrum_gain=100*(1-f(2)/C0.frozen(end,2));
        forecast_rows(row,:)=[cfg.windows(wi),cfg.alphas(ai),f(1:2),f(4:5), ...
            benchmark(wi,2),field_gain,spectrum_gain,wins, ...
            f(4)<=benchmark(wi,3)+1e-12 && wins>=cfg.minimum_origin_wins, ...
            f(2)<=benchmark(wi,5)+1e-12];
        r=R.rolling_metrics; d=R.diagnostic_metrics(end,:);
        rolling_rows(row,:)=[cfg.windows(wi),cfg.alphas(ai),r(1:2),r(4:6)];
        diagnostic_rows(row,:)=[cfg.windows(wi),cfg.alphas(ai),d(1:2),d(4:5),d(7)];
        val=R.C.operator_end_snapshots>cfg.n_fit;
        numeric_rows(row,:)=[cfg.windows(wi),cfg.alphas(ai),max(R.raw_condition(val)), ...
            max(R.augmented_condition(val)),max(R.fit_error(val)),R.verification];
        for j=1:numel(cfg.origins)
            oo=oo+1;
            origin_rows(oo,:)=[cfg.windows(wi),cfg.alphas(ai),cfg.origins(j), ...
                R.origin_error(j),R.origin_frozen_error(j),R.origin_persistence_error(j),R.origin_spectrum(j)];
        end
        for h=1:nh
            hh=hh+1; f0=R.forecast_metrics(h,:); d0=R.diagnostic_metrics(h,:);
            horizon_rows(hh,:)=[cfg.windows(wi),cfg.alphas(ai),cfg.horizons(h), ...
                f0(2),f0(4:5),f0(6),d0(4),C0.frozen(h,4)];
        end
        if R.forecast_metrics(end,4)<results{wi,best}.forecast_metrics(end,4)-1e-12
            best=ai;
        end
    end
    selected_index(wi)=best;
end
forecast_table=array2table(forecast_rows,'VariableNames',{'window_pairs','alpha', ...
    'reference_operator_RMSE','reference_spectrum_RMSE','standard_Q','preserved_Q', ...
    'strong_baseline_Q','field_gain_pct','spectrum_gain_pct','origin_wins','field_goal_met','spectrum_goal_met'});
forecast_table.field_goal_met=logical(forecast_table.field_goal_met);
forecast_table.spectrum_goal_met=logical(forecast_table.spectrum_goal_met);
rolling_table=array2table(rolling_rows,'VariableNames',{'window_pairs','alpha','reference_operator_RMSE', ...
    'reference_spectrum_RMSE','standard_Q','preserved_Q','persistence_Q'});
diagnostic_table=array2table(diagnostic_rows,'VariableNames',{'window_pairs','alpha', ...
    'reference_operator_RMSE','reference_spectrum_RMSE','standard_Q','preserved_Q','projection_Q'});
verification_table=array2table(numeric_rows,'VariableNames',{'window_pairs','alpha', ...
    'max_raw_condition','max_augmented_condition','max_window_fit_error', ...
    'normal_equation_error','augmented_pinv_difference','packing_error','shift_commutator', ...
    'spectrum_check_error','first_step_difference','future_prediction_difference'});
origin_table=array2table(origin_rows,'VariableNames',{'window_pairs','alpha','origin_snapshot', ...
    'standard_Q','unregularized_frozen_Q','persistence_Q','reference_spectrum_RMSE'});
horizon_table=array2table(horizon_rows,'VariableNames',{'window_pairs','alpha','steps', ...
    'reference_spectrum_RMSE','standard_Q','preserved_Q','persistence_Q', ...
    'measured_operator_standard_Q','unregularized_frozen_Q'});
benchmark_table=array2table(benchmark,'VariableNames',{'window_pairs','strong_baseline_Q', ...
    'field_error_goal','frozen_reference_spectrum_RMSE','spectrum_error_goal','required_origin_wins'});
benchmark_table.baseline_policy=baseline_names;
selected_rows=(0:nw-1)'*na+selected_index;
selected_table=forecast_table(selected_rows,:);
reproduction_table=array2table([cfg.windows(:),checks],'VariableNames', ...
    {'window_pairs','baseline_difference','zero_regularization_difference'});
disp(benchmark_table)
disp(forecast_table)
disp(selected_table)
disp(rolling_table)
disp(diagnostic_table)
disp(verification_table)
disp(reproduction_table)
save(fullfile(out,'regularized_pidmd_comparison.mat'),'cfg','source','case_files','stamps', ...
    'result_files','benchmark_table','forecast_table','selected_table','rolling_table', ...
    'diagnostic_table','verification_table','origin_table','horizon_table','reproduction_table','-v7.3');
for name={'benchmark_table','forecast_table','selected_table','rolling_table','diagnostic_table', ...
        'verification_table','origin_table','horizon_table','reproduction_table'}
    writetable(eval(name{1}),fullfile(out,[name{1} '.csv']));
end
fprintf('\nSaved Code 51 in %s\n',out);
fprintf('Selection uses forecast field error, never the measured-future diagnostic.\n');
fprintf('All spectral targets remain fixed at the original unregularized fits.\n');
fprintf('A validation goal is a screening result, not fresh-test evidence.\n');
fprintf('No new conservation law or NN was added. No test was evaluated.\n');
if any(selected_table.field_goal_met)
    fprintf('A field goal passed: freeze that candidate before fresh testing.\n');
else
    fprintf('The field goal was not met. Do not automatically expand the alpha grid.\n');
end

if make_plots
    labels=string(compose('%.0e',cfg.alphas)); labels(1)="0";
    f=figure('Visible','off','Color','w','Position',[40 70 1200 470]);
    tiles=tiledlayout(f,1,nw,'TileSpacing','compact');
    for wi=1:nw
        ax=nexttile(tiles); hold(ax,'on'); T=forecast_table(forecast_table.window_pairs==cfg.windows(wi),:);
        plot(ax,1:na,T.standard_Q,'o-','DisplayName','Frozen regularized operator');
        yline(ax,benchmark(wi,2),'k--','DisplayName','Stronger existing baseline');
        yline(ax,benchmark(wi,3),'k:','DisplayName','10% field-improvement goal');
        xticks(ax,1:na); xticklabels(ax,labels); xlabel(ax,'Dimensionless regularization alpha');
        ylabel(ax,'20-step standard full-field error'); title(ax,sprintf('w=%d',cfg.windows(wi)));
        grid(ax,'on'); legend(ax,'Location','best');
    end
    saveNative(f,out,1);
    f=figure('Visible','off','Color','w','Position',[40 70 1200 470]);
    tiles=tiledlayout(f,1,nw,'TileSpacing','compact');
    for wi=1:nw
        ax=nexttile(tiles); T=forecast_table(forecast_table.window_pairs==cfg.windows(wi),:);
        plot(ax,1:na,T.reference_spectrum_RMSE/benchmark(wi,4),'o-');
        yline(ax,1,'k--'); yline(ax,0.9,'k:');
        xticks(ax,1:na); xticklabels(ax,labels); xlabel(ax,'Dimensionless regularization alpha');
        ylabel(ax,'Spectrum RMSE / unregularized frozen reference');
        title(ax,sprintf('w=%d; fixed spectral targets',cfg.windows(wi))); grid(ax,'on');
    end
    saveNative(f,out,2);
    f=figure('Visible','off','Color','w','Position',[40 70 1200 470]);
    tiles=tiledlayout(f,1,nw,'TileSpacing','compact');
    for wi=1:nw
        ax=nexttile(tiles); hold(ax,'on'); R=results{wi,selected_index(wi)};
        plot(ax,cfg.origins,R.origin_error,'o-','DisplayName','Selected regularized fit');
        plot(ax,cfg.origins,R.origin_frozen_error,'s--','DisplayName','Unregularized frozen DMD');
        plot(ax,cfg.origins,R.origin_persistence_error,'k:','DisplayName','Field persistence');
        xlabel(ax,'Origin snapshot'); ylabel(ax,'20-step standard full-field error');
        title(ax,sprintf('w=%d, selected alpha %.1g',cfg.windows(wi),R.alpha));
        grid(ax,'on'); legend(ax,'Location','best');
    end
    saveNative(f,out,3);
end

function [V,O,p0,b0]=evaluationData(C,cfg)
H=max(cfg.horizons); target=(1:H)'+cfg.origins; no=numel(cfg.origins);
assert(isequal(target(:)',cfg.validation_targets));
[found,index]=ismember(target(:),C.operator_end_snapshots); assert(all(found));
V.P=reshape(C.coefficients(:,index),C.q,H,no);
V.spectra=reshape(C.spectra(:,index),C.r,H,no);
V.B=reshape(C.B(:,target(:)),C.r,H,no); V.geometry=C.geometry; V.target_snapshot=target; O=V;
for name={'field_energy','projection_energy','unresolved_energy','persistence_energy'}
    O.geometry.(name{1})=reshape(C.geometry.(['rolling_' name{1}]),1,H,no);
end
[found,index]=ismember(cfg.origins,C.operator_end_snapshots); assert(all(found));
p0=C.coefficients(:,index); b0=C.B(:,cfg.origins);
end

function [p,raw,augmented,residual,normal,independent]=fitRegularized(C,first,last,alpha,check)
X=C.B(:,first:last-1); Y=C.B(:,first+1:last);
p=zeros(C.q,1); raw=0; augmented=0; squared_error=0; normal=0; independent=0;
for j=1:numel(C.blocks)
    b=C.blocks{j}; m=b.m; factor=1;
    if b.real_mode
        x=X(b.rows,:); y=Y(b.rows,:);
    else
        x=(X(b.rows(1:m),:)+1i*X(b.rows(m+1:end),:))/sqrt(2);
        y=(Y(b.rows(1:m),:)+1i*Y(b.rows(m+1:end),:))/sqrt(2); factor=2;
    end
    [U,S,V]=svd(x,'econ'); s=diag(S);
    assert(numel(s)==m && all(s>max(size(x))*eps(max(s))),'A block lost row rank.');
    tau=alpha*sum(s.^2)/m;
    gain=s./(s.^2+tau); A=(y*V.*gain')*U';
    if b.real_mode, A=real(A); end
    values=[real(A(:));imag(A(:))];
    if b.real_mode, values=real(A(:)); end
    p(b.indices)=values;
    raw=max(raw,s(1)/s(end));
    augmented=max(augmented,sqrt((s(1)^2+tau)/(s(end)^2+tau)));
    squared_error=squared_error+factor*norm(y-A*x,'fro')^2;
    normal=max(normal,norm((A*x-y)*x'+tau*A,'fro')/max(1,norm(y*x','fro')));
    if check
        ref=[y,zeros(m)]*pinv([x,sqrt(tau)*eye(m)]);
        independent=max(independent,relative(A,ref));
    end
end
residual=sqrt(squared_error)/max(norm(Y,'fro'),eps);
end

function [P,B]=repeatForecast(p0,b0,C,H)
P=repmat(reshape(p0,C.q,1,[]),1,H,1); B=propagate(P,b0,C);
end

function B=propagate(P,state,C)
H=size(P,2); no=size(P,3); B=NaN(C.r,H,no);
for h=1:H
    for j=1:no
        if all(isfinite(state(:,j)))
            state(:,j)=decode(C,P(:,h,j))*state(:,j);
        else
            state(:,j)=NaN;
        end
    end
    B(:,h,:)=reshape(state,C.r,1,no);
end
end

function B=observedStates(P,state,C)
B=NaN(size(state));
for j=1:size(P,2), B(:,j)=decode(C,P(:,j))*state(:,j); end
end

function e=originField(B,V)
no=size(B,3); e=Inf(no,1); G=V.geometry;
for j=1:no
    d=B(:,:,j)-V.B(:,:,j);
    if all(isfinite(d(:)))
        e(j)=hypot(norm(d,'fro'),sqrt(sum(G.projection_energy(:,:,j),'all'))) ...
            /sqrt(sum(G.field_energy(:,:,j),'all'));
    end
end
end

function e=originSpectrum(P,V,C)
H=size(P,2); no=size(P,3); e=zeros(no,1);
for j=1:no
    for h=1:H
        e(j)=e(j)+matchCost(V.spectra(:,h,j),coefficientSpectrum(C,P(:,h,j)));
    end
end
e=sqrt(e/(C.r*H));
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

function saveNative(f,folder,index)
prefix=fullfile(folder, ...
    sprintf('kolmogorov_flow_51_regularized_pidmd__figure_%02d',index));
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
        warning('Code51:PlotExport','Could not export %s: %s',format{1},ME.message);
    end
    if isgraphics(g,'figure'), close(g); end
end
if isgraphics(f,'figure'), set(f,'Visible','on'); end
end
