% Code 50: consolidate saved Codes 44-49. No fitting or forecasting.
% All results are from the explored validation record.
clear; clc;
make_plots=true;
base=pwd;
if isfolder(thesis_drive_root()), base=thesis_drive_root(); end
file49=fullfile(base,'kolmogorov_high_rank_results','pidmd_shift', ...
    'rank_sweep_36','selected_windows_37','coupling_42','window_audit_46', ...
    'nn_49','recursive_window_comparison.mat');
file49=locateFile(file49,'Select recursive_window_comparison.mat from Code 49');
root42=fileparts(fileparts(fileparts(file49)));
files={fullfile(root42,'nn_44','neural_comparison.mat'); ...
    fullfile(root42,'nn_44','diagnostic_45','feedback_diagnostics.mat'); ...
    fullfile(root42,'window_audit_46','window_audit.mat'); ...
    fullfile(root42,'window_audit_46','linear_47','linear_window_controls.mat'); ...
    fullfile(root42,'window_audit_46','nn_48','short_window_NN_comparison.mat');file49};
fields={{'cfg','A','candidate_table','selected_table','final_rolling_table','verification_table'}; ...
    {'cfg','history_table','field_table','horizon_table','baseline_table','verification_table'}; ...
    {'cfg','conditioning_table','fit_table','reconstruction_table','rolling_table','verification_table'}; ...
    {'cfg','candidate_table','selected_table','rolling_table','baseline_table','verification_table'}; ...
    {'cfg','candidate_table','selected_table','final_rolling_table','verification_table'}; ...
    {'cfg','candidate_table','selected_table','final_rolling_table','final_rolling','baseline_table','verification_table'}};
saved=cell(6,1); stamps=zeros(6,2);
for j=1:6
    files{j}=locateFile(files{j},sprintf('Select saved master results from Code %d',j+43));
    saved{j}=load(files{j},fields{j}{:});
    info=dir(files{j}); stamps(j,:)=[info.bytes info.datenum];
    assert(isequal(saved{j}.cfg.origins,[320 340 360 380]) ...
        && isequal(saved{j}.cfg.horizons,[1 5 10 20]));
end
M44=saved{1}; M45=saved{2}; M46=saved{3};
M47=saved{4}; M48=saved{5}; M49=saved{6}; clear saved
assert(M44.cfg.w==200 && M45.cfg.w==200 ...
    && isequal(M46.cfg.windows,[10 20 50 100 200]) ...
    && isequal(M47.cfg.windows,[20 50 200]) ...
    && isequal(M48.cfg.windows,[20 50 200]) && isequal(M49.cfg.windows,[20 50]));
cfg.version=1; cfg.fixed_lambda=1e-4; cfg.final_budget=80;
cfg.origins=[320 340 360 380]; cfg.horizons=[1 5 10 20]; cfg.rank=50;
cfg.final_setting='All penalties retained; displayed subset uses lambda 1e-4 and NN budget 80';
cfg.selection='Existing choices imported; no new checkpoint, penalty or window selection';
cfg.note='Spectral targets differ by window. Compare each model with its own baseline.';
cfg.test_evaluated=false;
out=fullfile(root42,'summary_50');
if ~isfolder(out), mkdir(out); end

% Common baselines, kept separate from trained models.
baseline_table=M46.reconstruction_table;
[found,index]=ismember(baseline_table.window_pairs,M46.rolling_table.window_pairs);
assert(all(found));
baseline_table.previous_operator_RMSE=M46.rolling_table.previous_operator_RMSE(index);
baseline_table.previous_spectrum_RMSE=M46.rolling_table.previous_spectrum_RMSE(index);
baseline_table.previous_standard_Q=M46.rolling_table.previous_standard_Q(index);
baseline_table.previous_preserved_Q=M46.rolling_table.previous_preserved_Q(index);
baseline_table.rolling_persistence_Q=M46.rolling_table.persistence_Q(index);

% One common table of final-budget models. Window-200 Code 48 is a duplicate
% of the Code 44 shared NN, so verify it below and include it only once.
comparison_table=table;
T=M44.candidate_table;
for j=find(T.budget==cfg.final_budget)'
    x=T(j,:); a=x.model_id; ell=x.penalty_id; b=x.budget_id;
    r=oneRow(M44.final_rolling_table, ...
        M44.final_rolling_table.model_id==a & M44.final_rolling_table.lambda==x.lambda);
    rolling=[r.operator_RMSE,r.spectrum_RMSE,r.std_spectrum_RMSE,r.standard_error_Q,r.preserved_error_Q];
    autonomous=[x.operator_RMSE,x.spectrum_RMSE,x.std_spectrum_RMSE, ...
        mean(M44.A(end,4,a,ell,:,b),'all'),x.preserved_error_Q];
    comparison_table=appendSetting(comparison_table,44,200,x.architecture,"One-step", ...
        x.parameters,5,x.lambda,x.budget,x.mean_updates,rolling,autonomous,baseline_table);
end
T=M47.candidate_table;
for j=find(T.parameters>0)'
    x=T(j,:);
    r=oneRow(M47.rolling_table,M47.rolling_table.window_pairs==x.window_pairs ...
        & M47.rolling_table.model_id==x.model_id);
    rolling=[r.operator_RMSE,r.spectrum_RMSE,0,r.standard_Q,r.preserved_Q];
    autonomous=[x.autonomous_operator_RMSE,x.autonomous_spectrum_RMSE,0, ...
        x.autonomous_standard_Q,x.autonomous_preserved_Q];
    comparison_table=appendSetting(comparison_table,47,x.window_pairs,x.family,"One-step", ...
        x.parameters,1,x.lambda,NaN,NaN,rolling,autonomous,baseline_table);
end
T=M48.candidate_table;
for j=find(T.budget==cfg.final_budget & T.window_pairs~=200)'
    x=T(j,:);
    r=oneRow(M48.final_rolling_table,M48.final_rolling_table.window_pairs==x.window_pairs ...
        & M48.final_rolling_table.lambda==x.lambda);
    rolling=[r.operator_RMSE,r.spectrum_RMSE,r.std_spectrum_RMSE,r.standard_Q,r.preserved_Q];
    autonomous=[x.operator_RMSE,x.spectrum_RMSE,x.std_spectrum_RMSE,x.standard_Q,x.preserved_Q];
    comparison_table=appendSetting(comparison_table,48,x.window_pairs,"Shared scalar NN","One-step", ...
        57,5,x.lambda,x.budget,x.mean_updates,rolling,autonomous,baseline_table);
end
T=M49.candidate_table;
for j=find(T.budget==cfg.final_budget)'
    x=T(j,:);
    r=oneRow(M49.final_rolling_table,M49.final_rolling_table.window_pairs==x.window_pairs ...
        & M49.final_rolling_table.training_id==x.training_id & M49.final_rolling_table.lambda==x.lambda);
    wi=find(M49.cfg.windows==x.window_pairs); ell=x.penalty_id;
    deviation=std(reshape(M49.final_rolling(wi,x.training_id,ell,:,2),[],1));
    rolling=[r.operator_RMSE,r.spectrum_RMSE,deviation,r.standard_Q,r.preserved_Q];
    autonomous=[x.operator_RMSE,x.spectrum_RMSE,x.std_spectrum_RMSE,x.standard_Q,x.preserved_Q];
    comparison_table=appendSetting(comparison_table,49,x.window_pairs,"Shared scalar NN",x.training, ...
        57,5,x.lambda,x.budget,x.mean_updates,rolling,autonomous,baseline_table);
end
comparison_table=sortrows(comparison_table,{'window_pairs','source_code','training','model','lambda'});
assert(height(comparison_table)==30);
fixed_table=comparison_table(comparison_table.lambda==cfg.fixed_lambda,:);
summary_table=fixed_table(:,{'source_code','window_pairs','model','training','parameters', ...
    'rolling_spectrum_gain_pct','autonomous_spectrum_gain_pct','autonomous_standard_Q','persistence_Q'});
assert(height(summary_table)==12);

% Import existing validation choices. Budget zero is explicitly labeled.
selected_policy_table=table;
for j=1:height(M44.selected_table)
    x=M44.selected_table(j,:);
    selected_policy_table=appendPolicy(selected_policy_table,44,200,x.architecture,"One-step", ...
        x.lambda,x.budget,x.mean_updates>0,x.spectrum_RMSE, ...
        mean(M44.A(end,4,x.model_id,x.penalty_id,:,x.budget_id),'all'),baseline_table);
end
for j=1:height(M47.selected_table)
    x=M47.selected_table(j,:);
    selected_policy_table=appendPolicy(selected_policy_table,47,x.window_pairs,"Independent ridge","One-step", ...
        x.lambda,NaN,x.parameters>0,x.autonomous_spectrum_RMSE,x.autonomous_standard_Q,baseline_table);
end
for j=find(M48.selected_table.window_pairs~=200)'
    x=M48.selected_table(j,:);
    selected_policy_table=appendPolicy(selected_policy_table,48,x.window_pairs,"Shared scalar NN","One-step", ...
        x.lambda,x.budget,x.mean_updates>0,x.spectrum_RMSE,x.standard_Q,baseline_table);
end
for j=1:height(M49.selected_table)
    x=M49.selected_table(j,:);
    selected_policy_table=appendPolicy(selected_policy_table,49,x.window_pairs,"Shared scalar NN",x.training, ...
        x.lambda,x.budget,x.mean_updates>0,x.spectrum_RMSE,x.standard_Q,baseline_table);
end
selected_policy_table=sortrows(selected_policy_table,{'window_pairs','source_code','candidate_model','training'});
assert(height(selected_policy_table)==12);

% Keep audit and feedback diagnostics in their own tables.
window_table=M46.conditioning_table;
assert(isequal(window_table.window_pairs,M46.fit_table.window_pairs) ...
    && isequal(window_table.window_pairs,M46.reconstruction_table.window_pairs));
for source={M46.fit_table,M46.reconstruction_table}
    names=source{1}.Properties.VariableNames;
    for j=2:numel(names), window_table.(names{j})=source{1}.(names{j}); end
end
feedback_table=M45.history_table;
assert(isequal(feedback_table.model_id,M45.field_table.model_id) ...
    && isequal(feedback_table.lambda,M45.field_table.lambda) ...
    && isequal(feedback_table.budget,M45.field_table.budget));
for name={'reset_state_error_B','observed_history_error_B','autonomous_error_B', ...
        'reset_state_preserved_Q','observed_history_standard_Q','autonomous_standard_Q', ...
        'observed_history_preserved_Q','autonomous_preserved_Q'}
    feedback_table.(name{1})=M45.field_table.(name{1});
end
feedback_horizon_table=M45.horizon_table;

% Verify repeated control scores across the saved studies.
cross=zeros(4,1);
for ell=1:numel(M44.cfg.l2_candidates)
    lambda=M44.cfg.l2_candidates(ell);
    x=oneRow(M48.candidate_table,M48.candidate_table.window_pairs==200 ...
        & M48.candidate_table.lambda==lambda & M48.candidate_table.budget==80);
    y=oneRow(comparison_table,comparison_table.source_code==44 ...
        & comparison_table.model=="Shared scalar NN" & comparison_table.lambda==lambda);
    cross(1)=max(cross(1),relative([x.operator_RMSE,x.spectrum_RMSE,x.standard_Q,x.preserved_Q], ...
        [y.autonomous_operator_RMSE,y.autonomous_spectrum_RMSE,y.autonomous_standard_Q,y.autonomous_preserved_Q]));
end
for j=1:height(feedback_table)
    x=feedback_table(j,:);
    y=oneRow(comparison_table,comparison_table.source_code==44 ...
        & comparison_table.model==string(x.architecture) & comparison_table.lambda==x.lambda);
    cross(2)=max(cross(2),relative([x.autonomous_spectrum_RMSE,x.observed_spectrum_RMSE,x.autonomous_standard_Q], ...
        [y.autonomous_spectrum_RMSE,y.rolling_spectrum_RMSE,y.autonomous_standard_Q]));
end
for j=1:height(M47.baseline_table)
    x=M47.baseline_table(j,:); y=oneRow(baseline_table,baseline_table.window_pairs==x.window_pairs);
    cross(3)=max(cross(3),relative([x.frozen_spectrum_RMSE,x.frozen_standard_Q,x.persistence_Q], ...
        [y.frozen_spectrum_RMSE,y.frozen_standard_Q,y.persistence_Q]));
end
for j=1:height(M49.baseline_table)
    x=M49.baseline_table(j,:); y=oneRow(baseline_table,baseline_table.window_pairs==x.window_pairs);
    cross(4)=max(cross(4),relative([x.spectrum_RMSE,x.standard_Q,x.persistence_Q], ...
        [y.frozen_spectrum_RMSE,y.frozen_standard_Q,y.persistence_Q]));
end
assert(all(cross<1e-8),'Saved studies do not reproduce the same controls.');
crosscheck_table=table(["Code 44/48 shared control";"Code 44/45 feedback control"; ...
    "Code 46/47 frozen control";"Code 46/49 frozen control"],cross, ...
    'VariableNames',{'comparison','relative_difference'});
check_values=zeros(6,1);
checks={M44.verification_table,M45.verification_table,M46.verification_table, ...
    M47.verification_table,M48.verification_table,M49.verification_table};
for j=1:6
    T=checks{j}; names=T.Properties.VariableNames;
    names=names(~strcmp(names,'window_pairs'));
    values=T{:,names}; check_values(j)=max(abs(values(:)));
end
assert(all(isfinite(check_values)) && all(check_values<1e-6));
verification_table=table((44:49)',check_values,'VariableNames',{'source_code','maximum_saved_check'});
for j=1:6
    info=dir(files{j}); assert(isequal(stamps(j,:),[info.bytes info.datenum]),'Source file changed.');
end
source_table=table((44:49)',string(files),stamps(:,1),stamps(:,2), ...
    'VariableNames',{'source_code','file','bytes','datenum'});

disp(summary_table)
disp(selected_policy_table)
disp(crosscheck_table)
disp(verification_table)
save(fullfile(out,'consolidated_results.mat'),'cfg','source_table','summary_table', ...
    'comparison_table','fixed_table','selected_policy_table','baseline_table','window_table', ...
    'feedback_table','feedback_horizon_table','crosscheck_table','verification_table','-v7.3');
for name={'source_table','summary_table','comparison_table','selected_policy_table','baseline_table', ...
        'window_table','feedback_table','feedback_horizon_table','crosscheck_table','verification_table'}
    writetable(eval(name{1}),fullfile(out,[name{1} '.csv']));
end
writeTex(summary_table,fullfile(out,'summary_table.tex'));
archive=fullfile(out,'source_tables'); if ~isfolder(archive), mkdir(archive); end
masters={M44,M45,M46,M47,M48,M49};
for k=1:6
    names=fieldnames(masters{k});
    for j=1:numel(names)
        value=masters{k}.(names{j});
        if istable(value)
            writetable(value,fullfile(archive,sprintf('code_%d_%s.csv',k+43,names{j})));
        end
    end
end
fprintf('\nSaved summaries in %s\n',out);
fprintf('30 final-setting rows; 12 rows at fixed lambda 1e-4; 12 imported validation choices.\n');
fprintf('Code 48 window 200 duplicates Code 44 shared NN and appears only once.\n');
fprintf('No models were fitted, forecasts rerun, or new policies selected.\n');
fprintf('NN entries are means across five seeds; ridge fits are deterministic.\n');
fprintf('Compare spectral gains to each window own baseline. These are validation results.\n');

if make_plots
    f=figure('Visible','off','Color','w','Position',[40 70 1300 470]);
    tiles=tiledlayout(f,1,2,'TileSpacing','compact');
    T=fixed_table(fixed_table.source_code==44 | (fixed_table.source_code==47 & fixed_table.window_pairs==200),:);
    for panel=1:2
        ax=nexttile(tiles);
        if panel==1
            ratio=T.rolling_spectrum_RMSE./T.rolling_baseline_spectrum_RMSE;
            deviation=T.rolling_std_spectrum_RMSE./T.rolling_baseline_spectrum_RMSE;
            title(ax,'Rolling one-step');
        else
            ratio=T.autonomous_spectrum_RMSE./T.autonomous_baseline_spectrum_RMSE;
            deviation=T.autonomous_std_spectrum_RMSE./T.autonomous_baseline_spectrum_RMSE;
            title(ax,'Autonomous, 20 steps');
        end
        bar(ax,ratio); hold(ax,'on'); errorbar(ax,1:height(T),ratio,deviation,'k.');
        yline(ax,1,'k:'); xticks(ax,1:height(T)); xticklabels(ax,T.model);
        xtickangle(ax,20); ylabel(ax,'Spectrum RMSE / corresponding baseline'); grid(ax,'on');
    end
    title(tiles,'Window 200, fixed settings. Error bars show NN seed variability.');
    saveNative(f,out,1);
    f=figure('Visible','off','Color','w','Position',[40 70 1200 470]);
    tiles=tiledlayout(f,1,2,'TileSpacing','compact');
    ax=nexttile(tiles); semilogy(ax,window_table.window_pairs,window_table.max_validation_condition,'o-');
    xlabel(ax,'Window pairs'); ylabel(ax,'Maximum validation condition number'); grid(ax,'on');
    ax=nexttile(tiles); hold(ax,'on');
    semilogy(ax,baseline_table.window_pairs,baseline_table.frozen_standard_Q,'o-','DisplayName','Frozen DMD');
    semilogy(ax,baseline_table.window_pairs,baseline_table.measured_operator_standard_Q,'s-', ...
        'DisplayName','Measured future operators (diagnostic)');
    semilogy(ax,baseline_table.window_pairs,baseline_table.persistence_Q,'k:','DisplayName','Field persistence');
    semilogy(ax,baseline_table.window_pairs,baseline_table.projection_Q,'k--','DisplayName','Projection diagnostic');
    set(ax,'YScale','log'); xlabel(ax,'Window pairs'); ylabel(ax,'20-step standard full-field error');
    grid(ax,'on'); legend(ax,'Location','best'); saveNative(f,out,2);
    f=figure('Visible','off','Color','w','Position',[40 70 1200 470]);
    tiles=tiledlayout(f,1,2,'TileSpacing','compact'); windows=[20 50 200];
    for panel=1:2
        values=zeros(3,2);
        for wi=1:3
            nn=oneRow(fixed_table,fixed_table.window_pairs==windows(wi) ...
                & fixed_table.model=="Shared scalar NN" & fixed_table.training=="One-step");
            ridge=oneRow(fixed_table,fixed_table.window_pairs==windows(wi) & fixed_table.source_code==47);
            if panel==1
                values(wi,:)=[nn.rolling_spectrum_gain_pct,ridge.rolling_spectrum_gain_pct];
            else
                values(wi,:)=[nn.autonomous_spectrum_gain_pct,ridge.autonomous_spectrum_gain_pct];
            end
        end
        ax=nexttile(tiles); bar(ax,values); yline(ax,0,'k:');
        xticks(ax,1:3); xticklabels(ax,"w="+string(windows));
        ylabel(ax,'Spectral improvement over own baseline (%)'); grid(ax,'on');
        legend(ax,{'Shared NN','Independent ridge'},'Location','best');
        if panel==1, title(ax,'Rolling one-step'); else, title(ax,'Autonomous, 20 steps'); end
    end
    saveNative(f,out,3);
    f=figure('Visible','off','Color','w','Position',[40 70 1200 780]);
    tiles=tiledlayout(f,2,2,'TileSpacing','compact');
    for panel=1:2
        for w=[20 50]
            ax=nexttile(tiles); T=fixed_table(fixed_table.source_code==49 & fixed_table.window_pairs==w,:);
            [~,index]=ismember(["One-step reset";"Recursive-5"],T.training); T=T(index,:);
            if panel==1
                values=T.autonomous_spectrum_RMSE./T.autonomous_baseline_spectrum_RMSE;
                bar(ax,values); hold(ax,'on');
                errorbar(ax,1:2,values,T.autonomous_std_spectrum_RMSE./T.autonomous_baseline_spectrum_RMSE,'k.');
                yline(ax,1,'k:'); ylabel(ax,'Spectrum RMSE / own frozen baseline');
            else
                bar(ax,[T.autonomous_standard_Q;T.frozen_standard_Q(1)]);
                yline(ax,T.persistence_Q(1),'k:','Field persistence'); ylabel(ax,'Standard full-field error');
            end
            xticks(ax,1:(2+(panel==2)));
            if panel==1, xticklabels(ax,{'Reset','Recursive-5'});
            else, xticklabels(ax,{'Reset','Recursive-5','Frozen'}); end
            title(ax,sprintf('w=%d, matched training, budget 80',w)); grid(ax,'on');
        end
    end
    saveNative(f,out,4);
    f=figure('Visible','off','Color','w','Position',[40 70 1250 470]);
    tiles=tiledlayout(f,1,2,'TileSpacing','compact');
    H=feedback_horizon_table(feedback_horizon_table.model_id==1 ...
        & feedback_horizon_table.lambda==cfg.fixed_lambda,:);
    H=sortrows(H,'steps'); ax=nexttile(tiles); hold(ax,'on');
    semilogy(ax,H.steps,H.observed_spectrum_RMSE,'o-','DisplayName','Observed histories (diagnostic)');
    semilogy(ax,H.steps,H.autonomous_spectrum_RMSE,'s-','DisplayName','Autonomous');
    semilogy(ax,M45.baseline_table.steps,M45.baseline_table.frozen_spectrum_RMSE,'k:','DisplayName','Frozen DMD');
    set(ax,'YScale','log'); xlabel(ax,'Forecast prefix (steps)'); ylabel(ax,'Spectrum RMSE');
    title(ax,'Shared NN, window 200'); grid(ax,'on'); legend(ax,'Location','best');
    x=oneRow(feedback_table,feedback_table.model_id==1 & feedback_table.lambda==cfg.fixed_lambda);
    ax=nexttile(tiles); bar(ax,[x.reset_state_error_B,x.observed_history_error_B,x.autonomous_error_B]);
    xticks(ax,1:3); xticklabels(ax,{'Observed history + state','Observed history','Autonomous'});
    xtickangle(ax,15); ylabel(ax,'Relative reduced-flow error B');
    title(ax,'Observed modes use later measurements'); grid(ax,'on'); saveNative(f,out,5);
    pdfs=dir(fullfile(out,'kolmogorov_flow_50_summary__figure_*.pdf'));
    if numel(pdfs)==5
        zip(fullfile(out,'overleaf_plots_50.zip'),{pdfs.name},out);
        fprintf('Saved Overleaf plot ZIP: %s\n',fullfile(out,'overleaf_plots_50.zip'));
    end
end

function T=appendSetting(T,code,w,model,training,parameters,seeds,lambda,budget,updates,r,a,B)
b=oneRow(B,B.window_pairs==w);
x.source_code=code; x.window_pairs=w; x.model=string(model); x.training=string(training);
x.parameters=parameters; x.n_seeds=seeds; x.lambda=lambda; x.budget=budget; x.mean_updates=updates;
x.rolling_operator_RMSE=r(1); x.rolling_spectrum_RMSE=r(2); x.rolling_std_spectrum_RMSE=r(3);
x.rolling_standard_Q=r(4); x.rolling_preserved_Q=r(5);
x.autonomous_operator_RMSE=a(1); x.autonomous_spectrum_RMSE=a(2); x.autonomous_std_spectrum_RMSE=a(3);
x.autonomous_standard_Q=a(4); x.autonomous_preserved_Q=a(5);
x.rolling_spectrum_gain_pct=100*(1-r(2)/b.previous_spectrum_RMSE);
x.autonomous_spectrum_gain_pct=100*(1-a(2)/b.frozen_spectrum_RMSE);
x.frozen_standard_Q=b.frozen_standard_Q; x.persistence_Q=b.persistence_Q;
x.rolling_baseline_spectrum_RMSE=b.previous_spectrum_RMSE;
x.autonomous_baseline_spectrum_RMSE=b.frozen_spectrum_RMSE;
row=struct2table(x);
if width(T)==0, T=row; else, T=[T;row]; end
end

function T=appendPolicy(T,code,w,model,training,lambda,budget,trained,spectrum,field,B)
b=oneRow(B,B.window_pairs==w);
x.source_code=code; x.window_pairs=w; x.candidate_model=string(model); x.training=string(training);
x.lambda=lambda; x.budget=budget; x.retained_policy=string(model);
if ~trained, x.retained_policy="Frozen DMD"; end
x.autonomous_spectrum_RMSE=spectrum; x.frozen_spectrum_RMSE=b.frozen_spectrum_RMSE;
x.spectrum_gain_pct=100*(1-spectrum/b.frozen_spectrum_RMSE);
x.standard_Q=field; x.persistence_Q=b.persistence_Q;
row=struct2table(x);
if width(T)==0, T=row; else, T=[T;row]; end
end

function row=oneRow(T,mask)
assert(nnz(mask)==1,'Expected one matching saved row.'); row=T(mask,:);
end

function d=relative(a,b)
assert(isequal(size(a),size(b)) && all(isfinite(a(:))) && all(isfinite(b(:))));
d=norm(a(:)-b(:))/max(1,norm(b(:)));
end

function path=locateFile(path,message)
if isfile(path), return; end
[name,folder]=uigetfile('*.mat',message);
assert(~isequal(name,0),'No file selected.'); path=fullfile(folder,name);
end

function writeTex(T,path)
fid=fopen(path,'w'); assert(fid>=0,'Could not write LaTeX table.');
cleanup=onCleanup(@() fclose(fid));
fprintf(fid,'%% Fixed lambda 1e-4, NN budget 80. Gains are percentages against own baselines.\n');
fprintf(fid,'%% Validation only. NN rows average five seeds; ridge rows are deterministic.\n');
fprintf(fid,'\\begin{tabular}{rllrrr}\n\\hline\n');
fprintf(fid,'$w$ & Model & Training & Rolling gain & Auto. gain & Field error \\\\ \n\\hline\n');
for j=1:height(T)
    model=replace(T.model(j),["Shared scalar NN","Scalar NN plus block correction","Independent scalar NNs"], ...
        ["Shared NN","Block-coupled NN","Independent NNs"]);
    fprintf(fid,'%d & %s & %s & %.1f & %.1f & %.4f \\\\ \n', ...
        T.window_pairs(j),char(model),char(T.training(j)),T.rolling_spectrum_gain_pct(j), ...
        T.autonomous_spectrum_gain_pct(j),T.autonomous_standard_Q(j));
end
fprintf(fid,'\\hline\n\\end{tabular}\n');
end

function saveNative(f,folder,index)
prefix=fullfile(folder, ...
    sprintf('kolmogorov_flow_50_summary__figure_%02d',index));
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
        warning('Code50:PlotExport','Could not export %s: %s',format{1},ME.message);
    end
    if isgraphics(g,'figure'), close(g); end
end
if isgraphics(f,'figure'), set(f,'Visible','on'); end
end
