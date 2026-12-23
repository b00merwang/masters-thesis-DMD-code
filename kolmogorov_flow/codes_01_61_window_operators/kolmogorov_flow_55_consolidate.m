% Code 55: consolidate saved Kolmogorov comparisons through Code 54.
% No training, forecasts, operator fitting, or new model selection.
% MAT files are read through temporary local copies. No graphics objects.
clc;
base=pwd; if isfolder(thesis_drive_root()), base=thesis_drive_root(); end
root=fullfile(base,'kolmogorov_high_rank_results','pidmd_shift', ...
    'rank_sweep_36','selected_windows_37','coupling_42');
codes=[50 51 52 54];
files={fullfile(root,'summary_50','consolidated_results.mat'); ...
    fullfile(root,'window_audit_46','regularized_51','regularized_pidmd_comparison.mat'); ...
    fullfile(root,'window_audit_46','soft_shift_52','soft_shift_comparison.mat'); ...
    fullfile(root,'flow_loss_54','flow_loss_comparison.mat')};
data=cell(4,1); stamps=zeros(4,2);
for j=1:4
    assert(isfile(files{j}),'Missing Code %d results: %s',codes(j),files{j});
    info=dir(files{j}); stamps(j,:)=[info.bytes info.datenum];
    fprintf('Reading saved Code %d tables...\n',codes(j));
    data{j}=loadCopy55(files{j});
    assert(isequal(data{j}.cfg.origins,[320 340 360 380]) ...
        && isequal(data{j}.cfg.horizons,[1 5 10 20]) ...
        && ~data{j}.cfg.test_evaluated);
end
M50=data{1}; M51=data{2}; M52=data{3}; M54=data{4};
assert(M50.cfg.rank==50 && M51.cfg.r==50 && M52.cfg.r==50 && M54.cfg.r==50);
assert(height(M50.comparison_table)==30 && height(M50.selected_policy_table)==12 ...
    && height(M51.selected_table)==2 && height(M52.selected_table)==1 ...
    && height(M54.selected_table)==2 && isequal(size(M54.final_rolling),[5 7 2]));
cfg.version=1; cfg.rank=50; cfg.horizons=[1 5 10 20];
cfg.origins=[320 340 360 380]; cfg.final_budget=80; cfg.fixed_lambda=1e-4;
cfg.selection='Import saved choices only; no new model or setting selection';
cfg.test_evaluated=false;
cfg.spectral_note='Each window uses its own fixed fitted spectral targets and baseline';
cfg.seed_note='NN metrics are means of seed errors, not ensemble forecasts';
out=fullfile(root,'summary_55'); if ~isfolder(out), mkdir(out); end

% Confirm common controls before combining any tables.
b200=oneRow(M50.baseline_table,M50.baseline_table.window_pairs==200);
hard=oneRow(M52.forecast_table,isinf(M52.forecast_table.beta));
soft=M52.selected_table;
cross=zeros(6,1);
cross(1)=relative([b200.frozen_standard_Q,b200.frozen_spectrum_RMSE], ...
    [hard.standard_Q,hard.reference_spectrum_RMSE]);
cross(2)=relative(M54.baseline_metrics(end,[4 2 6]), ...
    [hard.standard_Q,hard.reference_spectrum_RMSE,b200.persistence_Q]);
soft54=oneRow(M54.baseline_table,M54.baseline_table.method=="Frozen soft shift");
cross(3)=relative([soft54.standard_Q,soft54.spectrum_RMSE], ...
    [soft.standard_Q,soft.reference_spectrum_RMSE]);
for j=1:2
    w=M51.cfg.windows(j);
    x=oneRow(M51.forecast_table,M51.forecast_table.window_pairs==w ...
        & M51.forecast_table.alpha==0);
    b=oneRow(M50.baseline_table,M50.baseline_table.window_pairs==w);
    cross(3+j)=relative([x.standard_Q,x.reference_spectrum_RMSE], ...
        [b.frozen_standard_Q,b.frozen_spectrum_RMSE]);
end
cross(6)=relative(M54.cfg.field_error_goal,M52.benchmark_table.field_error_goal);
assert(all(cross<1e-8),'Saved controls do not agree. No summary was fitted or selected.');
crosscheck_table=table(["Code 50/52 exact control";"Code 52/54 baselines"; ...
    "Code 52/54 soft control";"Code 50/51 window 20"; ...
    "Code 50/51 window 50";"Code 52/54 field target"],cross, ...
    'VariableNames',{'comparison','relative_difference'});

% Extend the existing final-setting predictor table with the matched losses.
predictor_table=M50.comparison_table;
for j=1:height(M54.final_budget_table)
    x=M54.final_budget_table(j,:);
    r=oneRow(M54.rolling_table,M54.rolling_table.training_id==x.training_id ...
        & M54.rolling_table.setting_id==2);
    rolling=[r.operator_RMSE,r.spectrum_RMSE, ...
        std(M54.final_rolling(:,2,x.training_id)),r.standard_Q,r.preserved_Q];
    autonomous=[x.operator_RMSE,x.spectrum_RMSE,x.std_spectrum_RMSE, ...
        x.standard_Q,x.preserved_Q];
    predictor_table=appendSetting(predictor_table,54,200,x.training+" NN", ...
        "Recursive-5",57,5,M54.cfg.lambda,x.budget,x.mean_updates, ...
        rolling,autonomous,M50.baseline_table);
end
assert(height(predictor_table)==32);
fixed_predictor_table=predictor_table(predictor_table.lambda==cfg.fixed_lambda,:);
assert(height(fixed_predictor_table)==14);

% Import policies without choosing another budget or regularization strength.
policy_table=M50.selected_policy_table;
for j=1:height(M54.selected_table)
    x=M54.selected_table(j,:);
    policy_table=appendPolicy(policy_table,54,200,x.training+" NN", ...
        "Recursive-5",M54.cfg.lambda,x.budget,x.mean_updates>0, ...
        x.spectrum_RMSE,x.standard_Q,M50.baseline_table);
    policy_table.retained_policy(end)=x.retained_policy;
end
policy_table.selection_metric=repmat("Autonomous spectrum RMSE",height(policy_table),1);
policy_table.selection_metric(policy_table.source_code==54)= ...
    "Mean autonomous standard field error";

% A compact field table. Do not compare raw spectra across window lengths.
field_summary_table=table;
ordinary=oneRow(M52.forecast_table,M52.forecast_table.beta==0);
field_summary_table=fieldRow(field_summary_table,52,"Ordinary DMD",200, ...
    ordinary.standard_Q,b200.persistence_Q,"Frozen origin fits");
field_summary_table=fieldRow(field_summary_table,52,"Exact piDMD",200, ...
    hard.standard_Q,b200.persistence_Q,"Frozen origin fits");
field_summary_table=fieldRow(field_summary_table,52,"Soft shift",200, ...
    soft.standard_Q,b200.persistence_Q,"Imported beta choice");
for j=1:height(M51.selected_table)
    x=M51.selected_table(j,:);
    b=oneRow(M50.baseline_table,M50.baseline_table.window_pairs==x.window_pairs);
    field_summary_table=fieldRow(field_summary_table,51,"Regularized piDMD", ...
        x.window_pairs,x.standard_Q,b.persistence_Q,"Imported alpha choice");
end
for j=1:height(fixed_predictor_table)
    x=fixed_predictor_table(j,:);
    if x.window_pairs~=200, continue; end
    label=x.model;
    if x.source_code==54, label=label+" / Recursive-5"; end
    field_summary_table=fieldRow(field_summary_table,x.source_code,label,200, ...
        x.autonomous_standard_Q,x.persistence_Q,"Fixed final settings");
end
field_summary_table=fieldRow(field_summary_table,52,"Field persistence",200, ...
    b200.persistence_Q,b200.persistence_Q,"Observed field held fixed");

% The final battery's original stopping flags, imported without reselection.
battery_table=table;
for j=1:height(M51.selected_table)
    x=M51.selected_table(j,:);
    battery_table=batteryRow(battery_table,51,"Regularized piDMD",x.window_pairs, ...
        x.alpha,NaN,NaN,"Regularized piDMD",x.standard_Q, ...
        x.reference_spectrum_RMSE,x.origin_wins,x.field_goal_met,x.spectrum_goal_met);
end
x=M52.selected_table;
battery_table=batteryRow(battery_table,52,"Soft shift",200,NaN,x.beta,NaN, ...
    "Soft shift",x.standard_Q,x.reference_spectrum_RMSE, ...
    x.origin_wins,x.field_goal_met,x.spectrum_goal_met);
for j=1:height(M54.selected_table)
    x=M54.selected_table(j,:);
    battery_table=batteryRow(battery_table,54,x.training+" NN",200, ...
        NaN,NaN,x.budget,x.retained_policy,x.standard_Q,x.spectrum_RMSE, ...
        x.origin_wins,x.field_goal_met,x.spectrum_goal_met);
end
matched_loss_table=M54.final_budget_table;
selected_loss_table=M54.selected_table;
loss_horizon_table=M54.horizon_table;
loss_origin_table=M54.origin_table;
run_status_table=M54.run_status_table;
complete=run_status_table.status=="active" ...
    & run_status_table.updates>=M54.cfg.budgets(end);
run_status_table.status(complete)="budget complete";
benchmark_table=M52.benchmark_table;

% Check saved numerical checks, excluding ranks, penalties and conditions.
error51={'normal_equation_error','augmented_pinv_difference','packing_error', ...
    'shift_commutator','spectrum_check_error','first_step_difference','future_prediction_difference'};
error52={'normal_equation_error','independent_solve_difference','realness_error', ...
    'projection_identity_error','future_window_difference'};
check=[max(abs(M50.verification_table.maximum_saved_check)); ...
    max(abs(M51.verification_table{:,error51}),[],'all'); ...
    max(abs(M52.verification_table{:,error52}),[],'all'); ...
    max(abs(table2array(M54.verification_table)),[],'all')];
assert(all(isfinite(check)) && all(check<1e-6));
verification_table=table(codes(:),check,'VariableNames',{'source_code','maximum_saved_error'});
for j=1:4
    info=dir(files{j});
    assert(isequal([info.bytes info.datenum],stamps(j,:)),'An input file changed.');
end
source_table=table(codes(:),string(files),stamps(:,1),stamps(:,2), ...
    'VariableNames',{'source_code','file','bytes','datenum'});

% Archive source tables, keeping original selection labels and status values.
archive=fullfile(out,'source_tables'); if ~isfolder(archive), mkdir(archive); end
for j=1:4
    names=fieldnames(data{j});
    for k=1:numel(names)
        T=data{j}.(names{k});
        if istable(T)
            writetable(T,fullfile(archive,sprintf('code_%d_%s.csv',codes(j),names{k})));
        end
    end
end
result_file=fullfile(out,'consolidated_results_55.mat');
save(result_file,'cfg','source_table','predictor_table','fixed_predictor_table', ...
    'policy_table','field_summary_table','battery_table','matched_loss_table', ...
    'selected_loss_table','loss_horizon_table','loss_origin_table','run_status_table', ...
    'benchmark_table','crosscheck_table','verification_table','-v7');
verified=loadCopy55(result_file);
assert(isequaln(verified.field_summary_table,field_summary_table) ...
    && isequaln(verified.predictor_table,predictor_table) ...
    && isequaln(verified.policy_table,policy_table) ...
    && isequaln(verified.battery_table,battery_table), ...
    'Consolidated MAT-file read-back failed.');
for name={'source_table','predictor_table','fixed_predictor_table','policy_table', ...
        'field_summary_table','battery_table','matched_loss_table','selected_loss_table', ...
        'loss_horizon_table','loss_origin_table','run_status_table','benchmark_table', ...
        'crosscheck_table','verification_table'}
    writetable(eval(name{1}),fullfile(out,[name{1} '.csv']));
end
writeTables55(out,field_summary_table,matched_loss_table);
disp(field_summary_table(:,{'source_code','method','window_pairs','standard_Q','gain_vs_persistence_pct'}))
disp(battery_table(:,{'source_code','candidate','window_pairs','retained_policy', ...
    'standard_Q','origin_wins','field_goal_met'}))
disp(crosscheck_table)
disp(verification_table)
fprintf('Saved and verified: %s\n',result_file);
fprintf('32 final-setting rows; 14 at lambda 1e-4. Earlier duplicate controls stay removed.\n');
fprintf('NN rows are five-seed means, not ensembles. Predictor parameter counts exclude DMD entries.\n');
fprintf('Policy criteria are labeled. Code 55 selects no model, window, penalty or budget.\n');
fprintf('Compare spectral gains against each window own baseline.\n');
fprintf('Legacy active statuses at 80 updates are displayed as budget complete.\n');
fprintf('Validation only. No fitting, forecasting or test evaluation.\n');
try
    export55(out,cfg,M51,M52,M54,fixed_predictor_table);
catch ME
    warning('Code55:PDF','Numerical summaries are saved. Export failed: %s',ME.message);
end
fprintf('Code 55 finished. Consolidation only.\n');

function S=loadCopy55(file)
localFile=[tempname '.mat'];
[ok,message]=copyfile(file,localFile); assert(ok,message);
cleanup=onCleanup(@()delete(localFile));
S=load(localFile,'-mat');
end

function T=fieldRow(T,code,method,w,field,persistence,setting)
x=table(code,string(method),w,field,100*(1-field/persistence),string(setting), ...
    'VariableNames',{'source_code','method','window_pairs','standard_Q', ...
    'gain_vs_persistence_pct','setting'});
if width(T)==0, T=x; else, T=[T;x]; end
end

function T=batteryRow(T,code,method,w,alpha,beta,budget,policy,field,spectrum,wins,fg,sg)
x=table(code,string(method),w,alpha,beta,budget,string(policy),field,spectrum,wins,logical(fg),logical(sg), ...
    'VariableNames',{'source_code','candidate','window_pairs','alpha','beta','budget', ...
    'retained_policy','standard_Q','spectrum_RMSE','origin_wins','field_goal_met','spectrum_goal_met'});
if width(T)==0, T=x; else, T=[T;x]; end
end

function writeTables55(out,F,L)
fid=fopen(fullfile(out,'field_summary_table.tex'),'wt'); assert(fid>=0);
cleanup=onCleanup(@()fclose(fid));
fprintf(fid,'%s\n','\begin{tabular}{lrrr}','\hline', ...
    'Method & Window & Field error & Gain (\%) \\', '\hline');
for j=1:height(F)
    row=[tex55(F.method(j)),' & ',number55(F.window_pairs(j)), ...
        ' & ',number55(F.standard_Q(j)),' & ',number55(F.gain_vs_persistence_pct(j)),' \\'];
    fprintf(fid,'%s\n',row);
end
fprintf(fid,'%s\n','\hline','\end{tabular}');
clear cleanup
fid=fopen(fullfile(out,'matched_loss_table.tex'),'wt'); assert(fid>=0);
cleanup=onCleanup(@()fclose(fid));
fprintf(fid,'%s\n','\begin{tabular}{lrrrr}','\hline', ...
    'Training & Field error & Spectral RMSE & Norm. op. loss & Norm. flow loss \\', '\hline');
for j=1:height(L)
    row=[tex55(L.training(j)),' & ',number55(L.standard_Q(j)), ...
        ' & ',number55(L.spectrum_RMSE(j)),' & ',number55(L.normalized_operator_loss(j)), ...
        ' & ',number55(L.normalized_flow_loss(j)),' \\'];
    fprintf(fid,'%s\n',row);
end
fprintf(fid,'%s\n','\hline','\end{tabular}');
end

function s=number55(x)
if isnan(x), s='--'; elseif isinf(x)
    s='$\infty$'; if x<0, s='$-\infty$'; end
else, s=sprintf('%.5g',x); end
end

function s=tex55(value)
s=char(string(value)); pieces=cell(size(s));
special={'\','&','%','$','#','_','{','}','~','^'};
replace={'\textbackslash{}','\&','\%','\$','\#','\_', ...
    '\{','\}','\textasciitilde{}','\textasciicircum{}'};
for j=1:numel(s)
    k=find(strcmp(special,s(j)),1);
    if isempty(k), pieces{j}=s(j); else, pieces{j}=replace{k}; end
end
s=[pieces{:}];
end

function export55(out,cfg,M51,M52,M54,T)
folder=fullfile(fileparts(out),'Code55_Overleaf_Figures');
if isfolder(thesis_drive_root()), folder=fullfile(thesis_drive_root(),'Code55_Overleaf_Figures'); end
if ~isfolder(folder), mkdir(folder); end
names=cell(5,1);
for j=1:5, names{j}=sprintf('kolmogorov_flow_55_consolidated__figure_%02d.pdf',j); end
Q=[oneRow(T,T.source_code==44 & T.model=="Shared scalar NN"); ...
    oneRow(T,T.source_code==44 & T.model=="Independent scalar NNs"); ...
    oneRow(T,T.source_code==44 & T.model=="Scalar NN plus block correction"); ...
    oneRow(T,T.source_code==47 & T.window_pairs==200); ...
    oneRow(T,T.source_code==54 & T.model=="Operator only NN"); ...
    oneRow(T,T.source_code==54 & T.model=="Operator + flow NN")];
Y=[(Q.rolling_spectrum_RMSE./Q.rolling_baseline_spectrum_RMSE)'; ...
    (Q.autonomous_spectrum_RMSE./Q.autonomous_baseline_spectrum_RMSE)';ones(1,6)];
pdfChart55(fullfile(folder,names{1}),1:6,Y, ...
    {'Shared','Independent','Coupled','Ridge','Rec operator','Rec joint'}, ...
    {'Rolling one-step','Autonomous 20','Own baseline'}, ...
    'Window 200: fixed-setting temporal predictors','Predictor', ...
    'Spectral RMSE / corresponding baseline',[true true false]);
F=M52.forecast_table; B=M52.benchmark_table;
ordinary=oneRow(F,F.beta==0); hard=oneRow(F,isinf(F.beta));
soft=M52.selected_table; L=M54.final_budget_table;
op=oneRow(L,L.training_id==1); joint=oneRow(L,L.training_id==2);
Y=[[ordinary.standard_Q,hard.standard_Q,soft.standard_Q,op.standard_Q,joint.standard_Q]; ...
    repmat(B.strong_existing_baseline_Q,1,5);repmat(B.field_error_goal,1,5)];
pdfChart55(fullfile(folder,names{2}),1:5,Y, ...
    {'Ordinary','Exact','Soft','Rec operator','Rec joint'}, ...
    {'Field error','Persistence','Original field goal'}, ...
    'Frozen fits and budget-80 NNs: validation','Model or imported setting', ...
    '20-step standard full-field error',[true false false]);
K=M54.candidate_table;
Y=[K.standard_Q(K.training_id==1)';K.standard_Q(K.training_id==2)'; ...
    repmat(B.strong_existing_baseline_Q,1,numel(M54.cfg.budgets))];
labels=arrayfun(@num2str,M54.cfg.budgets,'UniformOutput',false);
pdfChart55(fullfile(folder,names{3}),M54.cfg.budgets,Y,labels, ...
    {'Operator only','Operator + flow','Persistence'}, ...
    'Matched losses: five-seed validation means','Update budget', ...
    '20-step standard full-field error',[true true false]);
R=M51.forecast_table;
r20=sortrows(R(R.window_pairs==20,:),'alpha');
r50=sortrows(R(R.window_pairs==50,:),'alpha');
assert(isequal(r20.alpha,r50.alpha));
labels=arrayfun(@(x)sprintf('%.0e',x),r20.alpha','UniformOutput',false); labels{1}='0';
Y=[r20.standard_Q';r50.standard_Q';repmat(B.strong_existing_baseline_Q,1,height(r20))];
pdfChart55(fullfile(folder,names{4}),1:height(r20),Y,labels, ...
    {'Window 20','Window 50','Persistence'}, ...
    'Regularized piDMD fits: validation','Regularization alpha (categories)', ...
    '20-step standard full-field error',[true true false]);
O=M52.origin_table;
selected=sortrows(O(O.beta==soft.beta,:),'origin_snapshot');
exact=sortrows(O(isinf(O.beta),:),'origin_snapshot');
assert(isequal(selected.origin_snapshot,exact.origin_snapshot));
Y=[selected.standard_Q';exact.standard_Q';selected.persistence_Q'];
labels=arrayfun(@num2str,cfg.origins,'UniformOutput',false);
pdfChart55(fullfile(folder,names{5}),cfg.origins,Y,labels, ...
    {'Selected soft shift','Exact piDMD','Persistence'}, ...
    'Soft and exact structure: each validation origin','Origin snapshot', ...
    '20-step standard full-field error',[true true true]);
tables={'field_summary_table.tex','matched_loss_table.tex'};
for j=1:numel(tables), copyfile(fullfile(out,tables{j}),fullfile(folder,tables{j})); end
zip_file=fullfile(folder,'overleaf_plots_55.zip'); zip(zip_file,[names;tables(:)],folder);
report=table((1:5)',names,true(5,1), ...
    'VariableNames',{'figure_index','filename','success'});
writetable(report,fullfile(folder,'plot_export_log.csv'));
fprintf('Saved five custom vector PDFs and two TeX tables: %s\n',zip_file);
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
function pdfChart55(path,x,Y,ticklabels,legends,title_text,xlabel_text,ylabel_text,markers)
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
c=[c,pdfText55(W/2,423,title_text,15,'center',false)];
for value=0:step:top
    py=bottom+value/top*height;
    c=[c,sprintf('0.88 0.88 0.88 RG 0.5 w [] 0 d %.3f %.3f m %.3f %.3f l S\n', ...
        L,py,L+width,py),pdfText55(L-10,py-3,sprintf('%.3g',value),10,'right',false)]; %#ok<AGROW>
end
c=[c,sprintf('0 0 0 RG 0.8 w [] 0 d %g %g %g %g re S\n',L,bottom,width,height)];
for k=1:numel(x)
    c=[c,sprintf('%.3f %g m %.3f %g l S\n',px(k),bottom,px(k),bottom-4), ...
        pdfText55(px(k),bottom-20,ticklabels{k},10,'center',false)]; %#ok<AGROW>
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
                    c=[c,pdfText55(px(k),py+9,sprintf('%.5g',Y(series,k)), ...
                        9,'center',false)]; %#ok<AGROW>
                end
            end
        end
    end
end
c=[c,pdfText55(L+width/2,42,xlabel_text,11,'center',false), ...
    pdfText55(24,bottom+height/2,ylabel_text,11,'center',true)];
for series=1:numel(legends)
    lx=L+(series-1)*width/numel(legends);
    color=colors(mod(series-1,size(colors,1))+1,:);
    c=[c,sprintf('%.3f %.3f %.3f RG 1.6 w %s %.3f 18 m %.3f 18 l S\n', ...
        color(1),color(2),color(3), ...
        styles{mod(series-1,numel(styles))+1},lx,lx+23), ...
        pdfText55(lx+29,15,legends{series},9,'left',false)]; %#ok<AGROW>
end
writePdf55(path,c,W,H);
fprintf('Saved %s\n',path);
end
function command=pdfText55(x,y,value,size,align,rotate)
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
function writePdf55(path,content,W,H)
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
