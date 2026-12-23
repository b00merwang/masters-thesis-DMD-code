% Code 14: feedback DMD baseline for the irrational-frequency flow.
% Fitting and validation only; nothing is trained or selected.
%
% Oakley's research report proposes "feedback DMD": predict one step with
% DMD fitted on the latest window, append the prediction, refit, repeat.
% Here the same idea runs in the fixed fitting-only POD coordinates with the
% Code 2 window of five snapshot pairs. At step h the operator is the
% least-squares fit Y/X to the latest five pairs, which contain observed
% states up to the origin and predicted states after it. Step 1 therefore
% equals frozen sliding-window DMD. The operator used at step h is scored
% against the reference operator for that step, as in Codes 9 and 12.
% No future observation, analytical frequency or time value is used.
% When predicted states make a window nearly rank deficient, the 2-by-2 fit
% is not unique: field forecasts are unaffected, but operator and spectral
% errors then depend on the least-squares solver. The largest window
% condition number per origin is reported for this reason.
clc;
here = fileparts(mfilename('fullpath'));
source = locate14('kinematic_irrational_long_02_dmd_results.mat',here);
code9_file = locate14('kinematic_irrational_long_09_full_validation_results.mat',here);
assert(~isempty(source) && ~isempty(code9_file),'Put this script beside the saved Code 2 and 9 results.');
source_info = dir(source);
S = readMat14(source,'A_train','B','Q','spatial_modes','t','w','n_fitting_operators', ...
    'last_train_snapshot','validation_origins');
N = readMat14(code9_file,'origins','steps','frozen_metrics','persistence_errors','diagnostic_errors');

A = S.A_train; B = S.B(:,1:S.last_train_snapshot); Q = S.Q(:,1:S.last_train_snapshot);
P = S.spatial_modes; t = S.t(1:S.last_train_snapshot); w = S.w;
cfg.version = 1; cfg.window_pairs = w;
cfg.origins = S.validation_origins(:); cfg.steps = S.last_train_snapshot-cfg.origins;
cfg.report_horizons = [1 5 10 20];
cfg.test_evaluated = false; cfg.training_performed = false;
assert(w == 5 && isequal(cfg.steps,[42;32;21]) && isequal(cfg.origins,N.origins(:)));
out = fullfile(fileparts(source),'feedback_14'); if ~isfolder(out), mkdir(out); end
no = numel(cfg.origins);

% Window operators recomputed from observed states must reproduce Code 2.
window_check = 0;
for k = [1 100 434 476]
    window_check = max(window_check,norm(windowOperator14(B,k,w)-A(:,k))/norm(A(:,k)));
end

feedback_A = cell(no,1); feedback_B = cell(no,1); rows = zeros(no,6); max_condition = zeros(no,1);
reference_A = cell(no,1); reference_Q = cell(no,1); frozen_A = cell(no,1);
for q = 1:no
    o = cfg.origins(q); H = cfg.steps(q); index = o-w;
    [F,b,c] = feedback14(B(:,1:o),w,H); max_condition(q) = max(c);
    feedback_A{q} = F; feedback_B{q} = b;
    reference_A{q} = A(:,index+1:index+H); reference_Q{q} = Q(:,o+1:o+H);
    frozen_A{q} = repmat(A(:,index),1,H);
    m = metrics14(F,b,reference_A{q},reference_Q{q},P);
    fz = metrics14(frozen_A{q},advance14(frozen_A{q},B(:,o)),reference_A{q},reference_Q{q},P);
    rows(q,:) = [t(o) H m fz(3)];
end
origin_table = array2table(rows,'VariableNames',{'start_time','steps','operator_RMSE', ...
    'spectrum_RMSE','relative_field_error','frozen_field_error'});
origin_table.persistence_field_error = N.persistence_errors(:);
origin_table.actual_operator_field_error = N.diagnostic_errors(:);
origin_table.max_window_condition = max_condition;

comparison_table = table(["Feedback DMD";"Frozen sliding-window DMD";"Field persistence"; ...
    "Actual future operators (diagnostic)"], ...
    [mean(rows(:,3));mean(N.frozen_metrics(:,1));NaN;0], ...
    [mean(rows(:,4));mean(N.frozen_metrics(:,2));NaN;0], ...
    [mean(rows(:,5));mean(N.frozen_metrics(:,3));mean(N.persistence_errors);mean(N.diagnostic_errors)], ...
    'VariableNames',{'method','operator_RMSE','spectrum_RMSE','relative_field_error'});

hz = cfg.report_horizons; hrows = zeros(2*numel(hz),4); hnames = strings(2*numel(hz),1); r = 0;
sets = {feedback_A,frozen_A}; names = ["Feedback DMD","Frozen sliding-window DMD"];
for k = 1:2
    for h = hz
        r = r+1; v = zeros(1,3);
        for q = 1:no
            F = sets{k}{q}(:,1:h);
            v = v+metrics14(F,advance14(F,B(:,cfg.origins(q))),reference_A{q}(:,1:h), ...
                reference_Q{q}(:,1:h),P)/no;
        end
        hrows(r,:) = [h v]; hnames(r) = names(k);
    end
end
horizon_table = table(hnames,hrows(:,1),hrows(:,2),hrows(:,3),hrows(:,4),'VariableNames', ...
    {'method','steps','operator_RMSE','spectrum_RMSE','relative_field_error'});

% Verification: step 1 equals frozen DMD; future observations do not enter.
first_step = 0; future = 0;
for q = 1:no
    o = cfg.origins(q); H = cfg.steps(q);
    first_step = max(first_step,norm(feedback_A{q}(:,1)-A(:,o-w)));
    altered = B; altered(:,o+1:end) = altered(:,o+1:end)+123;
    [F2,~,~] = feedback14(altered(:,1:o),w,H);
    future = max(future,norm(F2-feedback_A{q},'fro'));
end
frozen_difference = max(abs(rows(:,6)-N.frozen_metrics(:,3)));
verification_table = table(window_check,first_step,future,frozen_difference, ...
    'VariableNames',{'window_operator_reproduction','first_step_vs_frozen', ...
    'future_input_difference','code9_frozen_field_difference'});
assert(window_check < 1e-10 && first_step < 1e-12 && future == 0 && frozen_difference < 1e-10);
info = dir(source); assert(isequal([info.bytes info.datenum],[source_info.bytes source_info.datenum]));

result_file = fullfile(out,'kinematic_irrational_long_14_feedback_dmd_results.mat');
save(result_file,'cfg','source','source_info','feedback_A','feedback_B','origin_table', ...
    'comparison_table','horizon_table','verification_table','-v7');
for name = {'origin_table','comparison_table','horizon_table','verification_table'}
    writetable(eval(name{1}),fullfile(out,[name{1} '.csv']));
end
disp(origin_table); disp(comparison_table); disp(horizon_table); disp(verification_table);
fprintf('Saved %s\nValidation origins only; no test data scored.\n',result_file);

function [F,b,c] = feedback14(Bobs,w,H)
% Bobs holds observed states up to the origin; predictions are appended.
states = Bobs; F = zeros(4,H); b = zeros(2,H); c = zeros(1,H);
for h = 1:H
    n = size(states,2);
    X = states(:,n-w:n-1); Y = states(:,n-w+1:n);
    c(h) = cond(X); Ak = Y/X; F(:,h) = Ak(:);
    states(:,n+1) = Ak*states(:,n); b(:,h) = states(:,n+1);
end
end

function a = windowOperator14(B,k,w)
X = B(:,k:k+w-1); Y = B(:,k+1:k+w); Ak = Y/X; a = Ak(:);
end

function b = advance14(F,b0)
b = zeros(2,size(F,2)); s = b0;
for k = 1:size(F,2), s = reshape(F(:,k),2,2)*s; b(:,k) = s; end
end

function m = metrics14(F,b,R,QR,P)
m = [sqrt(mean((F-R).^2,'all')) spectrum14(F,R) norm(P*b-QR,'fro')/norm(QR,'fro')];
end

function value = spectrum14(F,R)
total = 0;
for h = 1:size(R,2)
    a = eig(reshape(F(:,h),2,2)); c = eig(reshape(R(:,h),2,2));
    total = total+min(sum(abs(a-c).^2),sum(abs(a-flipud(c)).^2));
end
value = sqrt(total/(2*size(R,2)));
end

function S = readMat14(file,varargin)
temporary = [tempname '.mat']; [ok,message] = copyfile(file,temporary); assert(ok,message);
cleanup = onCleanup(@() delete(temporary)); S = load(temporary,varargin{:});
end

function path = locate14(name,folder)
candidates = {fullfile(folder,name),fullfile(pwd,name), ...
    fullfile(thesis_drive_root(),'kinematic_irrational_long',name)};
path = '';
for k = 1:numel(candidates)
    if isfile(candidates{k}), path = candidates{k}; return; end
end
end
