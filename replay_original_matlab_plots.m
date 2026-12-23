function output_folder = replay_original_matlab_plots(root_folder, experiment_filter)
% Replay the original experiment plots from saved MATLAB results.
%
% output_folder = replay_original_matlab_plots('/MATLAB Drive');
% output_folder = replay_original_matlab_plots('/MATLAB Drive','kolmogorov_flow');
%
% Uses plotting sections from b00merwang/masters-thesis-DMD at commit
% fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb.
% Original scripts are not executed or modified. No networks are trained,
% evaluated, or selected; no BIN files are read and no DMD fits are repeated.
% Restores plotting aliases from saved tables/arrays. A few original plots
% also require eig(), norms, or propagation of already-saved operators.
%
% Each experiment's figures are saved as native FIG, PDF, and PNG. Figures
% are closed after export to avoid leaving more than 100 windows open.
% The first exported FIG is reopened in MATLAB at the end.
%
% 53 scripts have explicit result-file saves. The other 15 need separately
% retained full workspaces named <original_script_name>_workspace.mat.
% Missing files are listed in recovery_report.csv; no experiment is rerun.
%
% MATLAB with exportgraphics is required. No Deep Learning Toolbox calls
% are made, although saved objects may require their original MATLAB release.
%
% This replay utility was source-checked but has not been run in MATLAB.
% Keep recovery_report.csv if a saved-file version differs from the code.

if nargin < 1 || isempty(root_folder)
    root_folder = pwd;
end
if nargin < 2
    experiment_filter = '';
end
root_folder = char(root_folder);
experiment_filter = char(experiment_filter);
assert(isfolder(root_folder),'The results folder does not exist: %s',root_folder);

catalog = pb_catalog();
selected = contains(string(catalog(:,1)),string(experiment_filter));
catalog = catalog(selected,:);
assert(~isempty(catalog),'No experiment names match the filter.');

pbFiles = dir(fullfile(root_folder,'**','*.mat'));
output_folder = fullfile(root_folder, ...
    ['matlab_figure_bank_',datestr(now,'yyyymmdd_HHMMSS_FFF')]);
mkdir(output_folder);

n = size(catalog,1);
report = table(string(catalog(:,1)),string(catalog(:,2)), ...
    strings(n,1),zeros(n,1),strings(n,1), ...
    'VariableNames',{'script','expected_results','status','figures_saved','detail'});
manifest_rows = cell(0,7);
first_figure_file = '';
graphics_stopped = false;

fprintf('Replaying plotting sections for %d scripts.\n',n);
fprintf('Original experiment files will not be run.\n');

for pbJob = 1:n
    pbId = catalog{pbJob,1};
    pbExpected = catalog{pbJob,4};
    fprintf('[%d/%d] %s\n',pbJob,n,pbId);
    pbBefore = findall(groot,'Type','figure');
    try
        pb_resolve(pbFiles,catalog{pbJob,2});
        feval(catalog{pbJob,3},pbFiles);
        pbFigures = pb_new_figures(pbBefore);
        assert(~isempty(pbFigures),'Plot replay produced no figures.');
        pbNumbers = arrayfun(@(f) double(f.Number),pbFigures);
        [~,pbOrder] = sort(pbNumbers);
        pbFigures = pbFigures(pbOrder);
        pbExperimentFolder = fullfile(output_folder,pbId);
        mkdir(pbExperimentFolder);

        for pbFigure = 1:numel(pbFigures)
            pbF = pbFigures(pbFigure);
            pbStem = sprintf('%s__figure_%02d',pbId,pbFigure);
            pbFig = fullfile(pbExperimentFolder,[pbStem,'.fig']);
            pbPDF = fullfile(pbExperimentFolder,[pbStem,'.pdf']);
            pbPNG = fullfile(pbExperimentFolder,[pbStem,'.png']);
            pbTitles = pb_titles(pbF);
            % Save the native MATLAB figure before rendering export formats.
            savefig(pbF,pbFig);
            if isempty(first_figure_file)
                first_figure_file = pbFig;
            end
            pbExportStatus = "complete";
            pbExportDetail = "";
            try
                set(pbF,'Visible','on');
                drawnow;
                exportgraphics(pbF,pbPDF,'ContentType','vector');
                exportgraphics(pbF,pbPNG,'Resolution',300);
            catch pbExportError
                pbExportStatus = "native FIG saved; export incomplete";
                pbExportDetail = string(pbExportError.message);
                if contains(pbExportError.identifier,'timeoutDuringDrawnow') ...
                        || contains(lower(pbExportError.message),'graphics timeout')
                    graphics_stopped = true;
                end
            end
            manifest_rows(end+1,:) = {pbId,catalog{pbJob,5},pbFigure, ...
                pbTitles,pbFig,pbPDF,pbPNG}; %#ok<AGROW>
            report.figures_saved(pbJob) = report.figures_saved(pbJob)+1;
            if pbExportStatus ~= "complete"
                report.detail(pbJob) = report.detail(pbJob)+" "+pbExportDetail;
                report.status(pbJob) = pbExportStatus;
            end
            close(pbF);
            if graphics_stopped
                break
            end
        end

        if report.status(pbJob) == ""
            if report.figures_saved(pbJob) == pbExpected
                report.status(pbJob) = "complete";
            else
                report.status(pbJob) = "partial";
                report.detail(pbJob) = sprintf( ...
                    '%d of %d original figure definitions recovered. Some test plots were conditional on retained test results.', ...
                    report.figures_saved(pbJob),pbExpected);
            end
        end
    catch pbError
        if strcmp(pbError.identifier,'FigureReplay:MissingResults')
            report.status(pbJob) = "missing saved results";
        elseif strcmp(pbError.identifier,'FigureReplay:AmbiguousResults')
            report.status(pbJob) = "multiple result copies";
        else
            report.status(pbJob) = "replay needs attention";
        end
        report.detail(pbJob) = string(pbError.message);
        fprintf('  %s\n',pbError.message);
        if contains(pbError.identifier,'timeoutDuringDrawnow') ...
                || contains(lower(pbError.message),'graphics timeout')
            graphics_stopped = true;
        end
    end

    pbLeft = pb_new_figures(pbBefore);
    if ~isempty(pbLeft)
        close(pbLeft);
    end
    writetable(report,fullfile(output_folder,'recovery_report.csv'));
    if graphics_stopped
        report.status(pbJob+1:end) = "not attempted after graphics timeout";
        fprintf('Graphics client timed out. Native FIG files already saved are retained.\n');
        break
    end
end

manifest = cell2table(manifest_rows,'VariableNames', ...
    {'script','original_source','figure_in_script','titles','fig_file','pdf_file','png_file'});
writetable(manifest,fullfile(output_folder,'figure_manifest.csv'));
writetable(report,fullfile(output_folder,'recovery_report.csv'));
save(fullfile(output_folder,'figure_manifest.mat'),'manifest','report');

pbWrite = fopen(fullfile(output_folder,'READ_ME.txt'),'w');
if pbWrite >= 0
    fprintf(pbWrite,'Original MATLAB figure bank\n\n');
    fprintf(pbWrite,'Source commit: fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb\n');
    fprintf(pbWrite,'Figures use original plotting sections and saved results.\n');
    fprintf(pbWrite,'No training, model evaluation, selection, BIN loading, or DMD fitting was run.\n');
    fprintf(pbWrite,'A few plots restore display quantities from retained arrays.\n\n');
    fprintf(pbWrite,'figure_manifest.csv maps each figure to its original script.\n');
    fprintf(pbWrite,'recovery_report.csv lists missing results or replay problems.\n');
    fprintf(pbWrite,'Native FIG files contain the MATLAB figures and can be opened in MATLAB.\n');
    fprintf(pbWrite,'PNG and PDF are exported copies of those figures.\n');
    fprintf(pbWrite,'No thesis figures have been selected or discarded.\n');
    fclose(pbWrite);
end

try
    [pbParent,pbFolderName] = fileparts(output_folder);
    zip([output_folder,'.zip'],pbFolderName,pbParent);
    fprintf('ZIP: %s.zip\n',output_folder);
catch pbZipError
    fprintf('Figures are saved; ZIP creation did not finish: %s\n',pbZipError.message);
end

fprintf('\nSaved %d native MATLAB figures.\n',height(manifest));
fprintf('Folder: %s\n',output_folder);
fprintf('Check recovery_report.csv for anything that could not be recovered.\n');
disp(report(:,{'script','status','figures_saved'}));

if ~isempty(first_figure_file) && ~graphics_stopped
    openfig(first_figure_file,'new','visible');
end
end

function pbPath = pb_resolve(pbFiles,pbRequested)
pbRequested = strrep(char(pbRequested),'\','/');
[~,pbName,pbExtension] = fileparts(pbRequested);
pbBaseName = [pbName,pbExtension];
pbCandidates = find(strcmp({pbFiles.name},pbBaseName));
if isempty(pbCandidates)
    error('FigureReplay:MissingResults', ...
        'Missing %s. This experiment will not be rerun.',pbRequested);
end
pbPaths = arrayfun(@(d) fullfile(d.folder,d.name), ...
    pbFiles(pbCandidates),'UniformOutput',false);
pbNormalized = strrep(string(pbPaths),'\','/');
pbExact = endsWith(pbNormalized,"/"+string(pbRequested));
if sum(pbExact) == 1
    pbPath = pbPaths{find(pbExact,1)};
elseif numel(pbCandidates) == 1
    pbPath = pbPaths{1};
else
    error('FigureReplay:AmbiguousResults', ...
        'Multiple copies of %s were found. Run with a narrower results root so the record is unambiguous.',pbRequested);
end
end

function pbS = pb_read(pbFiles,pbRequested,pbVariables)
pbPath = pb_resolve(pbFiles,pbRequested);
pbMetadata = whos('-file',pbPath);
pbMissing = setdiff(pbVariables,{pbMetadata.name});
if ~isempty(pbMissing)
    error('FigureReplay:MissingVariables','%s lacks saved variables: %s', ...
        pbRequested,strjoin(pbMissing,', '));
end
pbS = load(pbPath,pbVariables{:});
end

function pbFigures = pb_new_figures(pbBefore)
pbAll = findall(groot,'Type','figure');
pbFigures = pbAll(~ismember(pbAll,pbBefore));
end

function pbText = pb_titles(pbFigure)
pbAxes = findall(pbFigure,'Type','axes');
pbParts = strings(0,1);
for pbK = 1:numel(pbAxes)
    pbValue = string(pbAxes(pbK).Title.String);
    if ~isempty(pbValue) && any(strlength(pbValue)>0)
        pbParts(end+1) = strjoin(pbValue(:)'," "); %#ok<AGROW>
    end
end
pbText = strjoin(pbParts," | ");
end

function catalog = pb_catalog()
catalog = {
'kinematic_flow_01_svd','kinematic_flow_01_svd_workspace.mat',@pb_plot_001,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kinematic_flow/kinematic_flow_01_svd.m';
'kinematic_flow_02_dmd','kinematic_flow_02_dmd_workspace.mat',@pb_plot_002,3,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kinematic_flow/kinematic_flow_02_dmd.m';
'kinematic_flow_03_windows','kinematic_flow_03_windows_workspace.mat',@pb_plot_003,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kinematic_flow/kinematic_flow_03_windows.m';
'kinematic_flow_04_nn_windows','kinematic_flow_04_nn_windows_results.mat',@pb_plot_004,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kinematic_flow/kinematic_flow_04_nn_windows.m';
'kinematic_flow_05_flow_loss','kinematic_flow_05_flow_loss_results.mat',@pb_plot_005,3,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kinematic_flow/kinematic_flow_05_flow_loss.m';
'kinematic_flow_06_nn_diagnostic','kinematic_flow_06_nn_diagnostic/diagnostic_results.mat',@pb_plot_006,4,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kinematic_flow/kinematic_flow_06_nn_diagnostic.m';
'kinematic_flow_07_direct_nn','kinematic_flow_07_direct_nn_results.mat',@pb_plot_007,3,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kinematic_flow/kinematic_flow_07_direct_nn.m';
'kinematic_flow_08_gradual_nn','kinematic_flow_08_gradual_nn_results.mat',@pb_plot_008,3,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kinematic_flow/kinematic_flow_08_gradual_nn.m';
'kinematic_flow_09_horizon_phase','kinematic_flow_09_horizon_phase/horizon_check_results.mat',@pb_plot_009,3,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kinematic_flow/kinematic_flow_09_horizon_phase.m';
'kinematic_flow_10_capacity','kinematic_flow_10_capacity_results.mat',@pb_plot_010,3,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kinematic_flow/kinematic_flow_10_capacity.m';
'kinematic_flow_11_final_evaluation','kinematic_flow_11_final_evaluation/final_results.mat',@pb_plot_011,4,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kinematic_flow/kinematic_flow_11_final_evaluation.m';
'kinematic_irrational_long_01_svd','kinematic_irrational_long_01_svd_results.mat',@pb_plot_012,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kinematic_irrational_long/kinematic_irrational_long_01_svd.m';
'kinematic_irrational_long_02_dmd','kinematic_irrational_long_02_dmd_results.mat',@pb_plot_013,3,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kinematic_irrational_long/kinematic_irrational_long_02_dmd.m';
'kinematic_irrational_long_03_nn','kinematic_irrational_long_03_nn_results.mat',@pb_plot_014,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kinematic_irrational_long/kinematic_irrational_long_03_nn.m';
'kinematic_irrational_long_04_test','kinematic_irrational_long_04_test_results.mat',@pb_plot_015,3,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kinematic_irrational_long/kinematic_irrational_long_04_test.m';
'kinematic_irrational_long_05_one_step','kinematic_irrational_long_05_one_step_results.mat',@pb_plot_016,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kinematic_irrational_long/kinematic_irrational_long_05_one_step.m';
'kinematic_irrational_long_06_flow_loss','kinematic_irrational_long_06_flow_loss_results.mat',@pb_plot_017,3,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kinematic_irrational_long/kinematic_irrational_long_06_flow_loss.m';
'kinematic_irrational_long_07_recursive_validation','kinematic_irrational_long_07_recursive_validation_results.mat',@pb_plot_018,3,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kinematic_irrational_long/kinematic_irrational_long_07_recursive_validation.m';
'kinematic_irrational_long_08_recursive_training','kinematic_irrational_long_08_recursive_training_results.mat',@pb_plot_019,3,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kinematic_irrational_long/kinematic_irrational_long_08_recursive_training.m';
'kinematic_irrational_long_09_full_validation','kinematic_irrational_long_09_full_validation_results.mat',@pb_plot_020,3,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kinematic_irrational_long/kinematic_irrational_long_09_full_validation.m';
'kinematic_irrational_long_10_fresh_test','kinematic_irrational_long_10_fresh_test_results.mat',@pb_plot_021,3,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kinematic_irrational_long/kinematic_irrational_long_10_fresh_test.m';
'kinematic_irrational_01_svd','kinematic_irrational_01_svd_results.mat',@pb_plot_022,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kinematic_irrational/kinematic_irrational_01_svd.m';
'kinematic_irrational_02_dmd','kinematic_irrational_02_dmd_results.mat',@pb_plot_023,3,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kinematic_irrational/kinematic_irrational_02_dmd.m';
'kinematic_irrational_03_nn','kinematic_irrational_03_nn_results.mat',@pb_plot_024,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kinematic_irrational/kinematic_irrational_03_nn.m';
'kinematic_irrational_04_diagnostic','kinematic_irrational_04_diagnostic_results.mat',@pb_plot_025,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kinematic_irrational/kinematic_irrational_04_diagnostic.m';
'kinematic_irrational_05_history_futures','kinematic_irrational_05_history_futures_results.mat',@pb_plot_026,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kinematic_irrational/kinematic_irrational_05_history_futures.m';
'kolmogorov_flow_01_svd','kolmogorov_flow_01_svd_results.mat',@pb_plot_027,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kolmogorov_flow/kolmogorov_flow_01_svd.m';
'kolmogorov_flow_02_rank_comparison','kolmogorov_flow_02_rank_comparison_results.mat',@pb_plot_028,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kolmogorov_flow/kolmogorov_flow_02_rank_comparison.m';
'kolmogorov_flow_03_window_comparison','kolmogorov_flow_03_window_comparison_results.mat',@pb_plot_029,3,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kolmogorov_flow/kolmogorov_flow_03_window_comparison.m';
'kolmogorov_flow_04_nn','kolmogorov_flow_04_nn_results.mat',@pb_plot_030,3,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kolmogorov_flow/kolmogorov_flow_04_nn.m';
'kolmogorov_flow_05_nn_diagnostic','kolmogorov_flow_05_nn_diagnostic_results.mat',@pb_plot_031,3,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kolmogorov_flow/kolmogorov_flow_05_nn_diagnostic.m';
'kolmogorov_flow_06_operator_only','kolmogorov_flow_06_operator_only_results.mat',@pb_plot_032,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kolmogorov_flow/kolmogorov_flow_06_operator_only.m';
'kolmogorov_flow_07_operator_svd','kolmogorov_flow_07_operator_svd_results.mat',@pb_plot_033,3,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kolmogorov_flow/kolmogorov_flow_07_operator_svd.m';
'kolmogorov_flow_08_change_svd','kolmogorov_flow_08_change_svd_results.mat',@pb_plot_034,3,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kolmogorov_flow/kolmogorov_flow_08_change_svd.m';
'kolmogorov_flow_09_full_spectrum','kolmogorov_flow_09_full_spectrum_results.mat',@pb_plot_035,3,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kolmogorov_flow/kolmogorov_flow_09_full_spectrum.m';
'kolmogorov_flow_10_coverage','kolmogorov_flow_10_coverage_results.mat',@pb_plot_036,4,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kolmogorov_flow/kolmogorov_flow_10_coverage.m';
'kolmogorov_flow_11_recent_basis','kolmogorov_flow_11_recent_basis_results.mat',@pb_plot_037,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kolmogorov_flow/kolmogorov_flow_11_recent_basis.m';
'kolmogorov_flow_12_residual_preservation','kolmogorov_flow_12_residual_preservation_results.mat',@pb_plot_038,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kolmogorov_flow/kolmogorov_flow_12_residual_preservation.m';
'kolmogorov_flow_13_nn_comparison','kolmogorov_flow_13_nn_comparison_results.mat',@pb_plot_039,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kolmogorov_flow/kolmogorov_flow_13_nn_comparison.m';
'kolmogorov_flow_14_shared_nn','kolmogorov_flow_14_shared_nn_results.mat',@pb_plot_040,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kolmogorov_flow/kolmogorov_flow_14_shared_nn.m';
'kolmogorov_flow_15_shared_rollout','kolmogorov_flow_15_shared_rollout_results.mat',@pb_plot_041,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kolmogorov_flow/kolmogorov_flow_15_shared_rollout.m';
'kolmogorov_flow_16_test','kolmogorov_flow_16_test_results.mat',@pb_plot_042,3,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kolmogorov_flow/kolmogorov_flow_16_test.m';
'kolmogorov_flow_17_damped_validation','kolmogorov_flow_17_damped_validation_results.mat',@pb_plot_043,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kolmogorov_flow/kolmogorov_flow_17_damped_validation.m';
'kolmogorov_flow_18_spectral_moments','kolmogorov_flow_18_spectral_moments_results.mat',@pb_plot_044,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kolmogorov_flow/kolmogorov_flow_18_spectral_moments.m';
'kolmogorov_flow_19_training_horizon','kolmogorov_flow_19_training_horizon_results.mat',@pb_plot_045,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kolmogorov_flow/kolmogorov_flow_19_training_horizon.m';
'kolmogorov_flow_20_fit_validation','kolmogorov_flow_20_fit_validation_results.mat',@pb_plot_046,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kolmogorov_flow/kolmogorov_flow_20_fit_validation.m';
'kolmogorov_flow_21_memorization','kolmogorov_flow_21_memorization_results.mat',@pb_plot_047,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kolmogorov_flow/kolmogorov_flow_21_memorization.m';
'kolmogorov_flow_22_observed_history','kolmogorov_flow_22_observed_history_results.mat',@pb_plot_048,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kolmogorov_flow/kolmogorov_flow_22_observed_history.m';
'kolmogorov_flow_23_width_comparison','kolmogorov_flow_23_width_comparison_results.mat',@pb_plot_049,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kolmogorov_flow/kolmogorov_flow_23_width_comparison.m';
'kolmogorov_flow_24_operator_context','kolmogorov_flow_24_operator_context_results.mat',@pb_plot_050,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kolmogorov_flow/kolmogorov_flow_24_operator_context.m';
'kolmogorov_flow_25_context_rollout','kolmogorov_flow_25_context_rollout_results.mat',@pb_plot_051,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kolmogorov_flow/kolmogorov_flow_25_context_rollout.m';
'kolmogorov_flow_26_joint_matrix','kolmogorov_flow_26_joint_matrix_results.mat',@pb_plot_052,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kolmogorov_flow/kolmogorov_flow_26_joint_matrix.m';
'kolmogorov_flow_27_joint_validation','kolmogorov_flow_27_joint_validation_results.mat',@pb_plot_053,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kolmogorov_flow/kolmogorov_flow_27_joint_validation.m';
'kolmogorov_flow_28_joint_l2','kolmogorov_flow_28_joint_l2_results.mat',@pb_plot_054,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kolmogorov_flow/kolmogorov_flow_28_joint_l2.m';
'kolmogorov_flow_29_consolidated','kolmogorov_flow_29_consolidated/consolidated_results.mat',@pb_plot_055,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/kolmogorov_flow/kolmogorov_flow_29_consolidated.m';
'pulsating_flow_01_svd','pulsating_flow_01_svd_workspace.mat',@pb_plot_056,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/pulsating_flow/pulsating_flow_01_svd.m';
'pulsating_flow_02_dmd','pulsating_flow_02_dmd_workspace.mat',@pb_plot_057,3,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/pulsating_flow/pulsating_flow_02_dmd.m';
'pulsating_flow_03_nn','pulsating_flow_03_nn_workspace.mat',@pb_plot_058,3,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/pulsating_flow/pulsating_flow_03_nn.m';
'pulsating_flow_04_recursive_validation','pulsating_flow_04_recursive_validation_workspace.mat',@pb_plot_059,1,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/pulsating_flow/pulsating_flow_04_recursive_validation.m';
'pulsating_flow_05_multistep_training','pulsating_flow_05_multistep_training_workspace.mat',@pb_plot_060,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/pulsating_flow/pulsating_flow_05_multistep_training.m';
'pulsating_flow_06_robust_nn','pulsating_flow_06_robust_nn_results.mat',@pb_plot_061,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/pulsating_flow/pulsating_flow_06_robust_nn.m';
'scalar_pulse_01_dmd','scalar_pulse_01_dmd_workspace.mat',@pb_plot_062,3,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/scalar_pulse/scalar_pulse_01_dmd.m';
'scalar_pulse_02_nn','scalar_pulse_02_nn_workspace.mat',@pb_plot_063,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/scalar_pulse/scalar_pulse_02_nn.m';
'scalar_pulse_03_seeds','scalar_pulse_03_seeds_workspace.mat',@pb_plot_064,1,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/scalar_pulse/scalar_pulse_03_seeds.m';
'scalar_pulse_04_windows','scalar_pulse_04_windows_workspace.mat',@pb_plot_065,1,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/scalar_pulse/scalar_pulse_04_windows.m';
'scalar_pulse_05_timesteps','scalar_pulse_05_timesteps_workspace.mat',@pb_plot_066,1,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/scalar_pulse/scalar_pulse_05_timesteps.m';
'scalar_pulse_06_signal_forecast','scalar_pulse_06_signal_forecast_workspace.mat',@pb_plot_067,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/scalar_pulse/scalar_pulse_06_signal_forecast.m';
'scalar_pulse_07_w1_signal','scalar_pulse_07_w1_signal_workspace.mat',@pb_plot_068,2,'https://github.com/b00merwang/masters-thesis-DMD/blob/fdf76f74b46558eccfb905dce1bb5b7b0d4ad0cb/scalar_pulse/scalar_pulse_07_w1_signal.m';
};
end

% kinematic_flow/kinematic_flow_01_svd.m
% Original plotting ranges: 86-103.
function pb_plot_001(pbFiles)
pbPath = pb_resolve(pbFiles,'kinematic_flow_01_svd_workspace.mat');
% This early script had no automatic result save; use a retained workspace only.
load(pbPath);
figure
plot(singular_values)
xlabel('Singular value index')
ylabel('Singular value')
title('Kinematic flow: SVD of fitting snapshots')

% Show both velocity components together at t = 0.
n_space = numel(x);
u0 = reshape(Q(1:n_space,1),size(x));
v0 = reshape(Q(n_space+1:end,1),size(y));

figure
quiver(x,y,u0,v0)
axis equal
xlabel('x')
ylabel('y')
title('Kinematic velocity field at t = 0')
end

% kinematic_flow/kinematic_flow_02_dmd.m
% Original plotting ranges: 127-204.
function pb_plot_002(pbFiles)
pbPath = pb_resolve(pbFiles,'kinematic_flow_02_dmd_workspace.mat');
% This early script had no automatic result save; use a retained workspace only.
load(pbPath);
figure

for i = 1:r
    for j = 1:r

        subplot(r,r,(i-1)*r+j)

        plot(t_A,squeeze(Atilde(i,j,:)))
        hold on
        xline(basis_cutoff_time,':')
        xline(training_cutoff_time,'--')
        hold off

        xlabel('Window end time')
        ylabel(sprintf('Atilde(%d,%d)',i,j))

        legend('Reference operators', ...
            'Fitting cutoff','Training cutoff')

    end
end

% Spectrum of the final training-window operator
figure

theta = (0:100)*2*pi/100;

plot(cos(theta),sin(theta),'k--')
hold on
scatter(real(mu),imag(mu),36,'k','o')
hold off

axis equal
grid on
xlabel('Real part')
ylabel('Imaginary part')
title('DMD spectrum: final training window')

% Final velocity fields with shared color limits
color_limit = max(abs([Q_test(:,end); Q_frozen_DMD(:,end)]));

figure

subplot(2,2,1)
imagesc(x(1,:),y(:,1), ...
    reshape(Q_test(1:n_space,end),size(x)))
axis xy
axis equal tight
caxis([-color_limit,color_limit])
colorbar
title('Original u at t = 6')

subplot(2,2,2)
imagesc(x(1,:),y(:,1), ...
    reshape(Q_frozen_DMD(1:n_space,end),size(x)))
axis xy
axis equal tight
caxis([-color_limit,color_limit])
colorbar
title('Frozen DMD u at t = 6')

subplot(2,2,3)
imagesc(x(1,:),y(:,1), ...
    reshape(Q_test(n_space+1:end,end),size(y)))
axis xy
axis equal tight
caxis([-color_limit,color_limit])
colorbar
title('Original v at t = 6')

subplot(2,2,4)
imagesc(x(1,:),y(:,1), ...
    reshape(Q_frozen_DMD(n_space+1:end,end),size(y)))
axis xy
axis equal tight
caxis([-color_limit,color_limit])
colorbar
title('Frozen DMD v at t = 6')
end

% kinematic_flow/kinematic_flow_03_windows.m
% Original plotting ranges: 173-209.
function pb_plot_003(pbFiles)
pbPath = pb_resolve(pbFiles,'kinematic_flow_03_windows_workspace.mat');
% This early script had no automatic result save; use a retained workspace only.
load(pbPath);
figure

subplot(2,1,1)
plot(t_validation,actual_error_curves)
hold on
plot(t_validation,persistence_curve,'k--')
hold off
xlabel('Time')
ylabel('Relative field error at each time')
title('Actual validation operators: diagnostic')
legend('w = 2','w = 5','w = 10','w = 25','Field persistence')

subplot(2,1,2)
plot(t_validation,frozen_error_curves)
hold on
plot(t_validation,persistence_curve,'k--')
hold off
xlabel('Time')
ylabel('Relative field error at each time')
title('Frozen DMD forecasts from the fitting cutoff')
legend('w = 2','w = 5','w = 10','w = 25','Field persistence')

% Conditioning and matrix variation during fitting.
figure

subplot(2,1,1)
semilogy(w_values,results(:,3),'o-')
xlabel('Snapshot pairs per window')
ylabel('Maximum condition number')
title('Conditioning of fitting windows')

subplot(2,1,2)
plot(w_values,results(:,5:6),'o-')
xlabel('Snapshot pairs per window')
ylabel('Frobenius norm')
legend('Maximum operator norm','Maximum change between operators')
title('Size and variation of fitting operators')
end

% kinematic_flow/kinematic_flow_04_nn_windows.m
% Original plotting ranges: 405-447.
function pb_plot_004(pbFiles)
pbPath = pb_resolve(pbFiles,'kinematic_flow_04_nn_windows_results.mat');
pbWanted = {'datasets','validation_seed_table','seeds','w_values','selected_case','A_ensemble','A_test','Q_ensemble','Q_test','field_error_curves','t_test'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
n_seeds = numel(seeds);
n_cases = numel(w_values);
val_field = reshape(validation_seed_table.val_relative_field_error,n_seeds,n_cases);
r = round(sqrt(size(A_test,1)));
data = datasets{selected_case};
pointwise_norm = sqrt(sum(Q_test.^2,1));
Q_persistence = data.Q(:,end)*ones(1,numel(t_test));

figure

subplot(2,1,1)
semilogy(seeds,val_field,'o-')
xlabel('Random seed')
ylabel('Mean validation field error')
legend('w = 2','w = 5')
title('Window comparison uses validation only')

subplot(2,1,2)
semilogy(t_test,field_error_curves)
hold on

semilogy(t_test, ...
    sqrt(sum((Q_ensemble-Q_test).^2,1))./pointwise_norm, ...
    'b','LineWidth',2)

semilogy(t_test, ...
    sqrt(sum((Q_persistence-Q_test).^2,1))./pointwise_norm, ...
    'k--')

hold off
xlabel('Time')
ylabel('Relative test field error')
legend('Seed 1','Seed 2','Seed 3','Seed 4','Seed 5', ...
    'Ensemble','Field persistence')

figure

for i = 1:r
    for j = 1:r

        row = i+(j-1)*r;

        subplot(r,r,(i-1)*r+j)
        plot(t_test,[A_test(row,:);A_ensemble(row,:)]')

        xlabel('Window end time')
        ylabel(sprintf('Atilde(%d,%d)',i,j))
        legend('Reference','NN ensemble')

    end
end
end

% kinematic_flow/kinematic_flow_05_flow_loss.m
% Original plotting ranges: 196-226, 281-290.
function pb_plot_005(pbFiles)
pbPath = pb_resolve(pbFiles,'kinematic_flow_05_flow_loss_results.mat');
pbWanted = {'data','training_logs','validation_seed_table','validation_table','seeds','Q_ensemble','field_error_curves','test'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
n_seeds = numel(seeds);
val_field = reshape(validation_seed_table.relative_field_error,n_seeds,2);
persistence_validation_error = validation_table.mean_seed_error(1);
if exist('test','var') && isfield(test,'Q_test')
    pointwise_norm = max(sqrt(sum(test.Q_test.^2,1)),eps);
    Q_persistence = data.Q(:,end)*ones(1,size(test.Q_test,2));
end

figure
semilogy(seeds,val_field,'o-')
hold on
yline(persistence_validation_error,'k--')
hold off
xlabel('Random seed')
ylabel('Mean validation field error')
legend('Operator-only loss','Operator + field loss','Field persistence')
title('Same fitting data, architecture, and initialization seeds')

figure
for j = 1:n_seeds
    values = training_logs{j};
    subplot(2,1,1)
    semilogy(values.iteration,values.operator_loss)
    hold on
    subplot(2,1,2)
    semilogy(values.iteration,values.field_loss)
    hold on
end
subplot(2,1,1)
hold off
xlabel('Optimizer iteration')
ylabel('Operator training loss')
legend('Seed 1','Seed 2','Seed 3','Seed 4','Seed 5')
subplot(2,1,2)
hold off
xlabel('Optimizer iteration')
ylabel('Relative field training MSE')
legend('Seed 1','Seed 2','Seed 3','Seed 4','Seed 5')


if exist('test','var') && exist('Q_ensemble','var')

figure
semilogy(test.t_test,field_error_curves)
hold on
semilogy(test.t_test,sqrt(sum((Q_ensemble-test.Q_test).^2,1))./pointwise_norm, ...
    'b','LineWidth',2)
semilogy(test.t_test,sqrt(sum((Q_persistence-test.Q_test).^2,1))./pointwise_norm,'k--')
hold off
xlabel('Time')
ylabel('Relative test field error')
legend('Seed 1','Seed 2','Seed 3','Seed 4','Seed 5','Ensemble','Field persistence')
end
end

% kinematic_flow/kinematic_flow_06_nn_diagnostic.m
% Original plotting ranges: 144-216.
function pb_plot_006(pbFiles)
pbPath = pb_resolve(pbFiles,'kinematic_flow_06_nn_diagnostic/diagnostic_results.mat');
pbWanted = {'seeds','diagnostics','baselines','selected_detail_table','focus_seed','focus_origin_snapshot'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
pbS = pb_read(pbFiles,'kinematic_flow_05_flow_loss_results.mat',{'data','stage_steps'});
data = pbS.data;
training_horizon = max(pbS.stage_steps);
n_seeds = numel(seeds);
n_origins = numel(baselines);
focus_j = find(seeds == focus_seed,1);
focus_q = find(data.origins == focus_origin_snapshot,1);
D = diagnostics{focus_j,focus_q};
baseline = baselines{focus_q};
horizon = size(D.A_reference,2);
steps = 1:horizon;
initial_B = data.B(:,focus_origin_snapshot);
Q_observed = pb_plot_006_advanceFlow(D.A_observed,initial_B,data.P);
Q_reset = zeros(size(D.Q_reference));
for h = 1:horizon
    A = reshape(D.A_recursive(:,h),2,2);
    Q_reset(:,h) = data.P*(A*data.B(:,focus_origin_snapshot+h-1));
end
Q_persistence = data.Q(:,focus_origin_snapshot)*ones(1,horizon);
predictions = {D.Q_recursive,Q_observed,Q_reset,baseline.Q_actual,Q_persistence};
method = selected_detail_table.method;
reference_norms = max(sqrt(sum(D.Q_reference.^2,1)),eps);
detail_curves = zeros(horizon,5);
for k = 1:5
    detail_curves(:,k) = (sqrt(sum((predictions{k}-D.Q_reference).^2,1))./reference_norms)';
end

f1 = figure;
seed_labels = "Seed " + string(seeds);
for q = 1:n_origins
    subplot(n_origins,1,q)
    horizon_q = data.last_snapshot-data.origins(q);
    for j = 1:n_seeds
        semilogy(1:horizon_q,max(diagnostics{j,q}.field_error,eps))
        hold on
    end
    semilogy(1:horizon_q,max(baselines{q}.actual_field_error,eps),'k:')
    semilogy(1:horizon_q,max(baselines{q}.persistence_error,eps),'k--')
    xline(training_horizon,':','Training horizon','HandleVisibility','off');
    hold off
    xlabel('Forecast step')
    ylabel('Relative field error')
    title(sprintf('Validation origin: snapshot %d',data.origins(q)))
    if q == 1
        legend([seed_labels;"Actual operators (diagnostic)";"Field persistence"], ...
            'Location','best')
    end
end

% Plot 2: the four matrix entries for the selected seed and origin.
f2 = figure;
entry_names = {'A_{11}','A_{21}','A_{12}','A_{22}'};
for k = 1:4
    subplot(2,2,k)
    plot(steps,[D.A_reference(k,:);D.A_recursive(k,:);D.A_observed(k,:)]')
    xlabel('Forecast step')
    ylabel(entry_names{k})
    title(sprintf('Seed %d, origin snapshot %d',focus_seed,focus_origin_snapshot))
    if k == 1
        legend('Actual DMD','Recursive NN','Observed histories (diagnostic)', ...
            'Location','best')
    end
end

% Plot 3: matrix-product amplification and growth of the forecast state.
f3 = figure;
subplot(2,1,1)
semilogy(steps,max([D.product_gain;baseline.product_gain]',eps))
xlabel('Forecast step')
ylabel('Matrix product 2-norm')
legend('Predicted operators','Actual operators (diagnostic)','Location','best')
subplot(2,1,2)
actual_B = data.B(:,focus_origin_snapshot+1:data.last_snapshot);
state_norms = [sqrt(sum(D.B_recursive.^2,1)); ...
    sqrt(sum(baseline.B_actual.^2,1));sqrt(sum(actual_B.^2,1))]/norm(initial_B);
semilogy(steps,max(state_norms',eps))
xlabel('Forecast step')
ylabel('Coefficient norm / initial norm')
legend('Recursive NN','Actual operators (diagnostic)','Observed flow','Location','best')

% Plot 4: separate operator-history feedback from state-error accumulation.
f4 = figure;
subplot(2,1,1)
operator_errors = [sqrt(mean((D.A_recursive-D.A_reference).^2,1)); ...
    sqrt(mean((D.A_observed-D.A_reference).^2,1))];
semilogy(steps,max(operator_errors',eps))
xline(training_horizon,':','Training horizon','HandleVisibility','off');
xlabel('Forecast step')
ylabel('Operator RMSE across entries')
legend('Recursive NN','Observed histories (diagnostic)','Location','best')
subplot(2,1,2)
semilogy(steps,max(detail_curves,eps))
xline(training_horizon,':','Training horizon','HandleVisibility','off');
xlabel('Forecast step')
ylabel('Relative field error')
legend(method,'Location','best')
end

function [Q_prediction,coefficients,gain] = pb_plot_006_advanceFlow(matrices,initial_B,P)
    horizon = size(matrices,2);
    coefficients = zeros(2,horizon);
    gain = zeros(1,horizon);
    state = initial_B;
    product = eye(2);
    for h = 1:horizon
        A = reshape(matrices(:,h),2,2);
        state = A*state;
        coefficients(:,h) = state;
        product = A*product;
        if all(isfinite(product(:)))
            gain(h) = norm(product,2);
        else
            gain(h) = Inf;
        end
    end
    Q_prediction = P*coefficients;
end

% kinematic_flow/kinematic_flow_07_direct_nn.m
% Original plotting ranges: 195-202, 259-280.
function pb_plot_007(pbFiles)
pbPath = pb_resolve(pbFiles,'kinematic_flow_07_direct_nn_results.mat');
pbWanted = {'data','seeds','validation_seed_table','validation_table','test','A_ensemble','Q_ensemble','field_curves'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
n_seeds = numel(seeds);
val_field = reshape(validation_seed_table.relative_field_error,n_seeds,2);
persistence_error = validation_table.mean_seed_error(1);
if exist('test','var') && isfield(test,'Q_test')
    reference_norms = max(sqrt(sum(test.Q_test.^2,1)),eps);
    Q_persistence = data.Q(:,end)*ones(1,size(test.Q_test,2));
end

figure
semilogy(seeds,val_field,'o-')
hold on
yline(persistence_error,'k--')
hold off
xlabel('Random seed')
ylabel('Mean validation field error')
legend('Previous recursive NN','Direct NN','Field persistence')

if exist('test','var') && exist('Q_ensemble','var')

figure
entry_names = {'A_{11}','A_{21}','A_{12}','A_{22}'};
for k = 1:4
    subplot(2,2,k)
    plot(test.t_test,[test.A_test(k,:);A_ensemble(k,:)]')
    xlabel('Time')
    ylabel(entry_names{k})
    if k == 1
        legend('Actual DMD','Selected NN ensemble')
    end
end

figure
semilogy(test.t_test,max(field_curves,eps))
hold on
semilogy(test.t_test,max(sqrt(sum((Q_ensemble-test.Q_test).^2,1))./reference_norms,eps), ...
    'b','LineWidth',2)
semilogy(test.t_test,max(sqrt(sum((Q_persistence-test.Q_test).^2,1))./reference_norms,eps),'k--')
hold off
xlabel('Time')
ylabel('Relative test field error')
legend('Seed 1','Seed 2','Seed 3','Seed 4','Seed 5','Ensemble','Field persistence')
end
end

% kinematic_flow/kinematic_flow_08_gradual_nn.m
% Original plotting ranges: 256-263, 319-340.
function pb_plot_008(pbFiles)
pbPath = pb_resolve(pbFiles,'kinematic_flow_08_gradual_nn_results.mat');
pbWanted = {'data','seeds','validation_seed_table','validation_table','test','A_ensemble','Q_ensemble','field_curves'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
n_seeds = numel(seeds);
val_field = reshape(validation_seed_table.relative_field_error,n_seeds,2);
persistence_error = validation_table.mean_seed_error(1);
if exist('test','var') && isfield(test,'Q_test')
    reference_norms = max(sqrt(sum(test.Q_test.^2,1)),eps);
    Q_persistence = data.Q(:,end)*ones(1,size(test.Q_test,2));
end

figure
semilogy(seeds,val_field,'o-')
hold on
yline(persistence_error,'k--')
hold off
xlabel('Random seed')
ylabel('Mean validation field error')
legend('Previous direct NN','Gradual direct NN','Field persistence')

if exist('test','var') && exist('Q_ensemble','var')

figure
entry_names = {'A_{11}','A_{21}','A_{12}','A_{22}'};
for k = 1:4
    subplot(2,2,k)
    plot(test.t_test,[test.A_test(k,:);A_ensemble(k,:)]')
    xlabel('Time')
    ylabel(entry_names{k})
    if k == 1
        legend('Actual DMD','Selected NN ensemble')
    end
end

figure
semilogy(test.t_test,max(field_curves,eps))
hold on
semilogy(test.t_test,max(sqrt(sum((Q_ensemble-test.Q_test).^2,1))./reference_norms,eps), ...
    'b','LineWidth',2)
semilogy(test.t_test,max(sqrt(sum((Q_persistence-test.Q_test).^2,1))./reference_norms,eps),'k--')
hold off
xlabel('Time')
ylabel('Relative test field error')
legend('Seed 1','Seed 2','Seed 3','Seed 4','Seed 5','Ensemble','Field persistence')
end
end

% kinematic_flow/kinematic_flow_09_horizon_phase.m
% Original plotting ranges: 178-205.
function pb_plot_009(pbFiles)
pbPath = pb_resolve(pbFiles,'kinematic_flow_09_horizon_phase/horizon_check_results.mat');
pbWanted = {'steps','horizon_table','operator_horizon_table'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
steps = horizon_table.steps;
mean_NN_error = horizon_table.mean_NN_error;
ensemble_error = horizon_table.ensemble_error;
persistence_error = horizon_table.persistence_error;
frozen_DMD_error = horizon_table.frozen_DMD_error;
actual_operator_error = horizon_table.actual_operator_error;
mean_NN_operator_RMSE = operator_horizon_table.mean_NN_operator_RMSE;
ensemble_operator_RMSE = operator_horizon_table.ensemble_operator_RMSE;
frozen_operator_RMSE = operator_horizon_table.frozen_operator_RMSE;
mean_NN_spectrum_RMSE = operator_horizon_table.mean_NN_spectrum_RMSE;
ensemble_spectrum_RMSE = operator_horizon_table.ensemble_spectrum_RMSE;
frozen_spectrum_RMSE = operator_horizon_table.frozen_spectrum_RMSE;

figure
plot(steps,[mean_NN_error,ensemble_error,persistence_error, ...
    frozen_DMD_error,actual_operator_error])
xlabel('Forecast steps')
ylabel('Relative field error')
legend('NN mean','NN ensemble','Field persistence', ...
    'Frozen DMD','Actual operators (diagnostic)')
title('Field forecast error')

% Plot 2: operator forecast errors.
figure
plot(steps,[mean_NN_operator_RMSE,ensemble_operator_RMSE, ...
    frozen_operator_RMSE])
xlabel('Forecast steps')
ylabel('Operator RMSE')
legend('NN mean','NN ensemble','Frozen DMD')
title('Operator forecast error')

% Plot 3: spectrum forecast errors.
figure
plot(steps,[mean_NN_spectrum_RMSE,ensemble_spectrum_RMSE, ...
    frozen_spectrum_RMSE])
xlabel('Forecast steps')
ylabel('Spectrum RMSE')
legend('NN mean','NN ensemble','Frozen DMD')
title('Spectrum forecast error')
end

% kinematic_flow/kinematic_flow_10_capacity.m
% Original plotting ranges: 308-338.
function pb_plot_010(pbFiles)
pbPath = pb_resolve(pbFiles,'kinematic_flow_10_capacity_results.mat');
pbWanted = {'seeds','widths','val_metrics','fit_metrics','validation_table'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
n_seeds = numel(seeds);
n_widths = numel(widths);
fit_loss = reshape(fit_metrics(:,1,:),n_seeds,n_widths);
val_field = reshape(val_metrics(:,3,:),n_seeds,n_widths);
persistence_error = validation_table.mean_seed_error(1);

figure
plot(widths,mean(fit_loss,1),'-o')
xlabel('Hidden units')
ylabel('Mean clean fitting operator loss')
title('Fitting loss versus network width')

% Plot 2: validation errors for individual seeds.
figure
plot(seeds,val_field,'o')
hold on
yline(persistence_error,'k--')
hold off
xlabel('Random seed')
ylabel('Mean validation field error')
legend('Width 16','Width 32','Width 64','Field persistence')
title('Validation error for each seed')

% Plot 3: mean and standard deviation across seeds.
figure
errorbar(widths,mean(val_field,1),std(val_field,0,1),'o-')
hold on
yline(persistence_error,'k--')
hold off
xlabel('Hidden units')
ylabel('Mean validation field error')
legend('NN mean with one standard deviation','Field persistence')
title('Validation error versus network width')
end

% kinematic_flow/kinematic_flow_11_final_evaluation.m
% Original plotting ranges: 428-483.
function pb_plot_011(pbFiles)
pbPath = pb_resolve(pbFiles,'kinematic_flow_11_final_evaluation/final_results.mat');
pbWanted = {'period','horizon_table','operator_horizon_table','phase_table','NN_operator','NN_spectrum'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
steps = horizon_table.steps;
mean_NN_error = horizon_table.mean_NN_error;
ensemble_error = horizon_table.ensemble_error;
persistence_error = horizon_table.persistence_error;
frozen_DMD_error = horizon_table.frozen_DMD_error;
actual_operator_error = horizon_table.actual_operator_error;
ensemble_operator_RMSE = operator_horizon_table.ensemble_operator_RMSE;
frozen_operator_RMSE = operator_horizon_table.frozen_operator_RMSE;
ensemble_spectrum_RMSE = operator_horizon_table.ensemble_spectrum_RMSE;
frozen_spectrum_RMSE = operator_horizon_table.frozen_spectrum_RMSE;
n_origins = height(phase_table);
n_fitting_replays = sum(phase_table.origin_kind == "Fitting replay");
data.origins = phase_table.origin_snapshot(phase_table.origin_kind == "Validation replay");
phase_fraction = phase_table.phase_fraction;

figure
plot(steps,[mean_NN_error,ensemble_error,persistence_error, ...
    frozen_DMD_error,actual_operator_error])
xlabel('Forecast steps')
ylabel('Relative field error')
legend('NN mean','NN ensemble','Field persistence','Frozen DMD', ...
    'Actual operators (diagnostic)')
title('Test field forecast error')

% Plot 2: operator forecast errors.
figure
plot(steps,[mean(NN_operator,1)',ensemble_operator_RMSE, ...
    frozen_operator_RMSE])
xlabel('Forecast steps')
ylabel('Operator RMSE')
legend('NN mean','NN ensemble','Frozen DMD')
title('Test operator forecast error')

% Plot 3: spectrum forecast errors.
figure
plot(steps,[mean(NN_spectrum,1)',ensemble_spectrum_RMSE, ...
    frozen_spectrum_RMSE])
xlabel('Forecast steps')
ylabel('Spectrum RMSE')
legend('NN mean','NN ensemble','Frozen DMD')
title('Test spectrum forecast error')

% Plot 4: phase comparison.
figure
bar([phase_table.mean_NN_error,phase_table.ensemble_error, ...
    phase_table.persistence_error])

labels = strings(n_origins,1);

short_names = [ ...
    repmat("Fit",n_fitting_replays,1);
    repmat("Val",length(data.origins),1);
    "Test"];

for q = 1:n_origins

    labels(q) = sprintf('%s %.2f', ...
        short_names(q),phase_fraction(q));

end

xticks(1:n_origins)
xticklabels(labels)
xlabel('Origin phase (fraction of period)')
ylabel('Relative field error over 20 steps')
legend('NN mean','NN ensemble','Field persistence')
title('Phase diagnostics: fitting and validation replays are diagnostic')
end

% kinematic_irrational_long/kinematic_irrational_long_01_svd.m
% Original plotting ranges: 141-163.
function pb_plot_012(pbFiles)
pbPath = pb_resolve(pbFiles,'kinematic_irrational_long_01_svd_results.mat');
pbWanted = {'t','c1','c2','last_fit_snapshot','last_train_snapshot','singular_values'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
basis_cutoff_time = t(last_fit_snapshot);
training_cutoff_time = t(last_train_snapshot);

figure

plot(singular_values)

xlabel('Singular value index')
ylabel('Singular value')
title('Long irrational flow: SVD of fitting snapshots')

figure

lines = plot(t,[c1;c2]');

hold on
xline(basis_cutoff_time,':')
xline(training_cutoff_time,'--')
hold off

xlabel('Time')
ylabel('Prescribed temporal amplitude')
legend(lines,'c1','c2')
title('Long irrational flow: temporal amplitudes')
end

% kinematic_irrational_long/kinematic_irrational_long_02_dmd.m
% Original plotting ranges: 174-245.
function pb_plot_013(pbFiles)
pbPath = pb_resolve(pbFiles,'kinematic_irrational_long_02_dmd_results.mat');
pbWanted = {'Atilde','eigenvalues','r','t_A','n_train','basis_cutoff_time'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
eigenvalues_final_training_window = eigenvalues(:,n_train);

figure

for i = 1:r
    for j = 1:r

        subplot(r,r,(i-1)*r+j)

        plot(t_A(1:n_train),squeeze(Atilde(i,j,1:n_train)))

        hold on
        xline(basis_cutoff_time,':')
        hold off

        xlabel('Window end time')
        ylabel(sprintf('Atilde(%d,%d)',i,j))

    end
end

% Spectrum at the final observed training/validation window.
figure

theta = linspace(0,2*pi,101);

plot(cos(theta),sin(theta),'--')

hold on
plot(real(eigenvalues_final_training_window), ...
    imag(eigenvalues_final_training_window),'o')
hold off

axis equal

xlabel('Real part')
ylabel('Imaginary part')
legend('Unit circle','DMD eigenvalues')
title('Spectrum at the final training/validation window')

% Spectral statistics do not depend on eigenvalue ordering.
spectral_radius = ...
    max(abs(eigenvalues(:,1:n_train)),[],1);

max_abs_imaginary_part = ...
    max(abs(imag(eigenvalues(:,1:n_train))),[],1);

figure

subplot(2,1,1)

plot(t_A(1:n_train),spectral_radius)

hold on
xline(basis_cutoff_time,':')
hold off

xlabel('Window end time')
ylabel('Spectral radius')

subplot(2,1,2)

plot(t_A(1:n_train),max_abs_imaginary_part)

hold on
xline(basis_cutoff_time,':')
hold off

xlabel('Window end time')
ylabel('Maximum absolute imaginary part')
end

% kinematic_irrational_long/kinematic_irrational_long_03_nn.m
% Original plotting ranges: 263-313.
function pb_plot_014(pbFiles)
pbPath = pb_resolve(pbFiles,'kinematic_irrational_long_03_nn_results.mat');
pbWanted = {'baseline','seeds','val_metrics','training_logs'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
n_seeds = numel(seeds);
field_errors = reshape(val_metrics(:,3,:),n_seeds,2);
spectrum_errors = reshape(val_metrics(:,4,:),n_seeds,2);
frozen_field = mean(baseline.frozen_field_error);
persistence_field = mean(baseline.persistence_field_error);
frozen_spectrum = mean(baseline.frozen_spectrum_RMSE);

figure

subplot(2,1,1)

plot(seeds,field_errors,'o-')

hold on
yline(frozen_field,'--')
yline(persistence_field,':')
hold off

xlabel('Random seed')
ylabel('Validation relative field error')
legend('All stages','Final stage','Frozen DMD','Field persistence')

subplot(2,1,2)

plot(seeds,spectrum_errors,'o-')

hold on
yline(frozen_spectrum,'--')
hold off

xlabel('Random seed')
ylabel('Validation spectrum RMSE')
legend('All stages','Final stage','Frozen DMD')

figure

for j = 1:n_seeds

    log = training_logs{j};

    plot(log.iteration,log.validation_field_error)
    hold on

end

yline(frozen_field,'--')
yline(persistence_field,':')

hold off

xlabel('Training iteration')
ylabel('Validation relative field error')
legend('Seed 1','Seed 2','Seed 3','Seed 4','Seed 5', ...
    'Frozen DMD','Field persistence')
end

% kinematic_irrational_long/kinematic_irrational_long_04_test.m
% Original plotting ranges: 291-380.
function pb_plot_015(pbFiles)
pbPath = pb_resolve(pbFiles,'kinematic_irrational_long_04_test_results.mat');
pbWanted = {'primary_policy','control_policy','data','H','origins','dt','horizons','ensemble_operators','ensemble_fields','reference_operators','frozen_fields','horizon_table'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
T = pb_read(pbFiles,'kinematic_irrational_long_02_dmd_results.mat',{'t','A_sequence','B'});
average_field_horizon = horizon_table{:,{'primary_field_error','control_field_error','frozen_field_error','persistence_field_error','actual_operator_field_error'}};
average_spectrum_horizon = zeros(numel(horizons),3);
average_spectrum_horizon(:,1) = horizon_table.primary_spectrum_RMSE;
average_spectrum_horizon(:,3) = horizon_table.frozen_spectrum_RMSE;
for pbH = 1:numel(horizons)
    pbErrors = zeros(numel(origins),1);
    for pbQ = 1:numel(origins)
        pbErrors(pbQ) = pb_plot_015_spectrumRMSE(ensemble_operators{pbQ,control_policy}(:,1:horizons(pbH)),reference_operators{pbQ}(:,1:horizons(pbH)));
    end
    average_spectrum_horizon(pbH,2) = mean(pbErrors);
end

figure

subplot(2,1,1)

plot(horizons*dt,average_field_horizon(:,1:4))

xlabel('Forecast lead time')
ylabel('Mean relative field error')
legend('Primary ensemble','Final-stage ensemble', ...
    'Frozen DMD','Field persistence')

subplot(2,1,2)

plot(horizons*dt,average_spectrum_horizon)

xlabel('Forecast lead time')
ylabel('Mean spectrum RMSE')
legend('Primary ensemble','Final-stage ensemble','Frozen DMD')

% Focus plots use the first planned test origin.
focus = 1;

origin = origins(focus);
index = origin-data.first_end+1;

plot_time = T.t(origin:origin+H);
initial_A = T.A_sequence(:,index);

reference_A = [initial_A,reference_operators{focus}];

primary_A = [
    initial_A,ensemble_operators{focus,primary_policy}];

frozen_A = repmat(initial_A,1,H+1);

reference_stats = pb_plot_015_spectrumStats(reference_A);
primary_stats = pb_plot_015_spectrumStats(primary_A);
frozen_stats = pb_plot_015_spectrumStats(frozen_A);

% Statistics of the unordered eigenvalue sets.
labels = {
    'Minimum real part'
    'Maximum real part'
    'Maximum absolute imaginary part'};

figure

for k = 1:3

    subplot(3,1,k)

    plot(plot_time,[reference_stats(k,:)', ...
        primary_stats(k,:)',frozen_stats(k,:)'])

    xlabel('Time')
    ylabel(labels{k})

    if k == 1
        legend('Reference DMD','Primary ensemble','Frozen DMD')
    end

end

% Flow evolution in the fixed spatial basis.
reference_B = T.B(:,origin:origin+H);

primary_B = [T.B(:,origin), ...
    data.P'*ensemble_fields{focus,primary_policy}];

frozen_B = [T.B(:,origin), ...
    data.P'*frozen_fields{focus}];

figure

for k = 1:2

    subplot(2,1,k)

    plot(plot_time,[reference_B(k,:)', ...
        primary_B(k,:)',frozen_B(k,:)'])

    xlabel('Time')
    ylabel(sprintf('POD coefficient %d',k))
    legend('Reference flow','Primary ensemble','Frozen DMD')

end
end

function statistics = pb_plot_015_spectrumStats(matrices)

    values = zeros(2,size(matrices,2));

    for h = 1:size(matrices,2)

        values(:,h) = eig(reshape(matrices(:,h),2,2));

    end

    statistics = [
        min(real(values),[],1)
        max(real(values),[],1)
        max(abs(imag(values)),[],1)];

end

function value = pb_plot_015_spectrumRMSE(prediction,reference)

    if any(~isfinite(prediction(:)))
        value = Inf;
        return
    end

    total = 0;

    for h = 1:size(reference,2)

        a = eig(reshape(prediction(:,h),2,2));
        b = eig(reshape(reference(:,h),2,2));

        total = total+min( ...
            sum(abs(a-b).^2), ...
            sum(abs(a-flipud(b)).^2));

    end

    value = sqrt(total/(2*size(reference,2)));

end

% kinematic_irrational_long/kinematic_irrational_long_05_one_step.m
% Original plotting ranges: 234-265.
function pb_plot_016(pbFiles)
pbPath = pb_resolve(pbFiles,'kinematic_irrational_long_05_one_step_results.mat');
pbWanted = {'validation_times','ensemble_A','A_val','persistence_A'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
figure
entry_names = {'A11','A21','A12','A22'};
for entry = 1:4
    subplot(2,2,entry)
    plot(validation_times,[A_val(entry,:);ensemble_A(entry,:); ...
        persistence_A(entry,:)]')
    xlabel('Target time')
    ylabel(entry_names{entry})
end
legend('Actual','NN ensemble','Previous operator')

actual_spectrum = pb_plot_016_spectrumStats(A_val);
NN_spectrum = pb_plot_016_spectrumStats(ensemble_A);
previous_spectrum = pb_plot_016_spectrumStats(persistence_A);

figure
subplot(2,1,1)
plot(validation_times,[actual_spectrum(1,:);NN_spectrum(1,:); ...
    previous_spectrum(1,:)]')
xlabel('Target time')
ylabel('Spectral radius')
legend('Actual','NN ensemble','Previous operator')

subplot(2,1,2)
plot(validation_times,[actual_spectrum(2,:);NN_spectrum(2,:); ...
    previous_spectrum(2,:)]')
xlabel('Target time')
ylabel('Maximum absolute imaginary part')
end

function statistics = pb_plot_016_spectrumStats(matrices)
    statistics = NaN(2,size(matrices,2));
    for k = 1:size(matrices,2)
        if all(isfinite(matrices(:,k)))
            values = eig(reshape(matrices(:,k),2,2));
            statistics(:,k) = [max(abs(values));max(abs(imag(values)))];
        end
    end
end

% kinematic_irrational_long/kinematic_irrational_long_06_flow_loss.m
% Original plotting ranges: 389-467.
function pb_plot_017(pbFiles)
pbPath = pb_resolve(pbFiles,'kinematic_irrational_long_06_flow_loss_results.mat');
pbWanted = {'metrics','w','val_targets','validation_times','ensemble_A','ensemble_Q','A_val','Q_val','persistence_A'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
pbS = pb_read(pbFiles,'kinematic_irrational_long_02_dmd_results.mat',{'B','Q','spatial_modes','w'});
P = pbS.spatial_modes;
pbPrev = val_targets + pbS.w - 1;
B_val_previous = pbS.B(:,pbPrev);
Q_persistence = pbS.Q(:,pbPrev);
entry_names = {'A11','A21','A12','A22'};

figure

for entry = 1:4

    subplot(2,2,entry)

    plot(validation_times,[A_val(entry,:); ...
        ensemble_A(entry,:,1);ensemble_A(entry,:,2); ...
        persistence_A(entry,:)]')

    xlabel('Target time')
    ylabel(entry_names{entry})

end

legend('Actual','Operator only','Operator + flow', ...
    'Previous operator')

% Spectral quantities.
actual_stats = pb_plot_017_spectrumStats(A_val);
operator_stats = pb_plot_017_spectrumStats(ensemble_A(:,:,1));
flow_stats = pb_plot_017_spectrumStats(ensemble_A(:,:,2));
previous_stats = pb_plot_017_spectrumStats(persistence_A);

figure

for entry = 1:2

    subplot(2,1,entry)

    plot(validation_times,[actual_stats(entry,:); ...
        operator_stats(entry,:);flow_stats(entry,:); ...
        previous_stats(entry,:)]')

    xlabel('Target time')

    if entry == 1
        ylabel('Spectral radius')
    else
        ylabel('Maximum absolute imaginary part')
    end

end

legend('Actual','Operator only','Operator + flow', ...
    'Previous operator')

% One-step field errors at each validation time.
[~,~,previous_Q] = pb_plot_017_measureErrors( ...
    persistence_A,A_val,B_val_previous,Q_val,P);

field_curves = zeros(4,length(val_targets));

field_curves(1,:) = sqrt( ...
    sum((ensemble_Q(:,:,1)-Q_val).^2,1)./sum(Q_val.^2,1));

field_curves(2,:) = sqrt( ...
    sum((ensemble_Q(:,:,2)-Q_val).^2,1)./sum(Q_val.^2,1));

field_curves(3,:) = sqrt( ...
    sum((previous_Q-Q_val).^2,1)./sum(Q_val.^2,1));

field_curves(4,:) = sqrt( ...
    sum((Q_persistence-Q_val).^2,1)./sum(Q_val.^2,1));

figure

plot(validation_times,field_curves')

xlabel('Target time')
ylabel('Relative one-step field error')

legend('Operator only','Operator + flow', ...
    'Previous operator','Field persistence')
end

function B_prediction = pb_plot_017_applyOperators(A,B_previous)

    row1 = A(1,:).*B_previous(1,:) ...
        + A(3,:).*B_previous(2,:);

    row2 = A(2,:).*B_previous(1,:) ...
        + A(4,:).*B_previous(2,:);

    B_prediction = [row1;row2];

end

function [metrics,flow_MSE,Q_prediction] = pb_plot_017_measureErrors( ...
        prediction,reference,B_previous,Q_reference,P)

    if any(~isfinite(prediction(:)))

        metrics = [Inf,Inf,Inf];
        flow_MSE = Inf;
        Q_prediction = NaN(size(Q_reference));

        return

    end

    difference = prediction-reference;
    operator_RMSE = sqrt(mean(difference(:).^2));

    total = 0;

    for k = 1:size(reference,2)

        a = eig(reshape(prediction(:,k),2,2));
        b = eig(reshape(reference(:,k),2,2));

        total = total+min( ...
            sum(abs(a-b).^2),sum(abs(a-flipud(b)).^2));

    end

    spectrum_RMSE = sqrt(total/(2*size(reference,2)));

    B_prediction = pb_plot_017_applyOperators(prediction,B_previous);
    B_reference = P'*Q_reference;

    flow_MSE = mean( ...
        (B_prediction-B_reference).^2,'all');

    Q_prediction = P*B_prediction;

    assert(isequal(size(Q_prediction),size(Q_reference)), ...
        'Predicted and reference fields must have the same size.');

    field_error = norm(Q_prediction-Q_reference,'fro') ...
        /norm(Q_reference,'fro');

    metrics = [operator_RMSE,spectrum_RMSE,field_error];

end

function statistics = pb_plot_017_spectrumStats(matrices)

    statistics = NaN(2,size(matrices,2));

    for k = 1:size(matrices,2)

        if all(isfinite(matrices(:,k)))

            values = eig(reshape(matrices(:,k),2,2));

            statistics(:,k) = [
                max(abs(values))
                max(abs(imag(values)))];

        end

    end

end

% kinematic_irrational_long/kinematic_irrational_long_07_recursive_validation.m
% Original plotting ranges: 345-417.
function pb_plot_018(pbFiles)
pbPath = pb_resolve(pbFiles,'kinematic_irrational_long_07_recursive_validation_results.mat');
pbWanted = {'origins','steps','dt','horizons','horizon_table','spectrum_horizon_table','ensemble_operators','ensemble_fields','reference_operators','reference_fields','frozen_fields'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
pbS = pb_read(pbFiles,'kinematic_irrational_long_02_dmd_results.mat',{'t','A_sequence','spatial_modes','w'});
t = pbS.t; A = pbS.A_sequence; P = pbS.spatial_modes; w = pbS.w;
mean_fields = horizon_table{:,{'operator_only_ensemble_field_error','joint_ensemble_field_error','frozen_field_error','persistence_field_error','actual_operator_field_error'}};
mean_spectra = spectrum_horizon_table{:,{'operator_only_spectrum_RMSE','joint_spectrum_RMSE','frozen_spectrum_RMSE'}};

figure

subplot(2,1,1)

plot(horizons*dt,mean_fields(:,2:5))

xlabel('Forecast duration')
ylabel('Relative field error')

legend('Operator + flow ensemble','Frozen DMD', ...
    'Field persistence','Actual operators (diagnostic)')

subplot(2,1,2)

plot(horizons*dt,mean_spectra(:,[2 3]))

xlabel('Forecast duration')
ylabel('Spectrum RMSE')

legend('Operator + flow ensemble','Frozen DMD')

% Spectral evolution at the first validation origin.
actual_stats = pb_plot_018_spectrumStats(reference_operators{1});
NN_stats = pb_plot_018_spectrumStats(ensemble_operators{1,2});

frozen_A = repmat(A(:,origins(1)-w),1,steps(1));
frozen_stats = pb_plot_018_spectrumStats(frozen_A);

times = t(origins(1)+1:origins(1)+steps(1));

figure

subplot(2,1,1)

plot(times,[actual_stats(1,:); ...
    NN_stats(1,:);frozen_stats(1,:)]')

xlabel('Time')
ylabel('Spectral radius')

legend('Actual','Operator + flow ensemble','Frozen DMD')

subplot(2,1,2)

plot(times,[actual_stats(2,:); ...
    NN_stats(2,:);frozen_stats(2,:)]')

xlabel('Time')
ylabel('Maximum absolute imaginary part')

% Flow coefficients at the same origin.
actual_B = P'*reference_fields{1};
NN_B = P'*ensemble_fields{1,2};
frozen_B = P'*frozen_fields{1};

figure

for k = 1:2

    subplot(2,1,k)

    plot(times,[actual_B(k,:);NN_B(k,:);frozen_B(k,:)]')

    xlabel('Time')
    ylabel(sprintf('POD coefficient %d',k))

end

legend('Actual','Operator + flow ensemble','Frozen DMD')
end

function statistics = pb_plot_018_spectrumStats(matrices)

    statistics = NaN(2,size(matrices,2));

    for k = 1:size(matrices,2)

        if all(isfinite(matrices(:,k)))

            values = eig(reshape(matrices(:,k),2,2));

            statistics(:,k) = [
                max(abs(values))
                max(abs(imag(values)))];

        end

    end

end

% kinematic_irrational_long/kinematic_irrational_long_08_recursive_training.m
% Original plotting ranges: 434-501.
function pb_plot_019(pbFiles)
pbPath = pb_resolve(pbFiles,'kinematic_irrational_long_08_recursive_training_results.mat');
pbWanted = {'seeds','metrics','validation_horizon','origins','validation','ensemble_A','ensemble_B','frozen_A','frozen_B','frozen_metrics','persistence_error'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
pbS = pb_read(pbFiles,'kinematic_irrational_long_02_dmd_results.mat',{'t'});
t = pbS.t; n_seeds = numel(seeds);
field_errors = reshape(metrics(:,3,:),n_seeds,2);

figure

plot(seeds,field_errors,'o-')

hold on
yline(frozen_metrics(3),'--')
yline(persistence_error,':')
hold off

xlabel('Seed')
ylabel('20-step relative field error')

legend('One-step training','Recursive-5 training', ...
    'Frozen DMD','Field persistence')

% Spectral evolution at the first validation origin.
times = t(origins(1)+1:origins(1)+validation_horizon);

actual_stats = pb_plot_019_spectrumStats(validation.A(:,:,1));
one_step_stats = pb_plot_019_spectrumStats(ensemble_A{1}(:,:,1));
recursive_stats = pb_plot_019_spectrumStats(ensemble_A{2}(:,:,1));
frozen_stats = pb_plot_019_spectrumStats(frozen_A(:,:,1));

figure

for k = 1:2

    subplot(2,1,k)

    plot(times,[actual_stats(k,:);one_step_stats(k,:); ...
        recursive_stats(k,:);frozen_stats(k,:)]')

    xlabel('Time')

    if k == 1
        ylabel('Spectral radius')
    else
        ylabel('Maximum absolute imaginary part')
    end

end

legend('Actual','One-step ensemble', ...
    'Recursive-5 ensemble','Frozen DMD')

% Flow coefficients at the same origin.
figure

for k = 1:2

    subplot(2,1,k)

    plot(times,[validation.B(k,:,1); ...
        ensemble_B{1}(k,:,1);ensemble_B{2}(k,:,1); ...
        frozen_B(k,:,1)]')

    xlabel('Time')
    ylabel(sprintf('POD coefficient %d',k))

end

legend('Actual','One-step ensemble', ...
    'Recursive-5 ensemble','Frozen DMD')
end

function statistics = pb_plot_019_spectrumStats(operators)

    statistics = NaN(2,size(operators,2));

    for h = 1:size(operators,2)

        if all(isfinite(operators(:,h)))

            values = eig(reshape(operators(:,h),2,2));

            statistics(:,h) = [
                max(abs(values))
                max(abs(imag(values)))];

        end

    end

end

% kinematic_irrational_long/kinematic_irrational_long_09_full_validation.m
% Original plotting ranges: 389-494.
function pb_plot_020(pbFiles)
pbPath = pb_resolve(pbFiles,'kinematic_irrational_long_09_full_validation_results.mat');
pbWanted = {'origins','start_time','steps','dt','selection_horizon','ensemble_A','ensemble_B','reference_A','reference_Q','frozen_A','frozen_B','error_curves'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
pbS = pb_read(pbFiles,'kinematic_irrational_long_02_dmd_results.mat',{'t','spatial_modes'});
t = pbS.t; P = pbS.spatial_modes; n_origins = numel(origins);

figure

for q = 1:n_origins

    subplot(n_origins,1,q)

    lines = plot((1:steps(q))*dt,error_curves{q});

    hold on
    xline(selection_horizon*dt,':')
    hold off

    xlabel('Forecast duration')
    ylabel('Relative field error')
    title(sprintf('Start time %.2f',start_time(q)))

    if q == 1

        legend(lines,'One-step ensemble','Recursive-5 ensemble', ...
            'Frozen DMD','Field persistence', ...
            'Actual operators (diagnostic)')

    end

end

% Spectral evolution at the first validation origin.
times = t(origins(1)+1:origins(1)+steps(1));

selection_end_time = ...
    t(origins(1))+selection_horizon*dt;

actual_stats = pb_plot_020_spectrumStats(reference_A{1});

one_step_stats = pb_plot_020_spectrumStats( ...
    ensemble_A{1}(:,1:steps(1),1));

recursive_stats = pb_plot_020_spectrumStats( ...
    ensemble_A{2}(:,1:steps(1),1));

frozen_stats = pb_plot_020_spectrumStats(frozen_A{1});

figure

for k = 1:2

    subplot(2,1,k)

    lines = plot(times,[actual_stats(k,:); ...
        one_step_stats(k,:);recursive_stats(k,:); ...
        frozen_stats(k,:)]');

    hold on
    xline(selection_end_time,':')
    hold off

    xlabel('Time')

    if k == 1

        ylabel('Spectral radius')

        legend(lines,'Actual','One-step ensemble', ...
            'Recursive-5 ensemble','Frozen DMD')

    else

        ylabel('Maximum absolute imaginary part')

    end

end

% Flow coefficients at the first validation origin.
actual_B = P'*reference_Q{1};

figure

for k = 1:2

    subplot(2,1,k)

    lines = plot(times,[actual_B(k,:); ...
        ensemble_B{1}(k,1:steps(1),1); ...
        ensemble_B{2}(k,1:steps(1),1); ...
        frozen_B{1}(k,:)]');

    hold on
    xline(selection_end_time,':')
    hold off

    xlabel('Time')
    ylabel(sprintf('POD coefficient %d',k))

    if k == 1

        legend(lines,'Actual','One-step ensemble', ...
            'Recursive-5 ensemble','Frozen DMD')

    end

end
end

function statistics = pb_plot_020_spectrumStats(operators)

    statistics = NaN(2,size(operators,2));

    for h = 1:size(operators,2)

        if all(isfinite(operators(:,h)))

            values = eig(reshape(operators(:,h),2,2));

            statistics(:,h) = [
                max(abs(values))
                max(abs(imag(values)))];

        end

    end

end

% kinematic_irrational_long/kinematic_irrational_long_10_fresh_test.m
% Original plotting ranges: 436-510.
function pb_plot_021(pbFiles)
pbPath = pb_resolve(pbFiles,'kinematic_irrational_long_10_fresh_test_results.mat');
pbWanted = {'P','dt','start_time','H','horizons','t_new','horizon_table','spectrum_horizon_table','ensemble_A','ensemble_B','reference_A','reference_Q','frozen_A','frozen_B'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
mean_fields = horizon_table{:,{'one_step_field_error','recursive5_field_error','frozen_field_error','persistence_field_error','actual_operator_field_error'}};
mean_spectra = spectrum_horizon_table{:,{'one_step_spectrum_RMSE','recursive5_spectrum_RMSE','frozen_spectrum_RMSE'}};
origins = round((start_time(:)-t_new(1))/dt)+1;
pbTimes = t_new(origins); assert(max(abs(pbTimes(:)-start_time(:))) < 1e-8);

figure

subplot(2,1,1)

plot(horizons*dt,mean_fields)

xlabel('Forecast duration')
ylabel('Relative field error')

legend('One-step ensemble','Recursive-5 ensemble', ...
    'Frozen DMD','Field persistence', ...
    'Actual operators (diagnostic)')

subplot(2,1,2)

plot(horizons*dt,mean_spectra)

xlabel('Forecast duration')
ylabel('Spectrum RMSE')

legend('One-step ensemble','Recursive-5 ensemble','Frozen DMD')

% Spectral evolution at the first new starting time.
times = t_new(origins(1)+1:origins(1)+H);

actual_stats = pb_plot_021_spectrumStats(reference_A(:,:,1));
one_step_stats = pb_plot_021_spectrumStats(ensemble_A{1}(:,:,1));
recursive_stats = pb_plot_021_spectrumStats(ensemble_A{2}(:,:,1));
frozen_stats = pb_plot_021_spectrumStats(frozen_A(:,:,1));

figure

for k = 1:2

    subplot(2,1,k)

    plot(times,[actual_stats(k,:);one_step_stats(k,:); ...
        recursive_stats(k,:);frozen_stats(k,:)]')

    xlabel('Time')

    if k == 1
        ylabel('Spectral radius')
    else
        ylabel('Maximum absolute imaginary part')
    end

end

legend('Actual','One-step ensemble', ...
    'Recursive-5 ensemble','Frozen DMD')

% Flow coefficients at the same starting time.
actual_B = P'*reference_Q(:,:,1);

figure

for k = 1:2

    subplot(2,1,k)

    plot(times,[actual_B(k,:);ensemble_B{1}(k,:,1); ...
        ensemble_B{2}(k,:,1);frozen_B(k,:,1)]')

    xlabel('Time')
    ylabel(sprintf('POD coefficient %d',k))

end

legend('Actual','One-step ensemble', ...
    'Recursive-5 ensemble','Frozen DMD')
end

function statistics = pb_plot_021_spectrumStats(operators)

    statistics = NaN(2,size(operators,2));

    for h = 1:size(operators,2)

        if all(isfinite(operators(:,h)))

            values = eig(reshape(operators(:,h),2,2));

            statistics(:,h) = [
                max(abs(values))
                max(abs(imag(values)))];

        end

    end

end

% kinematic_irrational/kinematic_irrational_01_svd.m
% Original plotting ranges: 96-109.
function pb_plot_022(pbFiles)
pbPath = pb_resolve(pbFiles,'kinematic_irrational_01_svd_results.mat');
pbWanted = {'t','c1','c2','singular_values'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
figure
plot(singular_values)
xlabel('Singular value index')
ylabel('Singular value')
title('Irrational-frequency flow: fitting SVD')

figure
plot(t,[c1;c2]')
xlabel('Time')
ylabel('Prescribed temporal amplitude')
legend('c1','c2')
title('Irrational-frequency temporal amplitudes')
end

% kinematic_irrational/kinematic_irrational_02_dmd.m
% Original plotting ranges: 155-229.
function pb_plot_023(pbFiles)
pbPath = pb_resolve(pbFiles,'kinematic_irrational_02_dmd_results.mat');
pbWanted = {'Atilde','r','t_A','mu','Q_test','Q_frozen_DMD','basis_cutoff_time','training_cutoff_time','x','y'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
figure

for i = 1:r
    for j = 1:r

        subplot(r,r,(i-1)*r+j)

        plot(t_A,squeeze(Atilde(i,j,:)))
        hold on
        xline(basis_cutoff_time,':')
        xline(training_cutoff_time,'--')
        hold off

        xlabel('Window end time')
        ylabel(sprintf('Atilde(%d,%d)',i,j))

    end
end

% Plot the final training-window eigenvalues.
figure

theta = linspace(0,2*pi,101);

plot(cos(theta),sin(theta),'--')
hold on
plot(real(mu),imag(mu),'o')
hold off

axis equal
xlabel('Real part')
ylabel('Imaginary part')
legend('Unit circle','DMD eigenvalues')
title('Final training-window DMD spectrum')

% Compare original and frozen-DMD velocity fields.
n_space = numel(x);

color_limit = max(abs([Q_test(:,end);Q_frozen_DMD(:,end)]));

figure

subplot(2,2,1)
imagesc(x(1,:),y(:,1),reshape(Q_test(1:n_space,end),size(x)))
axis xy
axis equal tight
caxis([-color_limit,color_limit])
colorbar
title('Original u at final time')

subplot(2,2,2)
imagesc(x(1,:),y(:,1),reshape(Q_frozen_DMD(1:n_space,end),size(x)))
axis xy
axis equal tight
caxis([-color_limit,color_limit])
colorbar
title('Frozen DMD u at final time')

subplot(2,2,3)
imagesc(x(1,:),y(:,1),reshape(Q_test(n_space+1:end,end),size(y)))
axis xy
axis equal tight
caxis([-color_limit,color_limit])
colorbar
title('Original v at final time')

subplot(2,2,4)
imagesc(x(1,:),y(:,1),reshape(Q_frozen_DMD(n_space+1:end,end),size(y)))
axis xy
axis equal tight
caxis([-color_limit,color_limit])
colorbar
title('Frozen DMD v at final time')
end

% kinematic_irrational/kinematic_irrational_03_nn.m
% Original plotting ranges: 207-244.
function pb_plot_024(pbFiles)
pbPath = pb_resolve(pbFiles,'kinematic_irrational_03_nn_results.mat');
pbWanted = {'seeds','val_metrics','training_logs','ensemble_metrics','persistence_error'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
n_seeds = numel(seeds);

figure

plot(seeds,val_metrics(:,3),'o')
hold on
yline(persistence_error,'--')

if isfinite(ensemble_metrics(3))
    yline(ensemble_metrics(3),':')
end

hold off

xlabel('Random seed')
ylabel('Mean validation relative field error')
legend('Individual NN','Field persistence','NN ensemble')
title('Irrational flow: validation results')

figure

for j = 1:n_seeds

    log = training_logs{j};

    plot(log.iteration,log.validation_field_error)
    hold on

end

hold off

xlabel('Training iteration')
ylabel('Mean validation relative field error')
legend('Seed 1','Seed 2','Seed 3','Seed 4','Seed 5')
title('Irrational flow: validation during training')
end

% kinematic_irrational/kinematic_irrational_04_diagnostic.m
% Original plotting ranges: 225-262.
function pb_plot_025(pbFiles)
pbPath = pb_resolve(pbFiles,'kinematic_irrational_04_diagnostic_results.mat');
pbWanted = {'comparison_table','baseline_table','checkpoint_table','fit_metrics','val_metrics'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
seeds = comparison_table.seed;
persistence_error = baseline_table.mean_relative_field_error(baseline_table.method == "Field persistence");
best_logged_field_error = checkpoint_table.best_logged_field_error;

figure

subplot(1,2,1)

plot(seeds,[fit_metrics(:,1),val_metrics(:,1)],'-o')

xlabel('Random seed')
ylabel('Operator RMSE')
legend('Clean fitting','Validation')
title('Matched forecast lengths')

subplot(1,2,2)

plot(seeds,[fit_metrics(:,3),val_metrics(:,3)],'-o')
hold on
yline(persistence_error,'--')
hold off

xlabel('Random seed')
ylabel('Relative field error')
legend('Clean fitting','Validation','Validation persistence')
title('Matched forecast lengths')

figure

plot(seeds,[val_metrics(:,3),best_logged_field_error],'-o')
hold on
yline(persistence_error,'--')
hold off

xlabel('Random seed')
ylabel('Mean validation relative field error')
legend('Saved model','Lowest logged error','Field persistence')
title('Checkpoint diagnostic: earlier weights were not saved')
end

% kinematic_irrational/kinematic_irrational_05_history_futures.m
% Original plotting ranges: 196-275.
function pb_plot_026(pbFiles)
pbPath = pb_resolve(pbFiles,'kinematic_irrational_05_history_futures_results.mat');
pbWanted = {'dt','p','history_future_table','validation_histories','matched_histories','validation_futures','matched_futures','operator_error','spectrum_error','field_error'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
validation_time = history_future_table.validation_time;
matched_fitting_time = history_future_table.matched_fitting_time;
steps = history_future_table.steps;
n_origins = numel(steps);
focus = 1;
relative_time = (-(p-1):steps(focus))*dt;
observed = [validation_histories{focus},validation_futures{focus}];
matched = [matched_histories{focus},matched_futures{focus}];

figure

for i = 1:2
    for j = 1:2

        entry = i+(j-1)*2;

        subplot(2,2,(i-1)*2+j)

        lines = plot(relative_time, ...
            [observed(entry,:)',matched(entry,:)']);

        hold on
        xline(0,'--')
        hold off

        xlabel('Time relative to forecast origin')
        ylabel(sprintf('Atilde(%d,%d)',i,j))
        legend(lines,'Validation','Closest fitting')

    end
end

sgtitle(sprintf('Validation t=%.2f; closest fitting t=%.2f', ...
    validation_time(focus),matched_fitting_time(focus)))

% Compare future differences at each lead time.
labels = cell(n_origins,1);

for q = 1:n_origins

    labels{q} = sprintf('Origin t=%.2f',validation_time(q));

end

figure

subplot(3,1,1)

for q = 1:n_origins
    plot((1:steps(q))*dt,operator_error{q})
    hold on
end

hold off

xlabel('Forecast lead time')
ylabel('Normalized operator RMSE')
legend(labels)
title('Difference between matched future operators')

subplot(3,1,2)

for q = 1:n_origins
    plot((1:steps(q))*dt,spectrum_error{q})
    hold on
end

hold off

xlabel('Forecast lead time')
ylabel('Spectrum RMSE')
title('Difference between matched future eigenvalue sets')

subplot(3,1,3)

for q = 1:n_origins
    plot((1:steps(q))*dt,field_error{q})
    hold on
end

hold off

xlabel('Forecast lead time')
ylabel('Relative field error')
title('Copied fitting operators applied to the validation state')
end

% kolmogorov_flow/kolmogorov_flow_01_svd.m
% Original plotting ranges: 190-206.
function pb_plot_027(pbFiles)
pbPath = pb_resolve(pbFiles,'kolmogorov_flow_01_svd_results.mat');
pbWanted = {'singular_values','cumulative_energy'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
figure

plot(singular_values)

xlabel('Mode index')
ylabel('Singular value')
title('Kolmogorov flow: fitting snapshots only')

figure

plot(cumulative_energy)

xlabel('Number of modes')
ylabel('Cumulative energy fraction')
title('Kolmogorov flow: fitting snapshots only')
end

% kolmogorov_flow/kolmogorov_flow_02_rank_comparison.m
% Original plotting ranges: 164-190.
function pb_plot_028(pbFiles)
pbPath = pb_resolve(pbFiles,'kolmogorov_flow_02_rank_comparison_results.mat');
pbWanted = {'r_values','rank_table','snapshot_errors','full_basis_validation_error','validation_indices'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
fitting_projection_error = rank_table.fitting_projection_error;
validation_projection_error = rank_table.validation_projection_error;

figure

lines = plot(r_values, ...
    [fitting_projection_error,validation_projection_error],'o-');

hold on
yline(full_basis_validation_error,':','Full fitting basis')
hold off

xlabel('Number of modes')
ylabel('Relative reconstruction error')

legend(lines,'Fitting','Validation')

figure

plot(validation_indices,snapshot_errors')

xlabel('Snapshot index')
ylabel('Relative reconstruction error')

legend("r = "+string(r_values))

title('Validation snapshots only')
end

% kolmogorov_flow/kolmogorov_flow_03_window_comparison.m
% Original plotting ranges: 234-267.
function pb_plot_029(pbFiles)
pbPath = pb_resolve(pbFiles,'kolmogorov_flow_03_window_comparison_results.mat');
pbWanted = {'r_values','w_values','horizons','window_table','horizon_table','validation_table'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
n_windows = numel(w_values); n_ranks = numel(r_values); n_horizons = numel(horizons);
pbRows = horizon_table.r == r_values(1) & horizon_table.w == w_values(1);
pbT = sortrows(horizon_table(pbRows,:),'steps');
persistence_Q_errors = pbT.persistence_error_Q;

figure
errors = reshape(validation_table.frozen_error_Q,n_windows,n_ranks);
plot(w_values,errors,'o-')
hold on
yline(persistence_Q_errors(end),'--')
hold off
xlabel('Snapshot pairs per window')
ylabel('Relative field error over 20 steps')
legend(["r = "+string(r_values);"Field persistence"])

figure
conditions = reshape(window_table.max_fitting_condition,n_windows,n_ranks);
semilogy(w_values,conditions,'o-')
xlabel('Snapshot pairs per window')
ylabel('Maximum fitting-window condition number')
legend("r = "+string(r_values))

figure
for j = 1:n_ranks
    subplot(n_ranks,1,j)
    selected = horizon_table.r == r_values(j);
    errors = reshape(horizon_table.frozen_error_Q(selected), ...
        n_horizons,n_windows);
    plot(horizons,errors,'o-')
    hold on
    plot(horizons,persistence_Q_errors,'--')
    hold off
    xlabel('Forecast steps')
    ylabel('Relative field error')
    title(sprintf('r = %d',r_values(j)))
    legend(["w = "+string(w_values(:));"Field persistence"])
end
end

% kolmogorov_flow/kolmogorov_flow_04_nn.m
% Original plotting ranges: 284-314.
function pb_plot_030(pbFiles)
pbPath = pb_resolve(pbFiles,'kolmogorov_flow_04_nn_results.mat');
pbWanted = {'logs','seeds','r','H','B','A','V','origins','frozen_A','frozen_B','actual_B','frozen_metrics','ensemble_A','ensemble_B'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
n_seeds = numel(seeds);

figure
plot(1:H,[pb_plot_030_fieldCurve(ensemble_B,V);pb_plot_030_fieldCurve(frozen_B,V); ...
    sqrt(cumsum(sum(V.persistence_energy,3)) ...
    ./cumsum(sum(V.field_energy,3)));pb_plot_030_fieldCurve(actual_B,V)]')
xlabel('Forecast steps')
ylabel('Relative field error')
legend('NN ensemble','Frozen DMD','Field persistence', ...
    'Actual operators (diagnostic)')

figure
plot(origins(1)+(1:H),[pb_plot_030_radiusCurve(V.A(:,:,1)); ...
    pb_plot_030_radiusCurve(ensemble_A(:,:,1));pb_plot_030_radiusCurve(frozen_A(:,:,1))]')
xlabel('Target snapshot index')
ylabel('Spectral radius')
legend('Actual operators','NN ensemble','Frozen DMD')
title('First validation forecast')

figure
hold on
for j = 1:n_seeds
    plot(logs{j}(:,1),logs{j}(:,4))
end
yline(frozen_metrics(3),'--')
hold off
xlabel('Training iteration')
ylabel('20-step validation field error')
legend(["Seed "+string(seeds);"Frozen DMD"])
end

function curve = pb_plot_030_fieldCurve(states,V)
    error_energy = sum((states-V.B).^2,1)+V.projection_energy;
    curve = sqrt(cumsum(sum(error_energy,3)) ...
        ./cumsum(sum(V.field_energy,3)));
end

function values = pb_plot_030_radiusCurve(operators)
    r = round(sqrt(size(operators,1)));
    values = zeros(1,size(operators,2));
    for h = 1:size(operators,2)
        values(h) = max(abs(eig(reshape(operators(:,h),r,r))));
    end
end

% kolmogorov_flow/kolmogorov_flow_05_nn_diagnostic.m
% Original plotting ranges: 292-330.
function pb_plot_031(pbFiles)
pbPath = pb_resolve(pbFiles,'kolmogorov_flow_05_nn_diagnostic_results.mat');
pbWanted = {'horizons','baseline_horizon_table','seeds','one_step_summary_table','latest_horizon_table','last_checkpoint_iteration'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
figure
subplot(2,1,1)
plot(one_step_summary_table.iteration, ...
    [one_step_summary_table.fit_data_loss, ...
    one_step_summary_table.val_data_loss],'o-')
xlabel('Training iteration')
ylabel('Clean one-step operator + flow loss')
legend('Fitting','Validation')

subplot(2,1,2)
plot(one_step_summary_table.iteration, ...
    [one_step_summary_table.fit_error_B,one_step_summary_table.val_error_B],'o-')
xlabel('Training iteration')
ylabel('Relative one-step coefficient error')
legend('Fitting','Validation')

figure
plot(horizons,[latest_horizon_table.reset_state_error_B, ...
    latest_horizon_table.observed_history_error_B, ...
    latest_horizon_table.recursive_error_B],'o-')
xlabel('Forecast steps')
ylabel('Relative coefficient error')
legend('Observed history and state','Observed history, recursive state', ...
    'Recursive history and state')
title(sprintf('Fixed iteration %d: mean over saved seeds',last_checkpoint_iteration))

figure
plot(horizons,[latest_horizon_table.recursive_error_Q, ...
    baseline_horizon_table.frozen_error_Q, ...
    baseline_horizon_table.persistence_error_Q, ...
    baseline_horizon_table.actual_operator_error_Q],'o-')
xlabel('Forecast steps')
ylabel('Relative field error')
legend('Trained NN mean','Frozen DMD','Field persistence', ...
    'Actual operators (diagnostic)')
end

% kolmogorov_flow/kolmogorov_flow_06_operator_only.m
% Original plotting ranges: 286-330.
function pb_plot_032(pbFiles)
pbPath = pb_resolve(pbFiles,'kolmogorov_flow_06_operator_only_results.mat');
pbWanted = {'baseline_horizon_table','one_step_summary_table','comparison_table','training_names'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
figure
subplot(2,1,1)
plot(one_step_summary_table.iteration, ...
    [one_step_summary_table.fit_scaled_operator_RMSE, ...
    one_step_summary_table.val_scaled_operator_RMSE],'o-')
xlabel('Training iteration')
ylabel('Scaled one-step operator RMSE')
legend('Fitting','Validation')

subplot(2,1,2)
plot(one_step_summary_table.iteration, ...
    [one_step_summary_table.fit_error_B,one_step_summary_table.val_error_B],'o-')
xlabel('Training iteration')
ylabel('Relative one-step coefficient error')
legend('Fitting','Validation')

figure
for method = 1:2
    selected = comparison_table.training == training_names(method);
    subplot(2,1,1)
    hold on
    plot(comparison_table.iteration(selected), ...
        comparison_table.val_scaled_operator_RMSE(selected),'o-')
    subplot(2,1,2)
    hold on
    plot(comparison_table.iteration(selected), ...
        comparison_table.val_recursive_error_Q(selected),'o-')
end
subplot(2,1,1)
hold off
xlabel('Training iteration')
ylabel('Validation operator RMSE (scaled)')
legend(training_names)

subplot(2,1,2)
yline(baseline_horizon_table.frozen_error_Q(end),'--')
yline(baseline_horizon_table.persistence_error_Q(end),':')
hold off
xlabel('Training iteration')
ylabel('20-step validation field error')
legend([training_names;"Frozen DMD";"Field persistence"])
end

% kolmogorov_flow/kolmogorov_flow_07_operator_svd.m
% Original plotting ranges: 183-226.
function pb_plot_033(pbFiles)
pbPath = pb_resolve(pbFiles,'kolmogorov_flow_07_operator_svd_results.mat');
pbWanted = {'singular_values','cumulative_variance','q_values','operator_rank_table','compression_diagnostic_table','baseline_table','previous_operator_validation_RMSE'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
actual_operator_field_error = baseline_table.actual_operator_field_error;
projection_field_error = baseline_table.projection_field_error;

figure
subplot(2,1,1)
plot(singular_values)
xlabel('Operator mode index')
ylabel('Singular value')
title('Centered fitting operators only')

subplot(2,1,2)
plot(cumulative_variance)
xlabel('Number of operator coefficients')
ylabel('Cumulative fitting variance fraction')

figure
subplot(2,1,1)
plot(q_values,[operator_rank_table.fit_relative_variation_error, ...
    operator_rank_table.val_relative_variation_error],'o-')
xlabel('Number of operator coefficients')
ylabel('Relative operator variation error')
legend('Fitting','Validation')

subplot(2,1,2)
plot(q_values,operator_rank_table.val_operator_RMSE,'o-')
hold on
yline(previous_operator_validation_RMSE,'--')
hold off
xlabel('Number of operator coefficients')
ylabel('Validation operator RMSE')
legend('Reconstruction diagnostic','Previous-operator prediction')

figure
plot(q_values,compression_diagnostic_table.val_future_operator_field_error,'o-')
hold on
yline(actual_operator_field_error,'--')
yline(projection_field_error,':')
hold off
xlabel('Number of operator coefficients')
ylabel('Relative validation field error')
legend('Compressed future operators (diagnostic)', ...
    'Original future operators (diagnostic)','Spatial projection error')
end

% kolmogorov_flow/kolmogorov_flow_08_change_svd.m
% Original plotting ranges: 228-269.
function pb_plot_034(pbFiles)
pbPath = pb_resolve(pbFiles,'kolmogorov_flow_08_change_svd_results.mat');
pbWanted = {'singular_values','q_values','horizons','change_rank_table','horizon_table','anchored_comparison_table','baseline_horizon_table'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
frozen_metrics = [NaN,NaN,baseline_horizon_table.frozen_error_Q(end)];
actual_metrics = [NaN,NaN,baseline_horizon_table.actual_operator_error_Q(end)];

figure
subplot(2,1,1)
plot(singular_values)
xlabel('Change mode index')
ylabel('Singular value')
title('Fitting operator changes only')

subplot(2,1,2)
plot(q_values,[change_rank_table.fit_relative_change_error, ...
    change_rank_table.val_relative_change_error_raw],'o-')
xlabel('Number of change coefficients')
ylabel('Relative change reconstruction error')
legend('Fitting','Validation')

figure
plot(q_values,[anchored_comparison_table.anchored_error_Q, ...
    anchored_comparison_table.old_basis_anchored_error_Q, ...
    anchored_comparison_table.old_whole_operator_error_Q],'o-')
hold on
yline(frozen_metrics(3),'--')
yline(actual_metrics(3),':')
hold off
xlabel('Number of coefficients')
ylabel('20-step relative field error')
legend('Change basis, observed anchor','Old basis, observed anchor', ...
    'Old basis, fitting mean','Frozen DMD','Actual operators (diagnostic)')

figure
for h = 1:length(horizons)
    selected = horizon_table.steps == horizons(h);
    plot(horizon_table.q(selected),horizon_table.operator_RMSE(selected),'o-')
    hold on
end
hold off
xlabel('Number of change coefficients')
ylabel('Operator RMSE')
legend(string(horizons)+" steps")
end

% kolmogorov_flow/kolmogorov_flow_09_full_spectrum.m
% Original plotting ranges: 268-338.
function pb_plot_035(pbFiles)
pbPath = pb_resolve(pbFiles,'kolmogorov_flow_09_full_spectrum_results.mat');
pbWanted = {'baseline_table','nn_summary_table','change_spectrum_table','spectral_details','reference_spectra','frozen_spectra','training_names','example_c','example_iteration','example_seed','example_seed_index','example_step'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
previous_metrics = baseline_table{baseline_table.method == "Previous operator (one-step)",{'spectrum_RMSE','spectral_radius_RMSE','operator_RMSE','field_error_Q'}};
frozen_metrics = baseline_table{baseline_table.method == "Frozen DMD (autonomous)",{'spectrum_RMSE','spectral_radius_RMSE','operator_RMSE','field_error_Q'}};

figure
for policy = 1:2
    selected = nn_summary_table.training == training_names(policy);
    subplot(2,1,1)
    hold on
    plot(nn_summary_table.iteration(selected), ...
        nn_summary_table.mean_one_step_spectrum_RMSE(selected),'o-')
    subplot(2,1,2)
    hold on
    plot(nn_summary_table.iteration(selected), ...
        nn_summary_table.mean_recursive_spectrum_RMSE(selected),'o-')
end
subplot(2,1,1)
yline(previous_metrics(1),'--')
hold off
xlabel('Training iteration')
ylabel('One-step spectrum RMSE')
legend([training_names;"Previous operator"])

subplot(2,1,2)
yline(frozen_metrics(1),'--')
hold off
xlabel('Training iteration')
ylabel('20-step spectrum RMSE')
legend([training_names;"Frozen DMD"])

figure
subplot(2,1,1)
plot(change_spectrum_table.q,change_spectrum_table.spectrum_RMSE,'o-')
hold on
yline(frozen_metrics(1),'--')
hold off
xlabel('Number of change coefficients')
ylabel('Spectrum RMSE')
legend('Measured-change diagnostic','Frozen DMD')

subplot(2,1,2)
plot(change_spectrum_table.q,change_spectrum_table.field_error_Q,'o-')
hold on
yline(frozen_metrics(4),'--')
hold off
xlabel('Number of change coefficients')
ylabel('Relative field error')
legend('Measured-change diagnostic','Frozen DMD')

figure
theta = linspace(0,2*pi,101);
for policy = 1:2
    detail = spectral_details{policy,example_seed_index,example_c};
    prediction = detail.recursive_spectra(:,example_step,1);
    reference = reference_spectra(:,example_step,1);
    frozen = frozen_spectra(:,example_step,1);

    subplot(1,2,policy)
    plot(cos(theta),sin(theta),'--')
    hold on
    plot(real(reference),imag(reference),'o')
    plot(real(frozen),imag(frozen),'x')
    plot(real(prediction),imag(prediction),'+')
    hold off
    axis equal
    xlabel('Real part')
    ylabel('Imaginary part')
    title(sprintf('%s, seed %d, iteration %d', ...
        training_names(policy),example_seed,example_iteration))
    legend('Unit circle','Actual','Frozen DMD','NN')
end
end

% kolmogorov_flow/kolmogorov_flow_10_coverage.m
% Original plotting ranges: 294-374.
function pb_plot_036(pbFiles)
pbPath = pb_resolve(pbFiles,'kolmogorov_flow_10_coverage_results.mat');
pbWanted = {'shown_snapshots','shown_Q','snapshot_table','projection_error','relative_snapshot_change','mean_squared_speed','operator_end_snapshots','operator_outside_fraction','change_end_snapshots','change_norm','change_outside_fraction','color_limit','k','r','w','n_fit','n_train'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
snapshot_block = string(snapshot_table.block);
bin_number = snapshot_table.bin_number;

for component = 1:2

    figure

    for j = 1:length(shown_snapshots)

        rows = (component-1)*k*k+(1:k*k);
        field = reshape(shown_Q(rows,j),k,k);

        subplot(2,3,j)

        imagesc(field')
        axis xy
        axis image

        caxis([-color_limit color_limit])
        colorbar

        xlabel('First grid index')
        ylabel('Second grid index')

        if component == 1
            name = 'u';
        else
            name = 'v';
        end

        title(sprintf('%s, %s, snapshot %d (bin%05d)', ...
            name,snapshot_block(j), ...
            shown_snapshots(j),bin_number(j)))

    end

end

% Figure 3: spatial representation and observed flow changes.
figure

subplot(3,1,1)
plot(1:n_train,projection_error)
xline(n_fit+0.5,'--')
xlabel('Snapshot index')
ylabel('Relative POD projection error')
title(sprintf( ...
    'Fixed spatial basis: r = %d; validation starts after %d', ...
    r,n_fit))

subplot(3,1,2)
plot(2:n_train,relative_snapshot_change(2:end))
xline(n_fit+0.5,'--')
xlabel('Snapshot index')
ylabel('Relative change from previous snapshot')

subplot(3,1,3)
plot(1:n_train,mean_squared_speed)
xline(n_fit+0.5,'--')
xlabel('Snapshot index')
ylabel('Grid mean of u^2 + v^2')

% Figure 4: operator changes and fitting-span coverage.
figure

subplot(3,1,1)
plot(change_end_snapshots,change_norm)
xline(n_fit+0.5,'--')
xlabel('Window end snapshot')
ylabel('Operator change Frobenius norm')
title(sprintf('Operator coverage: r = %d, w = %d',r,w))

subplot(3,1,2)
plot(operator_end_snapshots,operator_outside_fraction)
xline(n_fit+0.5,'--')
xlabel('Window end snapshot')
ylabel('Relative component outside operator span')

subplot(3,1,3)
plot(change_end_snapshots,change_outside_fraction)
xline(n_fit+0.5,'--')
xlabel('Window end snapshot')
ylabel('Relative component outside change span')
end

% kolmogorov_flow/kolmogorov_flow_11_recent_basis.m
% Original plotting ranges: 318-358.
function pb_plot_037(pbFiles)
pbPath = pb_resolve(pbFiles,'kolmogorov_flow_11_recent_basis_results.mat');
pbWanted = {'r','origins','horizons','basis_names','target_snapshots','projection_curve','horizon_table'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
n_basis = numel(basis_names); n_horizons = numel(horizons);

figure

plot(target_snapshots,projection_curve')

xlabel('Snapshot index')
ylabel('Relative projection error')
title(sprintf('Future projection onto %d spatial modes',r))
legend(basis_names,'Location','best')

figure

subplot(2,1,1)

plot(horizons,reshape(horizon_table.projection_error_Q, ...
    n_horizons,n_basis),'o-')

xlabel('Forecast steps')
ylabel('Relative projection error')
title('Projection error pooled across validation origins')
legend(basis_names,'Location','best')

subplot(2,1,2)

plot(horizons,reshape(horizon_table.frozen_error_Q, ...
    n_horizons,n_basis),'o-')

hold on

plot(horizons, ...
    horizon_table.persistence_error_Q(1:n_horizons),'k--')

hold off

xlabel('Forecast steps')
ylabel('Relative field error')
title('Frozen-DMD forecasts')
legend([basis_names;"Field persistence"],'Location','best')
end

% kolmogorov_flow/kolmogorov_flow_12_residual_preservation.m
% Original plotting ranges: 287-333.
function pb_plot_038(pbFiles)
pbPath = pb_resolve(pbFiles,'kolmogorov_flow_12_residual_preservation_results.mat');
pbWanted = {'basis_names','horizons','horizon_table'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
n_basis = numel(basis_names); n_horizons = numel(horizons);

figure

for j = 1:n_basis

    rows = (j-1)*n_horizons+(1:n_horizons);

    subplot(n_basis,1,j)

    plot(horizons,[ ...
        horizon_table.standard_error_Q(rows), ...
        horizon_table.preserved_error_Q(rows), ...
        horizon_table.persistence_error_Q(rows)],'o-')

    xlabel('Forecast steps')
    ylabel('Relative field error')
    title(basis_names(j)+" basis")

    legend('Ordinary reconstruction','Preserved residual', ...
        'Field persistence','Location','best')

end

figure

for j = 1:n_basis

    rows = (j-1)*n_horizons+(1:n_horizons);

    subplot(n_basis,1,j)

    plot(horizons,[ ...
        horizon_table.projection_error_Q(rows), ...
        horizon_table.unresolved_change_error_Q(rows), ...
        horizon_table.persistence_error_Q(rows)],'o-')

    xlabel('Forecast steps')
    ylabel('Relative error')
    title(basis_names(j)+": representation diagnostics")

    legend('Ordinary projection','Unresolved change', ...
        'Field persistence','Location','best')

end
end

% kolmogorov_flow/kolmogorov_flow_13_nn_comparison.m
% Original plotting ranges: 319-408.
function pb_plot_039(pbFiles)
pbPath = pb_resolve(pbFiles,'kolmogorov_flow_13_nn_comparison_results.mat');
pbWanted = {'horizons','training_names','display_iteration','baseline_table','horizon_table','checkpoint_table'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
baseline_values = table2array(baseline_table);

figure

for metric = 1:3

    subplot(3,1,metric)
    hold on

    for policy = 1:2

        rows = horizon_table.training == training_names(policy);

        if metric == 1
            values = horizon_table.mean_operator_RMSE(rows);
        elseif metric == 2
            values = horizon_table.mean_spectrum_RMSE(rows);
        else
            values = horizon_table.mean_preserved_error_Q(rows);
        end

        plot(horizons,values,'o-')

    end

    if metric == 1

        plot(horizons,baseline_values(:,2),'k--')

        ylabel('Operator RMSE')

        title(sprintf('Saved NN checkpoint: iteration %d', ...
            display_iteration))

        legend([training_names;"Frozen DMD"],'Location','best')

    elseif metric == 2

        plot(horizons,baseline_values(:,3),'k--')

        ylabel('Spectrum RMSE')

        legend([training_names;"Frozen DMD"],'Location','best')

    else

        plot(horizons,baseline_values(:,5),'k--')
        plot(horizons,baseline_values(:,6),'k:')

        ylabel('Relative field error')

        legend([training_names;"Frozen DMD";"Field persistence"], ...
            'Location','best')

    end

    hold off
    xlabel('Forecast steps')

end

figure
hold on

for policy = 1:2

    rows = checkpoint_table.training == training_names(policy);

    plot(checkpoint_table.iteration(rows), ...
        checkpoint_table.mean_preserved_error_Q(rows),'o-')

end

yline(baseline_values(end,5),'k--')
yline(baseline_values(end,6),'k:')

hold off

set(gca,'YScale','log')

xlabel('Training iteration')
ylabel('Relative field error')
title('20-step forecasts with preserved residual')

legend([training_names;"Frozen DMD";"Field persistence"], ...
    'Location','best')
end

% kolmogorov_flow/kolmogorov_flow_14_shared_nn.m
% Original plotting ranges: 479-562.
function pb_plot_040(pbFiles)
pbPath = pb_resolve(pbFiles,'kolmogorov_flow_14_shared_nn_results.mat');
pbWanted = {'training_names','baseline_table','learning_table','summary_table'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
figure

for policy = 1:2

    rows = learning_table.training == training_names(policy);

    subplot(2,1,policy)

    plot(learning_table.iteration_budget(rows), ...
        [learning_table.mean_fit_scaled_operator_RMSE(rows), ...
        learning_table.mean_val_scaled_operator_RMSE(rows)],'o-')

    xlabel('Iteration budget')
    ylabel('Scaled one-step operator RMSE')
    title(training_names(policy)+": shared NN")

    legend('Fitting','Validation','Location','best')

end

figure

for metric = 1:3

    subplot(3,1,metric)
    hold on

    for policy = 1:2

        rows = summary_table.training == training_names(policy);

        if metric == 1
            values = summary_table.mean_operator_RMSE(rows);
        elseif metric == 2
            values = summary_table.mean_spectrum_RMSE(rows);
        else
            values = summary_table.mean_preserved_error_Q(rows);
        end

        plot(summary_table.iteration_budget(rows),values,'o-')

    end

    if metric == 1

        yline(baseline_table.frozen_operator_RMSE(end),'k--')

        ylabel('Operator RMSE')
        title('20-step validation: shared NN')

        legend([training_names;"Frozen DMD"],'Location','best')

    elseif metric == 2

        yline(baseline_table.frozen_spectrum_RMSE(end),'k--')

        ylabel('Spectrum RMSE')

        legend([training_names;"Frozen DMD"],'Location','best')

    else

        yline(baseline_table.frozen_preserved_error_Q(end),'k--')
        yline(baseline_table.persistence_error_Q(end),'k:')

        set(gca,'YScale','log')
        ylabel('Relative field error')

        legend([training_names;"Frozen DMD";"Field persistence"], ...
            'Location','best')

    end

    hold off
    xlabel('Iteration budget')

end
end

% kolmogorov_flow/kolmogorov_flow_15_shared_rollout.m
% Original plotting ranges: 462-570.
function pb_plot_041(pbFiles)
pbPath = pb_resolve(pbFiles,'kolmogorov_flow_15_shared_rollout_results.mat');
pbWanted = {'sample_iterations','horizons','training_names','baseline_table','summary_table','horizon_table'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
figure

for metric = 1:2

    subplot(2,1,metric)
    hold on

    for policy = 1:2

        rows = summary_table.training == training_names(policy);

        if metric == 1
            values = summary_table.mean_spectrum_RMSE(rows);
        else
            values = summary_table.mean_preserved_error_Q(rows);
        end

        plot(summary_table.iteration_budget(rows),values,'o-')

    end

    if metric == 1

        yline(baseline_table.frozen_spectrum_RMSE(end),'k--')
        ylabel('Spectrum RMSE')
        title('20-step autonomous validation')

        legend([training_names;"Frozen DMD"],'Location','best')

    else

        yline(baseline_table.frozen_preserved_error_Q(end),'k--')
        yline(baseline_table.persistence_error_Q(end),'k:')

        set(gca,'YScale','log')
        ylabel('Relative field error')

        legend([training_names;"Frozen DMD";"Field persistence"], ...
            'Location','best')

    end

    hold off
    xlabel('Iteration budget')

end

figure

for metric = 1:3

    subplot(3,1,metric)
    hold on

    for policy = 1:2

        rows = horizon_table.training == training_names(policy);

        if metric == 1
            values = horizon_table.mean_operator_RMSE(rows);
        elseif metric == 2
            values = horizon_table.mean_spectrum_RMSE(rows);
        else
            values = horizon_table.mean_preserved_error_Q(rows);
        end

        plot(horizons,values,'o-')

    end

    if metric == 1

        plot(horizons,baseline_table.frozen_operator_RMSE,'k--')
        ylabel('Operator RMSE')

        title(sprintf('Iteration budget %d',sample_iterations(end)))

        legend([training_names;"Frozen DMD"],'Location','best')

    elseif metric == 2

        plot(horizons,baseline_table.frozen_spectrum_RMSE,'k--')
        ylabel('Spectrum RMSE')

        legend([training_names;"Frozen DMD"],'Location','best')

    else

        plot(horizons,baseline_table.frozen_preserved_error_Q,'k--')
        plot(horizons,baseline_table.persistence_error_Q,'k:')

        ylabel('Relative field error')

        legend([training_names;"Frozen DMD";"Field persistence"], ...
            'Location','best')

    end

    hold off
    xlabel('Forecast steps')

end
end

% kolmogorov_flow/kolmogorov_flow_16_test.m
% Original plotting ranges: 434-545.
function pb_plot_042(pbFiles)
pbPath = pb_resolve(pbFiles,'kolmogorov_flow_16_test_results.mat');
pbWanted = {'primary_method','training_names','seeds','r','w','n_test','test_targets','rolling_origins','horizons','shown_targets','A','rolling','rolling_spectra','rolling_forecasts','autonomous_baseline_table','autonomous_horizon_table','spectrum_curves','field_curves','previous_spectrum_errors','previous_B'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
primary_index = find(training_names == primary_method);
d = r*r;
previous_A = reshape(A(:,rolling_origins-w),d,1,n_test);

figure

subplot(2,1,1)
hold on
for policy = 1:2
    plot(test_targets,reshape(mean(spectrum_curves(policy,:,:),2),1,[]))
end
plot(test_targets,reshape(sqrt(mean(previous_spectrum_errors.^2,1)),1,[]),'k--')
hold off
xlabel('Target snapshot')
ylabel('Spectrum RMSE')
title('Rolling one-step: mean per-snapshot errors over seeds')
legend([training_names;"Previous operator"],'Location','best')

subplot(2,1,2)
hold on
for policy = 1:2
    plot(test_targets,reshape(mean(field_curves(policy,:,:),2),1,[]))
end
previous_energy = sum((previous_B-rolling.B).^2,1) ...
    +rolling.unresolved_energy;
plot(test_targets,reshape(sqrt(previous_energy./rolling.field_energy),1,[]),'k--')
plot(test_targets,reshape(sqrt(rolling.persistence_energy ...
    ./rolling.field_energy),1,[]),'k:')
hold off
xlabel('Target snapshot')
ylabel('Relative field error')
legend([training_names;"Previous operator";"Field persistence"], ...
    'Location','best')

figure

theta = linspace(0,2*pi,200);
example = rolling_forecasts{primary_index,1};

for q = 1:length(shown_targets)

    index = find(test_targets == shown_targets(q));
    truth = rolling_spectra(:,1,index);
    previous = eig(reshape(previous_A(:,1,index),r,r));

    predicted_operator = example.operators(:,1,index);
    prediction = complex(NaN(r,1));

    if all(isfinite(predicted_operator))
        prediction = eig(reshape(predicted_operator,r,r));
    end

    subplot(1,3,q)
    plot(cos(theta),sin(theta),'k:')
    hold on
    plot(real(truth),imag(truth),'ko')
    plot(real(previous),imag(previous),'b+')
    plot(real(prediction),imag(prediction),'rx')
    hold off
    axis equal
    xlabel('Real part')
    ylabel('Imaginary part')
    title(sprintf('Snapshot %d',shown_targets(q)))

    if q == 1
        legend('Unit circle','Actual','Previous operator', ...
            sprintf('NN seed %d',seeds(1)),'Location','best')
    end

end

figure

for metric = 1:2

    subplot(2,1,metric)
    hold on

    for policy = 1:2

        rows = autonomous_horizon_table.training == training_names(policy);

        if metric == 1
            values = autonomous_horizon_table.spectrum_RMSE(rows);
        else
            values = autonomous_horizon_table.field_error_Q(rows);
        end

        plot(horizons,values,'o-')

    end

    if metric == 1
        plot(horizons,autonomous_baseline_table.frozen_spectrum_RMSE,'k--')
        ylabel('Spectrum RMSE')
        title('Autonomous test blocks')
        legend([training_names;"Frozen DMD"],'Location','best')
    else
        plot(horizons,autonomous_baseline_table.frozen_field_error_Q,'k--')
        plot(horizons,autonomous_baseline_table.persistence_error_Q,'k:')
        ylabel('Relative field error')
        legend([training_names;"Frozen DMD";"Field persistence"], ...
            'Location','best')
    end

    hold off
    xlabel('Forecast steps')

end
end

% kolmogorov_flow/kolmogorov_flow_17_damped_validation.m
% Original plotting ranges: 266-322.
function pb_plot_043(pbFiles)
pbPath = pb_resolve(pbFiles,'kolmogorov_flow_17_damped_validation_results.mat');
pbWanted = {'seeds','alphas','horizons','selected_alpha','baseline_table','summary_table','strength_table','selected_horizon_table'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
figure

subplot(2,1,1)
plot(alphas,strength_table.spectrum_RMSE,'o-')
hold on
plot([alphas(1) alphas(end)], ...
    repmat(strength_table.spectrum_RMSE(1),1,2),'k--')
hold off
xlabel('Correction strength alpha')
ylabel('Spectrum RMSE')
title('20-step validation: mean error across seeds')
legend('NN with scaled changes','Frozen DMD','Location','best')

subplot(2,1,2)
plot(alphas,strength_table.field_error_Q,'o-')
hold on
plot([alphas(1) alphas(end)], ...
    repmat(strength_table.field_error_Q(1),1,2),'k--')
plot([alphas(1) alphas(end)], ...
    repmat(baseline_table.persistence_error_Q(end),1,2),'k:')
hold off
xlabel('Correction strength alpha')
ylabel('Relative field error')
legend('NN with scaled changes','Frozen DMD', ...
    'Field persistence','Location','best')

original_table = summary_table(summary_table.alpha == 1,:);

figure

subplot(2,1,1)
plot(horizons,selected_horizon_table.spectrum_RMSE,'o-')
hold on
plot(horizons,original_table.spectrum_RMSE,'s--')
plot(horizons,baseline_table.spectrum_RMSE,'k--')
hold off
xlabel('Forecast steps')
ylabel('Spectrum RMSE')
title(sprintf('Validation-selected alpha = %.2f',selected_alpha))
legend('Selected alpha','Original NN','Frozen DMD','Location','best')

subplot(2,1,2)
plot(horizons,selected_horizon_table.field_error_Q,'o-')
hold on
plot(horizons,original_table.field_error_Q,'s--')
plot(horizons,baseline_table.field_error_Q,'k--')
plot(horizons,baseline_table.persistence_error_Q,'k:')
hold off
xlabel('Forecast steps')
ylabel('Relative field error')
legend('Selected alpha','Original NN','Frozen DMD', ...
    'Field persistence','Location','best')
end

% kolmogorov_flow/kolmogorov_flow_18_spectral_moments.m
% Original plotting ranges: 460-548.
function pb_plot_044(pbFiles)
pbPath = pb_resolve(pbFiles,'kolmogorov_flow_18_spectral_moments_results.mat');
pbWanted = {'training_names','sample_iterations','horizons','baseline_table','summary_table','final_horizon_table'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
H = max(horizons);

figure

for metric = 1:2

    subplot(2,1,metric)
    hold on

    for policy = 1:2

        rows = summary_table.training == training_names(policy) ...
            & summary_table.steps == H;

        if metric == 1
            y = summary_table.spectrum_RMSE(rows);
        else
            y = summary_table.moment_RMSE(rows);
        end

        plot(sample_iterations,y,'o-')

    end

    hold off
    xlabel('Iteration budget')

    if metric == 1

        ylabel('Full-spectrum RMSE')
        title('20-step autonomous validation')

    else

        ylabel('Scaled spectral-moment RMSE')

    end

    legend(training_names,'Location','best')

end

figure

for metric = 1:2

    subplot(2,1,metric)
    hold on

    for policy = 1:2

        rows = final_horizon_table.training == training_names(policy);

        if metric == 1
            y = final_horizon_table.spectrum_RMSE(rows);
        else
            y = final_horizon_table.field_error_Q(rows);
        end

        plot(horizons,y,'o-')

    end

    if metric == 1

        plot(horizons,baseline_table.frozen_spectrum_RMSE,'k--')
        ylabel('Full-spectrum RMSE')
        title('Final iteration budget')
        legend([training_names;"Frozen DMD"],'Location','best')

    else

        plot(horizons,baseline_table.frozen_preserved_error_Q,'k--')
        plot(horizons,baseline_table.persistence_error_Q,'k:')
        ylabel('Relative field error')

        legend([training_names;"Frozen DMD";"Field persistence"], ...
            'Location','best')

    end

    hold off
    xlabel('Forecast steps')

end
end

% kolmogorov_flow/kolmogorov_flow_19_training_horizon.m
% Original plotting ranges: 392-481.
function pb_plot_045(pbFiles)
pbPath = pb_resolve(pbFiles,'kolmogorov_flow_19_training_horizon_results.mat');
pbWanted = {'training_names','sample_iterations','horizons','baseline_table','summary_table','final_horizon_table'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
H = max(horizons);

figure

for metric = 1:2

    subplot(2,1,metric)
    hold on

    for policy = 1:2

        rows = summary_table.training == training_names(policy) ...
            & summary_table.steps == H;

        if metric == 1
            y = summary_table.spectrum_RMSE(rows);
        else
            y = summary_table.moment_RMSE(rows);
        end

        plot(sample_iterations,y,'o-')

    end

    hold off
    xlabel('Iteration budget')

    if metric == 1

        ylabel('Full-spectrum RMSE')
        title('20-step autonomous validation')

    else

        ylabel('Scaled spectral-moment RMSE')

    end

    legend(training_names,'Location','best')

end

figure

for metric = 1:2

    subplot(2,1,metric)
    hold on

    for policy = 1:2

        rows = final_horizon_table.training == training_names(policy);

        if metric == 1
            y = final_horizon_table.spectrum_RMSE(rows);
        else
            y = final_horizon_table.field_error_Q(rows);
        end

        plot(horizons,y,'o-')

    end

    if metric == 1

        plot(horizons,baseline_table.frozen_spectrum_RMSE,'k--')
        ylabel('Full-spectrum RMSE')
        title('Final iteration budget')
        legend([training_names;"Frozen DMD"],'Location','best')

    else

        plot(horizons,baseline_table.frozen_preserved_error_Q,'k--')
        plot(horizons,baseline_table.persistence_error_Q,'k:')
        ylabel('Relative field error')

        legend([training_names;"Frozen DMD";"Field persistence"], ...
            'Location','best')

    end

    hold off
    xlabel('Forecast steps')

end
end

% kolmogorov_flow/kolmogorov_flow_20_fit_validation.m
% Original plotting ranges: 389-450.
function pb_plot_046(pbFiles)
pbPath = pb_resolve(pbFiles,'kolmogorov_flow_20_fit_validation_results.mat');
pbWanted = {'sample_iterations','training_names','objective_values','objective_table','curve_table'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
n_checkpoints = numel(sample_iterations);

figure

for policy = 1:2

    subplot(2,1,policy)

    rows = curve_table.training == training_names(policy);

    plot(sample_iterations, ...
        curve_table.fit_autonomous_data_loss(rows),'o-')

    hold on

    plot(sample_iterations, ...
        curve_table.validation_autonomous_data_loss(rows),'s-')

    hold off

    xlabel('Iteration budget')
    ylabel('Operator + moment data loss')
    title(training_names(policy))

    legend('Fitting: autonomous 20','Validation: autonomous 20', ...
        'Location','best')

end

figure

hold on

for policy = 1:2

    initial = objective_table.initial_augmented_objective(policy);
    means = zeros(size(sample_iterations));

    for c = 1:n_checkpoints

        rows = objective_values(:,1) == policy ...
            & objective_values(:,3) == sample_iterations(c);

        means(c) = mean(objective_values(rows,5))/initial;

    end

    plot(sample_iterations,means,'o-')

end

hold off

xlabel('Iteration budget')
ylabel('Fitting objective / initial objective')
title('Actual augmented fitting objective, using each training protocol')
legend(training_names,'Location','best')
end

% kolmogorov_flow/kolmogorov_flow_21_memorization.m
% Original plotting ranges: 274-323.
function pb_plot_047(pbFiles)
pbPath = pb_resolve(pbFiles,'kolmogorov_flow_21_memorization_results.mat');
pbWanted = {'training_names','seeds','sample_iterations','baseline_table','summary_table'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
frozen_metrics = baseline_table{1,2:end};

figure
for metric = 1:2

    subplot(2,1,metric)
    hold on

    for policy = 1:2
        rows = summary_table.training == training_names(policy);
        if metric == 1
            y = summary_table.relative_operator_error(rows);
        else
            y = summary_table.spectrum_RMSE(rows);
        end
        plot(sample_iterations,y,'o-')
    end

    if metric == 1
        plot([sample_iterations(1),sample_iterations(end)], ...
            repmat(frozen_metrics(3),1,2),'k--')
        ylabel('Relative operator error')
        title('One-window memorization: mean errors across seeds')
    else
        plot([sample_iterations(1),sample_iterations(end)], ...
            repmat(frozen_metrics(4),1,2),'k--')
        ylabel('Full-spectrum RMSE')
    end

    hold off
    xlabel('Iteration budget')
    legend([training_names;"Frozen DMD"],'Location','best')
end

figure
hold on
for policy = 1:2
    rows = summary_table.training == training_names(policy);
    losses = summary_table.objective(rows);
    plot(sample_iterations,losses/losses(1),'o-')
end
hold off
xlabel('Iteration budget')
ylabel('Objective / initial objective')
title('Each loss is normalized by its own initial value')
legend(training_names,'Location','best')
end

% kolmogorov_flow/kolmogorov_flow_22_observed_history.m
% Original plotting ranges: 318-359.
function pb_plot_048(pbFiles)
pbPath = pb_resolve(pbFiles,'kolmogorov_flow_22_observed_history_results.mat');
pbWanted = {'sample_iterations','training_names','protocol_names','baseline_table','summary_table'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
baseline_metrics = baseline_table{:,2:end};

figure
for protocol = 1:2
    subplot(2,1,protocol)
    hold on
    for policy = 1:2
        rows = summary_table.training == training_names(policy) ...
            & summary_table.protocol == protocol_names(protocol);
        plot(sample_iterations, ...
            summary_table.relative_operator_error(rows),'o-')
    end
    plot([sample_iterations(1),sample_iterations(end)], ...
        repmat(baseline_metrics(protocol,3),1,2),'k--')
    hold off
    xlabel('Iteration budget')
    ylabel('Relative operator error')
    title(protocol_names(protocol))
    legend([training_names;"Previous-operator baseline"],'Location','best')
end

figure
for protocol = 1:2
    subplot(2,1,protocol)
    hold on
    for policy = 1:2
        rows = summary_table.training == training_names(policy) ...
            & summary_table.protocol == protocol_names(protocol);
        plot(sample_iterations,summary_table.spectrum_RMSE(rows),'o-')
    end
    plot([sample_iterations(1),sample_iterations(end)], ...
        repmat(baseline_metrics(protocol,4),1,2),'k--')
    hold off
    xlabel('Iteration budget')
    ylabel('Full-spectrum RMSE')
    title(protocol_names(protocol))
    legend([training_names;"Previous-operator baseline"],'Location','best')
end
end

% kolmogorov_flow/kolmogorov_flow_23_width_comparison.m
% Original plotting ranges: 310-352.
function pb_plot_049(pbFiles)
pbPath = pb_resolve(pbFiles,'kolmogorov_flow_23_width_comparison_results.mat');
pbWanted = {'sample_iterations','widths','protocol_names','baseline_table','summary_table'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
baseline_metrics = baseline_table{:,2:end};
plot_names = ["Width 8";"Width 64";"Previous-operator baseline"];

figure
for protocol = 1:2
    subplot(2,1,protocol)
    hold on
    for k = 1:2
        rows = summary_table.width == widths(k) ...
            & summary_table.protocol == protocol_names(protocol);
        plot(sample_iterations, ...
            summary_table.relative_operator_error(rows),'o-')
    end
    plot([sample_iterations(1),sample_iterations(end)], ...
        repmat(baseline_metrics(protocol,3),1,2),'k--')
    hold off
    xlabel('Iteration budget')
    ylabel('Relative operator error')
    title(protocol_names(protocol))
    legend(plot_names,'Location','best')
end

figure
for protocol = 1:2
    subplot(2,1,protocol)
    hold on
    for k = 1:2
        rows = summary_table.width == widths(k) ...
            & summary_table.protocol == protocol_names(protocol);
        plot(sample_iterations,summary_table.spectrum_RMSE(rows),'o-')
    end
    plot([sample_iterations(1),sample_iterations(end)], ...
        repmat(baseline_metrics(protocol,4),1,2),'k--')
    hold off
    xlabel('Iteration budget')
    ylabel('Full-spectrum RMSE')
    title(protocol_names(protocol))
    legend(plot_names,'Location','best')
end
end

% kolmogorov_flow/kolmogorov_flow_24_operator_context.m
% Original plotting ranges: 322-363.
function pb_plot_050(pbFiles)
pbPath = pb_resolve(pbFiles,'kolmogorov_flow_24_operator_context_results.mat');
pbWanted = {'sample_iterations','model_names','protocol_names','baseline_table','summary_table'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
baseline_metrics = baseline_table{:,2:end};
plot_names = [model_names;"Previous-operator baseline"];

figure
for protocol = 1:2
    subplot(2,1,protocol)
    hold on
    for k = 1:2
        rows = summary_table.model == model_names(k) ...
            & summary_table.protocol == protocol_names(protocol);
        plot(sample_iterations, ...
            summary_table.relative_operator_error(rows),'o-')
    end
    plot([sample_iterations(1),sample_iterations(end)], ...
        repmat(baseline_metrics(protocol,3),1,2),'k--')
    hold off
    xlabel('Iteration budget')
    ylabel('Relative operator error')
    title(protocol_names(protocol))
    legend(plot_names,'Location','best')
end

figure
for protocol = 1:2
    subplot(2,1,protocol)
    hold on
    for k = 1:2
        rows = summary_table.model == model_names(k) ...
            & summary_table.protocol == protocol_names(protocol);
        plot(sample_iterations,summary_table.spectrum_RMSE(rows),'o-')
    end
    plot([sample_iterations(1),sample_iterations(end)], ...
        repmat(baseline_metrics(protocol,4),1,2),'k--')
    hold off
    xlabel('Iteration budget')
    ylabel('Full-spectrum RMSE')
    title(protocol_names(protocol))
    legend(plot_names,'Location','best')
end
end

% kolmogorov_flow/kolmogorov_flow_25_context_rollout.m
% Original plotting ranges: 318-360.
function pb_plot_051(pbFiles)
pbPath = pb_resolve(pbFiles,'kolmogorov_flow_25_context_rollout_results.mat');
pbWanted = {'sample_iterations','training_names','protocol_names','baseline_table','summary_table'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
baseline_metrics = baseline_table{:,2:end};
plot_names = [training_names;"Previous-operator baseline"];

figure
for protocol = 1:2
    subplot(2,1,protocol)
    hold on
    for k = 1:2
        rows = summary_table.training == training_names(k) ...
            & summary_table.protocol == protocol_names(protocol);
        plot(sample_iterations, ...
            summary_table.relative_operator_error(rows),'o-')
    end
    plot([sample_iterations(1),sample_iterations(end)], ...
        repmat(baseline_metrics(protocol,3),1,2),'k--')
    hold off
    xlabel('Iteration budget')
    ylabel('Relative operator error')
    title(protocol_names(protocol))
    legend(plot_names,'Location','best')
end

figure
for protocol = 1:2
    subplot(2,1,protocol)
    hold on
    for k = 1:2
        rows = summary_table.training == training_names(k) ...
            & summary_table.protocol == protocol_names(protocol);
        plot(sample_iterations,summary_table.spectrum_RMSE(rows),'o-')
    end
    plot([sample_iterations(1),sample_iterations(end)], ...
        repmat(baseline_metrics(protocol,4),1,2),'k--')
    hold off
    xlabel('Iteration budget')
    ylabel('Full-spectrum RMSE')
    title(protocol_names(protocol))
    legend(plot_names,'Location','best')
end
end

% kolmogorov_flow/kolmogorov_flow_26_joint_matrix.m
% Original plotting ranges: 328-370.
function pb_plot_052(pbFiles)
pbPath = pb_resolve(pbFiles,'kolmogorov_flow_26_joint_matrix_results.mat');
pbWanted = {'sample_iterations','model_names','protocol_names','baseline_table','summary_table'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
baseline_metrics = baseline_table{:,2:end};
plot_names = [model_names;"Previous-operator baseline"];

figure
for protocol = 1:2
    subplot(2,1,protocol)
    hold on
    for k = 1:2
        rows = summary_table.model == model_names(k) ...
            & summary_table.protocol == protocol_names(protocol);
        plot(sample_iterations, ...
            summary_table.relative_operator_error(rows),'o-')
    end
    plot([sample_iterations(1),sample_iterations(end)], ...
        repmat(baseline_metrics(protocol,3),1,2),'k--')
    hold off
    xlabel('Iteration budget')
    ylabel('Relative operator error')
    title(protocol_names(protocol))
    legend(plot_names,'Location','best')
end

figure
for protocol = 1:2
    subplot(2,1,protocol)
    hold on
    for k = 1:2
        rows = summary_table.model == model_names(k) ...
            & summary_table.protocol == protocol_names(protocol);
        plot(sample_iterations,summary_table.spectrum_RMSE(rows),'o-')
    end
    plot([sample_iterations(1),sample_iterations(end)], ...
        repmat(baseline_metrics(protocol,4),1,2),'k--')
    hold off
    xlabel('Iteration budget')
    ylabel('Full-spectrum RMSE')
    title(protocol_names(protocol))
    legend(plot_names,'Location','best')
end
end

% kolmogorov_flow/kolmogorov_flow_27_joint_validation.m
% Original plotting ranges: 396-438.
function pb_plot_053(pbFiles)
pbPath = pb_resolve(pbFiles,'kolmogorov_flow_27_joint_validation_results.mat');
pbWanted = {'sample_iterations','horizons','baseline_table','learning_summary_table','horizon_table'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
learning_values = table2array(learning_summary_table);
horizon_values = table2array(horizon_table);
baseline_metrics = baseline_table{:,{'operator_RMSE','scaled_operator_RMSE','relative_operator_error','spectrum_RMSE','error_B'}};

figure
subplot(2,1,1)
semilogy(sample_iterations,max(learning_values(:,3:5),eps),'o-')
xlabel('Iteration budget')
ylabel('Mean relative operator error')
legend('Fitting one-step','Validation one-step','Validation autonomous', ...
    'Location','best')

subplot(2,1,2)
plot(sample_iterations,learning_values(:,6:7),'o-')
hold on
plot([sample_iterations(1),sample_iterations(end)], ...
    repmat(baseline_metrics(:,4)',2,1),'--')
hold off
xlabel('Iteration budget')
ylabel('Validation spectrum RMSE')
legend('One-step','Autonomous 20','Previous operator','Frozen DMD', ...
    'Location','best')

figure
subplot(2,1,1)
errorbar(horizons,horizon_values(:,2),horizon_values(:,3),'o-')
hold on
plot(horizons,horizon_values(:,4:5),'o-')
hold off
xlabel('Forecast steps')
ylabel('Autonomous spectrum RMSE')
legend('NN mean and seed SD','NN ensemble','Frozen DMD','Location','best')

subplot(2,1,2)
plot(horizons,horizon_values(:,6:10),'o-')
xlabel('Forecast steps')
ylabel('Relative reduced-flow error B')
legend('NN mean','NN ensemble','Frozen DMD','Persistence', ...
    'Actual operators (diagnostic)','Location','best')
end

% kolmogorov_flow/kolmogorov_flow_28_joint_l2.m
% Original plotting ranges: 470-520.
function pb_plot_054(pbFiles)
pbPath = pb_resolve(pbFiles,'kolmogorov_flow_28_joint_l2_results.mat');
pbWanted = {'lambda','sample_iterations','horizons','lambda_values','baseline_table','horizon_table','learning_summary_table'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
labels = compose('lambda = %g',lambda_values(:));
n_strengths = numel(lambda_values);
learning_values = table2array(learning_summary_table);
horizon_values = table2array(horizon_table);
baseline_metrics = baseline_table{:,{'operator_RMSE','scaled_operator_RMSE','relative_operator_error','spectrum_RMSE','error_B'}};

figure
subplot(2,1,1)
hold on
for a = 1:n_strengths
    rows = learning_values(:,1) == lambda_values(a);
    semilogy(sample_iterations,max(learning_values(rows,3),eps),'o-')
end
hold off
set(gca,'YScale','log')
xlabel('Iteration budget')
ylabel('Mean fitting operator error')
legend(labels,'Location','best')

subplot(2,1,2)
hold on
for a = 1:n_strengths
    rows = learning_values(:,1) == lambda_values(a);
    plot(sample_iterations,learning_values(rows,5),'o-')
end
plot([sample_iterations(1),sample_iterations(end)], ...
    repmat(baseline_metrics(2,4),1,2),'k--')
hold off
xlabel('Iteration budget')
ylabel('20-step validation spectrum RMSE')
legend([labels;"Frozen DMD"],'Location','best')

figure
subplot(2,1,1)
errorbar(horizons,horizon_values(:,2),horizon_values(:,3),'o-')
hold on
plot(horizons,horizon_values(:,4:5),'o-')
hold off
xlabel('Forecast steps')
ylabel('Autonomous spectrum RMSE')
legend('Selected mean and seed SD','Ensemble','Frozen DMD','Location','best')

subplot(2,1,2)
plot(horizons,horizon_values(:,6:10),'o-')
xlabel('Forecast steps')
ylabel('Relative reduced-flow error B')
legend('Selected mean','Ensemble','Frozen DMD','Persistence', ...
    'Actual operators (diagnostic)','Location','best')
end

% kolmogorov_flow/kolmogorov_flow_29_consolidated.m
% Original plotting ranges: 233-285.
function pb_plot_055(pbFiles)
pbPath = pb_resolve(pbFiles,'kolmogorov_flow_29_consolidated/consolidated_results.mat');
pbWanted = {};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
T = pb_read(pbFiles,'kolmogorov_flow_16_test_results.mat',{'rolling_summary_table','rolling_baseline_table','autonomous_horizon_table','autonomous_baseline_table','training_names'});
previous = T.rolling_baseline_table(T.rolling_baseline_table.method == "Previous operator",:);
persistence = T.rolling_baseline_table(T.rolling_baseline_table.method == "Field persistence",:);

% Rolling test plots: fixed order, no ordering by observed performance.
labels = [string(T.rolling_summary_table.training);"Previous operator"];
spectrum = [T.rolling_summary_table.spectrum_RMSE;previous.spectrum_RMSE];
field = [T.rolling_summary_table.field_error_Q; ...
    previous.field_error_Q;persistence.field_error_Q];

figure
subplot(2,1,1)
bar(spectrum)
xticks(1:length(labels))
xticklabels(labels)
ylabel('Full-spectrum RMSE')
title('Earlier designated test: rolling one-step')

subplot(2,1,2)
bar(field)
xticks(1:length(field))
xticklabels([labels;"Field persistence"])
ylabel('Relative full-field error Q')
title('Residual-preserving reconstruction')

figure
subplot(2,1,1)
hold on
for k = 1:length(T.training_names)
    rows = T.autonomous_horizon_table.training == T.training_names(k);
    current = sortrows(T.autonomous_horizon_table(rows,:),'steps');
    plot(current.steps,current.spectrum_RMSE,'o-')
end
b = sortrows(T.autonomous_baseline_table,'steps');
plot(b.steps,b.frozen_spectrum_RMSE,'k--')
hold off
xlabel('Forecast steps')
ylabel('Full-spectrum RMSE')
title('Earlier designated test: autonomous blocks')
legend([string(T.training_names);"Frozen DMD"],'Location','best')

subplot(2,1,2)
hold on
for k = 1:length(T.training_names)
    rows = T.autonomous_horizon_table.training == T.training_names(k);
    current = sortrows(T.autonomous_horizon_table(rows,:),'steps');
    plot(current.steps,current.field_error_Q,'o-')
end
plot(b.steps,[b.frozen_field_error_Q,b.persistence_error_Q, ...
    b.actual_operator_error_Q],'--')
hold off
xlabel('Forecast steps')
ylabel('Relative full-field error Q')
legend([string(T.training_names);"Frozen DMD";"Field persistence"; ...
    "Actual operators (diagnostic)"],'Location','best')
end

% pulsating_flow/pulsating_flow_01_svd.m
% Original plotting ranges: 77-94.
function pb_plot_056(pbFiles)
pbPath = pb_resolve(pbFiles,'pulsating_flow_01_svd_workspace.mat');
% This early script had no automatic result save; use a retained workspace only.
load(pbPath);
figure
plot(singular_values)
xlabel('Singular value index')
ylabel('Singular value')
title('SVD of fitting snapshots')

% Velocity field at t = 0
n_space = numel(x);

u0 = reshape(Q(1:n_space,1),size(x));
v0 = reshape(Q(n_space+1:end,1),size(y));

figure
quiver(x,y,u0,v0)
axis equal
xlabel('x')
ylabel('y')
title('Pulsating velocity field at t = 0')
end

% pulsating_flow/pulsating_flow_02_dmd.m
% Original plotting ranges: 98-157.
function pb_plot_057(pbFiles)
pbPath = pb_resolve(pbFiles,'pulsating_flow_02_dmd_workspace.mat');
% This early script had no automatic result save; use a retained workspace only.
load(pbPath);
figure
plot(t_A,Atilde)
hold on
xline(training_cutoff_time,'--')
hold off
xlabel('Window end time')
ylabel('Atilde')
legend('Reference operators','Training cutoff')
title('Pulsating flow: sliding-window DMD')

% Final training-window spectrum
figure
theta = (0:100)*2*pi/100;
plot(cos(theta),sin(theta),'k--')
hold on
scatter(real(mu),imag(mu),36,'k','o')
hold off
axis equal
grid on
xlabel('Real part')
ylabel('Imaginary part')
title('DMD spectrum: final training window')

% Compare velocity fields at the final forecast time
% Shared color limits preserve amplitude differences
color_limit = max(abs([Q(:,end); Q_frozen_DMD(:,end)]));

figure

subplot(2,2,1)
imagesc(x(1,:),y(:,1),reshape(Q(1:n_space,end),size(x)))
axis xy
axis equal tight
caxis([-color_limit,color_limit])
colorbar
title('Original u at t = 6')

subplot(2,2,2)
imagesc(x(1,:),y(:,1),reshape(Q_frozen_DMD(1:n_space,end),size(x)))
axis xy
axis equal tight
caxis([-color_limit,color_limit])
colorbar
title('Frozen DMD u at t = 6')

subplot(2,2,3)
imagesc(x(1,:),y(:,1),reshape(Q(n_space+1:end,end),size(y)))
axis xy
axis equal tight
caxis([-color_limit,color_limit])
colorbar
title('Original v at t = 6')

subplot(2,2,4)
imagesc(x(1,:),y(:,1),reshape(Q_frozen_DMD(n_space+1:end,end),size(y)))
axis xy
axis equal tight
caxis([-color_limit,color_limit])
colorbar
title('Frozen DMD v at t = 6')
end

% pulsating_flow/pulsating_flow_03_nn.m
% Original plotting ranges: 184-246.
function pb_plot_058(pbFiles)
pbPath = pb_resolve(pbFiles,'pulsating_flow_03_nn_workspace.mat');
% This early script had no automatic result save; use a retained workspace only.
load(pbPath);
figure

subplot(2,1,1)
semilogy(info_seed1.TrainingHistory.Iteration, ...
    info_seed1.TrainingHistory.Loss)
hold on
semilogy(info_seed1.ValidationHistory.Iteration, ...
    info_seed1.ValidationHistory.Loss)
hold off
xlabel('Training iteration')
ylabel('Normalized one-step MSE')
legend('Training','Validation')
title('NN training: seed 1')

subplot(2,1,2)
plot(t_test,[A_test; A_predictions(1,:); A_persistence]')
xlabel('Window end time')
ylabel('Atilde')
legend('Test reference','NN seed 1','Operator persistence')
title('Recursive operator forecast')

% Pointwise relative field errors
figure
plot(t_test,[mean(relative_error_curves,1); ...
    sqrt(sum(error_frozen.^2,1))./test_field_norms; ...
    sqrt(sum(error_persistence.^2,1))./test_field_norms; ...
    sqrt(sum(error_diagnostic.^2,1))./test_field_norms]')
xlabel('Time')
ylabel('Relative field error at each time')
legend('NN mean error','Frozen DMD','Field persistence', ...
    'Actual future operators (diagnostic)')
title('Velocity-field forecast errors')

% Final velocity fields; seed 1 is fixed in advance
fields_at_end = [Q_test(:,end),Q_predictions(:,end,1), ...
    Q_frozen_test(:,end)];

field_names = {'Original','NN seed 1','Frozen DMD'};
color_limit = max(abs(fields_at_end(:)));

figure

for j = 1:3

    subplot(2,3,j)
    imagesc(x(1,:),y(:,1), ...
        reshape(fields_at_end(1:n_space,j),size(x)))
    axis xy
    axis equal tight
    caxis([-color_limit,color_limit])
    colorbar
    title([field_names{j},' u at t = 6'])

    subplot(2,3,j+3)
    imagesc(x(1,:),y(:,1), ...
        reshape(fields_at_end(n_space+1:end,j),size(y)))
    axis xy
    axis equal tight
    caxis([-color_limit,color_limit])
    colorbar
    title([field_names{j},' v at t = 6'])

end
end

% pulsating_flow/pulsating_flow_04_recursive_validation.m
% Original plotting ranges: 203-220.
function pb_plot_059(pbFiles)
pbPath = pb_resolve(pbFiles,'pulsating_flow_04_recursive_validation_workspace.mat');
% This early script had no automatic result save; use a retained workspace only.
load(pbPath);
figure

subplot(2,1,1)
semilogy(seeds,validation_results(:,2:3),'o-')
xlabel('Random seed')
ylabel('Validation operator RMSE')
legend('One-step','Recursive')
title('Validation over the same 44 target times')

subplot(2,1,2)
semilogy(seeds,[validation_results(:,4),test_results(:,3)],'o-')
hold on
xline(selected_seed,'--')
hold off
xlabel('Random seed')
ylabel('Relative field error')
legend('44-step validation','59-step test','Selected using validation')
title('Recursive validation and test forecasts')
end

% pulsating_flow/pulsating_flow_05_multistep_training.m
% Original plotting ranges: 197-232.
function pb_plot_060(pbFiles)
pbPath = pb_resolve(pbFiles,'pulsating_flow_05_multistep_training_workspace.mat');
% This early script had no automatic result save; use a retained workspace only.
load(pbPath);
figure
subplot(2,1,1)
semilogy(seeds,test_operator_RMSE,'o-')
hold on
yline(RMSE_operator_persistence,'k--')
hold off
xlabel('Random seed')
ylabel('Test operator RMSE')
legend('One-step training','Recursive-10 training','Operator persistence')

subplot(2,1,2)
semilogy(seeds,test_field_error,'o-')
hold on
yline(relative_frozen_DMD_field_error,'k--')
yline(relative_field_persistence_error,'k:')
hold off
xlabel('Random seed')
ylabel('Relative test field error')
legend('One-step training','Recursive-10 training', ...
    'Frozen DMD','Field persistence')

figure
for m = 1:2
    subplot(2,1,m)
    plot(t_test,A_test,'k','LineWidth',1.5)
    hold on
    plot(t_test,A_predictions(:,:,m)')
    hold off
    xlabel('Time')
    ylabel('Atilde')
    title(method_names(m))
    legend('Reference','Seed 1','Seed 2','Seed 3','Seed 4','Seed 5')
end

% The training loss uses operators, not the velocity field.
% Keep predicted values as dlarrays throughout the recursive calculation.
end

% pulsating_flow/pulsating_flow_06_robust_nn.m
% Original plotting ranges: 211-257.
function pb_plot_061(pbFiles)
pbPath = pb_resolve(pbFiles,'pulsating_flow_06_robust_nn_results.mat');
pbWanted = {'training_logs','A_predictions','A_ensemble','Q_ensemble','A_train','A_test','B','last_train_snapshot','Q_test','spatial_modes','seeds','t_test'};
pbMetadata = whos('-file',pbPath);
pbKeep = intersect(pbWanted,{pbMetadata.name},'stable');
if ~isempty(pbKeep)
    load(pbPath,pbKeep{:});
end
n_seeds = numel(seeds); n_test = numel(A_test);
pointwise_norm = sqrt(sum(Q_test.^2,1));
field_error_curves = zeros(n_seeds,n_test);
for j = 1:n_seeds
    pbQ = spatial_modes*(B(:,last_train_snapshot)*cumprod(A_predictions(j,:)));
    field_error_curves(j,:) = sqrt(sum((pbQ-Q_test).^2,1))./pointwise_norm;
end
Q_frozen_DMD = spatial_modes*(B(:,last_train_snapshot)*(A_train(end).^(0:n_test)));

figure
for j = 1:n_seeds
    values = training_logs{j};
    subplot(2,1,1)
    semilogy(values.iteration,values.fitting_loss)
    hold on
    subplot(2,1,2)
    semilogy(values.iteration,values.validation_score)
    hold on
end
subplot(2,1,1)
hold off
xlabel('Optimizer iteration')
ylabel('Fitting loss')
title('Training horizons increase from 1 to 5 to 10 steps')
legend('Seed 1','Seed 2','Seed 3','Seed 4','Seed 5')
subplot(2,1,2)
hold off
xlabel('Optimizer iteration')
ylabel('Validation score')
title('Recursive validation from three starting times')
legend('Seed 1','Seed 2','Seed 3','Seed 4','Seed 5')

figure
subplot(2,1,1)
plot(t_test,A_predictions')
hold on
plot(t_test,A_ensemble,'b','LineWidth',2)
plot(t_test,A_test,'k--','LineWidth',2)
hold off
xlabel('Time')
ylabel('Atilde')
legend('Seed 1','Seed 2','Seed 3','Seed 4','Seed 5','Ensemble','Reference')
title('Recursive test operator forecasts')

subplot(2,1,2)
plot(t_test,field_error_curves')
hold on
plot(t_test,sqrt(sum((Q_ensemble-Q_test).^2,1))./pointwise_norm, ...
    'b','LineWidth',2)
plot(t_test,sqrt(sum((Q_frozen_DMD(:,2:end)-Q_test).^2,1))./pointwise_norm, ...
    'k--','LineWidth',2)
hold off
xlabel('Time')
ylabel('Relative field error at each time')
legend('Seed 1','Seed 2','Seed 3','Seed 4','Seed 5','Ensemble','Frozen DMD')
end

% scalar_pulse/scalar_pulse_01_dmd.m
% Original plotting ranges: 77-126.
function pb_plot_062(pbFiles)
pbPath = pb_resolve(pbFiles,'scalar_pulse_01_dmd_workspace.mat');
% This early script had no automatic result save; use a retained workspace only.
load(pbPath);
figure
plot(t_A,Atilde)
hold on
xline(training_cutoff_time,'--')
hold off
xlabel('Window end time')
ylabel('Atilde')
legend('Reference operators','Training cutoff')
title('Sliding-window DMD operators')

% Standard DMD reconstruction
x1 = X_reference(:,1);
b0 = Phi\x1;
mu = diag(eigs);

t_DMD = t(n_train:end);
temporal = zeros(r,length(t_DMD));

for i = 1:length(t_DMD)

    temporal(:,i) = b0.*mu.^(i-1);

end

X_dmd = Phi*temporal;

% Original signal versus standard DMD
figure
plot(t_DMD,[v(n_train:end); real(X_dmd)]')
hold on
xline(training_cutoff_time,'--')
hold off
xlabel('Time')
ylabel('v')
legend('Original data','Standard DMD','Training cutoff')
title('Standard DMD: reconstruction and forecast')

%Plot
figure
theta = (0:100)*2*pi/100;
plot(cos(theta),sin(theta),'k--')
hold on
grid on
scatter(real(mu),imag(mu),36,'k','o')
hold off
axis([-1.1 1.1 -1.1 1.1])
axis equal
xlabel('Real part')
ylabel('Imaginary part')
title('DMD spectrum: final training window')
end

% scalar_pulse/scalar_pulse_02_nn.m
% Original plotting ranges: 97-111.
function pb_plot_063(pbFiles)
pbPath = pb_resolve(pbFiles,'scalar_pulse_02_nn_workspace.mat');
% This early script had no automatic result save; use a retained workspace only.
load(pbPath);
figure
plot(info.TrainingHistory.Iteration,info.TrainingHistory.Loss)
hold on
plot(info.ValidationHistory.Iteration,info.ValidationHistory.Loss)
hold off
xlabel('Training iteration')
ylabel('Normalized one-step MSE')
legend('Training','Validation')

% Recursive forecasts of the test operators
figure
plot(t_test,[A_test; A_prediction; A_persistence]')
xlabel('Window end time')
ylabel('Atilde')
legend('Test reference','NN forecast','Persistence')
end

% scalar_pulse/scalar_pulse_03_seeds.m
% Original plotting ranges: 111-118.
function pb_plot_064(pbFiles)
pbPath = pb_resolve(pbFiles,'scalar_pulse_03_seeds_workspace.mat');
% This early script had no automatic result save; use a retained workspace only.
load(pbPath);
figure
semilogy(seeds,results(:,2),'o')
hold on
semilogy(seeds,RMSE_persistence*ones(size(seeds)),'--')
hold off
xlabel('Random seed')
ylabel('Recursive test RMSE')
legend('NN','Persistence')
end

% scalar_pulse/scalar_pulse_04_windows.m
% Original plotting ranges: 174-198.
function pb_plot_065(pbFiles)
pbPath = pb_resolve(pbFiles,'scalar_pulse_04_windows_workspace.mat');
% This early script had no automatic result save; use a retained workspace only.
load(pbPath);
figure

subplot(2,1,1)
semilogy(seed_results(:,1),seed_results(:,3),'o')
hold on
semilogy(w_values,results(:,4),'-')
semilogy(w_values,results(:,6),'--')
hold off
xticks(w_values)
xlabel('Snapshot pairs per window, w')
ylabel('Recursive test RMSE')
legend('NN runs','NN mean','Persistence')
title('All 59 test operators')

subplot(2,1,2)
semilogy(seed_results(:,1),seed_results(:,4),'o')
hold on
semilogy(w_values,results(:,7),'-')
semilogy(w_values,results(:,9),'--')
hold off
xticks(w_values)
xlabel('Snapshot pairs per window, w')
ylabel('Recursive test RMSE')
legend('NN runs','NN mean','Persistence')
title('Common subset without training-window overlap')
end

% scalar_pulse/scalar_pulse_05_timesteps.m
% Original plotting ranges: 188-212.
function pb_plot_066(pbFiles)
pbPath = pb_resolve(pbFiles,'scalar_pulse_05_timesteps_workspace.mat');
% This early script had no automatic result save; use a retained workspace only.
load(pbPath);
figure

subplot(2,1,1)
semilogy(seed_results(:,1),seed_results(:,4),'o')
hold on
semilogy(dt_values,results(:,4),'-')
semilogy(dt_values,results(:,6),'--')
hold off
xticks(sort(dt_values))
xlabel('dt')
ylabel('RMSE / dt')
legend('NN runs','NN mean','Persistence')
title('Same 30 evaluation times')

subplot(2,1,2)
semilogy(seed_results(:,1),seed_results(:,5),'o')
hold on
semilogy(dt_values,results(:,7),'-')
semilogy(dt_values,results(:,9),'--')
hold off
xticks(sort(dt_values))
xlabel('dt')
ylabel('RMSE / dt')
legend('NN runs','NN mean','Persistence')
title('Same 25 times beyond training-window overlap')
end

% scalar_pulse/scalar_pulse_06_signal_forecast.m
% Original plotting ranges: 103-126.
function pb_plot_067(pbFiles)
pbPath = pb_resolve(pbFiles,'scalar_pulse_06_signal_forecast_workspace.mat');
% This early script had no automatic result save; use a retained workspace only.
load(pbPath);
figure
plot([training_cutoff_time,t_test], ...
    [v0,v_test; ...
    v0,v_NN(1,:); ...
    v0,v_frozen_DMD; ...
    v0,v_persistence; ...
    v0,v_actual_operators]')
xlabel('Time')
ylabel('v')
legend('Test reference','NN seed 1','Frozen DMD', ...
    'Signal persistence','Actual future operators (diagnostic)')
title('Scalar signal forecasts')

% Average the pointwise NN absolute errors over all five seeds
figure
plot(t_test,[mean(abs(v_NN-v_test),1); ...
    abs(v_frozen_DMD-v_test); ...
    abs(v_persistence-v_test); ...
    abs(v_actual_operators-v_test)]')
xlabel('Time')
ylabel('Absolute signal error')
legend('NN mean absolute error','Frozen DMD', ...
    'Signal persistence','Actual future operators (diagnostic)')
title('Signal forecast errors')
end

% scalar_pulse/scalar_pulse_07_w1_signal.m
% Original plotting ranges: 222-245.
function pb_plot_068(pbFiles)
pbPath = pb_resolve(pbFiles,'scalar_pulse_07_w1_signal_workspace.mat');
% This early script had no automatic result save; use a retained workspace only.
load(pbPath);
figure
plot([training_cutoff_time,t_test], ...
    [v0,v_test; ...
    v0,v_NN(1,:); ...
    v0,v_frozen_DMD; ...
    v0,v_persistence; ...
    v0,v_actual_operators]')
xlabel('Time')
ylabel('v')
legend('Test reference','NN seed 1','Frozen DMD', ...
    'Signal persistence','Actual future operators (diagnostic)')
title('Signal forecasts with w = 1')

% Average pointwise NN absolute errors across seeds
figure
plot(t_test,[mean(abs(v_NN-v_test),1); ...
    abs(v_frozen_DMD-v_test); ...
    abs(v_persistence-v_test); ...
    abs(v_actual_operators-v_test)]')
xlabel('Time')
ylabel('Absolute signal error')
legend('NN mean absolute error','Frozen DMD', ...
    'Signal persistence','Actual future operators (diagnostic)')
title('Signal forecast errors with w = 1')
end

