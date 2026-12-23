function export_new_kolmogorov_plots(codes)
% Export only the new native MATLAB figures from Codes 30:41.
% Recreate closed figures using saved results and the original plotting code.
% No training, DMD fitting, POD, or raw-snapshot processing is performed.
if nargin==0, codes=30:41; end
assert(isnumeric(codes) && isvector(codes) && all(ismember(codes,30:41)));
codes=unique(codes(:)','stable');
highrank=fullfile(pwd,'kolmogorov_high_rank_results');
if ~isfolder(highrank)
    highrank=uigetdir(pwd,'Select the kolmogorov_high_rank_results folder');
    assert(~isequal(highrank,0),'No results folder selected.');
end
base=fileparts(highrank);
stem=sprintf('kolmogorov_new_plots_%02d_%02d',min(codes),max(codes));
folder=fullfile(base,stem);
if ~isfolder(folder), mkdir(folder); end
zip_file=fullfile(base,[stem '.zip']);
catalog=plotCatalog(highrank,base);
exported={}; log_code=[]; log_figure=[]; log_file=strings(0,1); log_status=strings(0,1);

for code=codes
    item=catalog{code-29}; handles=cell(size(item.names));
    for j=1:numel(item.names), handles{j}=latestFigure(item.names{j}); end
    before=findall(groot,'Type','figure');
    made=gobjects(0);
    if any(cellfun(@isempty,handles))
        if isfile(item.result)
            fprintf('Recreating Code %d figures from saved results...\n',code);
            try
                drawSaved(code,item.result);
                after=findall(groot,'Type','figure');
                made=after(~ismember(after,before));
                for j=1:numel(item.names)
                    if isempty(handles{j}), handles{j}=latestFigure(item.names{j}); end
                end
            catch err
                warning('newplots:Recreate','Code %d could not be recreated: %s',code,err.message);
                after=findall(groot,'Type','figure');
                made=after(~ismember(after,before));
            end
        else
            fprintf('Saved Code %d results not found: %s\n',code,item.result);
        end
    end
    for j=1:numel(item.names)
        filename=sprintf('%s__figure_%02d.pdf',item.script,j);
        status="missing";
        if ~isempty(handles{j}) && isgraphics(handles{j},'figure')
            try
                fprintf('Exporting Code %d, figure %d: %s\n',code,j,filename);
                drawnow;
                exportgraphics(handles{j},fullfile(folder,filename), ...
                    'ContentType','vector','BackgroundColor','white');
                info=dir(fullfile(folder,filename));
                assert(~isempty(info) && info.bytes>0,'The exported PDF is empty.');
                exported{end+1}=filename;
                status="exported";
            catch err
                status="export failed: "+string(err.message);
                warning('newplots:Export','Code %d figure %d: %s',code,j,err.message);
            end
        end
        log_code(end+1,1)=code; log_figure(end+1,1)=j;
        log_file(end+1,1)=string(filename); log_status(end+1,1)=status;
    end
    % Close only figures created here. Previously open figures are retained.
    if ~isempty(made), delete(made(isgraphics(made))); end
end

manifest=table(log_code,log_figure,log_file,log_status, ...
    'VariableNames',{'code','figure','filename','status'});
writetable(manifest,fullfile(folder,'export_manifest.csv'));
assert(~isempty(exported),'No PDFs were exported. Check the results-folder selection.');
if isfile(zip_file), delete(zip_file); end
zip(zip_file,exported,folder);
disp(manifest)
fprintf('\nExported %d of %d new figures.\n',numel(exported),height(manifest));
fprintf('ZIP file: %s\n',zip_file);
if any(manifest.status~="exported")
    fprintf('Some figures are missing. Their details are listed above and in export_manifest.csv.\n');
end
fprintf('Download the ZIP from the MATLAB Drive Files panel and upload its PDFs to Overleaf.\n');
end

function f=latestFigure(name)
    f=findall(groot,'Type','figure','Name',name);
    if isempty(f), return; end
    numbers=arrayfun(@(x)x.Number,f); [~,j]=max(numbers); f=f(j);
end

function catalog=plotCatalog(highrank,base)
    shift=fullfile(highrank,'pidmd_shift');
    window=fullfile(shift,'window_200');
    sweep=fullfile(shift,'rank_sweep_36');
    selected=fullfile(sweep,'selected_windows_37');
    result={fullfile(highrank,'high_rank_dmd_prepared.mat'), ...
        fullfile(highrank,'high_rank_nn_validation.mat'), ...
        fullfile(base,'kolmogorov_momentum_audit','momentum_audit.mat'), ...
        fullfile(shift,'shift_pidmd_validation.mat'), ...
        fullfile(window,'window_comparison.mat'), ...
        fullfile(window,'nn_35','nn_validation.mat'), ...
        fullfile(sweep,'rank_sweep.mat'), ...
        fullfile(selected,'selected_window_comparison.mat'), ...
        fullfile(selected,'nn_38','nn_validation.mat'), ...
        fullfile(selected,'nn_38','diagnostics_39','observed_autonomous.mat'), ...
        fullfile(selected,'nn_40','recursive_comparison.mat'), ...
        fullfile(selected,'nn_40','test_41','fixed_model_test.mat')};
    catalog=cell(12,1);
    catalog{1}=struct('script','kolmogorov_flow_30_high_rank_prepare', ...
        'result',result{1},'names',{{'Higher POD ranks','Higher-rank DMD validation'}});
    catalog{2}=struct('script','kolmogorov_flow_31_high_rank_train', ...
        'result',result{2},'names',{{'Higher-rank NN comparison'}});
    catalog{3}=struct('script','kolmogorov_flow_32_momentum_audit', ...
        'result',result{3},'names',{{'Fitting-data momentum audit'}});
    catalog{4}=struct('script','kolmogorov_flow_33_shift_pidmd', ...
        'result',result{4},'names',{{'Shift-invariant DMD validation','Estimated DMD spectra'}});
    catalog{5}=struct('script','kolmogorov_flow_34_shift_windows', ...
        'result',result{5},'names',{{'Window DMD validation','Window operator evolution'}});
    catalog{6}=struct('script','kolmogorov_flow_35_shift_nn', ...
        'result',result{6},'names',{{'Code 35 selected checkpoints','Code 35 all checkpoints'}});
    catalog{7}=struct('script','kolmogorov_flow_36_rank_sweep', ...
        'result',result{7},'names',{{'Code 36 rank sweep','Code 36 projection and forecast tradeoff'}});
    catalog{8}=struct('script','kolmogorov_flow_37_selected_windows', ...
        'result',result{8},'names',{{'Code 37 all-window audit','Code 37 autonomous baselines'}});
    catalog{9}=struct('script','kolmogorov_flow_38_selected_rank_nn', ...
        'result',result{9},'names',{{'Code 38 selected checkpoints','Code 38 all checkpoints'}});
    catalog{10}=struct('script','kolmogorov_flow_39_observed_autonomous', ...
        'result',result{10},'names',{{'Code 39 checkpoint diagnostics','Code 39 final checkpoint horizons'}});
    catalog{11}=struct('script','kolmogorov_flow_40_recursive_training', ...
        'result',result{11},'names',{{'Code 40 autonomous spectral learning','Code 40 final autonomous field forecasts'}});
    catalog{12}=struct('script','kolmogorov_flow_41_fixed_test', ...
        'result',result{12},'names',{{'Code 41 autonomous spectra','Code 41 autonomous preserved fields','Code 41 observed versus autonomous spectra'}});
end

function drawSaved(code,file)
    switch code
        case 30, draw30(file);
        case 31, draw31(file);
        case 32, draw32(file);
        case 33, draw33(file);
        case 34, draw34(file);
        case 35, draw35(file);
        case 36, draw36(file);
        case 37, draw37(file);
        case 38, draw38(file);
        case 39, draw39(file);
        case 40, draw40(file);
        case 41, draw41(file);
    end
end


function draw30(file)
load(file,'settings','rank_table','window_table','baseline_table');
r_values=settings.ranks; w=settings.w; n_ranks=numel(r_values);
figure('Color','w','Name','Higher POD ranks');
    subplot(1,2,1)
    plot(r_values,rank_table.fitting_projection_error,'o-','LineWidth',1.2)
    hold on
    plot(r_values,rank_table.validation_projection_error,'s-','LineWidth',1.2)
    hold off
    grid on
    xlabel('POD modes')
    ylabel('Relative projection error')
    legend('Fitting','Validation','Location','best')
    subplot(1,2,2)
    semilogy(r_values,window_table.max_fitting_condition,'o-','LineWidth',1.2)
    hold on
    semilogy(r_values,window_table.max_validation_condition,'s-','LineWidth',1.2)
    hold off
    grid on
    xlabel('POD modes')
    ylabel('Maximum window condition number')
    legend('Fitting','Validation','Location','best')

    figure('Color','w','Name','Higher-rank DMD validation');
    for j = 1:n_ranks
        subplot(2,2,j)
        rows = baseline_table.r == r_values(j);
        T = baseline_table(rows,:);
        plot(T.steps,T.frozen_standard_error_Q,'o-', ...
            T.steps,T.frozen_preserved_error_Q,'s-', ...
            T.steps,T.persistence_error_Q,'--', ...
            T.steps,T.actual_standard_error_Q,':','LineWidth',1.2)
        grid on
        xlabel('Forecast steps')
        ylabel('Relative field error')
        title(sprintf('r = %d, w = %d',r_values(j),w))
        legend('Frozen: standard','Frozen: preserved','Field persistence', ...
            'Measured operators: standard','Location','best')
    end
end


function draw31(file)
load(file,'cfg','rank_summary_table');
figure('Color','w','Name','Higher-rank NN comparison');
    subplot(1,2,1)
    plot(cfg.ranks,rank_summary_table.spectral_skill_vs_frozen,'o-','LineWidth',1.2)
    yline(0,'--')
    xlabel('POD modes'); ylabel('Spectral skill versus frozen DMD'); grid on
    subplot(1,2,2)
    errorbar(cfg.ranks,rank_summary_table.mean_preserved_error_Q, ...
        rank_summary_table.std_preserved_error_Q,'o-','LineWidth',1.2)
    hold on
    plot(cfg.ranks,rank_summary_table.frozen_preserved_error_Q,'s--')
    plot(cfg.ranks,rank_summary_table.persistence_error_Q,'k:')
    hold off
    xlabel('POD modes'); ylabel('20-step relative field error'); grid on
    legend('NN mean and seed SD','Frozen DMD','Field persistence','Location','best')
end


function draw32(file)
load(file,'n_fit','observed_means','velocity_reference','diagnostic_tolerance');
mean_drift=observed_means-observed_means(:,1);
f = figure('Name','Fitting-data momentum audit','Color','w','Visible','on');
    ax = subplot(2,1,1,'Parent',f);
    plot(ax,1:n_fit,observed_means'/velocity_reference,'LineWidth',1.1);
    xlabel(ax,'Fitting snapshot'); ylabel(ax,'Spatial mean / velocity scale');
    legend(ax,'u','v','Location','best'); grid(ax,'on');
    title(ax,'Observed mean velocities');
    ax = subplot(2,1,2,'Parent',f);
    semilogy(ax,1:n_fit,max(abs(mean_drift')/velocity_reference,eps), ...
        'LineWidth',1.1);
    hold(ax,'on'); yline(ax,diagnostic_tolerance,'k--','Tolerance');
    xlabel(ax,'Fitting snapshot'); ylabel(ax,'Absolute mean drift / velocity scale');
    legend(ax,'u','v','Location','best'); grid(ax,'on');
end


function draw33(file)
load(file,'cfg','model_table','horizon_table','eigenvalues');
method=model_table.method; models=cell(numel(method),1);
figure('Color','w','Name','Shift-invariant DMD validation');
    for panel = 1:2
        subplot(1,2,panel); hold on
        for k = 1:numel(models)
            rows = horizon_table.method == method(k);
            if panel == 1, y = horizon_table.standard_error_Q(rows);
            else, y = horizon_table.preserved_error_Q(rows); end
            plot(cfg.horizons,y,'o-','DisplayName',method(k));
        end
        plot(cfg.horizons,horizon_table.persistence_error_Q(1:4),'k:', ...
            'DisplayName','Field persistence');
        xlabel('Forecast steps'); ylabel('Relative field error'); grid on
        if panel == 1, title('Standard reconstruction');
        else, title('Residual-preserving reconstruction'); end
        legend('Location','best'); hold off
    end
    figure('Color','w','Name','Estimated DMD spectra');
    theta = linspace(0,2*pi,300);
    for k = 1:numel(models)
        subplot(2,3,k)
        plot(cos(theta),sin(theta),'k:'); hold on
        plot(real(eigenvalues{k}),imag(eigenvalues{k}),'.'); hold off
        axis equal; grid on; xlabel('Real'); ylabel('Imaginary'); title(method(k))
    end
end


function draw34(file)
load(file,'cfg','protocol_table','horizon_table','case_files');
method=protocol_table.method; cases=readCases(case_files,file);
figure('Color','w','Name','Window DMD validation');
    for panel = 1:2
        subplot(1,2,panel); hold on
        for k = 1:5
            rows = horizon_table.method == method(k);
            if panel == 1, y = horizon_table.frozen_standard_error_Q(rows);
            else, y = horizon_table.frozen_preserved_error_Q(rows); end
            plot(cfg.horizons,y,'o-','DisplayName',method(k));
        end
        plot(cfg.horizons,cases{1}.frozen(:,6),'k:','DisplayName','Field persistence');
        xlabel('Forecast steps'); ylabel('Relative field error'); grid on
        if panel == 1, title('Standard reconstruction'); else, title('Residual preserved'); end
        legend('Location','best'); hold off
    end
    figure('Color','w','Name','Window operator evolution');
    subplot(2,1,1); hold on
    for k = 1:5
        plot(cfg.operator_end_snapshots,max(abs(cases{k}.spectra),[],1),'DisplayName',method(k));
    end
    xline(320,'k--','Fitting cutoff','HandleVisibility','off');
    xlabel('Window end snapshot'); ylabel('Spectral radius'); grid on; legend('Location','best')
    subplot(2,1,2); hold on
    for k = 1:5
        C = cases{k}; delta = diff(C.coefficients,1,2);
        change = sqrt(sum(C.weights.*delta.^2,1));
        previous = sqrt(sum(C.weights.*C.coefficients(:,1:end-1).^2,1));
        plot(cfg.operator_end_snapshots(2:end),change./max(previous,eps),'DisplayName',method(k));
    end
    xline(320,'k--','Fitting cutoff','HandleVisibility','off');
    xlabel('Window end snapshot'); ylabel('Relative operator change'); grid on; legend('Location','best')
end


function draw35(file)
load(file,'cfg','validation_summary_table','seed_statistics_table','checkpoint_table','baselines');
method_names=validation_summary_table.method;
figure('Color','w','Name','Code 35 selected checkpoints');
    subplot(1,2,1)
    bar(1:5,validation_summary_table.spectral_skill_vs_own_frozen);
    yline(0,'k--'); xticks(1:5); xticklabels(method_names); xtickangle(30);
    ylabel('Spectral skill versus own frozen baseline'); grid on
    subplot(1,2,2)
    errorbar(1:5,validation_summary_table.mean_preserved_error_Q, ...
        seed_statistics_table.std_preserved_error_Q,'o-'); hold on
    plot(1:5,validation_summary_table.frozen_preserved_error_Q,'s--');
    plot(1:5,validation_summary_table.persistence_error_Q,'k:'); hold off
    xticks(1:5); xticklabels(method_names); xtickangle(30);
    ylabel('20-step relative field error, residual preserved'); grid on
    legend('NN mean and seed SD','Frozen DMD','Field persistence','Location','best');
    figure('Color','w','Name','Code 35 all checkpoints'); hold on
    for k = 1:5
        curve = zeros(size(cfg.budgets));
        for j = 1:numel(cfg.budgets)
            rows = checkpoint_table.case_id == k & checkpoint_table.budget == cfg.budgets(j);
            curve(j) = mean(checkpoint_table.spectrum_RMSE(rows))/baselines{k}(end,2);
        end
        plot(cfg.budgets,curve,'o-','DisplayName',method_names(k));
    end
    yline(1,'k--','Frozen baseline','HandleVisibility','off');
    xlabel('Training update budget'); ylabel('Spectrum RMSE / own frozen RMSE');
    grid on; legend('Location','best'); hold off
end


function draw36(file)
load(file,'cfg','basis_table','condition_table','validation_table','selection_table');
basis_names=unique(basis_table.basis,'stable'); methods=selection_table.method;
figure('Color','w','Name','Code 36 rank sweep');
    subplot(2,2,1); hold on
    for b=1:3
        rows = basis_table.basis==basis_names(b);
        plot(basis_table.r(rows),basis_table.validation_projection_error_Q(rows), ...
            'o-','DisplayName',basis_names(b));
    end
    xlabel('Real dimensions'); ylabel('Validation projection error'); grid on; legend('Location','best')
    for panel=2:4
        subplot(2,2,panel); hold on
        for k=1:5
            rows = validation_table.method==methods(k);
            if panel==2, y=validation_table.standard_error_Q(rows);
            elseif panel==3, y=validation_table.preserved_error_Q(rows);
            else, y=condition_table.max_condition_at_checks(rows); end
            if panel==4, semilogy(cfg.ranks,y,'o-','DisplayName',methods(k));
            else, plot(cfg.ranks,y,'o-','DisplayName',methods(k)); end
        end
        if panel<4, yline(validation_table.persistence_error_Q(1),'k:','Persistence','HandleVisibility','off'); end
        xlabel('Real dimensions'); grid on; legend('Location','best')
        if panel==2, ylabel('20-step standard field error');
        elseif panel==3, ylabel('20-step residual-preserved error');
        else, set(gca,'YScale','log'); ylabel('Largest checked window condition'); end
    end
    figure('Color','w','Name','Code 36 projection and forecast tradeoff'); hold on
    for k=1:5
        rows = validation_table.method==methods(k); T=validation_table(rows,:);
        plot(T.projection_error_Q,T.standard_error_Q,'o-','DisplayName',methods(k));
        for j=1:height(T)
            text(T.projection_error_Q(j),T.standard_error_Q(j),sprintf(' %d',T.r(j)));
        end
    end
    xlabel('Validation projection error'); ylabel('20-step standard field error');
    grid on; legend('Location','best'); hold off
end


function draw37(file)
load(file,'cfg','protocol_table','case_files');
method=protocol_table.method; cases=readCases(case_files,file);
labels=method+", r="+string(cfg.ranks');
    figure('Color','w','Name','Code 37 all-window audit');
    subplot(2,1,1); hold on
    for k=1:4
        semilogy(cfg.operator_end_snapshots,cases{k}.condition,'DisplayName',labels(k));
    end
    set(gca,'YScale','log'); xline(320,'k--','Fitting cutoff','HandleVisibility','off');
    xlabel('Window end snapshot'); ylabel('Window condition number'); grid on; legend('Location','best')
    subplot(2,1,2); hold on
    for k=1:4
        plot(cfg.operator_end_snapshots,max(abs(cases{k}.spectra),[],1),'DisplayName',labels(k));
    end
    yline(1,'k:','HandleVisibility','off'); xline(320,'k--','Fitting cutoff','HandleVisibility','off');
    xlabel('Window end snapshot'); ylabel('Spectral radius'); grid on; legend('Location','best')
    figure('Color','w','Name','Code 37 autonomous baselines');
    for panel=1:2
        subplot(1,2,panel); hold on
        for k=1:4
            plot(cfg.horizons,cases{k}.frozen(:,3+panel),'o-','DisplayName',labels(k));
        end
        plot(cfg.horizons,cases{1}.frozen(:,6),'k:','DisplayName','Field persistence');
        xlabel('Forecast steps'); ylabel('Relative field error'); grid on; legend('Location','best')
        if panel==1, title('Standard reconstruction'); else, title('Residual preserved'); end
    end
end


function draw38(file)
load(file,'cfg','validation_summary_table','seed_statistics_table','checkpoint_table','baselines');
method_names=validation_summary_table.method; rank_values=cfg.ranks(:); nc=numel(method_names);
labels = method_names+", r="+string(rank_values);
    figure('Color','w','Name','Code 38 selected checkpoints');
    subplot(1,2,1)
    bar(1:nc,validation_summary_table.spectral_skill_vs_own_frozen);
    yline(0,'k--'); xticks(1:nc); xticklabels(labels); xtickangle(30);
    ylabel('Spectral skill versus own frozen baseline'); grid on
    subplot(1,2,2)
    errorbar(1:nc,validation_summary_table.mean_preserved_error_Q, ...
        seed_statistics_table.std_preserved_error_Q,'o-'); hold on
    plot(1:nc,validation_summary_table.frozen_preserved_error_Q,'s--');
    plot(1:nc,validation_summary_table.persistence_error_Q,'k:'); hold off
    xticks(1:nc); xticklabels(labels); xtickangle(30);
    ylabel('20-step relative field error, residual preserved'); grid on
    legend('NN mean and seed SD','Frozen DMD','Field persistence','Location','best');
    figure('Color','w','Name','Code 38 all checkpoints'); hold on
    for k = 1:nc
        curve = zeros(size(cfg.budgets));
        for j = 1:numel(cfg.budgets)
            rows = checkpoint_table.case_id == k & checkpoint_table.budget == cfg.budgets(j);
            curve(j) = mean(checkpoint_table.spectrum_RMSE(rows))/baselines{k}(end,2);
        end
        plot(cfg.budgets,curve,'o-','DisplayName',labels(k));
    end
    yline(1,'k--','Frozen baseline','HandleVisibility','off');
    xlabel('Training update budget'); ylabel('Spectrum RMSE / own frozen RMSE');
    grid on; legend('Location','best'); hold off
end


function draw39(file)
load(file,'settings','checkpoint_table','baseline_table','horizon_table');
cfg=settings.training_cfg; method_names=unique(checkpoint_table.method,'stable');
rank_values=cfg.ranks(:); nc=numel(method_names); H=max(cfg.horizons);
protocol_names=["Rolling one-step";"Autonomous"];
labels = method_names+", r="+string(rank_values);
    figure('Color','w','Name','Code 39 checkpoint diagnostics');
    for k = 1:nc
        subplot(2,2,k)
        T = checkpoint_table(checkpoint_table.case_id == k,:);
        br = baseline_table(baseline_table.case_id == k & baseline_table.steps == H,:);
        bo = br.spectrum_RMSE(br.protocol_id == 1);
        ba = br.spectrum_RMSE(br.protocol_id == 2);
        plot(T.budget,T.rolling_spectrum_RMSE/bo,'o-'); hold on
        plot(T.budget,T.auto_spectrum_RMSE/ba,'s-');
        yline(1,'k:','HandleVisibility','off'); hold off
        title(labels(k)); xlabel('Training update budget');
        ylabel('Spectrum RMSE / own protocol baseline'); grid on
        legend('Rolling one-step','Autonomous 20','Location','best');
    end
    figure('Color','w','Name','Code 39 final checkpoint horizons');
    for k = 1:nc
        subplot(2,2,k); hold on
        for mode = 1:2
            T = horizon_table(horizon_table.case_id == k & horizon_table.protocol_id == mode,:);
            errorbar(T.steps,T.preserved_error_Q,T.std_preserved_error_Q, ...
                'o-','DisplayName',protocol_names(mode));
        end
        T = baseline_table(baseline_table.case_id == k & baseline_table.protocol_id == 2,:);
        plot(T.steps,T.preserved_error_Q,'k--','DisplayName','Frozen DMD');
        plot(T.steps,T.persistence_error_Q,'k:','DisplayName','Field persistence');
        title(labels(k)); xlabel('Steps scored per origin');
        ylabel('Relative field error, residual preserved'); grid on
        legend('Location','best'); hold off
    end
end


function draw40(file)
load(file,'cfg','checkpoint_table','horizon_table','baselines','validation_summary_table');
methods=unique(validation_summary_table.method,'stable');
rank_values=cfg.ranks(:); nc=numel(methods); nt=numel(cfg.training_names);
labels = methods+", r="+string(rank_values);
    figure('Color','w','Name','Code 40 autonomous spectral learning');
    for k = 1:nc
        subplot(2,2,k); hold on
        for mode = 1:nt
            curve = zeros(size(cfg.budgets));
            for j = 1:numel(cfg.budgets)
                T = checkpoint_table(checkpoint_table.case_id == k ...
                    & checkpoint_table.training_id == mode ...
                    & checkpoint_table.budget == cfg.budgets(j),:);
                curve(j) = mean(T.spectrum_RMSE)/baselines{k}(end,2);
            end
            plot(cfg.budgets,curve,'o-','DisplayName',cfg.training_names(mode));
        end
        yline(1,'k:','HandleVisibility','off'); title(labels(k));
        xlabel('Training update budget'); ylabel('Spectrum RMSE / own frozen RMSE');
        grid on; legend('Location','best'); hold off
    end
    figure('Color','w','Name','Code 40 final autonomous field forecasts');
    for k = 1:nc
        subplot(2,2,k); hold on
        for mode = 1:nt
            T = horizon_table(horizon_table.case_id == k ...
                & horizon_table.training_id == mode & horizon_table.stage_id == 2,:);
            plot(T.steps,T.preserved_error_Q,'o-','DisplayName',cfg.training_names(mode));
        end
        plot(cfg.horizons,baselines{k}(:,5),'k--','DisplayName','Frozen DMD');
        plot(cfg.horizons,baselines{k}(:,6),'k:','DisplayName','Field persistence');
        title(labels(k)); xlabel('Forecast steps'); ylabel('Relative field error, residual preserved');
        grid on; legend('Location','best'); hold off
    end
end


function draw41(file)
load(file,'cfg','E','horizon_summary_table','baseline_table','matched_summary_table');
methods=unique(baseline_table.method,'stable');
T=horizon_summary_table; B=baseline_table; matched=matched_summary_table;
    figure('Color','w','Name','Code 41 autonomous spectra');
    for k=1:4
        subplot(2,2,k); hold on
        for stage=1:2
            for mode=1:2
                A=T(T.case_id==k & T.protocol_id==2 & T.training_id==mode & T.stage_id==stage,:);
                plot(A.steps,A.mean_spectrum_RMSE./A.frozen_spectrum_RMSE,'o-', ...
                    'DisplayName',cfg.training_names(mode)+", "+E.stages(stage));
            end
        end
        yline(1,'k:','DisplayName','Own frozen DMD'); grid on
        title(methods(k)+", r="+string(cfg.ranks(k)));
        xlabel('Forecast steps'); ylabel('Spectrum RMSE / own frozen'); legend('Location','best');
    end
    figure('Color','w','Name','Code 41 autonomous preserved fields');
    for k=1:4
        subplot(2,2,k); hold on
        for stage=1:2
            for mode=1:2
                A=T(T.case_id==k & T.protocol_id==2 & T.training_id==mode & T.stage_id==stage,:);
                plot(A.steps,A.mean_preserved_error_Q,'o-', ...
                    'DisplayName',cfg.training_names(mode)+", "+E.stages(stage));
            end
        end
        A=B(B.case_id==k & B.protocol_id==2 & B.baseline_id==1,:);
        plot(A.steps,A.preserved_error_Q,'k--','DisplayName','Own frozen DMD');
        plot(A.steps,A.persistence_error_Q,'k:','DisplayName','Field persistence');
        A=B(B.case_id==k & B.protocol_id==2 & B.baseline_id==2,:);
        plot(A.steps,A.preserved_error_Q,'-.','DisplayName','Measured operators (diagnostic)');
        grid on; title(methods(k)+", r="+string(cfg.ranks(k)));
        xlabel('Forecast steps'); ylabel('Relative full-field error'); legend('Location','best');
    end
    figure('Color','w','Name','Code 41 observed versus autonomous spectra');
    labels=methods+", r="+string(cfg.ranks(:));
    for protocol=1:2
        subplot(2,1,protocol); values=zeros(4,4); names=strings(1,4); col=0;
        for stage=1:2
            for mode=1:2
                col=col+1; names(col)=cfg.training_names(mode)+", "+E.stages(stage);
                for k=1:4
                    A=matched(matched.case_id==k & matched.protocol_id==protocol ...
                        & matched.training_id==mode & matched.stage_id==stage,:);
                    values(k,col)=A.spectral_skill_vs_own_frozen;
                end
            end
        end
        bar(values); yline(0,'k:'); grid on; xticks(1:4); xticklabels(labels);
        ylabel('Spectral skill versus own baseline'); title(E.protocols(protocol+1));
        legend(names,'Location','best');
    end
end


function cases=readCases(files,result_file)
    cases=cell(size(files));
    for j=1:numel(files)
        path=files{j};
        if ~isfile(path)
            [~,name,ext]=fileparts(path);
            path=fullfile(fileparts(result_file),[name ext]);
        end
        assert(isfile(path),'Saved case file is missing: %s',path);
        D=load(path,'C'); cases{j}=D.C;
    end
end
