% Code 44 plotting recovery. Saved metrics only; no training or selection.
clear; clc;
base=pwd;
if isfolder(thesis_drive_root()), base=thesis_drive_root(); end
folder=fullfile(base,'kolmogorov_high_rank_results','pidmd_shift', ...
    'rank_sweep_36','selected_windows_37','coupling_42','nn_44');
file=fullfile(folder,'neural_comparison.mat');
if ~isfile(file)
    [name,path]=uigetfile('*.mat','Select neural_comparison.mat from Code 44');
    assert(~isequal(name,0),'No file selected.');
    file=fullfile(path,name);
end
S=load(file,'cfg','C','A','fit','selected_table','selected_metrics');
cfg=S.cfg; C=S.C; folder=fileparts(file);
na=numel(cfg.architectures); ns=numel(cfg.seeds);
nh=numel(cfg.horizons); nb=numel(cfg.budgets);
colors=lines(na);
assert(na==3 && ns==5 && size(S.selected_metrics,1)==nh);

% Original checkpoint curves, using each selected penalty.
f=figure('Visible','off','Color','w','Position',[60 100 1100 430]);
tiles=tiledlayout(f,1,2,'TileSpacing','compact');
for panel=1:2
    ax=nexttile(tiles); hold(ax,'on');
    for a=1:na
        ell=S.selected_table.penalty_id(a); values=zeros(nb,1);
        for b=1:nb
            if panel==1
                values(b)=mean(S.A(end,2,a,ell,:,b),'all');
            else
                values(b)=mean(S.fit(a,ell,:,b),'all');
            end
        end
        plot(ax,cfg.budgets,values,'o-','Color',colors(a,:), ...
            'DisplayName',char(cfg.architectures(a)));
    end
    if panel==1
        yline(ax,C.frozen(end,2),'k--','DisplayName','Frozen DMD');
        ylabel(ax,'20-step spectrum RMSE');
    else
        ylabel(ax,'Clean fitting operator RMSE');
    end
    xlabel(ax,'Update budget'); grid(ax,'on'); legend(ax,'Location','best');
end
saveNative(f,folder,1);

% Original selected-policy horizons. Budget zero means frozen DMD.
f=drawHorizons(S.selected_metrics,S.selected_table.budget,cfg,C,colors);
sgtitle(f,'Validation-selected policies');
saveNative(f,folder,2);

% Additional view of the actual trained checkpoints at the final budget.
Q=zeros(nh,7,na,ns);
for a=1:na
    ell=S.selected_table.penalty_id(a);
    Q(:,:,a,:)=reshape(S.A(:,:,a,ell,:,end),nh,7,1,ns);
end
f=drawHorizons(Q,repmat(cfg.budgets(end),na,1),cfg,C,colors);
sgtitle(f,'Final-budget comparison at the selected penalties');
saveNative(f,folder,3);

fprintf('Plots recreated from saved metrics in:\n%s\n',folder);
fprintf('No networks were trained and no settings were reselected.\n');

function f=drawHorizons(M,budgets,cfg,C,colors)
nh=numel(cfg.horizons); ns=numel(cfg.seeds);
f=figure('Visible','off','Color','w','Position',[60 100 1450 430]);
tiles=tiledlayout(f,1,3,'TileSpacing','compact');
columns=[2 4 5];
labels={'Spectrum RMSE','Standard field error','Preserved-residual field error'};
for panel=1:3
    ax=nexttile(tiles); hold(ax,'on');
    for a=1:numel(cfg.architectures)
        values=reshape(M(:,columns(panel),a,:),nh,ns);
        label=sprintf('%s, budget %d',char(cfg.architectures(a)),budgets(a));
        errorbar(ax,cfg.horizons(:),mean(values,2),std(values,0,2),'o-', ...
            'Color',colors(a,:),'DisplayName',label);
    end
    plot(ax,cfg.horizons,C.frozen(:,columns(panel)),'k--', ...
        'DisplayName','Frozen DMD');
    if panel>1
        plot(ax,cfg.horizons,C.frozen(:,6),'k:', ...
            'DisplayName','Field persistence');
    end
    xlabel(ax,'Forecast steps'); ylabel(ax,labels{panel});
    grid(ax,'on'); legend(ax,'Location','best');
end
end

function saveNative(f,folder,index)
prefix=fullfile(folder, ...
    sprintf('kolmogorov_flow_44_neural_coupling__figure_%02d',index));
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
        warning('Code44:PlotExport','Could not export %s: %s',format{1},ME.message);
    end
    if isgraphics(g,'figure'), close(g); end
end
if isgraphics(f,'figure'), set(f,'Visible','on'); end
end
