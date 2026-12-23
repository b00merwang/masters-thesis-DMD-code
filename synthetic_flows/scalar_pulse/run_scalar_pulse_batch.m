function summary = run_scalar_pulse_batch(scripts,export_pdf)
%RUN_SCALAR_PULSE_BATCH Rerun scalar-pulse Codes 1-7 and archive every output.
% Put this file in the scalar_pulse folder and call it with no arguments, or
% pass a subset, e.g. run_scalar_pulse_batch(["scalar_pulse_01_dmd.m"]).
% Each script runs in its own workspace. For each one the runner keeps the
% console text, the full final workspace (-v7.3), every open figure as FIG
% (and PDF when export works), and a copy of the exact script that ran.
% The scripts are not modified. Code 6 retrains Code 3 internally.
% Figures are created invisibly; reopen a saved one with
% openfig('figure_01.fig','visible'). If PDF export hangs (as MATLAB Online
% graphics did for Code 52), rerun with run_scalar_pulse_batch([],false).

here = fileparts(mfilename('fullpath'));
if nargin < 2, export_pdf = true; end
if nargin < 1 || isempty(scripts)
    scripts = "scalar_pulse_0" + (1:7) + ["_dmd","_nn","_seeds","_windows", ...
        "_timesteps","_signal_forecast","_w1_signal"] + ".m";
end
scripts = string(scripts);
stamp = string(datetime('now','Format','yyyyMMdd_HHmmss'));
root = fullfile(here,"scalar_pulse_results_" + stamp);
mkdir(root);

old_folder = cd(here);
restore_folder = onCleanup(@() cd(old_folder));
old_visible = get(groot,'defaultFigureVisible');
set(groot,'defaultFigureVisible','off');
restore_visible = onCleanup(@() set(groot,'defaultFigureVisible',old_visible));

% Record the environment once.
v = ver;
env = table(string({v.Name})',string({v.Version})',string({v.Release})', ...
    'VariableNames',{'product','version','release'});
writetable(env,fullfile(root,'matlab_environment.csv'));

n = numel(scripts);
status = strings(n,1); message = strings(n,1);
seconds = NaN(n,1); n_figures = zeros(n,1);

for j = 1:n
    name = scripts(j);
    assert(isfile(fullfile(here,name)),'Missing %s.',name);
    [~,base] = fileparts(name);
    out = fullfile(root,base); mkdir(out);
    copyfile(fullfile(here,name),fullfile(out,name));
    fprintf('Running %s ...\n',name);
    close all force
    started = tic;
    [status(j),message(j)] = runOne(fullfile(here,name),out);
    seconds(j) = toc(started);
    n_figures(j) = saveFigures(out,export_pdf);
    close all force
    fprintf('  %s in %.1f s, %d figures.\n',status(j),seconds(j),n_figures(j));
end

summary = table(scripts(:),status,seconds,n_figures,message, ...
    'VariableNames',{'script','status','seconds','figures','message'});
writetable(summary,fullfile(root,'run_summary.csv'));
disp(summary)
fprintf('Outputs saved in %s\n',root);
end


function [status,message] = runOne(script__,out__)
% The scripts begin with "clear", which clears this function's workspace,
% so the output folder is kept in appdata rather than a local variable.
setappdata(groot,'scalar_batch_out',out__);
diary(fullfile(out__,'console.txt')); diary on
try
    run(script__);
    status__ = "finished"; message__ = "";
catch err__
    status__ = "error"; message__ = string(err__.message);
    fprintf(2,'%s\n',getReport(err__,'extended','hyperlinks','off'));
end
diary off
out__ = getappdata(groot,'scalar_batch_out');
rmappdata(groot,'scalar_batch_out');
save(fullfile(out__,'workspace.mat'),'-v7.3');
status = status__; message = message__;
end


function count = saveFigures(out,export_pdf)
figures = findall(groot,'Type','figure');
[~,order] = sort([figures.Number]);
figures = figures(order);
count = numel(figures);
for k = 1:count
    base = fullfile(out,sprintf('figure_%02d',k));
    savefig(figures(k),base + ".fig");
    if ~export_pdf, continue, end
    try
        exportgraphics(figures(k),base + ".pdf",'ContentType','vector');
    catch err
        fprintf(2,'  PDF export skipped for figure %d: %s\n',k,err.message);
    end
end
end
